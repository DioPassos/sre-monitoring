"""Entrainement sur le jeu de reference, evaluation honnete et (option) registre MLflow.

Essai sans enregistrement dans le registre (experience MLflow separee) :
    .venv/bin/python mlops/src/train_reference.py --test-cycle 3 --experiment AI-Cloud-Monitoring-essais
Entrainement officiel (enregistre le modele s'il bat la persistance) :
    .venv/bin/python mlops/src/train_reference.py --register

Donnees supplementaires (ajoutees automatiquement si elles existent) :
    mlops/reference/extra/*/cpu_reference.csv    -> ajoutees a l'entrainement
    mlops/reference/holdout/*/cpu_reference.csv  -> deuxieme test, jamais vu a l'entrainement
Les features sont calculees dans chaque fichier separement (jamais a travers un trou).
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURES, HORIZON_STEPS, TARGET, add_features  # noqa: E402

MODEL_NAME = "cpu-forecaster"
ALIAS = "production"


def split(df, test_cycle):
    """Test = un cycle complet jamais vu. On retire aussi les 20 lignes juste avant le test,
    car leur cible (5 min plus tard) tombe deja dans le cycle de test."""
    if test_cycle in df["cycle"].values:
        first_test = df.index[df["cycle"] == test_cycle][0]
        test = df[df["cycle"] == test_cycle]
        method = f"cycle {test_cycle} en test"
    else:
        first_test = int(len(df) * 0.8)
        test = df[df.index >= first_test]
        method = "20 % les plus recents en test (pas de cycles)"
    train = df[df.index < first_test - HORIZON_STEPS]
    return train, test, method


def load_segment(path):
    """Un fichier = une periode continue : features calculees a l'interieur seulement."""
    raw = pd.read_csv(path).sort_values("timestamp").reset_index(drop=True)
    return add_features(raw).dropna(subset=FEATURES + [TARGET])


def load_many(pattern):
    paths = sorted(glob.glob(pattern))
    frames = [load_segment(p) for p in paths]
    return (pd.concat(frames, ignore_index=True) if frames else None), paths


def scores(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="mlops/reference/cpu_reference.csv")
    parser.add_argument("--test-cycle", type=int, default=4)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--experiment", default="AI-Cloud-Monitoring")
    parser.add_argument("--extra", default="mlops/reference/extra/*/cpu_reference.csv")
    parser.add_argument("--holdout", default="mlops/reference/holdout/*/cpu_reference.csv")
    args = parser.parse_args()

    data_path = Path(args.data)
    metadata_path = data_path.parent / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}

    raw = pd.read_csv(data_path).sort_values("timestamp").reset_index(drop=True)
    df = add_features(raw).dropna(subset=FEATURES + [TARGET])
    train, test, method = split(df, args.test_cycle)
    if len(train) < 50 or len(test) < 20:
        print(f"ERREUR : pas assez de donnees (entrainement : {len(train)}, test : {len(test)}).")
        sys.exit(1)

    main_train_samples = len(train)
    extra, extra_paths = load_many(args.extra)
    if extra is not None:
        train = pd.concat([train, extra], ignore_index=True)
    holdout, holdout_paths = load_many(args.holdout)

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    # Reference a battre : "dans 5 minutes, ce sera comme maintenant"
    persistence = scores(y_test, X_test["cpu_usage_percent"])

    print(f"Donnees : {data_path} | decoupage : {method}")
    print(f"Exemples : entrainement = {len(train)} (dont {len(train) - main_train_samples} venant de "
          f"{len(extra_paths)} periode(s) supplementaire(s)) | test = {len(test)}")
    if holdout is not None:
        hold_persistence = scores(holdout[TARGET], holdout["cpu_usage_percent"])
        print(f"Deuxieme test (repos reel, {len(holdout)} exemples) : persistance MAE = {hold_persistence['MAE']:.2f}")
    print(f"Persistance (test 1) : MAE = {persistence['MAE']:.2f}")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(args.experiment)

    candidates = {
        "random-forest": RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=3,
                                               random_state=42, n_jobs=1),
        "linear-regression": LinearRegression(),
    }
    results = []
    for name, model in candidates.items():
        with mlflow.start_run(run_name=f"{name}-tendance") as run:
            model.fit(X_train, y_train)
            s = scores(y_test, model.predict(X_test))
            hold = scores(holdout[TARGET], model.predict(holdout[FEATURES])) if holdout is not None else None
            mlflow.log_params({
                "model": type(model).__name__, "features": ",".join(FEATURES),
                "horizon_minutes": 5, "split": method, "training_samples": len(train),
                "testing_samples": len(test), "data_file": str(data_path),
                "data_sha256": metadata.get("sha256", "inconnu"),
                "extra_periods": len(extra_paths), "holdout_periods": len(holdout_paths),
                **({k: v for k, v in model.get_params().items()
                    if k in ("n_estimators", "max_depth", "min_samples_leaf")}),
            })
            mlflow.log_metrics({**s, "persistence_MAE": persistence["MAE"],
                                "improvement_vs_persistence_pct":
                                    100 * (persistence["MAE"] - s["MAE"]) / persistence["MAE"],
                                **({"holdout_MAE": hold["MAE"], "holdout_persistence_MAE": hold_persistence["MAE"]}
                                   if hold else {})})
            info = mlflow.sklearn.log_model(model, name="model", input_example=X_train.head(3),
                                            skops_trusted_types=["sklearn.tree._tree.Tree"])
            results.append({"name": name, "run_id": run.info.run_id, "model_uri": info.model_uri, **s})
            print(f"{name:20s} : MAE = {s['MAE']:.2f} | RMSE = {s['RMSE']:.2f} | R2 = {s['R2']:.3f}"
                  + (f" | repos reel : MAE = {hold['MAE']:.2f}" if hold else ""))

    best = min(results, key=lambda r: r["MAE"])
    valid = best["MAE"] < persistence["MAE"]
    gain = 100 * (persistence["MAE"] - best["MAE"]) / persistence["MAE"]
    print(f"\nMeilleur modele : {best['name']} (MAE = {best['MAE']:.2f}, {gain:+.1f} % par rapport a la persistance)")

    summary = {"best": best, "persistence_MAE": persistence["MAE"], "valid": valid, "registered_version": None}
    if not valid:
        print("VERDICT : REFUSE - le modele ne bat pas la persistance. Rien n'est enregistre dans le registre.")
    elif not args.register:
        print("VERDICT : VALIDE - mais mode essai : rien n'est enregistre dans le registre (ajouter --register).")
    else:
        version = mlflow.register_model(best["model_uri"], MODEL_NAME).version
        MlflowClient().set_registered_model_alias(MODEL_NAME, ALIAS, version)
        summary["registered_version"] = version
        print(f"VERDICT : VALIDE - enregistre comme {MODEL_NAME} version {version}, etiquette '{ALIAS}'.")

    Path("mlops/data").mkdir(parents=True, exist_ok=True)
    Path("mlops/data/last_training.json").write_text(json.dumps(summary, indent=2, default=str))
    if args.register and not valid:
        sys.exit(1)


if __name__ == "__main__":
    main()
