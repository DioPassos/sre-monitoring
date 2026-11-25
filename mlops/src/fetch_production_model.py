"""Telecharge le modele etiquete 'production' dans le registre MLflow
et le prepare pour l'image Docker de l'API (mlops/models/).

    .venv/bin/python mlops/src/fetch_production_model.py
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURES  # noqa: E402

MODEL_NAME = "cpu-forecaster"
ALIAS = "production"
OUTPUT_DIR = Path("mlops/models")


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    try:
        version = MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS)
    except Exception as error:
        print(f"ERREUR : aucun modele '{MODEL_NAME}' avec l'etiquette '{ALIAS}' dans MLflow ({error}).")
        print("Lancer d'abord : .venv/bin/python mlops/src/train_reference.py --register")
        sys.exit(1)

    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")

    # Securite : le modele doit attendre exactement les features de features.py
    expected = list(FEATURES)
    actual = list(getattr(model, "feature_names_in_", []))
    if actual != expected:
        print(f"ERREUR : le modele attend {actual}, mais features.py fournit {expected}.")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUTPUT_DIR / "cpu_model.pkl")
    info = {
        "name": MODEL_NAME, "alias": ALIAS, "version": str(version.version), "run_id": version.run_id,
        "features": expected, "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUTPUT_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"Modele {MODEL_NAME} version {version.version} ({ALIAS}) pret : {OUTPUT_DIR / 'cpu_model.pkl'}")


if __name__ == "__main__":
    main()
