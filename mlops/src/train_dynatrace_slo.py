"""Train exploratory XGBoost models for the Astroshop Dynatrace SLO pilot."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier, __version__ as XGBOOST_VERSION


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = (
    ROOT / "data/dynatrace/astroshop_frontend_slo_split_5m.csv"
)
DEFAULT_OUTPUT_DIR = ROOT / "mlops/models/dynatrace_pilot"
TARGETS = {
    "1h": "target_breach_episode_next_1h",
    "3h": "target_breach_episode_next_3h",
}
SLI_FEATURES = [
    "requests_5m",
    "errors_5xx_5m",
    "failure_rate_pct",
    "bucket_breach",
    "failure_rate_trailing_15m_pct",
    "failure_rate_trailing_30m_pct",
    "failure_rate_trailing_60m_pct",
    "breached_buckets_trailing_60m",
]
FOURXX_FEATURES = [
    "errors_4xx_sum",
    "http_4xx_rate_pct",
    "http_4xx_rate_trailing_15m_pct",
    "http_4xx_rate_trailing_30m_pct",
    "http_4xx_rate_trailing_60m_pct",
]
LATENCY_FEATURES = [
    "response_time_p95_ms_sum",
    "response_time_p99_ms_sum",
]
INFRA_FEATURES = [
    "cpu_usage_sum",
    "cpu_throttled_sum",
    "cpu_requests_sum",
    "cpu_limits_sum",
    "memory_working_set_sum",
    "memory_requests_sum",
    "memory_limits_sum",
    "desired_pods_sum",
    "running_pods_sum",
]
CONTAINER_EVENT_FEATURES = [
    "oom_kills_sum",
    "container_restarts_sum",
    "crashloopbackoff_events_sum",
]
FEATURE_SETS = {
    "sli_only": SLI_FEATURES,
    "sli_plus_4xx": SLI_FEATURES + FOURXX_FEATURES,
    "infrastructure_only": INFRA_FEATURES,
    "combined": SLI_FEATURES + INFRA_FEATURES,
    "combined_plus_4xx": SLI_FEATURES + INFRA_FEATURES + FOURXX_FEATURES,
    "combined_plus_4xx_latency": (
        SLI_FEATURES + INFRA_FEATURES + FOURXX_FEATURES + LATENCY_FEATURES
    ),
    "combined_plus_4xx_container_signals": (
        SLI_FEATURES
        + INFRA_FEATURES
        + FOURXX_FEATURES
        + CONTAINER_EVENT_FEATURES
    ),
    "combined_plus_4xx_reliability_signals": (
        SLI_FEATURES
        + INFRA_FEATURES
        + FOURXX_FEATURES
        + LATENCY_FEATURES
        + CONTAINER_EVENT_FEATURES
    ),
}
FINAL_FEATURE_SET = "combined_plus_4xx"
LATENCY_FEATURE_SET = "combined_plus_4xx_latency"
SPARSE_FEATURE_SET = "combined_plus_4xx_container_signals"
ALL_RELIABILITY_FEATURE_SET = "combined_plus_4xx_reliability_signals"
SPLITS = ("train", "validation", "test")


def load_dataset(path):
    frame = pd.read_csv(path)
    required = {
        "temporal_split",
        *TARGETS.values(),
        *SLI_FEATURES,
        *FOURXX_FEATURES,
        *LATENCY_FEATURES,
        *INFRA_FEATURES,
        *CONTAINER_EVENT_FEATURES,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{path} contains no rows.")
    if not set(frame["temporal_split"].dropna()).issubset(
        {*SPLITS, "purged_train_validation", "purged_validation_test"}
    ):
        raise ValueError(f"{path} contains unknown temporal split names.")
    return frame


def partition_xy(frame, split_name, target_column, feature_columns):
    partition = frame[frame["temporal_split"] == split_name]
    labels = pd.to_numeric(partition[target_column], errors="coerce")
    known = labels.notna()
    features = partition.loc[known, feature_columns].apply(
        pd.to_numeric, errors="raise"
    )
    labels = labels.loc[known].astype(int)
    if features.empty:
        raise ValueError(
            f"No labeled {target_column} samples in {split_name}."
        )
    if set(labels.unique()) != {0, 1}:
        raise ValueError(
            f"{split_name} {target_column} must contain both classes."
        )
    return features, labels


def make_model():
    return XGBClassifier(
        n_estimators=600,
        max_depth=3,
        learning_rate=0.03,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42,
        n_jobs=1,
        verbosity=0,
        early_stopping_rounds=40,
    )


def score_model(model, features, labels):
    scores = model.predict_proba(features)[:, 1]
    predictions = scores >= 0.5
    return {
        "samples": int(len(labels)),
        "positive_samples": int(labels.sum()),
        "prevalence_baseline_average_precision": float(labels.mean()),
        "average_precision": float(
            average_precision_score(labels, scores)
        ),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "brier_score": float(brier_score_loss(labels, scores)),
        "precision_at_0_5": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall_at_0_5": float(
            recall_score(labels, predictions, zero_division=0)
        ),
    }


def threshold_tradeoff(scores, labels, thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)):
    negative_count = int((labels == 0).sum())
    rows = []
    for threshold in thresholds:
        predictions = scores >= threshold
        false_positives = int(((predictions) & (labels == 0)).sum())
        rows.append(
            {
                "score_threshold": threshold,
                "precision": float(
                    precision_score(labels, predictions, zero_division=0)
                ),
                "recall": float(
                    recall_score(labels, predictions, zero_division=0)
                ),
                "false_positive_rate": (
                    false_positives / negative_count if negative_count else 0.0
                ),
                "predicted_positive_samples": int(predictions.sum()),
            }
        )
    return rows


def train_horizon(frame, horizon, target_column, output_dir):
    partitions = {
        (split_name, feature_set): partition_xy(
            frame, split_name, target_column, feature_columns
        )
        for feature_set, feature_columns in FEATURE_SETS.items()
        for split_name in SPLITS
    }
    results = {}
    selected_model = None
    baseline_combined_model = None
    latency_feature_model = None
    sparse_feature_model = None
    all_reliability_model = None
    for feature_set, feature_columns in FEATURE_SETS.items():
        train_x, train_y = partitions[("train", feature_set)]
        validation_x, validation_y = partitions[("validation", feature_set)]
        model = make_model()
        model.fit(
            train_x,
            train_y,
            eval_set=[(validation_x, validation_y)],
            verbose=False,
        )
        results[feature_set] = {
            "features": feature_columns,
            "train": {
                "samples": int(len(train_y)),
                "positive_samples": int(train_y.sum()),
            },
            "validation": score_model(model, validation_x, validation_y),
            "best_iteration": int(model.best_iteration),
        }
        if feature_set == FINAL_FEATURE_SET:
            selected_model = model
        elif feature_set == "combined":
            baseline_combined_model = model
        elif feature_set == LATENCY_FEATURE_SET:
            latency_feature_model = model
        elif feature_set == SPARSE_FEATURE_SET:
            sparse_feature_model = model
        elif feature_set == ALL_RELIABILITY_FEATURE_SET:
            all_reliability_model = model

    for feature_set, model in (
        ("combined", baseline_combined_model),
        (FINAL_FEATURE_SET, selected_model),
        (LATENCY_FEATURE_SET, latency_feature_model),
        (SPARSE_FEATURE_SET, sparse_feature_model),
        (ALL_RELIABILITY_FEATURE_SET, all_reliability_model),
    ):
        test_x, test_y = partitions[("test", feature_set)]
        results[feature_set]["test"] = score_model(model, test_x, test_y)
        results[feature_set]["test"]["best_iteration"] = int(
            model.best_iteration
        )

    validation_x, validation_y = partitions[
        ("validation", FINAL_FEATURE_SET)
    ]
    validation_scores = selected_model.predict_proba(validation_x)[:, 1]
    results[FINAL_FEATURE_SET]["validation"]["threshold_tradeoff"] = (
        threshold_tradeoff(validation_scores, validation_y)
    )

    model_path = output_dir / (
        f"astroshop_frontend_slo_risk_with_4xx_{horizon}.pkl"
    )
    joblib.dump(selected_model, model_path)
    return results, model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    frame = load_dataset(args.dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "model_library": "XGBoost",
        "model_library_version": XGBOOST_VERSION,
        "probabilities_calibrated": False,
        "decision_threshold_selected": False,
        "additional_feature_policy": (
            "Latency percentiles, OOM kills, container restarts, and "
            "CrashLoopBackOff warning events are compared as challenger "
            "features. Missing values are not replaced with zero."
        ),
        "fourxx_policy": (
            "4xx metrics are predictor features only; target labels remain "
            "based exclusively on 5xx SLI breaches."
        ),
        "split_method": (
            "Chronological 60/20/20 with 36 purged five-minute rows "
            "before validation and test."
        ),
        "evaluation_note": (
            "Metrics are bucket-level and exploratory. Positive windows "
            "overlap and are not independent incident counts."
        ),
        "targets": {},
    }

    for horizon, target_column in TARGETS.items():
        results, model_path = train_horizon(
            frame,
            horizon,
            target_column,
            args.output_dir,
        )
        report["targets"][horizon] = {
            "target_column": target_column,
            "feature_set_results": results,
            "selected_model_file": str(model_path),
        }
        print(f"\nAlvo {horizon}: {target_column}")
        for feature_set, metrics in results.items():
            validation = metrics["validation"]
            print(
                f"  {feature_set} validação: AP="
                f"{validation['average_precision']:.4f} "
                f"(baseline={validation['prevalence_baseline_average_precision']:.4f}), "
                f"ROC-AUC={validation['roc_auc']:.4f}"
            )
        for feature_set in (
            "combined",
            FINAL_FEATURE_SET,
            LATENCY_FEATURE_SET,
            SPARSE_FEATURE_SET,
            ALL_RELIABILITY_FEATURE_SET,
        ):
            test = results[feature_set]["test"]
            print(
                f"  {feature_set} teste: "
                f"AP={test['average_precision']:.4f} "
                f"(baseline={test['prevalence_baseline_average_precision']:.4f}), "
                f"ROC-AUC={test['roc_auc']:.4f}, "
                f"precision@0.5={test['precision_at_0_5']:.4f}, "
                f"recall@0.5={test['recall_at_0_5']:.4f}"
            )
        print("  Trade-off de threshold na validação (scores não calibrados):")
        for point in results[FINAL_FEATURE_SET]["validation"][
            "threshold_tradeoff"
        ]:
            print(
                f"    {point['score_threshold']:.1f}: "
                f"precision={point['precision']:.3f}, "
                f"recall={point['recall']:.3f}, "
                f"FPR={point['false_positive_rate']:.3f}"
            )
        print(f"  teste usa feature set: {FINAL_FEATURE_SET}")
        print(f"  modelo salvo: {args.output_dir / model_path.name}")

    report_path = args.output_dir / "astroshop_frontend_slo_metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "\nScores XGBoost não calibrados; não são probabilidades operacionais. "
        "Métricas de validação/teste são por bucket e exploratórias."
    )
    print(f"Relatório salvo: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
