"""Train a pilot XGBoost classifier for 60-minute Dynatrace event risk."""
import argparse
import json
import re
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier, __version__ as XGBOOST_VERSION

from slo_features import FEATURES, features_from_metrics

ROOT = Path(__file__).resolve().parents[2]
HORIZON = timedelta(minutes=60)
SAMPLE_INTERVAL = timedelta(minutes=5)
HORIZON_STEPS = HORIZON // SAMPLE_INTERVAL
SLO_FAILURE_LIMIT_PCT = 1.0
POSITIVE_CATEGORIES = {"AVAILABILITY", "ERROR"}
METRIC_COLUMNS = [
    "cpu_usage_m",
    "cpu_requests_m",
    "cpu_throttled_mcores",
    "mem_usage_bytes",
    "mem_limits_bytes",
    "total_requests_5m",
    "failures",
    "rt_p95_us",
    "rt_p99_us",
]


def parse_locale_number(value):
    text = str(value).strip()
    if text.lower() in {"", "null", "nan", "none"}:
        return np.nan

    multiplier = 1000.0 if text[-1:].lower() == "k" else 1.0
    if multiplier != 1.0:
        text = text[:-1]
    text = re.sub(r"[^0-9,.\-+]", "", text)
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    return float(text) * multiplier


def read_metrics(path, timestamp_column, required_columns, unique_timestamps=True):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set([timestamp_column, *required_columns]) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing required columns: {sorted(missing)}")
    frame[timestamp_column] = pd.to_datetime(
        frame[timestamp_column], format="%d/%m/%Y, %H:%M:%S", errors="coerce"
    )
    if frame[timestamp_column].isna().any():
        raise ValueError(f"{path}: contains invalid timestamps.")
    if unique_timestamps and frame[timestamp_column].duplicated().any():
        raise ValueError(f"{path}: contains duplicate timestamps.")
    return frame


def load_training_data(cpu_path, service_path, events_path, workload, service):
    cpu = read_metrics(
        cpu_path,
        "timestamp",
        [
            "k8s.workload.name",
            "cpu_usage_m",
            "cpu_requests_m",
            "cpu_throttled",
            "mem_usage_bytes",
            "mem_limits_bytes",
        ],
        unique_timestamps=False,
    )
    service_metrics = read_metrics(
        service_path,
        "timestamp",
        ["dt.service.name", "total", "failures", "rt_p95_us", "rt_p99_us"],
        unique_timestamps=False,
    )
    cpu = cpu[cpu["k8s.workload.name"] == workload].copy()
    service_metrics = service_metrics[service_metrics["dt.service.name"] == service].copy()
    if cpu.empty or service_metrics.empty:
        raise ValueError(
            f"No matching measurements for workload={workload!r}, service={service!r}."
        )
    for path, frame in ((cpu_path, cpu), (service_path, service_metrics)):
        if frame["timestamp"].duplicated().any():
            raise ValueError(f"{path}: selected workload/service has duplicate timestamps.")

    cpu_timestamps = set(cpu["timestamp"])
    service_timestamps = set(service_metrics["timestamp"])
    if cpu_timestamps != service_timestamps:
        raise ValueError(
            "CPU/memory and service CSV timestamps do not match "
            f"({len(cpu_timestamps - service_timestamps)} CPU-only, "
            f"{len(service_timestamps - cpu_timestamps)} service-only)."
        )

    cpu["cpu_throttled_mcores"] = cpu["cpu_throttled"].map(parse_locale_number)
    cpu["mem_usage_bytes"] = cpu["mem_usage_bytes"].map(parse_locale_number)
    cpu["mem_limits_bytes"] = cpu["mem_limits_bytes"].map(parse_locale_number)
    cpu["cpu_usage_m"] = cpu["cpu_usage_m"].map(parse_locale_number)
    cpu["cpu_requests_m"] = cpu["cpu_requests_m"].map(parse_locale_number)
    service_metrics["total_requests_5m"] = service_metrics["total"].map(parse_locale_number)
    for column in ("failures", "rt_p95_us", "rt_p99_us"):
        service_metrics[column] = service_metrics[column].map(parse_locale_number)
    invalid_counts = (
        service_metrics["failures"].notna()
        & service_metrics["total_requests_5m"].notna()
        & (
            (service_metrics["failures"] < 0)
            | (service_metrics["total_requests_5m"] <= 0)
            | (service_metrics["failures"] > service_metrics["total_requests_5m"])
        )
    )
    if invalid_counts.any():
        raise ValueError(f"{service_path}: contains invalid failure/request counts.")

    merged = cpu[["timestamp", *METRIC_COLUMNS[:5]]].merge(
        service_metrics[
            [
                "timestamp",
                "total_requests_5m",
                "failures",
                "rt_p95_us",
                "rt_p99_us",
            ]
        ],
        on="timestamp",
        how="inner",
        validate="one_to_one",
    ).sort_values("timestamp").reset_index(drop=True)

    events = read_metrics(
        events_path,
        "event.start",
        [
            "event.category",
            "event.end",
            "root_cause_entity_name",
            "affected_entity_names",
        ],
        unique_timestamps=False,
    )
    events["event.end"] = pd.to_datetime(
        events["event.end"], format="%d/%m/%Y, %H:%M:%S", errors="coerce"
    )
    if events["event.end"].isna().any():
        raise ValueError(f"{events_path}: contains invalid event end timestamps.")
    events["event.category"] = events["event.category"].str.strip().str.upper()
    categorized_events = events[events["event.category"].isin(POSITIVE_CATEGORIES)].copy()
    time_window_events = categorized_events[
        (categorized_events["event.end"] > merged["timestamp"].min())
        & (categorized_events["event.start"] <= merged["timestamp"].max() + HORIZON)
    ]
    entity_names = (
        time_window_events["root_cause_entity_name"].fillna("")
        + " "
        + time_window_events["affected_entity_names"].fillna("")
    )
    relevant_events = time_window_events[
        entity_names.str.contains(service, case=False, regex=False)
    ].copy()
    unrelated_event_count = len(time_window_events) - len(relevant_events)
    intervals = list(zip(relevant_events["event.start"], relevant_events["event.end"]))
    service_by_timestamp = service_metrics.set_index("timestamp")
    all_timestamps = set(service_by_timestamp.index)
    labels = []
    actual_breaches = 0
    censored = 0
    for timestamp in merged["timestamp"]:
        future_timestamps = [
            timestamp + SAMPLE_INTERVAL * step
            for step in range(1, HORIZON_STEPS + 1)
        ]
        if not all(future_timestamp in all_timestamps for future_timestamp in future_timestamps):
            labels.append(np.nan)
            censored += 1
            continue
        future = service_by_timestamp.loc[future_timestamps]
        if future[["total_requests_5m", "failures"]].isna().any().any():
            labels.append(np.nan)
            censored += 1
            continue
        future_total = float(future["total_requests_5m"].sum())
        future_failures = float(future["failures"].sum())
        if future_total <= 0:
            raise ValueError(f"Non-positive request volume in future window after {timestamp}.")
        measured_breach = 100.0 * future_failures / future_total > SLO_FAILURE_LIMIT_PCT
        actual_breaches += int(measured_breach)
        event_overlap = any(
            start <= timestamp + HORIZON and end > timestamp for start, end in intervals
        )
        labels.append(int(measured_breach or event_overlap))
    merged["event_risk"] = labels
    missing_features = merged[METRIC_COLUMNS].isna().any(axis=1)
    data = merged.loc[~missing_features & merged["event_risk"].notna()].copy().reset_index(drop=True)
    data["event_risk"] = data["event_risk"].astype(int)
    feature_records = [
        features_from_metrics(row)
        for row in data[METRIC_COLUMNS].to_dict(orient="records")
    ]
    feature_frame = pd.DataFrame(feature_records, columns=FEATURES)
    return (
        data,
        feature_frame,
        len(relevant_events),
        unrelated_event_count,
        int(missing_features.sum()),
        actual_breaches,
        censored,
    )


def make_model(labels):
    label_values = np.asarray(labels, dtype=int)
    positive_count = int(np.count_nonzero(label_values == 1))
    negative_count = int(np.count_nonzero(label_values == 0))
    if positive_count == 0 or negative_count == 0:
        raise ValueError("XGBoost training requires both positive and negative labels.")
    return XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=negative_count / positive_count,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )


def make_synthetic_positives(reference, sample_count, seed=42):
    rng = np.random.default_rng(seed)
    synthetic = []
    for index in range(sample_count):
        row = reference.iloc[int(rng.integers(len(reference)))].to_dict()
        scenario = index % 3
        row["failure_rate_pct"] = float(rng.uniform(0.0, 0.8))
        if scenario == 0:
            row["cpu_request_utilization_pct"] = float(rng.uniform(85.0, 145.0))
            row["cpu_throttled_mcores"] = float(rng.uniform(10.0, 60.0))
            row["memory_limit_utilization_pct"] = float(rng.uniform(45.0, 85.0))
            row["rt_p95_ms"] = float(rng.uniform(40.0, 350.0))
            row["rt_p99_ms"] = float(rng.uniform(100.0, 1500.0))
        elif scenario == 1:
            row["cpu_request_utilization_pct"] = float(rng.uniform(25.0, 75.0))
            row["cpu_throttled_mcores"] = float(rng.uniform(0.0, 5.0))
            row["memory_limit_utilization_pct"] = float(rng.uniform(90.0, 99.0))
            row["rt_p95_ms"] = float(rng.uniform(30.0, 250.0))
            row["rt_p99_ms"] = float(rng.uniform(80.0, 1300.0))
        else:
            row["cpu_request_utilization_pct"] = float(rng.uniform(25.0, 90.0))
            row["cpu_throttled_mcores"] = float(rng.uniform(0.0, 10.0))
            row["memory_limit_utilization_pct"] = float(rng.uniform(25.0, 80.0))
            row["rt_p95_ms"] = float(rng.uniform(100.0, 400.0))
            row["rt_p99_ms"] = float(rng.uniform(300.0, 2500.0))
        synthetic.append(row)
    return pd.DataFrame(synthetic, columns=FEATURES)


def evaluate(model, features, labels):
    probabilities = model.predict_proba(features)[:, list(model.classes_).index(1)]
    predictions = probabilities >= 0.5
    scores = {"brier_score": float(brier_score_loss(labels, probabilities))}
    observed_classes = set(labels)
    if observed_classes == {0, 1}:
        scores["precision_at_0_5"] = float(
            precision_score(labels, predictions, zero_division=0)
        )
        scores["recall_at_0_5"] = float(
            recall_score(labels, predictions, zero_division=0)
        )
        scores["roc_auc"] = float(roc_auc_score(labels, probabilities))
    elif observed_classes == {0}:
        scores["false_positive_rate_at_0_5"] = float(np.mean(predictions))
    elif observed_classes == {1}:
        scores["false_negative_rate_at_0_5"] = float(np.mean(~predictions))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, default=ROOT / "CPU,memoria.csv")
    parser.add_argument("--service-metrics", type=Path, default=ROOT / "erro,volume,latencia.csv")
    parser.add_argument("--events", type=Path, default=ROOT / "eventos.csv")
    parser.add_argument("--workload", default="cart")
    parser.add_argument("--service", default="astroshop-cart")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "mlops" / "models")
    parser.add_argument(
        "--synthetic-positive-samples",
        type=int,
        default=60,
        help="Number of labeled synthetic early-warning examples added to training only (0 disables).",
    )
    args = parser.parse_args()

    if args.synthetic_positive_samples < 0:
        raise SystemExit("--synthetic-positive-samples cannot be negative.")
    (
        data,
        features,
        event_count,
        unrelated_event_count,
        missing_count,
        actual_breaches,
        censored_count,
    ) = load_training_data(args.cpu, args.service_metrics, args.events, args.workload, args.service)
    labels = data["event_risk"].astype(int)
    real_positive_count = int(labels.sum())
    if event_count == 0 and actual_breaches == 0 and args.synthetic_positive_samples == 0:
        raise SystemExit(
            "No real SLO breach or AVAILABILITY/ERROR event is available, and synthetic examples are disabled."
        )
    if len(data) < 40:
        raise SystemExit(f"Only {len(data)} usable rows; at least 40 are required for this pilot.")

    split_index = int(len(data) * 0.8)
    test_start = data.loc[split_index, "timestamp"]
    train_mask = data["timestamp"] + HORIZON < test_start
    train_mask.iloc[split_index:] = False
    train_indices = np.flatnonzero(train_mask.to_numpy())
    test_indices = np.arange(split_index, len(data))
    synthetic_features = make_synthetic_positives(
        features.iloc[train_indices], args.synthetic_positive_samples
    )
    train_features = pd.concat(
        [features.iloc[train_indices], synthetic_features], ignore_index=True
    )
    train_labels = pd.concat(
        [
            labels.iloc[train_indices],
            pd.Series(np.ones(len(synthetic_features), dtype=int)),
        ],
        ignore_index=True,
    )
    if not len(train_indices) or len(set(train_labels)) < 2:
        raise SystemExit("Chronological training split does not contain both event and non-event labels.")

    test_scores = None
    test_positive_count = int(labels.iloc[test_indices].sum())
    evaluation_model = make_model(train_labels)
    evaluation_model.fit(train_features, train_labels)
    if len(test_indices):
        test_scores = evaluate(
            evaluation_model,
            features.iloc[test_indices],
            labels.iloc[test_indices],
        )

    final_synthetic_features = make_synthetic_positives(
        features, args.synthetic_positive_samples
    )
    final_training_features = pd.concat(
        [features, final_synthetic_features], ignore_index=True
    )
    final_training_labels = pd.concat(
        [labels, pd.Series(np.ones(len(final_synthetic_features), dtype=int))],
        ignore_index=True,
    )
    final_model = make_model(final_training_labels)
    final_model.fit(final_training_features, final_training_labels)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "slo_risk_model.pkl"
    info_path = args.output_dir / "slo_model_info.json"
    joblib.dump(final_model, model_path)

    info = {
        "model": "XGBClassifier",
        "model_library_version": XGBOOST_VERSION,
        "features": FEATURES,
        "horizon_minutes": 60,
        "slo_target": "At least 99% successful requests in a 30-minute window",
        "label_source": (
            "Real labels: a measured >1% failure rate in the next 60 minutes OR an overlapping "
            f"Dynatrace AVAILABILITY/ERROR event matching {args.service}. Synthetic positive scenarios are added to "
            "training only and assume a future >1% failure rate; they are not production observations."
        ),
        "synthetic_label_assumption": (
            "Illustrative CPU/memory/error precursors are labeled positive by assumption; "
            "no synthetic raw future metric values are generated."
        ),
        "probability_calibrated": False,
        "real_training_samples": len(data),
        "synthetic_positive_samples": len(final_synthetic_features),
        "training_samples_including_synthetic": len(data) + len(final_synthetic_features),
        "real_positive_samples": real_positive_count,
        "positive_event_episodes": event_count,
        "unrelated_event_episodes_excluded": unrelated_event_count,
        "measured_historical_slo_breach_windows": actual_breaches,
        "missing_metric_rows_excluded": missing_count,
        "incomplete_future_windows_excluded": censored_count,
        "chronological_test_samples": len(test_indices),
        "chronological_test_positive_samples": test_positive_count,
        "chronological_test_has_real_positive_labels": bool(test_positive_count),
        "chronological_test_scores": test_scores,
        "model_file": str(model_path),
    }
    info_path.write_text(json.dumps(info, indent=2))

    print(f"Usable real rows: {len(data)} (missing metrics excluded: {missing_count})")
    print(
        f"Real positives: {real_positive_count}; measured SLO breaches: {actual_breaches}; "
        f"service-matched events: {event_count}; unrelated events excluded: {unrelated_event_count}"
    )
    print(f"Synthetic positives added to training only: {len(final_synthetic_features)}")
    print(f"Incomplete future windows excluded: {censored_count}")
    print(f"Chronological holdout: {len(test_indices)} rows, {test_positive_count} positives")
    if test_scores is None:
        print("Holdout scores unavailable.")
    else:
        print("Chronological real-data holdout scores (exploratory, not calibrated):")
        for name, value in test_scores.items():
            print(f"  {name}: {value:.4f}")
        if test_positive_count == 0:
            print("Holdout has no positive labels; these scores do not measure event detection.")
    print(f"Pilot model saved to {model_path}")


if __name__ == "__main__":
    main()
