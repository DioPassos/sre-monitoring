"""Join five-minute SLI labels and Kubernetes features for offline analysis."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

from collect_slo_features import FEATURE_METRICS, SAMPLE_INTERVAL_MS


DEFAULT_SLI_INPUT = Path("data/dynatrace/astroshop_frontend_sli_5m_available.csv")
DEFAULT_FEATURE_INPUT = Path(
    "data/dynatrace/astroshop_frontend_features_5m.csv"
)
DEFAULT_OUTPUT = Path(
    "data/dynatrace/astroshop_frontend_slo_training_5m.csv"
)
SLI_FEATURE_COLUMNS = [
    "requests_5m",
    "errors_5xx_5m",
    "failure_rate_pct",
    "bucket_breach",
]
TARGET_COLUMNS = [
    "target_breach_episode_next_1h",
    "target_breach_episode_next_3h",
]
TRAILING_WINDOWS = {
    "15m": 3,
    "30m": 6,
    "60m": 12,
}


def read_timestamp_rows(path, required_columns):
    rows = {}
    with path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        fieldnames = set(reader.fieldnames or [])
        missing_columns = set(required_columns) - fieldnames
        if missing_columns:
            raise ValueError(
                f"{path} is missing columns: {', '.join(sorted(missing_columns))}"
            )
        for row in reader:
            timestamp = row["timestamp_utc"]
            if timestamp in rows:
                raise ValueError(f"{path} has duplicate timestamp {timestamp}.")
            rows[timestamp] = row
    if not rows:
        raise ValueError(f"No data rows found in {path}.")
    return rows


def parse_optional_float(value):
    if value is None or value == "":
        return None
    return float(value)


def parse_timestamp(timestamp):
    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp has no timezone: {timestamp}")
    return int(parsed.timestamp() * 1000)


def trailing_failure_rate(rows, start_index, end_index):
    window = rows[start_index : end_index + 1]
    if len(window) != end_index - start_index + 1:
        return None
    requests = [parse_optional_float(row["requests_5m"]) for row in window]
    errors = [parse_optional_float(row["errors_5xx_5m"]) for row in window]
    if any(value is None for value in requests + errors):
        return None
    total_requests = sum(requests)
    if total_requests <= 0:
        return None
    return 100.0 * sum(errors) / total_requests


def trailing_metric_rate(
    sli_rows, feature_rows, start_index, end_index, metric_column
):
    sli_window = sli_rows[start_index : end_index + 1]
    feature_window = feature_rows[start_index : end_index + 1]
    expected_length = end_index - start_index + 1
    if len(sli_window) != expected_length or len(feature_window) != expected_length:
        return None
    requests = [
        parse_optional_float(row["requests_5m"]) for row in sli_window
    ]
    errors = [
        parse_optional_float(row.get(metric_column)) for row in feature_window
    ]
    if any(value is None for value in requests + errors):
        return None
    total_requests = sum(requests)
    if total_requests <= 0:
        return None
    return 100.0 * sum(errors) / total_requests


def trailing_breach_count(rows, start_index, end_index):
    window = rows[start_index : end_index + 1]
    if len(window) != end_index - start_index + 1:
        return None
    breaches = [
        parse_optional_float(row["bucket_breach"])
        for row in window
    ]
    if any(value is None for value in breaches):
        return None
    return int(sum(breaches))


def build_dataset_rows(sli_rows, feature_rows):
    sli_timestamps = set(sli_rows)
    feature_timestamps = set(feature_rows)
    if sli_timestamps != feature_timestamps:
        missing_features = sorted(sli_timestamps - feature_timestamps)
        missing_sli = sorted(feature_timestamps - sli_timestamps)
        raise ValueError(
            "SLI and feature timestamps do not match "
            f"(missing features: {len(missing_features)}, "
            f"missing SLI: {len(missing_sli)})."
        )

    timestamps = sorted(sli_timestamps, key=parse_timestamp)
    parsed_timestamps = [parse_timestamp(timestamp) for timestamp in timestamps]
    for previous, current in zip(parsed_timestamps, parsed_timestamps[1:]):
        if current - previous != SAMPLE_INTERVAL_MS:
            raise ValueError(
                "The SLI timeline is not a continuous five-minute series."
            )

    ordered_sli_rows = [sli_rows[timestamp] for timestamp in timestamps]
    ordered_feature_rows = [
        feature_rows[timestamp] for timestamp in timestamps
    ]
    dataset_rows = []
    for index, timestamp in enumerate(timestamps):
        sli_row = sli_rows[timestamp]
        feature_row = feature_rows[timestamp]
        output = {"timestamp_utc": timestamp}
        for column in SLI_FEATURE_COLUMNS:
            output[column] = parse_optional_float(sli_row[column])
        output["http_4xx_rate_pct"] = trailing_metric_rate(
            ordered_sli_rows,
            ordered_feature_rows,
            index,
            index,
            "errors_4xx_sum",
        )

        for window_name, window_size in TRAILING_WINDOWS.items():
            start_index = index - window_size + 1
            output[f"failure_rate_trailing_{window_name}_pct"] = (
                trailing_failure_rate(ordered_sli_rows, start_index, index)
                if start_index >= 0
                else None
            )
            output[f"http_4xx_rate_trailing_{window_name}_pct"] = (
                trailing_metric_rate(
                    ordered_sli_rows,
                    ordered_feature_rows,
                    start_index,
                    index,
                    "errors_4xx_sum",
                )
                if start_index >= 0
                else None
            )
        start_index = index - TRAILING_WINDOWS["60m"] + 1
        output["breached_buckets_trailing_60m"] = (
            trailing_breach_count(ordered_sli_rows, start_index, index)
            if start_index >= 0
            else None
        )

        for feature_name in FEATURE_METRICS:
            output[f"{feature_name}_sum"] = parse_optional_float(
                feature_row.get(f"{feature_name}_sum")
            )
        for column in TARGET_COLUMNS:
            output[column] = parse_optional_float(sli_row[column])
        dataset_rows.append(output)
    return dataset_rows


def output_columns():
    columns = [
        "timestamp_utc",
        *SLI_FEATURE_COLUMNS,
        "http_4xx_rate_pct",
    ]
    for window_name in TRAILING_WINDOWS:
        columns.append(f"failure_rate_trailing_{window_name}_pct")
        columns.append(f"http_4xx_rate_trailing_{window_name}_pct")
    columns.append("breached_buckets_trailing_60m")
    columns.extend(f"{name}_sum" for name in FEATURE_METRICS)
    columns.extend(TARGET_COLUMNS)
    return columns


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=output_columns())
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows, output_path):
    print(f"Linhas no dataset: {len(rows)}")
    for target in TARGET_COLUMNS:
        known = [row[target] for row in rows if row[target] is not None]
        positives = sum(value == 1 for value in known)
        print(
            f"{target}: {positives} positivos / "
            f"{len(known) - positives} negativos / "
            f"{len(rows) - len(known)} desconhecidos"
        )
    for feature_name in FEATURE_METRICS:
        column = f"{feature_name}_sum"
        observed = sum(row[column] is not None for row in rows)
        print(f"{feature_name}: {observed}/{len(rows)} buckets com dados")
    print(f"Dataset preparado: {output_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sli-input", type=Path, default=DEFAULT_SLI_INPUT)
    parser.add_argument(
        "--features-input", type=Path, default=DEFAULT_FEATURE_INPUT
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    required_sli_columns = [
        "timestamp_utc",
        *SLI_FEATURE_COLUMNS,
        *TARGET_COLUMNS,
    ]
    required_feature_columns = [
        "timestamp_utc",
        *(f"{name}_sum" for name in FEATURE_METRICS),
    ]
    sli_rows = read_timestamp_rows(args.sli_input, required_sli_columns)
    feature_rows = read_timestamp_rows(
        args.features_input, required_feature_columns
    )
    rows = build_dataset_rows(sli_rows, feature_rows)
    write_csv(args.output, rows)
    print_summary(rows, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
