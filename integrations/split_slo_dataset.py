"""Create a chronological train/validation/test split with a three-hour purge."""

import argparse
import csv
from pathlib import Path

from build_slo_feature_dataset import DEFAULT_OUTPUT, parse_timestamp
from collect_slo_features import SAMPLE_INTERVAL_MS


DEFAULT_SPLIT_OUTPUT = Path(
    "data/dynatrace/astroshop_frontend_slo_split_5m.csv"
)
TRAIN_FRACTION = 0.60
VALIDATION_FRACTION = 0.20
PURGE_BUCKETS = 36
TARGET_COLUMNS = (
    "target_breach_episode_next_1h",
    "target_breach_episode_next_3h",
)
CORE_FEATURE_COLUMNS = (
    "cpu_usage_sum",
    "cpu_throttled_sum",
    "cpu_requests_sum",
    "cpu_limits_sum",
    "memory_working_set_sum",
    "memory_requests_sum",
    "memory_limits_sum",
    "desired_pods_sum",
    "running_pods_sum",
)


def load_dataset(path):
    with path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        required = {
            "timestamp_utc",
            *TARGET_COLUMNS,
            *CORE_FEATURE_COLUMNS,
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{path} is missing columns: {', '.join(sorted(missing))}"
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"No data rows found in {path}.")
    timestamps = [parse_timestamp(row["timestamp_utc"]) for row in rows]
    if any(
        current - previous != SAMPLE_INTERVAL_MS
        for previous, current in zip(timestamps, timestamps[1:])
    ):
        raise ValueError(
            "The dataset timeline must be continuous and aligned to five minutes."
        )
    return rows


def assign_splits(rows, purge_buckets=PURGE_BUCKETS):
    row_count = len(rows)
    train_boundary = int(row_count * TRAIN_FRACTION)
    validation_boundary = int(
        row_count * (TRAIN_FRACTION + VALIDATION_FRACTION)
    )
    validation_start = train_boundary
    test_start = validation_boundary
    if (
        purge_buckets <= 0
        or train_boundary - purge_buckets <= 0
        or validation_boundary - purge_buckets <= validation_start
        or validation_boundary >= row_count
    ):
        raise ValueError(
            "Dataset is too short for the requested chronological split "
            "and purge window."
        )

    assigned = []
    for index, row in enumerate(rows):
        if index < train_boundary - purge_buckets:
            split = "train"
        elif index < train_boundary:
            split = "purged_train_validation"
        elif index < validation_boundary - purge_buckets:
            split = "validation"
        elif index < validation_boundary:
            split = "purged_validation_test"
        else:
            split = "test"
        assigned.append({**row, "temporal_split": split})
    return assigned


def positive_runs(rows, target_column):
    runs = 0
    in_run = False
    for row in rows:
        value = row[target_column]
        positive = value != "" and float(value) == 1.0
        if positive and not in_run:
            runs += 1
        in_run = positive
    return runs


def print_summary(rows, output_path):
    split_names = (
        "train",
        "purged_train_validation",
        "validation",
        "purged_validation_test",
        "test",
    )
    print(
        "Split cronológico: 60% treino / 20% validação / 20% teste; "
        f"purga de {PURGE_BUCKETS * 5} minutos nas fronteiras."
    )
    for split_name in split_names:
        subset = [row for row in rows if row["temporal_split"] == split_name]
        if not subset:
            continue
        print(
            f"{split_name}: {len(subset)} linhas "
            f"({subset[0]['timestamp_utc']} a {subset[-1]['timestamp_utc']})"
        )
        if split_name.startswith("purged_"):
            continue
        missing_core = sum(
            any(row[column] == "" for column in CORE_FEATURE_COLUMNS)
            for row in subset
        )
        print(f"  linhas com feature principal ausente: {missing_core}")
        for target in TARGET_COLUMNS:
            known = [
                row[target]
                for row in subset
                if row[target] != ""
            ]
            positives = sum(float(value) == 1.0 for value in known)
            print(
                f"  {target}: {positives} positivos / "
                f"{len(known) - positives} negativos / "
                f"{len(subset) - len(known)} desconhecidos; "
                f"{positive_runs(subset, target)} sequências positivas "
                "contíguas"
            )
    print(
        "Sequências positivas contíguas são janelas sobrepostas, "
        "não incidentes independentes."
    )
    print(f"Arquivo de splits: {output_path.resolve()}")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [*rows[0].keys()]
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_SPLIT_OUTPUT)
    args = parser.parse_args()

    rows = load_dataset(args.input)
    split_rows = assign_splits(rows)
    write_csv(args.output, split_rows)
    print_summary(split_rows, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
