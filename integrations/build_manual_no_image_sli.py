"""Normalize manually exported frontend SLI counts that exclude image requests."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


DEFAULT_INPUT = Path(
    "data/dynatrace/astroshop_frontend_without_images_manual_input.csv"
)
DEFAULT_OUTPUT = Path(
    "data/dynatrace/astroshop_frontend_sli_without_images_manual_5m.csv"
)
SERVICE_ID = "SERVICE-39720C1E0047A5C0"
SOURCE_TIMEZONE = ZoneInfo("America/Sao_Paulo")
BUCKET_INTERVAL = timedelta(minutes=5)
SLO_ERROR_LIMIT_PERCENT = 0.05
INPUT_COLUMNS = (
    "timestamp_as_pasted",
    "requests_total_5m",
    "errors_5xx_total_5m",
    "requests_without_images_5m",
    "errors_5xx_without_images_5m",
    "requests_images_5m",
    "errors_5xx_images_5m",
)
OUTPUT_COLUMNS = (
    "timestamp_utc",
    "source_timestamp_as_pasted",
    "service_id",
    "requests_5m",
    "errors_5xx_5m",
    "failure_rate_pct",
    "bucket_breach",
    "requests_total_5m",
    "errors_5xx_total_5m",
    "requests_images_5m",
    "errors_5xx_images_5m",
)


def parse_reported_timestamp(value):
    try:
        local_time = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as error:
        raise ValueError(f"Invalid pasted timestamp: {value}") from error
    if local_time.minute % 5 or local_time.second or local_time.microsecond:
        raise ValueError(f"Timestamp is not aligned to five minutes: {value}")

    bucket_start_utc = local_time.replace(
        tzinfo=SOURCE_TIMEZONE
    ).astimezone(timezone.utc)
    return bucket_start_utc + BUCKET_INTERVAL


def parse_count(row, column):
    try:
        value = int(row[column])
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{column} must be a non-negative integer at "
            f"{row.get('timestamp_as_pasted', '<unknown timestamp>')}."
        ) from error
    if value < 0:
        raise ValueError(
            f"{column} must be non-negative at {row['timestamp_as_pasted']}."
        )
    return value


def build_rows(source_rows):
    output_rows = []
    seen_timestamps = set()

    for source_row in source_rows:
        missing_columns = set(INPUT_COLUMNS) - set(source_row)
        if missing_columns:
            raise ValueError(
                "Input is missing columns: "
                + ", ".join(sorted(missing_columns))
            )

        source_timestamp = source_row["timestamp_as_pasted"]
        timestamp = parse_reported_timestamp(source_timestamp)
        timestamp_text = timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")
        if timestamp_text in seen_timestamps:
            raise ValueError(f"Duplicate timestamp: {timestamp_text}")
        seen_timestamps.add(timestamp_text)

        counts = {
            column: parse_count(source_row, column)
            for column in INPUT_COLUMNS[1:]
        }
        requests = counts["requests_without_images_5m"]
        errors = counts["errors_5xx_without_images_5m"]
        if requests <= 0:
            raise ValueError(
                f"Non-positive request count at {source_timestamp}."
            )
        if errors > requests:
            raise ValueError(
                f"Errors exceed requests at {source_timestamp}."
            )
        if counts["requests_total_5m"] != (
            requests + counts["requests_images_5m"]
        ):
            raise ValueError(
                f"Request counts do not reconcile at {source_timestamp}."
            )
        if counts["errors_5xx_total_5m"] != (
            errors + counts["errors_5xx_images_5m"]
        ):
            raise ValueError(
                f"Error counts do not reconcile at {source_timestamp}."
            )

        failure_rate = 100.0 * errors / requests
        output_rows.append(
            {
                "timestamp_utc": timestamp_text,
                "source_timestamp_as_pasted": source_timestamp,
                "service_id": SERVICE_ID,
                "requests_5m": requests,
                "errors_5xx_5m": errors,
                "failure_rate_pct": f"{failure_rate:.12g}",
                "bucket_breach": int(
                    failure_rate > SLO_ERROR_LIMIT_PERCENT
                ),
                "requests_total_5m": counts["requests_total_5m"],
                "errors_5xx_total_5m": counts["errors_5xx_total_5m"],
                "requests_images_5m": counts["requests_images_5m"],
                "errors_5xx_images_5m": counts["errors_5xx_images_5m"],
            }
        )

    if not output_rows:
        raise ValueError("No input rows found.")
    return sorted(output_rows, key=lambda row: row["timestamp_utc"])


def convert_file(input_path, output_path):
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different.")

    with input_path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        missing_columns = set(INPUT_COLUMNS) - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"{input_path} is missing columns: "
                + ", ".join(sorted(missing_columns))
            )
        rows = build_rows(reader)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Gravados {len(rows)} buckets em {output_path}; "
        f"5xx sem imagens: {sum(int(row['errors_5xx_5m']) for row in rows)}; "
        f"buckets violados: {sum(int(row['bucket_breach']) for row in rows)}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    convert_file(args.input, args.output)


if __name__ == "__main__":
    main()
