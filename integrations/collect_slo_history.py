"""Collect 30-day five-minute SLI history from the Dynatrace Classic API."""

import argparse
import csv
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import time


DEFAULT_SERVICE_ID = "SERVICE-39720C1E0047A5C0"
REQUEST_METRIC = "builtin:service.requestCount.total"
ERROR_METRIC = "builtin:service.errors.fivexx.count"
SAMPLE_INTERVAL_MS = 5 * 60 * 1000
HOUR_MS = 60 * 60 * 1000
DAY_MS = 24 * 60 * 60 * 1000
BUCKETS_PER_HOUR = 12
SLO_ERROR_LIMIT_PERCENT = 0.05
QUERY_CHUNK_MS = DAY_MS
OUTPUT_COLUMNS = [
    "timestamp_utc",
    "service_id",
    "requests_5m",
    "errors_5xx_5m",
    "failure_rate_pct",
    "bucket_breach",
    "target_breach_episode_next_1h",
    "target_breach_episode_next_3h",
]
HOURLY_OUTPUT_COLUMNS = [
    "timestamp_utc",
    "service_id",
    "requests_1h",
    "errors_5xx_1h",
    "failure_rate_pct",
]


def format_api_time(timestamp_ms):
    return datetime.fromtimestamp(
        timestamp_ms / 1000, tz=timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")


def query_metric_chunk(base_url, token, metric, service_id, start_ms, end_ms, resolution):
    from_time = format_api_time(start_ms)
    to_time = format_api_time(end_ms)
    selector = f'{metric}:filter(eq("dt.entity.service","{service_id}"))'
    params = urllib.parse.urlencode(
        {
            "metricSelector": selector,
            "resolution": resolution,
            "from": from_time,
            "to": to_time,
        }
    )
    request = urllib.request.Request(
        f"{base_url}/api/v2/metrics/query?{params}",
        headers={
            "Accept": "application/json",
            "Authorization": f"Api-Token {token}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Dynatrace returned HTTP {error.code} for {metric}: {body[:300]}"
        ) from error

    actual_resolution = payload.get("resolution")
    if payload.get("nextPageKey"):
        raise RuntimeError(
            f"Dynatrace paginated {metric} for {from_time} to {to_time}; "
            "reduce the query chunk size."
        )

    points = {}
    for result in payload.get("result", []):
        for series in result.get("data", []):
            timestamps = series.get("timestamps", [])
            values = series.get("values", [])
            if len(timestamps) != len(values):
                raise ValueError(
                    f"{metric}: timestamps and values have different lengths."
                )
            for timestamp, value in zip(timestamps, values):
                if value is None:
                    continue
                timestamp = int(timestamp)
                if timestamp < start_ms or timestamp >= end_ms:
                    continue
                numeric_value = float(value)
                if timestamp in points and points[timestamp] != numeric_value:
                    raise ValueError(
                        f"{metric}: conflicting values for {service_id} "
                        f"at timestamp {timestamp}."
                    )
                points[timestamp] = numeric_value
    return points, actual_resolution


def query_metric_range(
    base_url, token, metric, service_id, start_ms, end_ms, resolution, chunk_ms
):
    points = {}
    chunk_start = start_ms
    while chunk_start < end_ms:
        chunk_end = min(chunk_start + chunk_ms, end_ms)
        chunk_points, actual_resolution = query_metric_chunk(
            base_url,
            token,
            metric,
            service_id,
            chunk_start,
            chunk_end,
            resolution,
        )
        if actual_resolution != resolution:
            raise RuntimeError(
                f"Dynatrace returned resolution {actual_resolution!r}, not "
                f"{resolution} for {format_api_time(chunk_start)} to "
                f"{format_api_time(chunk_end)} ({metric})."
            )
        points.update(chunk_points)
        chunk_start = chunk_end
    return points


def collect_recent_five_minute(
    base_url, token, service_id, start_ms, end_ms
):
    requests = {}
    errors = {}
    chunk_end = end_ms

    while chunk_end > start_ms:
        chunk_start = max(chunk_end - QUERY_CHUNK_MS, start_ms)
        request_points, request_resolution = query_metric_chunk(
            base_url,
            token,
            REQUEST_METRIC,
            service_id,
            chunk_start,
            chunk_end,
            "5m",
        )
        error_points, error_resolution = query_metric_chunk(
            base_url,
            token,
            ERROR_METRIC,
            service_id,
            chunk_start,
            chunk_end,
            "5m",
        )
        if request_resolution != "5m" or error_resolution != "5m":
            print(
                "Resolução de 5m indisponível antes de "
                f"{format_api_time(chunk_start)}; encerrando o histórico "
                f"de alta resolução nesse limite (requisições: "
                f"{request_resolution}, erros: {error_resolution})."
            )
            break
        requests.update(request_points)
        errors.update(error_points)
        chunk_end = chunk_start

    if not requests or not errors:
        raise RuntimeError(
            "Dynatrace did not return any recent five-minute data for both SLI metrics."
        )
    return requests, errors


def build_dataset(start_ms, end_ms, requests, errors, service_id):
    timestamps = list(range(start_ms, end_ms, SAMPLE_INTERVAL_MS))
    bucket_states = []
    raw_buckets = []

    for timestamp in timestamps:
        request_count = requests.get(timestamp)
        error_count = errors.get(timestamp)
        if request_count is None or error_count is None or request_count <= 0:
            bucket_states.append(None)
            raw_buckets.append((request_count, error_count, None, None))
            continue
        failure_rate = 100.0 * error_count / request_count
        breached = failure_rate > SLO_ERROR_LIMIT_PERCENT
        bucket_states.append(breached)
        raw_buckets.append((request_count, error_count, failure_rate, breached))

    rows = []
    for index, timestamp in enumerate(timestamps):
        future_hour = bucket_states[index + 1 : index + 1 + BUCKETS_PER_HOUR]
        target_1h = None
        if len(future_hour) == BUCKETS_PER_HOUR and all(
            state is not None for state in future_hour
        ):
            target_1h = int(sum(future_hour) >= 3)

        future_three_hours = bucket_states[
            index + 1 : index + 1 + (3 * BUCKETS_PER_HOUR)
        ]
        target_3h = None
        if len(future_three_hours) == 3 * BUCKETS_PER_HOUR and all(
            state is not None for state in future_three_hours
        ):
            target_3h = int(
                any(
                    sum(future_three_hours[offset : offset + BUCKETS_PER_HOUR]) >= 3
                    for offset in range(
                        len(future_three_hours) - BUCKETS_PER_HOUR + 1
                    )
                )
            )

        request_count, error_count, failure_rate, breached = raw_buckets[index]
        rows.append(
            {
                "timestamp_utc": datetime.fromtimestamp(
                    timestamp / 1000, tz=timezone.utc
                ).isoformat(),
                "service_id": service_id,
                "requests_5m": request_count,
                "errors_5xx_5m": error_count,
                "failure_rate_pct": failure_rate,
                "bucket_breach": (
                    int(breached) if breached is not None else None
                ),
                "target_breach_episode_next_1h": target_1h,
                "target_breach_episode_next_3h": target_3h,
            }
        )
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def build_hourly_rows(requests, errors, service_id):
    rows = []
    for timestamp in sorted(requests.keys() & errors.keys()):
        request_count = requests[timestamp]
        error_count = errors[timestamp]
        rows.append(
            {
                "timestamp_utc": datetime.fromtimestamp(
                    timestamp / 1000, tz=timezone.utc
                ).isoformat(),
                "service_id": service_id,
                "requests_1h": request_count,
                "errors_5xx_1h": error_count,
                "failure_rate_pct": (
                    100.0 * error_count / request_count
                    if request_count > 0
                    else None
                ),
            }
        )
    return rows


def write_hourly_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=HOURLY_OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--service-id", default=DEFAULT_SERVICE_ID)
    parser.add_argument(
        "--hourly-output",
        type=Path,
        default=Path("data/dynatrace/astroshop_frontend_sli_30d_hourly.csv"),
    )
    parser.add_argument(
        "--five-minute-output",
        type=Path,
        default=Path("data/dynatrace/astroshop_frontend_sli_5m_available.csv"),
    )
    args = parser.parse_args()
    if args.days <= 0:
        parser.error("--days must be greater than zero.")

    base_url = os.getenv("DT_BASE_URL", "").rstrip("/")
    token = os.getenv("DT_API_TOKEN", "").strip()
    if not base_url or not token:
        print(
            "Configure DT_BASE_URL and DT_API_TOKEN before running this script.",
            file=sys.stderr,
        )
        return 1

    now_ms = int(time() * 1000)
    hourly_end_ms = now_ms // HOUR_MS * HOUR_MS
    expected_hours = args.days * 24
    hourly_start_ms = hourly_end_ms - args.days * DAY_MS - HOUR_MS
    hourly_requests = query_metric_range(
        base_url,
        token,
        REQUEST_METRIC,
        args.service_id,
        hourly_start_ms,
        hourly_end_ms,
        "1h",
        args.days * DAY_MS + HOUR_MS,
    )
    hourly_errors = query_metric_range(
        base_url,
        token,
        ERROR_METRIC,
        args.service_id,
        hourly_start_ms,
        hourly_end_ms,
        "1h",
        args.days * DAY_MS + HOUR_MS,
    )
    hourly_rows = build_hourly_rows(
        hourly_requests, hourly_errors, args.service_id
    )
    if not hourly_rows:
        raise RuntimeError("Dynatrace returned no aligned hourly SLI data.")
    if len(hourly_rows) > expected_hours:
        hourly_rows = hourly_rows[-expected_hours:]
    write_hourly_csv(args.hourly_output, hourly_rows)

    total_requests = sum(row["requests_1h"] for row in hourly_rows)
    total_errors = sum(row["errors_5xx_1h"] for row in hourly_rows)
    if total_requests <= 0:
        raise RuntimeError("The hourly query returned no requests in the selected period.")
    aggregate_rate = 100.0 * total_errors / total_requests
    error_budget = total_requests * (SLO_ERROR_LIMIT_PERCENT / 100.0)
    budget_consumed_percent = 100.0 * total_errors / error_budget
    consecutive_hours = all(
        datetime.fromisoformat(hourly_rows[index]["timestamp_utc"])
        - datetime.fromisoformat(hourly_rows[index - 1]["timestamp_utc"])
        == timedelta(hours=1)
        for index in range(1, len(hourly_rows))
    )
    print(f"Service: {args.service_id}")
    print(
        f"SLI agregado em 1h: {len(hourly_rows)} buckets alinhados "
        f"de {expected_hours} esperados"
    )
    if len(hourly_rows) != expected_hours or not consecutive_hours:
        print(
            "AVISO: a cobertura horária não contém exatamente os buckets "
            "consecutivos esperados; o consumo abaixo não representa "
            "necessariamente todo o período do SLO."
        )
    print(
        f"Taxa 5xx nas horas disponíveis: {aggregate_rate:.4f}%; "
        f"error budget consumido: {budget_consumed_percent:.2f}%"
    )
    print(f"Erros permitidos estimados no período: {error_budget:.0f}")
    print(f"Erros observados no período: {total_errors:.0f}")
    print(f"CSV horário: {args.hourly_output.resolve()}")

    five_minute_end_ms = now_ms // SAMPLE_INTERVAL_MS * SAMPLE_INTERVAL_MS
    five_minute_start_ms = five_minute_end_ms - args.days * DAY_MS
    request_points, error_points = collect_recent_five_minute(
        base_url,
        token,
        args.service_id,
        five_minute_start_ms,
        five_minute_end_ms,
    )
    common_timestamps = request_points.keys() & error_points.keys()
    if not common_timestamps:
        raise RuntimeError(
            "The two five-minute SLI metrics have no timestamps in common."
        )
    dataset_start_ms = min(common_timestamps)
    dataset_end_ms = max(common_timestamps) + SAMPLE_INTERVAL_MS
    rows = build_dataset(
        dataset_start_ms,
        dataset_end_ms,
        request_points,
        error_points,
        args.service_id,
    )
    valid_rows = [row for row in rows if row["bucket_breach"] is not None]
    breach_count = sum(row["bucket_breach"] or 0 for row in valid_rows)
    labels_1h = [
        row["target_breach_episode_next_1h"]
        for row in rows
        if row["target_breach_episode_next_1h"] is not None
    ]
    labels_3h = [
        row["target_breach_episode_next_3h"]
        for row in rows
        if row["target_breach_episode_next_3h"] is not None
    ]
    if not valid_rows:
        raise RuntimeError("Dynatrace returned no aligned five-minute SLI buckets.")

    write_csv(args.five_minute_output, rows)
    coverage_days = (dataset_end_ms - dataset_start_ms) / DAY_MS
    print(f"Histórico 5m disponível: {coverage_days:.1f} dias")
    print(f"Buckets 5m válidos: {len(valid_rows)} de {len(rows)}")
    print(
        f"Buckets de 5m acima de {SLO_ERROR_LIMIT_PERCENT}%: {breach_count}"
    )
    print(
        "Rótulos 1h: "
        f"{sum(labels_1h)} positivos / {len(labels_1h)} conhecidos"
    )
    print(
        "Rótulos 3h: "
        f"{sum(labels_3h)} positivos / {len(labels_3h)} conhecidos"
    )
    print(f"CSV de alta resolução: {args.five_minute_output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
