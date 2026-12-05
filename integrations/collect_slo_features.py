"""Collect five-minute SLI context and Kubernetes features for Astroshop."""

import argparse
import csv
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


NAMESPACE_ID = "CLOUD_APPLICATION_NAMESPACE-05D56A6DEBE53BAB"
SERVICE_ID = "SERVICE-39720C1E0047A5C0"
SAMPLE_INTERVAL_MS = 5 * 60 * 1000
DAY_MS = 24 * 60 * 60 * 1000
DEFAULT_CHUNK_DAYS = 7
SLI_INPUT = Path("data/dynatrace/astroshop_frontend_sli_5m_available.csv")
DEFAULT_OUTPUT = Path("data/dynatrace/astroshop_frontend_features_5m.csv")

FEATURE_METRICS = {
    "cpu_usage": "builtin:kubernetes.workload.cpu_usage",
    "cpu_throttled": "builtin:kubernetes.workload.cpu_throttled",
    "cpu_requests": "builtin:kubernetes.workload.requests_cpu",
    "cpu_limits": "builtin:kubernetes.workload.limits_cpu",
    "memory_working_set": "builtin:kubernetes.workload.memory_working_set",
    "memory_requests": "builtin:kubernetes.workload.requests_memory",
    "memory_limits": "builtin:kubernetes.workload.limits_memory",
    "desired_pods": "builtin:kubernetes.workload.pods_desired",
    "running_pods": "builtin:kubernetes.pods",
    "errors_4xx": "builtin:service.errors.fourxx.count",
    "response_time_p95_ms": "builtin:service.response.time",
    "response_time_p99_ms": "builtin:service.response.time",
    "crashloopbackoff_events": "builtin:kubernetes.events",
    "oom_kills": "builtin:kubernetes.container.oom_kills",
    "container_restarts": "builtin:kubernetes.container.restarts",
}
PRIMARY_FILTERS = {
    "errors_4xx": ("dt.entity.service", SERVICE_ID),
    "response_time_p95_ms": ("dt.entity.service", SERVICE_ID),
    "response_time_p99_ms": ("dt.entity.service", SERVICE_ID),
}
EXTRA_FILTERS = {
    "running_pods": (
        ("pod_condition", "Ready"),
        ("pod_phase", "Running"),
    ),
    "crashloopbackoff_events": (
        ("k8s.event.reason", "CrashLoopBackOff"),
        ("k8s.event.type", "Warning"),
    ),
}
METRIC_TRANSFORMATIONS = {
    "response_time_p95_ms": "percentile(95)",
    "response_time_p99_ms": "percentile(99)",
}
FEATURE_VALUE_SCALES = {
    "response_time_p95_ms": 0.001,
    "response_time_p99_ms": 0.001,
}


def parse_timestamp(timestamp):
    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp has no timezone: {timestamp}")
    return int(parsed.astimezone(timezone.utc).timestamp() * 1000)


def format_api_time(timestamp_ms):
    return datetime.fromtimestamp(
        timestamp_ms / 1000, tz=timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_sli_timestamps(path):
    timestamps = {}
    with path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        if "timestamp_utc" not in (reader.fieldnames or []):
            raise ValueError(f"{path} does not contain timestamp_utc.")
        for row in reader:
            timestamp_text = row["timestamp_utc"]
            timestamp_ms = parse_timestamp(timestamp_text)
            if timestamp_ms % SAMPLE_INTERVAL_MS:
                raise ValueError(
                    f"SLI timestamp is not aligned to five minutes: "
                    f"{timestamp_text}"
                )
            if timestamp_ms in timestamps:
                raise ValueError(f"Duplicate SLI timestamp: {timestamp_text}")
            timestamps[timestamp_ms] = timestamp_text
    if not timestamps:
        raise ValueError(f"No SLI timestamps found in {path}.")
    return dict(sorted(timestamps.items()))


def metric_selector(
    metric_id,
    extra_filters=(),
    primary_filter=("dt.entity.cloud_application_namespace", NAMESPACE_ID),
):
    filters = [
        primary_filter,
        *extra_filters,
    ]
    expressions = [
        f'eq("{dimension}","{value}")'
        for dimension, value in filters
    ]
    predicate = expressions[0]
    if len(expressions) > 1:
        predicate = f"and({','.join(expressions)})"
    return f"{metric_id}:filter({predicate})"


def feature_selector(feature_name):
    selector = metric_selector(
        FEATURE_METRICS[feature_name],
        EXTRA_FILTERS.get(feature_name, ()),
        PRIMARY_FILTERS.get(
            feature_name,
            ("dt.entity.cloud_application_namespace", NAMESPACE_ID),
        ),
    )
    transformation = METRIC_TRANSFORMATIONS.get(feature_name)
    if transformation:
        selector = f"{selector}:{transformation}"
    return selector


def scale_feature_points(feature_name, points):
    scale = FEATURE_VALUE_SCALES.get(feature_name, 1.0)
    if scale == 1.0:
        return points
    return {
        timestamp: (total * scale, series_count)
        for timestamp, (total, series_count) in points.items()
    }


def aggregate_result(result, metric_id, start_ms, end_ms):
    aggregated = {}
    for series in result.get("data", []):
        timestamps = series.get("timestamps", [])
        values = series.get("values", [])
        if len(timestamps) != len(values):
            raise ValueError(
                f"{metric_id}: timestamps and values have different lengths."
            )
        for timestamp, value in zip(timestamps, values):
            if value is None:
                continue
            timestamp = int(timestamp)
            if timestamp < start_ms or timestamp >= end_ms:
                continue
            numeric_value = float(value)
            total, series_count = aggregated.get(timestamp, (0.0, 0))
            aggregated[timestamp] = (total + numeric_value, series_count + 1)
    return aggregated


def matches_metric_id(returned_metric_id, metric_id):
    return returned_metric_id == metric_id or returned_metric_id.startswith(
        f"{metric_id}:"
    )


def points_in_chunk(points, start_ms, end_ms):
    return {
        timestamp: values
        for timestamp, values in points.items()
        if start_ms <= timestamp < end_ms
    }


def query_metric_chunk(
    base_url, token, feature_name, metric_id, start_ms, end_ms
):
    selector = feature_selector(feature_name)
    params = urllib.parse.urlencode(
        {
            "metricSelector": selector,
            "resolution": "5m",
            "from": format_api_time(start_ms),
            "to": format_api_time(end_ms),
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
            f"Dynatrace returned HTTP {error.code} for {metric_id} "
            f"({format_api_time(start_ms)} to {format_api_time(end_ms)}): "
            f"{body[:300]}"
        ) from error

    if payload.get("nextPageKey"):
        raise RuntimeError(
            f"Dynatrace paginated {metric_id} for "
            f"{format_api_time(start_ms)} to {format_api_time(end_ms)}. "
            "Retry with a smaller --chunk-days value."
        )
    actual_resolution = payload.get("resolution")
    if not actual_resolution:
        raise RuntimeError(
            f"Dynatrace did not report a resolution for {metric_id}."
        )
    if actual_resolution != "5m":
        return {}, actual_resolution

    points = {}
    for result in payload.get("result", []):
        returned_metric_id = result.get("metricId")
        if returned_metric_id and not matches_metric_id(
            returned_metric_id, metric_id
        ):
            raise ValueError(
                f"Expected {metric_id}, received {returned_metric_id}."
            )
        chunk_points = aggregate_result(
            result, metric_id, start_ms, end_ms
        )
        for timestamp, (total, count) in chunk_points.items():
            previous_total, previous_count = points.get(
                timestamp, (0.0, 0)
            )
            points[timestamp] = (
                previous_total + total,
                previous_count + count,
            )
    return scale_feature_points(feature_name, points), actual_resolution


def collect_feature_points(
    base_url, token, start_ms, end_ms, chunk_days=DEFAULT_CHUNK_DAYS
):
    if chunk_days <= 0:
        raise ValueError("chunk_days must be greater than zero.")
    chunk_ms = chunk_days * DAY_MS
    feature_points = {name: {} for name in FEATURE_METRICS}

    for feature_name, metric_id in FEATURE_METRICS.items():
        print(f"Coletando {feature_name} ({metric_id})")
        chunk_start = start_ms
        while chunk_start < end_ms:
            chunk_end = min(chunk_start + chunk_ms, end_ms)
            query_start = chunk_start - SAMPLE_INTERVAL_MS
            points, resolution = query_metric_chunk(
                base_url,
                token,
                feature_name,
                metric_id,
                query_start,
                chunk_end,
            )
            if resolution != "5m":
                print(
                    f"AVISO: {feature_name} sem resolução 5m de "
                    f"{format_api_time(chunk_start)} a "
                    f"{format_api_time(chunk_end)} "
                    f"(Dynatrace retornou {resolution}); período ficará "
                    "ausente no CSV."
                )
            else:
                chunk_points = points_in_chunk(
                    points, chunk_start, chunk_end
                )
                for timestamp, values in chunk_points.items():
                    if timestamp in feature_points[feature_name]:
                        raise ValueError(
                            f"{feature_name}: duplicate timestamp "
                            f"{format_api_time(timestamp)} across chunks."
                        )
                    feature_points[feature_name][timestamp] = values
            chunk_start = chunk_end
    return feature_points


def build_feature_rows(timestamps, feature_points):
    rows = []
    for timestamp_ms, timestamp_text in timestamps.items():
        row = {"timestamp_utc": timestamp_text}
        for feature_name in FEATURE_METRICS:
            points = feature_points.get(feature_name, {})
            value = points.get(timestamp_ms)
            row[f"{feature_name}_sum"] = value[0] if value else None
            row[f"{feature_name}_series_count"] = value[1] if value else None
        rows.append(row)
    return rows


def write_csv(path, rows):
    columns = ["timestamp_utc"]
    for feature_name in FEATURE_METRICS:
        columns.extend(
            [f"{feature_name}_sum", f"{feature_name}_series_count"]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sli-input", type=Path, default=SLI_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chunk-days", type=int, default=DEFAULT_CHUNK_DAYS)
    args = parser.parse_args()
    if args.chunk_days <= 0:
        parser.error("--chunk-days must be greater than zero.")

    base_url = os.getenv("DT_BASE_URL", "").rstrip("/")
    token = os.getenv("DT_API_TOKEN", "").strip()
    if not base_url or not token:
        print(
            "Configure DT_BASE_URL and DT_API_TOKEN before running this script.",
            file=sys.stderr,
        )
        return 1

    timestamps = load_sli_timestamps(args.sli_input)
    start_ms = min(timestamps)
    end_ms = max(timestamps) + SAMPLE_INTERVAL_MS
    feature_points = collect_feature_points(
        base_url,
        token,
        start_ms,
        end_ms,
        args.chunk_days,
    )
    rows = build_feature_rows(timestamps, feature_points)
    write_csv(args.output, rows)

    print(
        f"Buckets alinhados ao SLI: {len(rows)} "
        f"({format_api_time(start_ms)} a {format_api_time(end_ms)})"
    )
    for feature_name, points in feature_points.items():
        observed = sum(timestamp in points for timestamp in timestamps)
        nonzero = sum(
            points[timestamp][0] != 0
            for timestamp in timestamps
            if timestamp in points
        )
        print(
            f"{feature_name}: {observed}/{len(rows)} buckets com dados; "
            f"{nonzero} buckets com soma não-zero"
        )
    print(f"CSV de features: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
