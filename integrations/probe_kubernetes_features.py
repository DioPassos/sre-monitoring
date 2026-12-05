"""Probe candidate Kubernetes features and namespace dimensions in Dynatrace."""

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request


NAMESPACE_ID = "CLOUD_APPLICATION_NAMESPACE-05D56A6DEBE53BAB"
NAMESPACE_NAME = "astroshop"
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
    "oom_kills": "builtin:kubernetes.container.oom_kills",
    "container_restarts": "builtin:kubernetes.container.restarts",
}
NAMESPACE_DIMENSIONS = (
    ("dt.entity.cloud_application_namespace", NAMESPACE_ID),
    ("k8s.namespace.name", NAMESPACE_NAME),
)


def query(
    base_url,
    token,
    metric,
    dimension=None,
    value=None,
    resolution="5m",
    lookback="now-1h",
    end_time=None,
):
    selector = metric
    if dimension:
        selector += f':filter(eq("{dimension}","{value}"))'
    query_params = {
        "metricSelector": selector,
        "resolution": resolution,
        "from": lookback,
    }
    if end_time:
        query_params["to"] = end_time
    params = urllib.parse.urlencode(query_params)
    request = urllib.request.Request(
        f"{base_url}/api/v2/metrics/query?{params}",
        headers={
            "Accept": "application/json",
            "Authorization": f"Api-Token {token}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.load(response), None
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        return error.code, None, body[:300]


def describe_result(status, payload, error):
    if payload is None:
        return f"HTTP {status}: {error}"
    series = [
        item
        for result in payload.get("result", [])
        for item in result.get("data", [])
    ]
    point_count = sum(len(item.get("timestamps", [])) for item in series)
    values = [
        value
        for item in series
        for value in item.get("values", [])
        if value is not None
    ]
    nonzero_count = sum(float(value) != 0 for value in values)
    sample_dimensions = [
        item.get("dimensionMap", {})
        for item in series[:3]
    ]
    return (
        f"HTTP {status}; resolution={payload.get('resolution')}; "
        f"series={len(series)}; datapoints={point_count}; "
        f"nonzero_datapoints={nonzero_count}; "
        f"sample_dimensions={sample_dimensions}"
    )


def main():
    base_url = os.getenv("DT_BASE_URL", "").rstrip("/")
    token = os.getenv("DT_API_TOKEN", "").strip()
    if not base_url or not token:
        print(
            "Configure DT_BASE_URL and DT_API_TOKEN before running this script.",
            file=sys.stderr,
        )
        return 1

    for label, metric in FEATURE_METRICS.items():
        print(f"\n{label}: {metric}")
        matched_namespace = False
        for dimension, value in NAMESPACE_DIMENSIONS:
            status, payload, error = query(
                base_url, token, metric, dimension, value
            )
            print(
                f"  filter {dimension}={value}: "
                f"{describe_result(status, payload, error)}"
            )
            has_data = payload and any(
                result.get("data") for result in payload.get("result", [])
            )
            if status == 200 and has_data:
                matched_namespace = True
        if not matched_namespace:
            status, payload, error = query(base_url, token, metric)
            print(
                "  unfiltered dimension probe: "
                f"{describe_result(status, payload, error)}"
            )
        if label in {"oom_kills", "container_restarts"}:
            status, payload, error = query(
                base_url,
                token,
                metric,
                "dt.entity.cloud_application_namespace",
                NAMESPACE_ID,
                resolution="1h",
                lookback="now-30d",
            )
            print(
                "  historical 30d check: "
                f"{describe_result(status, payload, error)}"
            )
            status, payload, error = query(
                base_url,
                token,
                metric,
                "dt.entity.cloud_application_namespace",
                NAMESPACE_ID,
                resolution="5m",
                lookback="now-27d",
                end_time="now-20d",
            )
            print(
                "  high-resolution historical 7d check: "
                f"{describe_result(status, payload, error)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
