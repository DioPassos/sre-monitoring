"""Shared feature construction for Dynatrace SLO-risk training and serving."""
from collections.abc import Mapping


FEATURES = [
    "cpu_request_utilization_pct",
    "cpu_throttled_mcores",
    "memory_limit_utilization_pct",
    "failure_rate_pct",
    "request_volume_5m",
    "rt_p95_ms",
    "rt_p99_ms",
]


def features_from_metrics(metrics: Mapping[str, float]) -> dict[str, float]:
    cpu_requests = float(metrics["cpu_requests_m"])
    memory_limit = float(metrics["mem_limits_bytes"])
    total_requests = float(metrics["total_requests_5m"])
    if cpu_requests <= 0 or memory_limit <= 0 or total_requests <= 0:
        raise ValueError("CPU request, memory limit, and request volume must be positive.")

    return {
        "cpu_request_utilization_pct": 100.0 * float(metrics["cpu_usage_m"]) / cpu_requests,
        "cpu_throttled_mcores": float(metrics["cpu_throttled_mcores"]),
        "memory_limit_utilization_pct": 100.0 * float(metrics["mem_usage_bytes"]) / memory_limit,
        "failure_rate_pct": 100.0 * float(metrics["failures"]) / total_requests,
        "request_volume_5m": total_requests,
        "rt_p95_ms": float(metrics["rt_p95_us"]) / 1000.0,
        "rt_p99_ms": float(metrics["rt_p99_us"]) / 1000.0,
    }
