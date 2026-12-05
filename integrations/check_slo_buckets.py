"""Check aligned five-minute SLO buckets for selected Dynatrace services."""

import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone


BASE_URL = os.getenv("DT_BASE_URL", "").rstrip("/")
TOKEN = os.getenv("DT_API_TOKEN", "").strip()
SERVICE_IDS = (
    "SERVICE-39720C1E0047A5C0",
    "SERVICE-4271E5CCD3E292C5",
)
REQUEST_METRIC = "builtin:service.requestCount.total"
ERROR_METRIC = "builtin:service.errors.fivexx.count"
BUCKET_MS = 5 * 60 * 1000
BUCKETS_PER_HOUR = 12
SLO_ERROR_LIMIT_PERCENT = 0.05


def query_metric(metric, service_id):
    selector = f'{metric}:filter(eq("dt.entity.service","{service_id}"))'
    params = urllib.parse.urlencode(
        {
            "metricSelector": selector,
            "resolution": "5m",
            "from": "now-24h",
        }
    )
    request = urllib.request.Request(
        f"{BASE_URL}/api/v2/metrics/query?{params}",
        headers={
            "Accept": "application/json",
            "Authorization": f"Api-Token {TOKEN}",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)

    points = {}
    for result in payload.get("result", []):
        for series in result.get("data", []):
            timestamps = series.get("timestamps", [])
            values = series.get("values", [])
            if len(timestamps) != len(values):
                raise ValueError(f"{metric}: timestamps and values have different lengths.")
            for timestamp, value in zip(timestamps, values):
                if value is None:
                    continue
                timestamp = int(timestamp)
                if timestamp in points:
                    raise ValueError(
                        f"{metric}: multiple series returned for {service_id} "
                        f"at {timestamp}."
                    )
                points[timestamp] = float(value)
    return points


def main():
    if not BASE_URL or not TOKEN:
        print(
            "Configure DT_BASE_URL and DT_API_TOKEN before running this script.",
            file=sys.stderr,
        )
        return 1

    for service_id in SERVICE_IDS:
        requests = query_metric(REQUEST_METRIC, service_id)
        errors = query_metric(ERROR_METRIC, service_id)
        rows = []
        for timestamp in sorted(requests.keys() & errors.keys()):
            request_count = requests[timestamp]
            if request_count <= 0:
                continue
            error_count = errors[timestamp]
            error_percent = 100.0 * error_count / request_count
            rows.append(
                (timestamp, request_count, error_count, error_percent,
                 error_percent > SLO_ERROR_LIMIT_PERCENT)
            )

        print(f"\nServiço: {service_id}")
        print(
            f"Buckets alinhados: {len(rows)}; "
            f"requisições: {sum(row[1] for row in rows):.0f}; "
            f"erros 5xx: {sum(row[2] for row in rows):.0f}"
        )
        if not rows:
            print("Sem buckets com dados válidos nas duas métricas.")
            continue

        breaches = [row for row in rows if row[4]]
        aggregate_percent = 100.0 * sum(row[2] for row in rows) / sum(
            row[1] for row in rows
        )
        print(
            f"Taxa agregada 24h: {aggregate_percent:.4f}%; "
            f"buckets acima de {SLO_ERROR_LIMIT_PERCENT}%: {len(breaches)}"
        )

        qualifying_windows = []
        for start in range(len(rows) - BUCKETS_PER_HOUR + 1):
            window = rows[start : start + BUCKETS_PER_HOUR]
            contiguous = all(
                window[index][0] - window[index - 1][0] == BUCKET_MS
                for index in range(1, len(window))
            )
            if contiguous and sum(row[4] for row in window) >= 3:
                qualifying_windows.append(window[0][0])
        print(
            "Janelas móveis completas de 1h com pelo menos 3 buckets violados: "
            f"{len(qualifying_windows)}"
        )

        for timestamp, _, _, error_percent, _ in breaches[:10]:
            time_utc = datetime.fromtimestamp(
                timestamp / 1000, tz=timezone.utc
            ).isoformat()
            print(f"  {time_utc}: {error_percent:.4f}% de 5xx")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
