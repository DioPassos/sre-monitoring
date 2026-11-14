import csv
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

PROMETHEUS_URL = "http://localhost:9090/api/v1/query_range"

QUERIES = {
    "cpu_usage_percent": '100 * (1 - avg(rate(node_cpu_seconds_total{mode="idle"}[5m])))',
    "ram_usage_percent": '100 * (1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes)'
}

def get_metrics(query, start, end):
    params = urllib.parse.urlencode({
        "query": query,
        "start": start,
        "end": end,
        "step": "15s"
    })

    url = f"{PROMETHEUS_URL}?{params}"

    with urllib.request.urlopen(url) as response:
        data = json.loads(response.read())

    if data["status"] != "success":
        raise RuntimeError(f"Prometheus query failed: {data}")

    metrics = {}

    for series in data["data"]["result"]:
        for timestamp, value in series["values"]:
            metrics[float(timestamp)] = float(value)

    return metrics


end = time.time()
start = end - 3600  # Last 1 hour

cpu_data = get_metrics(QUERIES["cpu_usage_percent"], start, end)
ram_data = get_metrics(QUERIES["ram_usage_percent"], start, end)

timestamps = sorted(set(cpu_data) | set(ram_data))

output_file = "mlops/data/metrics.csv"

with open(output_file, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "timestamp",
        "cpu_usage_percent",
        "ram_usage_percent"
    ])

    for timestamp in timestamps:
        date = datetime.fromtimestamp(
            timestamp, timezone.utc
        ).isoformat()

        writer.writerow([
            date,
            cpu_data.get(timestamp, ""),
            ram_data.get(timestamp, "")
        ])

print(f"Export completed: {output_file}")
print(f"CPU measurements: {len(cpu_data)}")
print(f"RAM measurements: {len(ram_data)}")
print(f"Total timestamps: {len(timestamps)}")
