"""List Dynatrace latency and Kubernetes metric candidates."""

import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request


SEARCH_TEXTS = (
    "kubernetes",
    "service response time",
    "crashloop",
    "container status",
)
PAGE_SIZE = 100
DETAIL_METRIC_IDS = (
    "builtin:service.request.response_time",
    "builtin:service.request.response_time_chart",
    "builtin:service.request.response_time_service_aggregation",
    "builtin:service.response.time",
    "builtin:kubernetes.events",
    "builtin:kubernetes.container.oom_kills",
    "builtin:kubernetes.container.restarts",
)
CANDIDATE_TERMS = re.compile(
    r"cpu|memory|mem|oom|restart|thrott|pod|container|node|limit|namespace|"
    r"ready|response|latency|percentile|crash|loop|waiting|reason|state",
    re.IGNORECASE,
)


def fetch_page(base_url, token, params):
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(
        f"{base_url}/api/v2/metrics?{query}",
        headers={
            "Accept": "application/json",
            "Authorization": f"Api-Token {token}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Dynatrace returned HTTP {error.code} while listing metrics: "
            f"{body[:300]}"
        ) from error


def fetch_metric_descriptor(base_url, token, metric_id):
    encoded_metric_id = urllib.parse.quote(metric_id, safe=":")
    request = urllib.request.Request(
        f"{base_url}/api/v2/metrics/{encoded_metric_id}",
        headers={
            "Accept": "application/json",
            "Authorization": f"Api-Token {token}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response), None
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        return None, f"HTTP {error.code}: {body[:300]}"


def main():
    base_url = os.getenv("DT_BASE_URL", "").rstrip("/")
    token = os.getenv("DT_API_TOKEN", "").strip()
    if not base_url or not token:
        print(
            "Configure DT_BASE_URL and DT_API_TOKEN before running this script.",
            file=sys.stderr,
        )
        return 1

    metrics_by_id = {}
    for search_text in SEARCH_TEXTS:
        params = {"text": search_text, "pageSize": PAGE_SIZE}
        while True:
            page = fetch_page(base_url, token, params)
            for metric in page.get("metrics", []):
                metric_id = metric.get("metricId")
                if metric_id:
                    metrics_by_id[metric_id] = metric
            next_page_key = page.get("nextPageKey")
            if not next_page_key:
                break
            params = {"nextPageKey": next_page_key}

    candidates = [
        metric
        for metric in metrics_by_id.values()
        if CANDIDATE_TERMS.search(
            " ".join(
                (
                    metric.get("metricId", ""),
                    metric.get("displayName", ""),
                    metric.get("description", ""),
                )
            )
        )
    ]
    print(f"Metric descriptors encontrados: {len(metrics_by_id)}")
    print(f"Candidatos de infraestrutura: {len(candidates)}")
    for metric in sorted(candidates, key=lambda item: item.get("metricId", "")):
        dimensions = metric.get("dimensions", [])
        print(f"{metric.get('metricId')} | {metric.get('displayName')}")
        print(
            "  unit: "
            f"{metric.get('unit')}; aggregations: "
            f"{metric.get('aggregationTypes')}; default: "
            f"{metric.get('defaultAggregation')}"
        )
        if dimensions:
            print(f"  dimensions: {', '.join(map(str, dimensions))}")
        entity_type = metric.get("entityType")
        if entity_type:
            print(f"  entityType: {entity_type}")

    print("\nDescritores detalhados para latência e sinais de container:")
    for metric_id in DETAIL_METRIC_IDS:
        descriptor, error = fetch_metric_descriptor(
            base_url, token, metric_id
        )
        if descriptor is None:
            print(f"{metric_id}: {error}")
            continue
        print(f"{metric_id} | {descriptor.get('displayName')}")
        print(
            f"  unit: {descriptor.get('unit')}; "
            f"aggregations: {descriptor.get('aggregationTypes')}; "
            f"default: {descriptor.get('defaultAggregation')}"
        )
        dimensions = descriptor.get("dimensionDefinitions", [])
        if dimensions:
            print(
                "  dimensions: "
                + ", ".join(
                    f"{dimension.get('key')} ({dimension.get('name')})"
                    for dimension in dimensions
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
