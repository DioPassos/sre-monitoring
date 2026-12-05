"""Non-destructive diagnostics for the Dynatrace Classic Environment API."""

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request


def get(base_url, token, path, params=None):
    query = urllib.parse.urlencode(params or {})
    url = f"{base_url}{path}" + (f"?{query}" if query else "")
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "Authorization": f"Api-Token {token}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            status = response.status
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as error:
        status = error.code
        body = error.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as error:
        print(f"{path} -> error: {error.reason}")
        return

    print(f"{path} -> {status}")
    try:
        parsed = json.loads(body)
        print(json.dumps(parsed, ensure_ascii=False)[:500])
    except json.JSONDecodeError:
        print(body[:500])
    print()


def main():
    base_url = os.getenv("DT_BASE_URL", "").rstrip("/")
    token = os.getenv("DT_API_TOKEN", "").strip()
    if not base_url or not token:
        print(
            "Configure DT_BASE_URL and DT_API_TOKEN before running this script.",
            file=sys.stderr,
        )
        return 1

    get(
        base_url,
        token,
        "/api/v2/metrics",
        {"text": "service.request", "pageSize": 5},
    )
    get(
        base_url,
        token,
        "/api/v2/entities",
        {
            "entitySelector": 'type(SERVICE),entityName.startsWith("astroshop-")',
            "pageSize": 20,
        },
    )
    get(
        base_url,
        token,
        "/api/v2/metrics/query",
        {
            "metricSelector": "builtin:service.requestCount.total",
            "resolution": "5m",
            "from": "now-2h",
        },
    )
    get(
        base_url,
        token,
        "/api/v2/problems",
        {"from": "now-30d", "pageSize": 50},
    )
    get(
        base_url,
        token,
        "/api/v2/metrics",
        {"text": "kubernetes", "pageSize": 20},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
