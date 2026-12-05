"""Collect Dynatrace problems affecting the Astroshop frontend service."""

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

from collect_slo_features import SERVICE_ID


DEFAULT_OUTPUT = Path(
    "data/dynatrace/astroshop_frontend_problems_30d.csv"
)
DEFAULT_FROM = "now-30d"
DEFAULT_TO = "now"
DEFAULT_PAGE_SIZE = 100
OUTPUT_COLUMNS = [
    "problem_id",
    "display_id",
    "title",
    "impact_level",
    "severity_level",
    "status",
    "start_time_utc",
    "end_time_utc",
    "root_cause_entity_id",
    "root_cause_entity_name",
    "affected_entity_ids",
    "affected_entity_names",
]


def fetch_page(
    base_url, token, from_time, to_time, page_size, next_page_key=None
):
    if next_page_key:
        params = {"nextPageKey": next_page_key}
    else:
        params = {
            "from": from_time,
            "to": to_time,
            "pageSize": page_size,
        }
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(
        f"{base_url}/api/v2/problems?{query}",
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
            f"Dynatrace returned HTTP {error.code} for Problems API: "
            f"{body[:300]}"
        ) from error


def problem_entities(problem):
    affected = problem.get("affectedEntities") or []
    root_cause = problem.get("rootCauseEntity") or {}
    if not isinstance(affected, list):
        affected = []
    if not isinstance(root_cause, dict):
        root_cause = {}
    return affected, root_cause


def normalize_entity_id(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("id", "entityId", "entity_id"):
            nested_value = value.get(key)
            if isinstance(nested_value, str):
                return nested_value
    return ""


def affects_service(problem, service_id=SERVICE_ID):
    affected, root_cause = problem_entities(problem)
    entity_ids = {
        normalize_entity_id(entity.get("entityId"))
        for entity in affected
        if isinstance(entity, dict)
    }
    entity_ids.add(normalize_entity_id(root_cause.get("entityId")))
    return service_id in entity_ids


def format_timestamp(timestamp_ms):
    if timestamp_ms is None:
        return ""
    timestamp = datetime.fromtimestamp(
        int(timestamp_ms) / 1000, tz=timezone.utc
    )
    return timestamp.isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def serialize_problem(problem):
    affected, root_cause = problem_entities(problem)
    return {
        "problem_id": problem.get("problemId", ""),
        "display_id": problem.get("displayId", ""),
        "title": problem.get("title", ""),
        "impact_level": problem.get("impactLevel", ""),
        "severity_level": problem.get("severityLevel", ""),
        "status": problem.get("status", ""),
        "start_time_utc": format_timestamp(problem.get("startTime")),
        "end_time_utc": format_timestamp(problem.get("endTime")),
        "root_cause_entity_id": normalize_entity_id(
            root_cause.get("entityId")
        ),
        "root_cause_entity_name": root_cause.get("name", ""),
        "affected_entity_ids": json.dumps(
            [
                normalize_entity_id(entity.get("entityId"))
                for entity in affected
                if isinstance(entity, dict)
                and normalize_entity_id(entity.get("entityId"))
            ],
            ensure_ascii=False,
        ),
        "affected_entity_names": json.dumps(
            [
                entity["name"]
                for entity in affected
                if isinstance(entity, dict) and entity.get("name")
            ],
            ensure_ascii=False,
        ),
    }


def collect_problems(
    base_url,
    token,
    from_time=DEFAULT_FROM,
    to_time=DEFAULT_TO,
    page_size=DEFAULT_PAGE_SIZE,
):
    if page_size <= 0:
        raise ValueError("page_size must be greater than zero.")

    collected = []
    total_received = 0
    next_page_key = None
    seen_page_keys = set()
    while True:
        payload = fetch_page(
            base_url,
            token,
            from_time,
            to_time,
            page_size,
            next_page_key,
        )
        problems = payload.get("problems", [])
        if not isinstance(problems, list):
            raise ValueError("Dynatrace Problems API returned invalid problems.")
        total_received += len(problems)
        collected.extend(
            serialize_problem(problem)
            for problem in problems
            if affects_service(problem)
        )
        next_page_key = payload.get("nextPageKey")
        if not next_page_key:
            break
        if next_page_key in seen_page_keys:
            raise RuntimeError(
                "Dynatrace Problems API repeated a pagination key."
            )
        seen_page_keys.add(next_page_key)
    return collected, total_received


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-time", default=DEFAULT_FROM)
    parser.add_argument("--to-time", default=DEFAULT_TO)
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.page_size <= 0:
        parser.error("--page-size must be greater than zero.")

    base_url = os.getenv("DT_BASE_URL", "").rstrip("/")
    token = os.getenv("DT_API_TOKEN", "").strip()
    if not base_url or not token:
        print(
            "Configure DT_BASE_URL and DT_API_TOKEN before running this script.",
            file=sys.stderr,
        )
        return 1

    rows, total_received = collect_problems(
        base_url,
        token,
        args.from_time,
        args.to_time,
        args.page_size,
    )
    write_csv(args.output, rows)
    print(f"Problemas recebidos da API: {total_received}")
    print(
        f"Problemas afetando {SERVICE_ID}: {len(rows)}"
    )
    print(f"CSV de problemas: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
