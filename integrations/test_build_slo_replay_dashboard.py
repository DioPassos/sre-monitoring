import csv
from datetime import datetime, timezone

import pytest

from build_slo_replay_dashboard import load_problem_periods


FIELDS = (
    "problem_id",
    "display_id",
    "title",
    "severity_level",
    "status",
    "start_time_utc",
    "end_time_utc",
    "root_cause_entity_name",
    "affected_entity_names",
)


def write_problem(path, *, status, start, end):
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "problem_id": "id-1",
                "display_id": "P-1",
                "severity_level": "AVAILABILITY",
                "status": status,
                "start_time_utc": start,
                "end_time_utc": end,
                "affected_entity_names": "[]",
            }
        )


def test_open_problem_epoch_end_uses_replay_end(tmp_path):
    problem_file = tmp_path / "problems.csv"
    write_problem(
        problem_file,
        status="OPEN",
        start="2026-12-01T10:00:00Z",
        end="1969-12-31T23:59:59.999Z",
    )
    replay_end = datetime(2026, 12, 2, 10, tzinfo=timezone.utc)

    periods = load_problem_periods(problem_file, replay_end)

    assert periods[0]["end"] == replay_end.isoformat()


def test_closed_problem_ending_before_start_is_rejected(tmp_path):
    problem_file = tmp_path / "problems.csv"
    write_problem(
        problem_file,
        status="CLOSED",
        start="2026-12-01T10:00:00Z",
        end="1969-12-31T23:59:59.999Z",
    )

    with pytest.raises(ValueError, match="ends before it starts"):
        load_problem_periods(
            problem_file,
            datetime(2026, 12, 2, 10, tzinfo=timezone.utc),
        )
