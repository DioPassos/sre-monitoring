from datetime import datetime, timedelta, timezone

from evaluate_slo_early_warning import (
    attach_overlapping_problems,
    evaluate_threshold,
    identify_episodes,
)


START = datetime(2026, 12, 1, tzinfo=timezone.utc)


def make_rows(breaches, count, split="test"):
    return [
        {
            "timestamp_utc": (START + timedelta(minutes=5 * index)).isoformat(),
            "temporal_split": split,
            "bucket_breach": int(index in breaches),
        }
        for index in range(count)
    ]


def test_identify_episodes_merges_overlapping_qualifying_windows():
    rows = make_rows({1, 4, 10}, 14)

    episodes = identify_episodes(rows)

    assert len(episodes) == 1
    assert episodes[0]["start"] == START + timedelta(minutes=5)
    assert episodes[0]["end"] == START + timedelta(minutes=55)
    assert episodes[0]["breach_bucket_count"] == 3


def test_identify_episodes_keeps_separated_qualifying_windows_distinct():
    rows = make_rows({1, 2, 3, 25, 26, 27}, 40)

    episodes = identify_episodes(rows)

    assert len(episodes) == 2
    assert episodes[0]["start"] == START + timedelta(minutes=5)
    assert episodes[1]["start"] == START + timedelta(minutes=125)


def test_evaluate_threshold_measures_advance_warning_and_false_runs():
    rows = []
    for index in range(240):
        timestamp = START + timedelta(minutes=5 * index)
        rows.append(
            {
                "timestamp": timestamp.isoformat(),
                "score": 0.7 if index in {48, 49, 120} else 0.1,
            }
        )
    episode_start = START + timedelta(minutes=5 * 60)
    episodes = [
        {
            "episode_id": "test-001",
            "start": episode_start,
            "end": episode_start + timedelta(minutes=15),
        }
    ]

    result = evaluate_threshold(rows, episodes, "score", 60, 0.5)

    assert result["episodes"] == 1
    assert result["episodes_with_advance_warning"] == 1
    assert result["median_lead_minutes"] == 60
    assert result["false_warning_runs"] == 1
    assert result["warning_active_minutes"] == 15
    assert result["longest_warning_minutes"] == 10


def test_warning_active_percentage_is_bounded_by_evaluation_window():
    rows = [
        {
            "timestamp": (START + timedelta(minutes=5 * index)).isoformat(),
            "score": 0.8,
        }
        for index in range(24)
    ]

    result = evaluate_threshold(rows, [], "score", 60, 0.5)

    assert result["warning_active_pct"] == 100


def test_problem_start_is_context_not_slo_episode_label():
    episode = {
        "start": START + timedelta(minutes=120),
        "end": START + timedelta(minutes=155),
    }
    problem = {
        "display_id": "P-1",
        "severity": "AVAILABILITY",
        "start": (episode["start"] - timedelta(minutes=30)).isoformat(),
        "end": (episode["start"] + timedelta(minutes=10)).isoformat(),
    }

    attach_overlapping_problems([episode], [problem])

    assert episode["problem_ids"] == ["P-1"]
    assert episode["problem_ids_started_within_60m"] == ["P-1"]
    assert episode["nearest_problem_lead_60m"] == 30
