"""Evaluate whether offline SLO risk scores precede 5xx breach episodes."""

import argparse
import csv
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "integrations"))

from build_slo_replay_dashboard import (  # noqa: E402
    DEFAULT_PROBLEMS,
    build_replay_rows,
    load_problem_periods,
    parse_utc,
)
from train_dynatrace_slo import DEFAULT_DATASET  # noqa: E402


DEFAULT_OUTPUT_DIR = ROOT / "data/dynatrace"
BUCKET_MINUTES = 5
BREACHES_PER_EPISODE = 3
BUCKETS_PER_EPISODE_WINDOW = 12
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
HORIZONS_MINUTES = {"1h": 60, "3h": 180}
MODEL_SCORE_COLUMNS = {
    "combined": "score_{horizon}_baseline",
    "combined_plus_4xx_reliability_signals": (
        "score_{horizon}_reliability"
    ),
}


def identify_episodes(rows):
    """Group overlapping qualifying rolling-hour windows into SLO episodes."""
    ordered = sorted(rows, key=lambda row: parse_utc(row["timestamp_utc"]))
    states = []
    for row in ordered:
        value = row.get("bucket_breach")
        states.append(None if value is None or pd.isna(value) else int(value))

    candidates = []
    window_size = BUCKETS_PER_EPISODE_WINDOW
    for window_start in range(len(ordered) - window_size + 1):
        window = states[window_start : window_start + window_size]
        if any(state is None for state in window):
            continue
        breached = [
            window_start + offset
            for offset, state in enumerate(window)
            if state == 1
        ]
        if len(breached) >= BREACHES_PER_EPISODE:
            candidates.append(
                {
                    "window_start": window_start,
                    "window_end": window_start + window_size - 1,
                    "start_index": breached[0],
                    "end_index": breached[-1],
                    "breach_indices": set(breached),
                }
            )

    groups = []
    for candidate in candidates:
        if not groups or candidate["window_start"] > groups[-1]["window_end"]:
            groups.append(candidate.copy())
            continue
        group = groups[-1]
        group["window_end"] = max(group["window_end"], candidate["window_end"])
        group["start_index"] = min(
            group["start_index"], candidate["start_index"]
        )
        group["end_index"] = max(group["end_index"], candidate["end_index"])
        group["breach_indices"].update(candidate["breach_indices"])

    split = ordered[0]["temporal_split"] if ordered else ""
    episodes = []
    for index, group in enumerate(groups, start=1):
        episodes.append(
            {
                "episode_id": f"{split}-{index:03d}",
                "split": split,
                "start": parse_utc(
                    ordered[group["start_index"]]["timestamp_utc"]
                ),
                "end": parse_utc(
                    ordered[group["end_index"]]["timestamp_utc"]
                )
                + timedelta(minutes=BUCKET_MINUTES),
                "breach_bucket_count": len(group["breach_indices"]),
            }
        )
    return episodes


def attach_overlapping_problems(episodes, problems):
    for episode in episodes:
        overlapping = [
            problem
            for problem in problems
            if parse_utc(problem["start"]) < episode["end"]
            and parse_utc(problem["end"]) >= episode["start"]
        ]
        episode["problem_ids"] = sorted(
            {problem["display_id"] for problem in overlapping if problem["display_id"]}
        )
        episode["problem_severities"] = sorted(
            {
                problem["severity"]
                for problem in overlapping
                if problem["severity"]
            }
        )
        for horizon_minutes in (60, 180):
            starts_before = [
                problem
                for problem in problems
                if episode["start"] - timedelta(minutes=horizon_minutes)
                <= parse_utc(problem["start"])
                < episode["start"]
                and parse_utc(problem["end"]) >= episode["start"]
            ]
            episode[f"problem_ids_started_within_{horizon_minutes}m"] = sorted(
                {
                    problem["display_id"]
                    for problem in starts_before
                    if problem["display_id"]
                }
            )
            leads = [
                (episode["start"] - parse_utc(problem["start"])).total_seconds()
                / 60
                for problem in starts_before
            ]
            episode[f"nearest_problem_lead_{horizon_minutes}m"] = (
                min(leads) if leads else None
            )
    return episodes


def threshold_runs(rows, score_column, threshold):
    runs = []
    current = None
    interval = timedelta(minutes=BUCKET_MINUTES)
    for row in rows:
        timestamp = parse_utc(row["timestamp"])
        if row[score_column] < threshold:
            if current:
                runs.append(current)
                current = None
            continue
        if current and timestamp - current["end"] <= interval:
            current["end"] = timestamp
            current["points"] += 1
        else:
            if current:
                runs.append(current)
            current = {
                "start": timestamp,
                "end": timestamp,
                "points": 1,
            }
    if current:
        runs.append(current)
    return runs


def evaluate_threshold(rows, episodes, score_column, horizon_minutes, threshold):
    ordered = sorted(rows, key=lambda row: parse_utc(row["timestamp"]))
    if not ordered:
        raise ValueError("Cannot evaluate an empty split.")
    split_start = parse_utc(ordered[0]["timestamp"])
    split_end = parse_utc(ordered[-1]["timestamp"]) + timedelta(
        minutes=BUCKET_MINUTES
    )
    horizon = timedelta(minutes=horizon_minutes)
    warning_end = split_end - horizon
    eligible_episodes = [
        episode
        for episode in episodes
        if episode["start"] >= split_start + horizon
    ]

    runs = []
    warning_active_minutes = 0.0
    longest_warning_minutes = 0.0
    for run in threshold_runs(ordered, score_column, threshold):
        if run["start"] > warning_end:
            continue
        evaluation_run_end = min(run["end"], warning_end)
        duration_minutes = (
            (evaluation_run_end - run["start"]).total_seconds() / 60
            + BUCKET_MINUTES
        )
        run["evaluation_end"] = evaluation_run_end
        runs.append(run)
        warning_active_minutes += duration_minutes
        longest_warning_minutes = max(
            longest_warning_minutes, duration_minutes
        )
    detected_episode_ids = set()
    lead_times = []
    future_warning_runs = 0
    ongoing_warning_runs = 0
    false_warning_runs = 0
    for episode in eligible_episodes:
        warning_points = [
            row
            for row in ordered
            if episode["start"] - horizon
            <= parse_utc(row["timestamp"])
            < episode["start"]
            and row[score_column] >= threshold
        ]
        if warning_points:
            detected_episode_ids.add(episode["episode_id"])
            first_warning = parse_utc(warning_points[0]["timestamp"])
            lead_times.append(
                (episode["start"] - first_warning).total_seconds() / 60
            )

    for run in runs:
        anticipated = any(
            episode["episode_id"] in detected_episode_ids
            and run["start"] < episode["start"]
            and run["end"] >= episode["start"] - horizon
            and run["start"] <= episode["start"] - timedelta(seconds=1)
            for episode in eligible_episodes
        )
        if anticipated:
            future_warning_runs += 1
            continue
        overlaps_episode = any(
            run["start"] < episode["end"]
            and run["end"] >= episode["start"]
            for episode in episodes
        )
        if overlaps_episode:
            ongoing_warning_runs += 1
        else:
            false_warning_runs += 1

    evaluable_seconds = max(
        (warning_end - split_start).total_seconds()
        + BUCKET_MINUTES * 60,
        0,
    )
    evaluable_weeks = evaluable_seconds / (7 * 24 * 60 * 60)
    return {
        "episodes": len(eligible_episodes),
        "episodes_with_advance_warning": len(detected_episode_ids),
        "event_recall": (
            len(detected_episode_ids) / len(eligible_episodes)
            if eligible_episodes
            else None
        ),
        "median_lead_minutes": median(lead_times) if lead_times else None,
        "warning_runs": len(runs),
        "warning_active_minutes": warning_active_minutes,
        "warning_active_pct": (
            min(
                warning_active_minutes
                / (evaluable_weeks * 7 * 24 * 60)
                * 100,
                100.0,
            )
            if evaluable_weeks
            else None
        ),
        "longest_warning_minutes": longest_warning_minutes,
        "advance_warning_runs": future_warning_runs,
        "ongoing_warning_runs": ongoing_warning_runs,
        "false_warning_runs": false_warning_runs,
        "false_warning_runs_per_week": (
            false_warning_runs / evaluable_weeks if evaluable_weeks else None
        ),
        "evaluation_weeks": evaluable_weeks,
    }


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--problems", type=Path, default=DEFAULT_PROBLEMS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if not args.problems.is_file():
        raise FileNotFoundError(f"Problems CSV not found: {args.problems}")

    frame = pd.read_csv(args.dataset)
    required = {"timestamp_utc", "temporal_split", "bucket_breach"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{args.dataset} is missing columns: {sorted(missing)}")

    scored_rows = build_replay_rows(frame)
    scored_by_split = {}
    for row in scored_rows:
        scored_by_split.setdefault(row["split"], []).append(row)

    episodes = []
    for split in ("validation", "test"):
        split_source = frame[frame["temporal_split"] == split].to_dict("records")
        split_episodes = identify_episodes(split_source)
        episodes.extend(split_episodes)

    data_end = max(parse_utc(row["timestamp_utc"]) for row in frame.to_dict("records"))
    problems = load_problem_periods(args.problems, data_end)
    attach_overlapping_problems(episodes, problems)

    episode_rows = [
        {
            "split": episode["split"],
            "episode_id": episode["episode_id"],
            "start_utc": episode["start"].isoformat(),
            "end_utc": episode["end"].isoformat(),
            "breach_bucket_count": episode["breach_bucket_count"],
            "overlapping_problem_ids": ";".join(episode["problem_ids"]),
            "overlapping_problem_severities": ";".join(
                episode["problem_severities"]
            ),
            "problem_ids_started_within_60m": ";".join(
                episode["problem_ids_started_within_60m"]
            ),
            "nearest_problem_lead_60m": episode["nearest_problem_lead_60m"],
            "problem_ids_started_within_180m": ";".join(
                episode["problem_ids_started_within_180m"]
            ),
            "nearest_problem_lead_180m": episode[
                "nearest_problem_lead_180m"
            ],
        }
        for episode in episodes
    ]
    metric_rows = []
    for split, rows in scored_by_split.items():
        split_episodes = [
            episode for episode in episodes if episode["split"] == split
        ]
        for horizon, horizon_minutes in HORIZONS_MINUTES.items():
            for feature_set, score_template in MODEL_SCORE_COLUMNS.items():
                score_column = score_template.format(horizon=horizon)
                for threshold in THRESHOLDS:
                    metric_rows.append(
                        {
                            "split": split,
                            "horizon": horizon,
                            "feature_set": feature_set,
                            "score_threshold": threshold,
                            **evaluate_threshold(
                                rows,
                                split_episodes,
                                score_column,
                                horizon_minutes,
                                threshold,
                            ),
                        }
                    )

    episodes_path = args.output_dir / "astroshop_frontend_slo_episodes.csv"
    metrics_path = (
        args.output_dir / "astroshop_frontend_early_warning_metrics.csv"
    )
    write_csv(
        episodes_path,
        (
            "split",
            "episode_id",
            "start_utc",
            "end_utc",
            "breach_bucket_count",
            "overlapping_problem_ids",
            "overlapping_problem_severities",
            "problem_ids_started_within_60m",
            "nearest_problem_lead_60m",
            "problem_ids_started_within_180m",
            "nearest_problem_lead_180m",
        ),
        episode_rows,
    )
    write_csv(
        metrics_path,
        (
            "split",
            "horizon",
            "feature_set",
            "score_threshold",
            "episodes",
            "episodes_with_advance_warning",
            "event_recall",
            "median_lead_minutes",
            "warning_runs",
            "warning_active_minutes",
            "warning_active_pct",
            "longest_warning_minutes",
            "advance_warning_runs",
            "ongoing_warning_runs",
            "false_warning_runs",
            "false_warning_runs_per_week",
            "evaluation_weeks",
        ),
        metric_rows,
    )
    print(f"Episodios SLO em validation/test: {len(episodes)}")
    print(
        "Episodios com problema Dynatrace sobreposto: "
        f"{sum(bool(row['problem_ids']) for row in episodes)}"
    )
    print(f"CSV de episodios: {episodes_path.resolve()}")
    print(f"CSV de lead time: {metrics_path.resolve()}")
    print(
        "Limiares sao exploratorios; scores nao calibrados e alertas nao "
        "foram ativados."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
