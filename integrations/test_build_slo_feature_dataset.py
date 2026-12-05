import unittest

from build_slo_feature_dataset import (
    build_dataset_rows,
    trailing_failure_rate,
    trailing_metric_rate,
)
from collect_slo_features import FEATURE_METRICS


def make_sli_row(timestamp, requests, errors, breach, target_1h=0, target_3h=0):
    return {
        "timestamp_utc": timestamp,
        "requests_5m": str(requests) if requests is not None else "",
        "errors_5xx_5m": str(errors) if errors is not None else "",
        "failure_rate_pct": "",
        "bucket_breach": str(breach) if breach is not None else "",
        "target_breach_episode_next_1h": str(target_1h)
        if target_1h is not None
        else "",
        "target_breach_episode_next_3h": str(target_3h)
        if target_3h is not None
        else "",
    }


def make_feature_row(
    timestamp,
    cpu_usage="1",
    errors_4xx="",
    response_time_p95="",
    response_time_p99="",
    crashloopbackoff_events="",
):
    row = {"timestamp_utc": timestamp}
    for name in FEATURE_METRICS:
        if name == "cpu_usage":
            value = cpu_usage
        elif name == "errors_4xx":
            value = errors_4xx
        elif name == "response_time_p95_ms":
            value = response_time_p95
        elif name == "response_time_p99_ms":
            value = response_time_p99
        elif name == "crashloopbackoff_events":
            value = crashloopbackoff_events
        else:
            value = ""
        row[f"{name}_sum"] = value
    return row


class BuildSLOFeatureDatasetTests(unittest.TestCase):
    def test_trailing_rate_is_request_weighted(self):
        rows = [
            make_sli_row("2026-01-01T00:00:00+00:00", 10, 1, 1),
            make_sli_row("2026-01-01T00:05:00+00:00", 90, 0, 0),
        ]

        rate = trailing_failure_rate(rows, 0, 1)

        self.assertEqual(rate, 1.0)

    def test_trailing_rate_keeps_missing_input_unknown(self):
        rows = [
            make_sli_row("2026-01-01T00:00:00+00:00", 10, 1, 1),
            make_sli_row("2026-01-01T00:05:00+00:00", None, None, None),
        ]

        rate = trailing_failure_rate(rows, 0, 1)

        self.assertIsNone(rate)

    def test_trailing_4xx_rate_uses_request_weighted_counts(self):
        sli_rows = [
            make_sli_row("2026-01-01T00:00:00+00:00", 10, 0, 0),
            make_sli_row("2026-01-01T00:05:00+00:00", 90, 0, 0),
        ]
        feature_rows = [
            make_feature_row(sli_rows[0]["timestamp_utc"], errors_4xx="1"),
            make_feature_row(sli_rows[1]["timestamp_utc"], errors_4xx="0"),
        ]

        rate = trailing_metric_rate(
            sli_rows, feature_rows, 0, 1, "errors_4xx_sum"
        )

        self.assertEqual(rate, 1.0)

    def test_dataset_joins_by_timestamp_and_keeps_sparse_features_blank(self):
        timestamps = [
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:05:00+00:00",
        ]
        sli_rows = {
            timestamps[0]: make_sli_row(timestamps[0], 10, 1, 1, 1, 0),
            timestamps[1]: make_sli_row(timestamps[1], 20, 0, 0, None, 1),
        }
        feature_rows = {
            timestamps[0]: make_feature_row(
                timestamps[0],
                "5",
                errors_4xx="1",
                response_time_p95="95",
                response_time_p99="120",
                crashloopbackoff_events="1",
            ),
            timestamps[1]: make_feature_row(timestamps[1], ""),
        }

        rows = build_dataset_rows(sli_rows, feature_rows)

        self.assertEqual(rows[0]["cpu_usage_sum"], 5.0)
        self.assertEqual(rows[0]["http_4xx_rate_pct"], 10.0)
        self.assertEqual(rows[0]["response_time_p95_ms_sum"], 95.0)
        self.assertEqual(rows[0]["response_time_p99_ms_sum"], 120.0)
        self.assertEqual(
            rows[0]["crashloopbackoff_events_sum"], 1.0
        )
        self.assertIsNone(rows[1]["cpu_usage_sum"])
        self.assertIsNone(rows[1]["http_4xx_rate_pct"])
        self.assertIsNone(rows[1]["target_breach_episode_next_1h"])
        self.assertEqual(rows[1]["target_breach_episode_next_3h"], 1.0)
        self.assertIsNone(rows[1]["failure_rate_trailing_15m_pct"])

    def test_dataset_rejects_mismatched_timestamps(self):
        timestamp = "2026-01-01T00:00:00+00:00"
        sli_rows = {timestamp: make_sli_row(timestamp, 10, 1, 1)}
        feature_rows = {}

        with self.assertRaisesRegex(ValueError, "timestamps do not match"):
            build_dataset_rows(sli_rows, feature_rows)


if __name__ == "__main__":
    unittest.main()
