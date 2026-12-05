import unittest

from collect_slo_history import (
    SAMPLE_INTERVAL_MS,
    build_dataset,
    build_hourly_rows,
)


class CollectSLOHistoryTests(unittest.TestCase):
    def make_points(self, bucket_count, breached_indices=(), missing_error_indices=()):
        requests = {
            index * SAMPLE_INTERVAL_MS: 1000.0 for index in range(bucket_count)
        }
        errors = {
            index * SAMPLE_INTERVAL_MS: (
                1.0 if index in breached_indices else 0.0
            )
            for index in range(bucket_count)
            if index not in missing_error_indices
        }
        return requests, errors

    def build(self, bucket_count, requests, errors):
        return build_dataset(
            0,
            bucket_count * SAMPLE_INTERVAL_MS,
            requests,
            errors,
            "SERVICE-test",
        )

    def test_marks_future_hour_positive_after_three_breached_buckets(self):
        requests, errors = self.make_points(40, breached_indices={1, 2, 3})

        rows = self.build(40, requests, errors)

        self.assertEqual(rows[0]["target_breach_episode_next_1h"], 1)

    def test_three_hour_target_finds_episode_after_first_hour(self):
        requests, errors = self.make_points(48, breached_indices={20, 21, 22})

        rows = self.build(48, requests, errors)

        self.assertEqual(rows[0]["target_breach_episode_next_1h"], 0)
        self.assertEqual(rows[0]["target_breach_episode_next_3h"], 1)

    def test_missing_future_bucket_censors_labels(self):
        requests, errors = self.make_points(
            40,
            breached_indices={1, 2, 3},
            missing_error_indices={4},
        )

        rows = self.build(40, requests, errors)

        self.assertIsNone(rows[0]["target_breach_episode_next_1h"])
        self.assertIsNone(rows[0]["target_breach_episode_next_3h"])

    def test_hourly_rows_keep_aligned_zero_request_hours_for_coverage(self):
        rows = build_hourly_rows(
            {0: 0.0, 3_600_000: 100.0},
            {0: 0.0, 3_600_000: 1.0},
            "SERVICE-test",
        )

        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[0]["failure_rate_pct"])
        self.assertAlmostEqual(rows[1]["failure_rate_pct"], 1.0)


if __name__ == "__main__":
    unittest.main()
