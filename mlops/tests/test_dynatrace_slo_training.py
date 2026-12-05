import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train_dynatrace_slo import (  # noqa: E402
    FEATURE_SETS,
    LATENCY_FEATURE_SET,
    SPARSE_FEATURE_SET,
    partition_xy,
    threshold_tradeoff,
)


class DynatraceSLOTrainingTests(unittest.TestCase):
    def test_feature_sets_exclude_future_targets(self):
        for columns in FEATURE_SETS.values():
            self.assertFalse(
                any(column.startswith("target_") for column in columns)
            )
            self.assertNotIn("temporal_split", columns)
        self.assertIn("errors_4xx_sum", FEATURE_SETS["combined_plus_4xx"])
        self.assertIn("oom_kills_sum", FEATURE_SETS[SPARSE_FEATURE_SET])
        self.assertIn(
            "container_restarts_sum", FEATURE_SETS[SPARSE_FEATURE_SET]
        )
        self.assertIn(
            "crashloopbackoff_events_sum",
            FEATURE_SETS[SPARSE_FEATURE_SET],
        )
        self.assertIn(
            "response_time_p95_ms_sum",
            FEATURE_SETS[LATENCY_FEATURE_SET],
        )
        self.assertIn(
            "response_time_p99_ms_sum",
            FEATURE_SETS[LATENCY_FEATURE_SET],
        )

    def test_partition_drops_unknown_labels_and_preserves_feature_gaps(self):
        frame = pd.DataFrame(
            {
                "temporal_split": ["train", "train", "train", "test"],
                "target_breach_episode_next_1h": [0.0, None, 1.0, 1.0],
                "cpu_usage_sum": [1.0, 2.0, None, None],
                "cpu_requests_sum": [3.0, 4.0, 5.0, 6.0],
            }
        )

        features, labels = partition_xy(
            frame,
            "train",
            "target_breach_episode_next_1h",
            ["cpu_usage_sum", "cpu_requests_sum"],
        )

        self.assertEqual(len(labels), 2)
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertEqual(features.iloc[0]["cpu_usage_sum"], 1.0)
        self.assertTrue(pd.isna(features.iloc[1]["cpu_usage_sum"]))

    def test_partition_requires_both_label_classes(self):
        frame = pd.DataFrame(
            {
                "temporal_split": ["train", "train"],
                "target_breach_episode_next_1h": [0.0, 0.0],
                "cpu_usage_sum": [1.0, 2.0],
            }
        )

        with self.assertRaisesRegex(ValueError, "both classes"):
            partition_xy(
                frame,
                "train",
                "target_breach_episode_next_1h",
                ["cpu_usage_sum"],
            )

    def test_threshold_tradeoff_reports_precision_recall_and_false_positive_rate(self):
        points = threshold_tradeoff(
            pd.Series([0.1, 0.4, 0.6, 0.9]),
            pd.Series([0, 1, 1, 0]),
            thresholds=(0.5,),
        )

        self.assertEqual(points[0]["precision"], 0.5)
        self.assertEqual(points[0]["recall"], 0.5)
        self.assertEqual(points[0]["false_positive_rate"], 0.5)
        self.assertEqual(points[0]["predicted_positive_samples"], 2)


if __name__ == "__main__":
    unittest.main()
