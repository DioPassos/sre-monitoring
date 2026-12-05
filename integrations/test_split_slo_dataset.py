import unittest

from split_slo_dataset import assign_splits, positive_runs


def make_rows(count):
    return [
        {
            "timestamp_utc": f"row-{index}",
            "target_breach_episode_next_1h": "0",
            "target_breach_episode_next_3h": "0",
        }
        for index in range(count)
    ]


class SplitSLODatasetTests(unittest.TestCase):
    def test_split_is_chronological_and_purges_both_boundaries(self):
        rows = make_rows(100)

        split_rows = assign_splits(rows, purge_buckets=2)

        self.assertEqual(split_rows[0]["temporal_split"], "train")
        self.assertEqual(split_rows[57]["temporal_split"], "train")
        self.assertEqual(split_rows[58]["temporal_split"], "purged_train_validation")
        self.assertEqual(split_rows[59]["temporal_split"], "purged_train_validation")
        self.assertEqual(split_rows[60]["temporal_split"], "validation")
        self.assertEqual(split_rows[77]["temporal_split"], "validation")
        self.assertEqual(split_rows[78]["temporal_split"], "purged_validation_test")
        self.assertEqual(split_rows[79]["temporal_split"], "purged_validation_test")
        self.assertEqual(split_rows[80]["temporal_split"], "test")

    def test_positive_runs_count_contiguous_windows_not_rows(self):
        rows = make_rows(6)
        rows[1]["target_breach_episode_next_1h"] = "1"
        rows[2]["target_breach_episode_next_1h"] = "1"
        rows[4]["target_breach_episode_next_1h"] = "1"

        self.assertEqual(
            positive_runs(rows, "target_breach_episode_next_1h"),
            2,
        )

    def test_rejects_dataset_too_short_for_split_and_purge(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            assign_splits(make_rows(10), purge_buckets=2)


if __name__ == "__main__":
    unittest.main()
