import unittest

from build_manual_no_image_sli import build_rows


def make_input_row(timestamp="2026-11-30T19:00:00Z"):
    return {
        "timestamp_as_pasted": timestamp,
        "requests_total_5m": "8951",
        "errors_5xx_total_5m": "9",
        "requests_without_images_5m": "3808",
        "errors_5xx_without_images_5m": "0",
        "requests_images_5m": "5143",
        "errors_5xx_images_5m": "9",
    }


class BuildManualNoImageSLITests(unittest.TestCase):
    def test_converts_local_bucket_start_to_utc_bucket_end(self):
        rows = build_rows([make_input_row()])

        self.assertEqual(rows[0]["timestamp_utc"], "2026-11-30T22:05:00Z")
        self.assertEqual(rows[0]["requests_5m"], 3808)
        self.assertEqual(rows[0]["errors_5xx_5m"], 0)
        self.assertEqual(rows[0]["bucket_breach"], 0)

    def test_rejects_unreconciled_route_counts(self):
        row = make_input_row()
        row["requests_images_5m"] = "5000"

        with self.assertRaisesRegex(ValueError, "Request counts do not reconcile"):
            build_rows([row])

    def test_rejects_duplicate_timestamps(self):
        row = make_input_row()

        with self.assertRaisesRegex(ValueError, "Duplicate timestamp"):
            build_rows([row, row])

    def test_rejects_non_five_minute_timestamp(self):
        with self.assertRaisesRegex(ValueError, "not aligned to five minutes"):
            build_rows([make_input_row("2026-11-30T19:01:00Z")])


if __name__ == "__main__":
    unittest.main()
