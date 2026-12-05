import unittest

from collect_slo_features import (
    NAMESPACE_ID,
    SERVICE_ID,
    aggregate_result,
    build_feature_rows,
    feature_selector,
    matches_metric_id,
    metric_selector,
    points_in_chunk,
    scale_feature_points,
)


class CollectSLOFeaturesTests(unittest.TestCase):
    def test_aggregate_result_sums_series_and_keeps_real_zero(self):
        result = {
            "data": [
                {"timestamps": [0, 300_000], "values": [2, 0]},
                {"timestamps": [0], "values": [3]},
            ]
        }

        points = aggregate_result(result, "metric.test", 0, 600_000)

        self.assertEqual(points, {0: (5.0, 2), 300_000: (0.0, 1)})

    def test_aggregate_result_skips_null_and_out_of_range_points(self):
        result = {
            "data": [
                {
                    "timestamps": [-300_000, 0, 300_000, 600_000],
                    "values": [8, None, 4, 9],
                }
            ]
        }

        points = aggregate_result(result, "metric.test", 0, 600_000)

        self.assertEqual(points, {300_000: (4.0, 1)})

    def test_running_pods_selector_requires_ready_running_pods(self):
        selector = metric_selector(
            "builtin:kubernetes.pods",
            (("pod_condition", "Ready"), ("pod_phase", "Running")),
        )

        self.assertIn('eq("pod_condition","Ready")', selector)
        self.assertIn('eq("pod_phase","Running")', selector)
        self.assertIn(NAMESPACE_ID, selector)

    def test_fourxx_selector_is_limited_to_frontend_service(self):
        selector = metric_selector(
            "builtin:service.errors.fourxx.count",
            primary_filter=("dt.entity.service", SERVICE_ID),
        )

        self.assertIn(
            f'eq("dt.entity.service","{SERVICE_ID}")',
            selector,
        )
        self.assertNotIn(NAMESPACE_ID, selector)

    def test_latency_selectors_request_percentiles_for_frontend_in_ms(self):
        p95 = feature_selector("response_time_p95_ms")
        p99 = feature_selector("response_time_p99_ms")

        self.assertIn(
            f'eq("dt.entity.service","{SERVICE_ID}")',
            p95,
        )
        self.assertIn(":percentile(95)", p95)
        self.assertIn(":percentile(99)", p99)
        self.assertNotIn(NAMESPACE_ID, p95)

    def test_crashloop_selector_is_namespace_scoped_warning_event(self):
        selector = feature_selector("crashloopbackoff_events")

        self.assertIn(NAMESPACE_ID, selector)
        self.assertIn(
            'eq("k8s.event.reason","CrashLoopBackOff")',
            selector,
        )
        self.assertIn('eq("k8s.event.type","Warning")', selector)

    def test_latency_microseconds_are_scaled_to_milliseconds(self):
        points = scale_feature_points(
            "response_time_p95_ms", {0: (95_000.0, 1)}
        )

        self.assertEqual(points, {0: (95.0, 1)})

    def test_missing_feature_bucket_stays_missing_not_zero(self):
        rows = build_feature_rows(
            {0: "2026-01-01T00:00:00+00:00", 300_000: "2026-01-01T00:05:00+00:00"},
            {"cpu_usage": {0: (0.0, 1)}},
        )

        self.assertEqual(rows[0]["cpu_usage_sum"], 0.0)
        self.assertIsNone(rows[1]["cpu_usage_sum"])
        self.assertIsNone(rows[1]["cpu_usage_series_count"])

    def test_api_metric_id_with_filter_suffix_is_accepted(self):
        returned_metric_id = (
            'builtin:kubernetes.workload.cpu_usage:filter(eq('
            '"dt.entity.cloud_application_namespace",'
            f"{NAMESPACE_ID}))"
        )

        self.assertTrue(
            matches_metric_id(
                returned_metric_id,
                "builtin:kubernetes.workload.cpu_usage",
            )
        )

    def test_overlapping_queries_keep_only_their_own_chunk_buckets(self):
        points = {
            300_000: (1.0, 1),
            600_000: (2.0, 1),
            900_000: (3.0, 1),
        }

        selected = points_in_chunk(points, 600_000, 900_000)

        self.assertEqual(selected, {600_000: (2.0, 1)})


if __name__ == "__main__":
    unittest.main()
