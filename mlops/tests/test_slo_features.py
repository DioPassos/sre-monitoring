import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slo_features import features_from_metrics
from train_slo import make_model


class SLOFeaturesTests(unittest.TestCase):
    def test_converts_dynatrace_metrics_to_model_features(self):
        features = features_from_metrics(
            {
                "cpu_usage_m": 39.63,
                "cpu_requests_m": 150.0,
                "cpu_throttled_mcores": 0.0,
                "mem_usage_bytes": 378_793_984.0,
                "mem_limits_bytes": 2_684_354_560.0,
                "total_requests_5m": 1130.0,
                "failures": 1.0,
                "rt_p95_us": 15_704.10,
                "rt_p99_us": 37_350.85,
            }
        )

        self.assertAlmostEqual(features["cpu_request_utilization_pct"], 26.42, places=2)
        self.assertAlmostEqual(features["failure_rate_pct"], 100 / 1130, places=5)
        self.assertAlmostEqual(features["rt_p95_ms"], 15.7041, places=4)
        self.assertAlmostEqual(features["rt_p99_ms"], 37.35085, places=4)

    def test_xgboost_returns_binary_class_probabilities(self):
        labels = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
        features = pd.DataFrame(np.arange(32).reshape(8, 4))

        model = make_model(labels)
        model.fit(features, labels)
        probabilities = model.predict_proba(features)

        self.assertEqual(model.classes_.tolist(), [0, 1])
        self.assertEqual(probabilities.shape, (8, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_xgboost_rejects_single_class_training_labels(self):
        with self.assertRaisesRegex(ValueError, "both positive and negative"):
            make_model(pd.Series([0, 0, 0]))

    def test_rejects_zero_denominators(self):
        with self.assertRaises(ValueError):
            features_from_metrics(
                {
                    "cpu_usage_m": 1.0,
                    "cpu_requests_m": 0.0,
                    "cpu_throttled_mcores": 0.0,
                    "mem_usage_bytes": 1.0,
                    "mem_limits_bytes": 1.0,
                    "total_requests_5m": 1.0,
                    "failures": 0.0,
                    "rt_p95_us": 1.0,
                    "rt_p99_us": 1.0,
                }
            )


if __name__ == "__main__":
    unittest.main()
