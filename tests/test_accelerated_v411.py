import unittest

import numpy as np
import pandas as pd

from accelerated_posterior_v411 import quantile_metrics, signed_log_ratio


class AcceleratedV411Tests(unittest.TestCase):
    def test_signed_transform_preserves_negative_flux(self):
        value = signed_log_ratio(np.asarray([-1.0, 0.0, 1.0]))
        self.assertLess(value[0], 0.0)
        self.assertEqual(value[1], 0.0)
        self.assertGreater(value[2], 0.0)
        self.assertAlmostEqual(abs(value[0]), value[2])

    def test_exact_predictions_pass_frozen_summary_metrics(self):
        parameters = ["oh12", "logNO", "ebv"]
        quantiles = ["q025", "q16", "q50", "q84", "q975"]
        base = np.asarray(
            [
                [7.8, 7.9, 8.0, 8.1, 8.2],
                [-1.2, -1.1, -1.0, -0.9, -0.8],
                [0.0, 0.1, 0.2, 0.3, 0.4],
            ]
        ).reshape(1, -1)
        truth = np.repeat(base, 10, axis=0)
        for row in range(len(truth)):
            truth[row, 0:5] += 0.01 * row
            truth[row, 5:10] += 0.008 * row
            truth[row, 10:15] += 0.004 * row
        rows = pd.DataFrame(
            {"panel": ["probability_sample"] * 8 + ["certainty_stress"] * 2}
        )
        settings = {
            "parameters": parameters,
            "posterior_quantiles": quantiles,
            "scientific_tolerance": {"oh12": 0.2, "logNO": 0.25, "ebv": 0.12},
            "gates": {
                "maximum_absolute_median_bias": {"oh12": 0.02, "logNO": 0.025, "ebv": 0.012},
                "maximum_median_absolute_q50_error": {"oh12": 0.05, "logNO": 0.0625, "ebv": 0.03},
                "maximum_p90_absolute_q50_error": {"oh12": 0.15, "logNO": 0.1875, "ebv": 0.09},
                "maximum_median_absolute_q16_q84_endpoint_error": {"oh12": 0.08, "logNO": 0.1, "ebv": 0.048},
                "maximum_p90_absolute_q16_q84_endpoint_error": {"oh12": 0.2, "logNO": 0.25, "ebv": 0.12},
                "minimum_median_68_interval_iou": 0.6,
                "minimum_q50_spearman": -1.0,
                "minimum_median_68_width_ratio": 0.75,
                "maximum_median_68_width_ratio": 1.33,
                "stress_maximum_p90_absolute_q50_error_in_scientific_tolerance_units": 1.0,
            },
        }
        metrics = quantile_metrics(truth, truth.copy(), rows, settings)
        self.assertTrue(metrics["passed"])
        self.assertEqual(metrics["raw_quantile_crossing_cases_summed_across_parameters"], 0)


if __name__ == "__main__":
    unittest.main()
