from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from validate_grid_domain_v32 import (
    duplicate_ratio_diagnostic,
    model_ratio_bounds,
    support_contrast,
    support_results,
)


class V32DomainTests(unittest.TestCase):
    def test_flux_contrast_accepts_negative_numerator_without_log_clipping(self):
        z = support_contrast(
            np.asarray([-1.0, 2.0]), np.asarray([1.0, 0.1]),
            np.asarray([10.0, 10.0]), np.asarray([0.1, 0.1]), 0.1, 0.3,
        )
        self.assertTrue(np.isfinite(z).all())
        self.assertGreater(z[0], 1.0)
        self.assertLess(z[1], 0.0)

    def test_model_bounds_use_full_inference_ebv_not_old_sparse_grid(self):
        config = {
            "inference": {"ebv_bounds": [0.0, 1.5], "extinction_law_id": "CCM89", "extinction_rv": 3.1},
        }
        grid = pd.DataFrame({"Ha_Hb": [np.log10(2.8)]})
        lower, upper = model_ratio_bounds(grid, "Ha_Hb", config)
        self.assertAlmostEqual(lower, 2.8)
        self.assertGreater(upper, 2.8)

    def test_support_uses_all_finite_fluxes_and_inflated_errors(self):
        config = {
            "emulator": {"targets": ["Ha_Hb"]},
            "inference": {
                "ebv_bounds": [0.0, 0.0], "extinction_law_id": "CCM89", "extinction_rv": 3.1,
                "formal_error_scale_by_line": {"Hb": 2.0, "Ha_Hb": 2.0},
                "calibration_fractional_floor": 0.01,
            },
        }
        observed = pd.DataFrame({
            "Hb_flux": [10.0, 10.0], "Hb_err": [0.1, 0.1],
            "Ha_flux": [28.0, -0.1], "Ha_err": [0.1, 10.0],
        })
        result = support_results(
            observed, pd.DataFrame({"Ha_Hb": [np.log10(2.8)]}), config,
            {"contrast_sigma": 3.0, "familywise_alpha": 0.01,
             "minimum_usable_observations_per_target": 2},
        )
        self.assertEqual(result["by_target"]["Ha_Hb"]["usable_observations"], 2)
        self.assertTrue(result["passed"])

    def test_repeat_scatter_is_finite_for_exact_repeat_ratios(self):
        lines = {
            "H_DELTA_FLUX": np.asarray([5.0, 5.1, 5.0, 4.9]),
            "H_DELTA_FLUX_ERR": np.ones(4) * 0.1,
            "H_GAMMA_FLUX": np.asarray([10.0, 10.2, 10.0, 9.8]),
            "H_GAMMA_FLUX_ERR": np.ones(4) * 0.1,
        }
        result = duplicate_ratio_diagnostic(
            lines, np.asarray([[0, 1], [2, 3]]), "H_DELTA", "H_GAMMA", 1, 1, 5,
        )
        self.assertEqual(result["pairs"], 2)
        self.assertAlmostEqual(result["normalized_mad"], 0.0)


if __name__ == "__main__":
    unittest.main()
