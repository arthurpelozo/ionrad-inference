from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from calibrate_emulator_uncertainty_v32 import (
    mahalanobis_scores,
    nested_cross_validation,
    second_moment_covariance,
)


class EmulatorCalibrationV32Tests(unittest.TestCase):
    def test_second_moment_preserves_fixed_mean_bias(self):
        residuals = np.asarray([[2.0], [2.0], [2.0]])
        covariance = second_moment_covariance(residuals)
        self.assertGreater(float(covariance[0, 0]), 3.99)

    def test_mahalanobis_score_uses_full_covariance(self):
        residuals = np.asarray([[1.0, 1.0]])
        covariance = np.asarray([[[2.0, 1.0], [1.0, 2.0]]])
        np.testing.assert_allclose(mahalanobis_scores(residuals, covariance), [2.0 / 3.0])

    def test_nested_calibration_is_deterministic_and_out_of_fold(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(120, 2))
        residuals = rng.normal(size=(120, 2)) * (1 + 0.2 * np.abs(x[:, :1]))
        settings = {
            "folds": 4, "neighbors": 16, "global_shrinkage": 0.25,
            "multivariate_coverage_probability": 0.95,
            "seed": 12, "minimum_fold_size": 25,
            "acceptable_cross_validated_coverage": [0.0, 1.0],
        }
        first = nested_cross_validation(x, residuals, settings)
        second = nested_cross_validation(x, residuals, settings)
        self.assertEqual(first, second)
        self.assertEqual(sum(row["heldout_cases"] for row in first["folds"]), len(x))
        self.assertGreaterEqual(first["final_covariance_inflation"], 1.0)


if __name__ == "__main__":
    unittest.main()
