import unittest

import numpy as np

from inference_sampler_v34 import one_ensemble_vectorized
from inference_sampler_v35 import one_ensemble_extended


class GaussianPosterior:
    def __init__(self):
        self.bounds = np.asarray([[-5.0, 5.0], [-5.0, 5.0]])

    def log_prior(self, theta):
        theta = np.asarray(theta)
        if np.any(theta < self.bounds[:, 0]) or np.any(theta > self.bounds[:, 1]):
            return -np.inf
        return 0.0

    def __call__(self, theta):
        theta = np.asarray(theta)
        if theta.ndim == 1:
            return self.log_prior(theta) - 0.5 * float(theta @ theta)
        values = -0.5 * np.sum(theta**2, axis=1)
        inside = np.all(theta >= self.bounds[:, 0], axis=1) & np.all(
            theta <= self.bounds[:, 1], axis=1
        )
        return np.where(inside, values, -np.inf)


class ExtendedSamplerTests(unittest.TestCase):
    def test_sparse_diagnostics_do_not_change_fixed_length_chain(self):
        config = {
            "inference": {
                "sampler": {
                    "walkers": 16,
                    "check_interval_steps": 500,
                    "minimum_steps": 4000,
                    "maximum_steps": 4000,
                    "burn_in_tau_multiplier": 3.0,
                    "minimum_postburn_tau_multiples": 50.0,
                    "minimum_ess_per_parameter": 400,
                    "minimum_acceptance_fraction": 0.0,
                    "maximum_acceptance_fraction": 1.0,
                    "dense_autocorr_checks_until_steps": 1000,
                    "late_autocorr_check_interval_steps": 2000,
                }
            }
        }
        posterior = GaussianPosterior()
        baseline_flat, baseline_chain, _ = one_ensemble_vectorized(
            posterior, np.zeros(2), config, 35001
        )
        extended_flat, extended_chain, diagnostics = one_ensemble_extended(
            posterior, np.zeros(2), config, 35001
        )
        np.testing.assert_array_equal(extended_chain, baseline_chain)
        np.testing.assert_array_equal(extended_flat, baseline_flat)
        self.assertEqual(diagnostics["steps"], 4000)
        self.assertEqual(diagnostics["autocorr_checks_performed"], 1)


if __name__ == "__main__":
    unittest.main()
