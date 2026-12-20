import unittest

import numpy as np

from inference_sampler_v33 import one_ensemble_preallocated
from inference_sampler_v34 import one_ensemble_vectorized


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


class VectorizedSamplerTests(unittest.TestCase):
    def test_vectorized_sampler_preserves_seeded_chain(self):
        config = {
            "inference": {
                "sampler": {
                    "walkers": 16,
                    "check_interval_steps": 10,
                    "minimum_steps": 20,
                    "maximum_steps": 40,
                    "burn_in_tau_multiplier": 3.0,
                    "minimum_postburn_tau_multiples": 50.0,
                    "minimum_ess_per_parameter": 400,
                    "minimum_acceptance_fraction": 0.0,
                    "maximum_acceptance_fraction": 1.0,
                }
            }
        }
        posterior = GaussianPosterior()
        scalar_flat, scalar_chain, scalar_diagnostics = one_ensemble_preallocated(
            posterior, np.zeros(2), config, 3456
        )
        vector_flat, vector_chain, vector_diagnostics = one_ensemble_vectorized(
            posterior, np.zeros(2), config, 3456
        )
        np.testing.assert_array_equal(vector_chain, scalar_chain)
        np.testing.assert_array_equal(vector_flat, scalar_flat)
        self.assertEqual(
            vector_diagnostics["steps"], scalar_diagnostics["steps"]
        )
        self.assertEqual(
            vector_diagnostics["tau"], scalar_diagnostics["tau"]
        )


if __name__ == "__main__":
    unittest.main()
