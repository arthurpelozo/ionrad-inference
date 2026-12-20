import unittest

import numpy as np

from inference_sampler_v37 import one_ensemble_multimodal


class BimodalPosterior:
    def __init__(self):
        self.bounds = np.asarray([[-8.0, 8.0], [-8.0, 8.0]])

    def log_prior(self, theta):
        theta = np.asarray(theta)
        if np.any(theta < self.bounds[:, 0]) or np.any(theta > self.bounds[:, 1]):
            return -np.inf
        return 0.0

    def __call__(self, theta):
        theta = np.asarray(theta)
        one = -0.5 * np.sum((theta + 2.0) ** 2, axis=-1)
        two = -0.5 * np.sum((theta - 2.0) ** 2, axis=-1)
        value = np.logaddexp(one, two)
        inside = np.all(theta >= self.bounds[:, 0], axis=-1) & np.all(
            theta <= self.bounds[:, 1], axis=-1
        )
        return np.where(inside, value, -np.inf)


class MultimodalFallbackTests(unittest.TestCase):
    def test_seeded_fallback_is_reproducible(self):
        config = {
            "inference": {
                "sampler": {
                    "walkers": 16,
                    "check_interval_steps": 100,
                    "minimum_steps": 200,
                    "maximum_steps": 200,
                    "burn_in_tau_multiplier": 3.0,
                    "minimum_postburn_tau_multiples": 50.0,
                    "minimum_ess_per_parameter": 400,
                    "minimum_acceptance_fraction": 0.0,
                    "maximum_acceptance_fraction": 1.0,
                    "dense_autocorr_checks_until_steps": 200,
                    "late_autocorr_check_interval_steps": 200,
                }
            }
        }
        posterior = BimodalPosterior()
        first_flat, first_chain, first = one_ensemble_multimodal(
            posterior, np.full(2, -2.0), config, 37001
        )
        second_flat, second_chain, second = one_ensemble_multimodal(
            posterior, np.full(2, -2.0), config, 37001
        )
        np.testing.assert_array_equal(first_chain, second_chain)
        np.testing.assert_array_equal(first_flat, second_flat)
        self.assertEqual(first["tau"], second["tau"])
        self.assertEqual(first["moves"][0]["name"], "DEMove")
        self.assertEqual(first["initialization"]["dispersed_prior_walkers"], 8)


if __name__ == "__main__":
    unittest.main()
