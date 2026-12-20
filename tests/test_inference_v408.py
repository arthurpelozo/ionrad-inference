import unittest

import numpy as np

from inference_v408 import FluxPosteriorV408


class _Artifacts:
    features = [
        "oh12",
        "logU",
        "logNO",
        "lognH",
        "source_logAgeYr",
        "stellar_logZ_absolute",
    ]


class InferenceV408Tests(unittest.TestCase):
    def test_parameter_order_contains_no_sii_amplitude(self):
        posterior = object.__new__(FluxPosteriorV408)
        posterior.artifacts = _Artifacts()
        posterior.dig_settings = {"parameter_name": "fDIG"}
        self.assertEqual(
            posterior.parameter_names,
            _Artifacts.features + ["fDIG", "ebv", "log_flux_scale"],
        )
        self.assertNotIn("delta_logSII", posterior.parameter_names)

    def test_half_normal_fdig_prior_penalizes_large_fraction(self):
        posterior = object.__new__(FluxPosteriorV408)
        posterior.artifacts = _Artifacts()
        posterior.dig_settings = {"parameter_name": "fDIG"}
        posterior.fdig_index = 6
        posterior.fdig_sigma = 0.2
        posterior.bounds = np.asarray(
            [[0.0, 1.0]] * 6 + [[0.0, 0.5], [0.0, 1.0], [-2.0, 4.0]]
        )
        posterior.config = {
            "inference": {
                "ebv_halfnormal_sigma": 0.5,
                "prior_sensitivity_normal": {},
            }
        }
        low = np.asarray([0.5] * 6 + [0.0, 0.0, 0.0])
        high = low.copy()
        high[6] = 0.4
        self.assertGreater(posterior.log_prior(low), posterior.log_prior(high))


if __name__ == "__main__":
    unittest.main()

