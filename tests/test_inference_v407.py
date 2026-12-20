import unittest

import numpy as np

from inference_v407 import dig_physical_coordinates, mix_log_ratios


class InferenceV407Tests(unittest.TestCase):
    def test_flux_ratio_mixture_uses_hbeta_fraction(self):
        hii = np.log10([1.0, 4.0])
        dig = np.log10([3.0, 2.0])
        mixed = mix_log_ratios(hii, dig, 0.25)
        np.testing.assert_allclose(10.0**mixed, [1.5, 3.5])

    def test_zero_fraction_returns_hii_component(self):
        hii = np.asarray([-0.2, 0.4])
        dig = np.asarray([0.7, -0.5])
        np.testing.assert_allclose(mix_log_ratios(hii, dig, 0.0), hii)

    def test_dig_transform_matches_frozen_recovery_convention_and_clips(self):
        names = ["oh12", "logU", "logNO", "lognH", "source_logAgeYr", "stellar_logZ_absolute"]
        physical = np.asarray([8.2, -3.7, -1.0, 2.4, 6.8, -2.0])
        bounds = np.asarray([[7.3, 9.0], [-4.0, -1.0], [-2.0, -0.1], [0.0, 4.0], [6.0, 6.9], [-4.0, -1.0]])
        transformed = dig_physical_coordinates(
            physical,
            names,
            bounds,
            {"logU_offset_dex": -0.8, "lognH": 1.0, "source_logAgeYr_offset_dex": 0.2},
        )
        np.testing.assert_allclose(transformed, [8.2, -4.0, -1.0, 1.0, 6.9, -2.0])


if __name__ == "__main__":
    unittest.main()

