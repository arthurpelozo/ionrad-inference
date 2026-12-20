import unittest

from calibrate_hardness_intervals_v40 import (
    asymmetric_score,
    calibrated_bounds,
    conformal_factor,
)


class HardnessCalibrationV40Tests(unittest.TestCase):
    def test_asymmetric_score_uses_corresponding_half_width(self):
        self.assertEqual(asymmetric_score(8.0, 10.0, 8.0, 14.0), 1.0)
        self.assertEqual(asymmetric_score(14.0, 10.0, 8.0, 14.0), 1.0)

    def test_factor_uses_finite_sample_order_statistic_and_never_shrinks(self):
        factor, rank = conformal_factor([0.1, 0.2, 0.3, 0.4], 0.68, True)
        self.assertEqual(rank, 4)
        self.assertEqual(factor, 1.0)

    def test_calibrated_bounds_expand_asymmetrically(self):
        lower, upper = calibrated_bounds(10.0, 8.0, 14.0, 1.5)
        self.assertEqual(lower, 7.0)
        self.assertEqual(upper, 16.0)


if __name__ == "__main__":
    unittest.main()
