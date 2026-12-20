import unittest

from calibrate_reported_intervals_v402 import (
    finite_sample_factor,
    holm_rejections,
    scaled_bounds,
)


class ReportedIntervalCalibrationV402Tests(unittest.TestCase):
    def test_finite_sample_factor_uses_conservative_rank_and_never_shrinks(self):
        factor, rank = finite_sample_factor([0.2, 0.4, 0.6, 0.8], 0.68)
        self.assertEqual(rank, 4)
        self.assertEqual(factor, 1.0)

    def test_scaled_bounds_are_asymmetric_and_clipped_to_support(self):
        self.assertEqual(scaled_bounds(5.0, 4.0, 7.0, 2.0, (2.0, 8.0)), (3.0, 8.0))

    def test_holm_stops_after_first_non_rejection(self):
        rejected = holm_rejections({"a": 0.001, "b": 0.03, "c": 0.04}, 0.05)
        self.assertEqual(rejected, {"a": True, "b": False, "c": False})

    def test_holm_rejects_no_tests_when_smallest_exceeds_first_threshold(self):
        rejected = holm_rejections({"a": 0.02, "b": 0.03}, 0.05)
        self.assertEqual(rejected, {"a": True, "b": True})


if __name__ == "__main__":
    unittest.main()
