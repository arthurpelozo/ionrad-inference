import math
import unittest

from derive_physical_diagnostics_v403 import log_ratio


class PhysicsExtensionV403Tests(unittest.TestCase):
    def test_log_ratio_and_uncertainty(self):
        value, sigma = log_ratio(10.0, 1.0, 5.0, 0.5)
        self.assertAlmostEqual(value, math.log10(2.0))
        self.assertAlmostEqual(sigma, math.sqrt(0.02) / math.log(10.0))

    def test_nonpositive_flux_is_not_silently_clipped(self):
        value, sigma = log_ratio(-1.0, 1.0, 5.0, 0.5)
        self.assertTrue(math.isnan(value))
        self.assertTrue(math.isnan(sigma))


if __name__ == "__main__":
    unittest.main()
