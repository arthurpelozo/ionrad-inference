import unittest

import numpy as np

from equivalent_blackbody_temperature import (
    EquivalentTemperatureInterpolator,
    log10_photon_ratio,
)


class EquivalentBlackbodyTemperatureTests(unittest.TestCase):
    def test_hardness_is_monotonic(self):
        temperature = np.linspace(20000.0, 150000.0, 100)
        hardness = log10_photon_ratio(temperature, 35.121)
        self.assertTrue(np.all(np.diff(hardness) > 0))

    def test_known_50kk_value(self):
        value = float(log10_photon_ratio(np.asarray([50000.0]), 35.121)[0])
        self.assertAlmostEqual(value, -1.51005697, places=6)

    def test_round_trip(self):
        converter = EquivalentTemperatureInterpolator(35.121)
        expected = np.asarray([30000.0, 50000.0, 80000.0, 120000.0])
        hardness = log10_photon_ratio(expected, 35.121)
        recovered = converter.evaluate(hardness)
        self.assertTrue(np.allclose(recovered, expected, atol=2.0, rtol=0.0))


if __name__ == "__main__":
    unittest.main()
