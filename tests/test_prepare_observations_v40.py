import unittest

import numpy as np

from prepare_observations_v40 import corrected_hbeta


class PrepareObservationsV40Tests(unittest.TestCase):
    def test_hbeta_correction_and_error_propagation(self):
        flux = np.asarray([10.0, 20.0])
        error = np.asarray([2.0, 3.0])
        continuum = np.asarray([4.0, 2.0])
        continuum_error = np.asarray([1.0, 0.5])
        corrected, corrected_error = corrected_hbeta(
            flux, error, continuum, continuum_error, 0.35, True
        )
        np.testing.assert_allclose(corrected, [11.4, 20.7])
        np.testing.assert_allclose(
            corrected_error,
            np.hypot(error, 0.35 * continuum_error),
        )

    def test_disabling_continuum_error_keeps_catalog_error(self):
        flux = np.asarray([10.0])
        error = np.asarray([2.0])
        corrected, corrected_error = corrected_hbeta(
            flux,
            error,
            np.asarray([4.0]),
            np.asarray([1.0]),
            0.35,
            False,
        )
        np.testing.assert_allclose(corrected, [11.4])
        np.testing.assert_allclose(corrected_error, error)


if __name__ == "__main__":
    unittest.main()
