import unittest

import numpy as np

from audit_observational_model_v40 import (
    cluster_bootstrap_interval,
    doublet_summary,
    normalized_mad,
    pair_cluster_labels,
    solve_flux_error_scale,
    wavelength_tilt_summary,
)


class ObservationModelAuditTests(unittest.TestCase):
    def test_normalized_mad_is_one_for_constructed_normal_quantiles(self):
        rng = np.random.default_rng(7)
        values = rng.normal(size=200000)
        self.assertAlmostEqual(normalized_mad(values), 1.0, delta=0.01)

    def test_scale_solver_recovers_common_factor(self):
        rng = np.random.default_rng(12)
        error = np.full((20000, 2), 2.0)
        true_scale = 1.7
        truth = rng.uniform(20.0, 100.0, size=20000)
        flux = truth[:, None] + rng.normal(
            scale=true_scale * error, size=(20000, 2)
        )
        recovered = solve_flux_error_scale(flux, error, 0.0)
        self.assertAlmostEqual(recovered, true_scale, delta=0.04)

    def test_doublet_summary_prefers_stable_sum_for_anticorrelated_deblend(self):
        rng = np.random.default_rng(21)
        count = 10000
        common = rng.normal(scale=0.5, size=(count, 2))
        trade = rng.normal(scale=2.0, size=(count, 2))
        first = 30.0 + common + trade
        second = 30.0 + common - trade
        error = np.full((count, 2), 1.0)
        result = doublet_summary(first, error, second, error, 1.0, 10.0)
        self.assertGreater(
            result["component_ratio_normalized_mad_assuming_independence"],
            result["summed_flux_normalized_mad_assuming_independence"],
        )

    def test_cluster_bootstrap_is_reproducible(self):
        values = np.arange(20.0)
        labels = np.repeat(np.arange(10), 2)
        first = cluster_bootstrap_interval(values, labels, np.mean, 40, 5)
        second = cluster_bootstrap_interval(values, labels, np.mean, 40, 5)
        self.assertEqual(first, second)

    def test_pair_cluster_labels_validate_both_members(self):
        pairs = np.array([[1, 2], [4, 7]])
        labels = pair_cluster_labels(pairs, {1: 1, 2: 1, 4: 4, 7: 4})
        np.testing.assert_array_equal(labels, [1, 4])
        with self.assertRaises(RuntimeError):
            pair_cluster_labels(np.array([[1, 4]]), {1: 1, 4: 4})

    def test_wavelength_tilt_recovers_injected_intrinsic_scatter(self):
        rng = np.random.default_rng(99)
        count, lines = 4000, 7
        wavelengths = np.geomspace(3727.0, 7135.0, lines)
        x = np.log(wavelengths / 4861.33)
        intrinsic = 0.08
        slopes = rng.normal(scale=intrinsic, size=(count, 2))
        grey = rng.normal(scale=0.05, size=(count, 2))
        truth = np.exp(
            4.0 + grey[:, :, None] + slopes[:, :, None] * x[None, None, :]
        )
        error = 0.01 * truth
        flux = truth + rng.normal(scale=error)
        result = wavelength_tilt_summary(
            flux,
            error,
            wavelengths,
            np.ones(lines),
            np.arange(count),
            0.0,
            3.0,
            5,
            40,
            11,
        )
        self.assertAlmostEqual(
            result["inferred_per_spectrum_log_wavelength_tilt_sigma"],
            intrinsic,
            delta=0.012,
        )


if __name__ == "__main__":
    unittest.main()
