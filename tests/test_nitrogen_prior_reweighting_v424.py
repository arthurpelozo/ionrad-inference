"""Analytic checks of the exploratory N/O-O/H prior reweighting (v4.2.4).

Run from the project root:
    .venv/Scripts/python.exe -m unittest tests.test_nitrogen_prior_reweighting_v424
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from nitrogen_prior_reweighting_v424 import (  # noqa: E402
    describe,
    dust_offsets,
    log_weights,
    nitrogen_relation,
    normalize,
    peak_check,
)

SETTINGS = yaml.safe_load((ROOT / "config/nitrogen_prior_v424.yaml").read_text(encoding="utf-8"))
BASE = yaml.safe_load((ROOT / "config/galaxy_v3.yaml").read_text(encoding="utf-8"))
RELATION = SETTINGS["relation"]
LOGNO_RANGE = tuple(map(float, BASE["grid"]["axes"]["logNO"]))


class RelationTest(unittest.TestCase):
    def test_reproduces_the_concordance_abundances_of_the_paper(self):
        # Nicholls et al. 2017, Table 1: 12 + log(N/H) = 7.790 and 12 + log(O/H) = 8.760.
        self.assertAlmostEqual(float(nitrogen_relation(8.760, RELATION, 0.0, 0.0)), 7.790 - 8.760, delta=0.005)

    def test_primary_and_secondary_limits(self):
        self.assertAlmostEqual(float(nitrogen_relation(5.0, RELATION, 0.0, 0.0)), -1.732, delta=0.001)
        slope = float(nitrogen_relation(11.0, RELATION, 0.0, 0.0) - nitrogen_relation(10.0, RELATION, 0.0, 0.0))
        self.assertAlmostEqual(slope, 1.0, delta=0.01)

    def test_grid_convention_uses_total_abundances(self):
        # Grid input: total O/H = gas O/H + 0.123 and total N/O = gas N/O - 0.014.
        oh_offset, no_offset = dust_offsets(BASE, "grid_total")
        self.assertEqual((oh_offset, no_offset), (0.123, -0.014))
        gas = nitrogen_relation(8.5, RELATION, oh_offset, no_offset)
        total = nitrogen_relation(8.623, RELATION, 0.0, 0.0)
        self.assertAlmostEqual(float(gas) + no_offset, float(total), places=12)
        self.assertEqual(dust_offsets(BASE, "as_published"), (0.0, 0.0))
        with self.assertRaises(ValueError):
            dust_offsets(BASE, "unknown")


class WeightTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_a_very_wide_prior_changes_nothing(self):
        logno = self.rng.uniform(*LOGNO_RANGE, 5000)
        weights = normalize(log_weights(np.full(5000, 8.0), logno, np.full(5000, -1.0), 1.0e4, LOGNO_RANGE))
        self.assertAlmostEqual(1.0 / np.sum(weights**2), 5000.0, delta=1e-3)

    def test_the_marginal_prior_on_oh_stays_flat(self):
        # Prior draws (flat in both parameters) must keep a flat O/H distribution after reweighting,
        # including high O/H, where the relation approaches the upper logNO limit of the grid.
        n = 400_000
        oh12 = self.rng.uniform(*BASE["grid"]["axes"]["oh12"], n)
        logno = self.rng.uniform(*LOGNO_RANGE, n)
        centre = nitrogen_relation(oh12, RELATION, *dust_offsets(BASE, "grid_total"))
        for scatter in SETTINGS["prior"]["scatter_dex"]:
            weights = normalize(log_weights(oh12, logno, centre, scatter, LOGNO_RANGE))
            mass, _ = np.histogram(oh12, bins=10, range=tuple(BASE["grid"]["axes"]["oh12"]), weights=weights)
            np.testing.assert_allclose(mass, 0.1, atol=0.004)

    def test_matches_the_product_of_two_gaussians(self):
        # Posterior N(-0.9, 0.15) under a flat prior, times a prior N(-1.2, 0.2).
        samples = np.zeros((400_000, 3))
        samples[:, 0] = 8.0
        samples[:, 2] = np.clip(self.rng.normal(-0.9, 0.15, len(samples)), *LOGNO_RANGE)
        weights = normalize(log_weights(samples[:, 0], samples[:, 2], np.full(len(samples), -1.2), 0.2, LOGNO_RANGE))
        precision = 1 / 0.15**2 + 1 / 0.2**2
        result = describe(samples, weights, 8.4)
        self.assertAlmostEqual(result["logNO_q50"], (-0.9 / 0.15**2 - 1.2 / 0.2**2) / precision, delta=0.003)
        self.assertAlmostEqual((result["logNO_q84"] - result["logNO_q16"]) / 2, precision**-0.5 * 0.99446, delta=0.003)

    def test_equal_weights_reproduce_plain_percentiles_and_fraction(self):
        samples = np.zeros((2000, 3))
        samples[:, 0] = self.rng.uniform(7.3, 9.0, 2000)
        samples[:, 2] = self.rng.uniform(*LOGNO_RANGE, 2000)
        result = describe(samples, np.full(2000, 1 / 2000), 8.4)
        np.testing.assert_allclose(
            [result["oh12_q16"], result["oh12_q50"], result["oh12_q84"]], np.percentile(samples[:, 0], [16, 50, 84]), atol=0.005
        )
        self.assertAlmostEqual(result["fraction_high"], np.mean(samples[:, 0] >= 8.4), places=12)
        self.assertAlmostEqual(result["ess"], 2000.0, places=6)
        fraction = result["fraction_high"]
        self.assertAlmostEqual(result["fraction_high_mc_error"], np.sqrt(fraction * (1 - fraction) / 2000), places=12)

    def test_rejects_samples_outside_the_grid_and_unnormalized_weights(self):
        with self.assertRaises(ValueError):
            log_weights(np.array([8.0]), np.array([0.2]), np.array([-1.0]), 0.2, LOGNO_RANGE)
        with self.assertRaises(ValueError):
            describe(np.zeros((4, 3)), np.ones(4), 8.4)


class PeakCheckTest(unittest.TestCase):
    def peak_rows(self, low_shift: float) -> pd.DataFrame:
        # Both optima sit at least six widths (0.1 dex) away from the logNO limits of the grid.
        offsets = dust_offsets(BASE, "grid_total")
        return pd.DataFrame(
            {
                "total_logMstar": [10.5, 9.0],  # the second galaxy is below the mass limit
                "low_map_oh12": 8.0,
                "low_map_logNO": float(nitrogen_relation(8.0, RELATION, *offsets)) + low_shift,
                "high_map_oh12": 8.5,
                "high_map_logNO": float(nitrogen_relation(8.5, RELATION, *offsets)),
                "delta_log_posterior_map_high_minus_low": 0.7,
            }
        )

    def narrow(self, low_shift: float) -> dict:
        found = [r for r in peak_check(self.peak_rows(low_shift), BASE, SETTINGS) if (r["convention"], r["scatter_dex"]) == ("grid_total", 0.1)]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["n"], 1)
        return found[0]

    def test_two_optima_on_the_relation_keep_their_difference(self):
        self.assertAlmostEqual(self.narrow(0.0)["median_delta_log_posterior_new_prior"], 0.7, places=6)

    def test_moving_the_low_optimum_off_the_relation_costs_half_its_squared_distance(self):
        result = self.narrow(0.3)  # three widths
        self.assertAlmostEqual(result["median_low_logNO_minus_relation"], 0.3, places=9)
        self.assertAlmostEqual(result["median_delta_log_posterior_new_prior"], 0.7 + 4.5, places=6)


if __name__ == "__main__":
    unittest.main()
