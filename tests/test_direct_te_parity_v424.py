"""Characterization tests of the frozen v4.2.3 direct-Te solvers (v4.2.4, handoff P0.3).

They pin down how the scalar reference and the paired-array implementation behave
on identical inputs, including the edge cases named in RESEARCH_HANDOFF.md:
non-positive catalogue errors, two negative [S II] draws, a failed
temperature-corrected density update, and a failed second solve after the
case-B update.  The frozen scripts are imported, not modified.

Run from the project root:  .venv/Scripts/python.exe -m unittest tests.test_direct_te_parity_v424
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

from direct_te_parity_v424 import make_atoms, scalar_loop, vectorized_pipeline  # noqa: E402
from direct_te_validation_v423 import OBSERVED_LINES, analyze_object, solve_draw  # noqa: E402
from direct_te_validation_v423_vectorized import draw_flux_arrays  # noqa: E402

SETTINGS = yaml.safe_load((ROOT / "config/direct_te_validation_v423.yaml").read_text(encoding="utf-8"))
BASE = yaml.safe_load((ROOT / "config/galaxy_v3.yaml").read_text(encoding="utf-8"))
TOLERANCES = yaml.safe_load((ROOT / "config/direct_te_parity_v424.yaml").read_text(encoding="utf-8"))["tolerances"]
ATOMS = make_atoms(BASE)

# A typical auroral-panel spectrum on the Hb = 100 scale (T_e[O III] about 12,000 K).
TEMPLATE = {
    "OII3726": 120.0,
    "OII3729": 160.0,
    "OIII4363": 3.0,
    "Hb": 100.0,
    "OIII5007": 300.0,
    "Ha": 300.0,
    "NII6584": 30.0,
    "SII6717": 25.0,
    "SII6731": 18.0,
}


def vector_single(draw: dict) -> tuple[dict, np.ndarray, dict]:
    flux = {line: np.asarray([draw[line]], float) for line in OBSERVED_LINES}
    return vectorized_pipeline(flux, SETTINGS, ATOMS)


def panel_row(errors: dict | None = None) -> pd.DataFrame:
    row = {
        "analysis_order": 0,
        "row_index": 0,
        "source_row": 0,
        "plate": 0,
        "mjd": 0,
        "fiber": 0,
        "selection_cell": "test",
        "scaled_SN_OIII4363": 5.0,
        "oh12_q16": 8.0,
        "oh12_q50": 8.1,
        "oh12_q84": 8.2,
        "logNO_q16": -1.4,
        "logNO_q50": -1.3,
        "logNO_q84": -1.2,
        "ebv_q16": 0.0,
        "ebv_q50": 0.05,
        "ebv_q84": 0.1,
    }
    for line, value in TEMPLATE.items():
        row[f"{line}_flux"] = value
        row[f"{line}_err"] = (errors or {}).get(line, 0.05 * value)
    return pd.DataFrame([row])


def assert_parity(case: unittest.TestCase, scalar: dict, vector: dict, intrinsic: np.ndarray) -> None:
    case.assertLessEqual(abs(scalar["oh12"] - vector["oh12"][0]), TOLERANCES["oh12_dex"])
    case.assertLessEqual(abs(scalar["logNO"] - vector["logNO"][0]), TOLERANCES["logNO_dex"])
    case.assertLessEqual(abs(scalar["ebv"] - vector["ebv"][0]), TOLERANCES["ebv_mag"])
    case.assertLessEqual(abs(scalar["te_o3"] - vector["te_o3"][0]), TOLERANCES["temperature_K"])
    case.assertLessEqual(abs(scalar["ne"] - vector["ne"][0]) / scalar["ne"], TOLERANCES["density_relative"])
    case.assertLessEqual(abs(scalar["intrinsic"] - intrinsic[0]) / scalar["intrinsic"], TOLERANCES["case_b_ratio_relative"])


class DrawTests(unittest.TestCase):
    def test_paired_array_draws_follow_the_scalar_seed_sequence(self):
        panel = panel_row()
        flux = draw_flux_arrays(panel, BASE, SETTINGS)
        rng = np.random.default_rng(int(SETTINGS["method"]["seed"]))
        draws = int(SETTINGS["method"]["monte_carlo_draws"])
        scales = BASE["inference"]["formal_error_scale_by_line"]
        for line in OBSERVED_LINES:
            key = "Hb" if line == "Hb" else f"{line}_Hb"
            expected = rng.normal(TEMPLATE[line], 0.05 * TEMPLATE[line] * float(scales[key]), draws)
            np.testing.assert_array_equal(flux[line], expected)

    def test_nonpositive_error_gives_missing_draws_and_crashes_the_scalar_reference(self):
        good = draw_flux_arrays(panel_row(), BASE, SETTINGS)
        flagged = panel_row({"SII6717": -0.74, "SII6731": -0.69})
        flux = draw_flux_arrays(flagged, BASE, SETTINGS)
        self.assertTrue(np.isnan(flux["SII6717"]).all())
        self.assertTrue(np.isnan(flux["SII6731"]).all())
        for line in OBSERVED_LINES[:-2]:  # [S II] come last, so earlier draws are unchanged
            np.testing.assert_array_equal(flux[line], good[line])
        with self.assertRaises(ValueError):
            analyze_object(flagged.iloc[0], BASE, SETTINGS, int(SETTINGS["method"]["seed"]), ATOMS)

    def test_missing_sulphur_falls_back_to_default_density_only_in_the_paired_path(self):
        draw = dict(TEMPLATE, SII6717=np.nan, SII6731=np.nan)
        _, _, vector = vector_single(draw)
        scalar, reason = scalar_loop(draw, SETTINGS, BASE, ATOMS)
        self.assertIsNone(scalar)
        self.assertEqual(reason, "first_solve_failed")
        self.assertTrue(np.isfinite(vector["oh12"][0]))
        self.assertEqual(vector["ne"][0], float(SETTINGS["method"]["default_electron_density_cm3"]))
        # The paired result equals the scalar result whenever the density falls back to the default.
        unphysical = dict(TEMPLATE, SII6717=1000.0, SII6731=1.0)
        scalar, reason = scalar_loop(unphysical, SETTINGS, BASE, ATOMS)
        self.assertEqual(reason, "valid")
        self.assertEqual(scalar["ne"], float(SETTINGS["method"]["default_electron_density_cm3"]))
        _, intrinsic, vector = vector_single(draw)
        assert_parity(self, scalar, vector, intrinsic)


class SulphurTests(unittest.TestCase):
    def test_two_negative_sulphur_draws_set_a_density_in_the_paired_path(self):
        positive = dict(TEMPLATE, SII6717=20.0, SII6731=20.0)  # ratio 1.0, ne of several hundred cm^-3
        negative = dict(TEMPLATE, SII6717=-20.0, SII6731=-20.0)
        _, intrinsic, vector_positive = vector_single(positive)
        _, _, vector_negative = vector_single(negative)
        scalar_negative, reason = scalar_loop(negative, SETTINGS, BASE, ATOMS)
        self.assertIsNone(scalar_negative)
        self.assertEqual(reason, "first_solve_failed")
        default = float(SETTINGS["method"]["default_electron_density_cm3"])
        self.assertGreater(vector_positive["ne"][0], default)
        # The sign is lost in the ratio: two negative fluxes give the same density as two positive ones.
        self.assertEqual(vector_negative["ne"][0], vector_positive["ne"][0])
        scalar_positive, _ = scalar_loop(positive, SETTINGS, BASE, ATOMS)
        assert_parity(self, scalar_positive, vector_positive, intrinsic)

    def test_one_negative_sulphur_draw_uses_default_density_in_the_paired_path(self):
        draw = dict(TEMPLATE, SII6717=-5.0)
        _, _, vector = vector_single(draw)
        self.assertEqual(vector["ne"][0], float(SETTINGS["method"]["default_electron_density_cm3"]))
        self.assertIsNone(scalar_loop(draw, SETTINGS, BASE, ATOMS)[0])


class SecondInversionTests(unittest.TestCase):
    def density_at(self, ratio: float, temperature: float) -> float:
        return float(ATOMS["S2"].getTemDen(ratio, tem=temperature, to_eval="L(6716)/L(6731)"))

    def test_failed_temperature_corrected_density_update_keeps_the_first_inversion(self):
        ne_high = float(SETTINGS["method"]["allowed_density_cm3"][1])
        # Find an [S II] ratio whose 10^4 K density is just inside the bound
        # (a ratio below the high-density limit has no solution and counts as too dense).
        low, high = 0.40, 0.70
        for _ in range(60):
            middle = 0.5 * (low + high)
            density = self.density_at(middle, 1.0e4)
            if not np.isfinite(density) or density > 0.97 * ne_high:
                low = middle
            else:
                high = middle
        ratio = high
        first = self.density_at(ratio, 1.0e4)
        self.assertTrue(np.isfinite(first) and first <= ne_high)
        draw = dict(TEMPLATE, SII6717=18.0 * ratio, SII6731=18.0)
        scalar, reason = scalar_loop(draw, SETTINGS, BASE, ATOMS)
        self.assertEqual(reason, "valid")
        updated = self.density_at(ratio, scalar["te_o3"])
        self.assertFalse(np.isfinite(updated) and updated <= ne_high)  # the update fails ...
        self.assertAlmostEqual(scalar["ne"] / first, 1.0, delta=1e-2)  # ... and the first inversion is kept
        _, intrinsic, vector = vector_single(draw)
        assert_parity(self, scalar, vector, intrinsic)

    def test_failed_second_solve_after_case_b_update_drops_the_draw_in_both_paths(self):
        # Raise [O III] 4363 until the first-pass T_e sits just below the 30,000 K bound.
        draw = dict(TEMPLATE, Ha=320.0)
        low, high = np.log(3.0), np.log(40.0)
        initial = float(SETTINGS["method"]["initial_case_b_Ha_to_Hb"])
        target = 29_900.0
        for _ in range(60):
            middle = 0.5 * (low + high)
            solved = solve_draw(dict(draw, OIII4363=float(np.exp(middle))), initial, BASE, SETTINGS, ATOMS)
            if solved is not None and solved["te_o3"] < target:
                low = middle
            else:
                high = middle
        draw["OIII4363"] = float(np.exp(low))
        first_pass = solve_draw(draw, initial, BASE, SETTINGS, ATOMS)
        self.assertIsNotNone(first_pass)
        scalar, reason = scalar_loop(draw, SETTINGS, BASE, ATOMS)
        first, _, vector = vector_single(draw)
        self.assertTrue(np.isfinite(first["oh12"][0]))
        self.assertIsNone(scalar)
        self.assertEqual(reason, "second_solve_failed")
        self.assertTrue(np.isnan(vector["oh12"][0]))


class ParityTests(unittest.TestCase):
    def test_identical_random_draws_give_identical_results(self):
        rng = np.random.default_rng(20261213)
        draws = 64
        flux = {
            line: value * (1.0 + 0.08 * rng.standard_normal(draws)) for line, value in TEMPLATE.items()
        }
        first, intrinsic, vector = vectorized_pipeline(flux, SETTINGS, ATOMS)
        for index in range(draws):
            draw = {line: float(flux[line][index]) for line in OBSERVED_LINES}
            scalar, _ = scalar_loop(draw, SETTINGS, BASE, ATOMS)
            if scalar is None:
                self.assertTrue(np.isnan(vector["oh12"][index]))
                continue
            single = {name: values[index : index + 1] for name, values in vector.items() if name != "low_zone_sensitivity"}
            assert_parity(self, scalar, single, intrinsic[index : index + 1])


if __name__ == "__main__":
    unittest.main()
