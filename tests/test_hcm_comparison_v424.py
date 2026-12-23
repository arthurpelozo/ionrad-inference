"""Checks of the HCm inputs, the HCm file formats, the task wrapper and the comparison statistics."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from hcm_comparison_v424 import (
    TEMPLATE_HEADER,
    auroral_block,
    branch_reading,
    deredden_lines,
    deredden_sii_sum,
    full_grid_template_text,
    hcm_dat_text,
    hcm_table,
    massive_readout,
    paired_spearman_bootstrap,
    parse_hcm_output,
    predicted_grid_index,
    probability_block,
    progress_times,
)
from hcm_wrapper_v424 import ScriptedAnswers
from inference_v2 import ccm89_k


WAVELENGTHS = {
    "Hb": 4861.33,
    "Ha_Hb": 6562.80,
    "OII3727sum_Hb": 3727.42,
    "OIII5007_Hb": 5006.84,
    "NII6584_Hb": 6583.45,
    "SII6717_Hb": 6716.44,
    "SII6731_Hb": 6730.82,
}
LINES = {
    "OII_3727": "OII3727sum_Hb",
    "OIII_5007": "OIII5007_Hb",
    "NII_6584": "NII6584_Hb",
    "SII_6717": "SII6717_Hb",
    "SII_6731": "SII6731_Hb",
}
K = {name: float(ccm89_k(np.array([wavelength]))[0]) for name, wavelength in WAVELENGTHS.items()}
INTRINSIC = {"Hb": 100.0, "Ha_Hb": 286.0, "OII3727sum_Hb": 250.0, "OIII5007_Hb": 80.0,
             "NII6584_Hb": 90.0, "SII6717_Hb": 30.0, "SII6731_Hb": 22.0}
BOUNDS = (0.0, 1.5)


def attenuate(intrinsic: dict, ebv: float) -> dict:
    return {name: value * 10.0 ** (-0.4 * ebv * K[name]) for name, value in intrinsic.items()}


def run(flux: dict, sigma: dict, snr: float = 3.0) -> dict:
    return deredden_lines(flux, sigma, K, LINES, 2.86, BOUNDS, snr)


def corrected_ln_ratio(f_line: float, f_ha: float, f_hb: float, line: str) -> float:
    ebv = np.clip(2.5 / (K["Hb"] - K["Ha_Hb"]) * np.log10(f_ha / f_hb / 2.86), *BOUNDS)
    return np.log(f_line / f_hb * 10.0 ** (0.4 * ebv * (K[line] - K["Hb"])))


class DereddenTests(unittest.TestCase):
    def setUp(self):
        self.flux = attenuate(INTRINSIC, 0.3)
        self.sigma = {name: 0.02 * value for name, value in self.flux.items()}

    def test_round_trip_recovers_intrinsic_ratios(self):
        out = run(self.flux, self.sigma)
        self.assertAlmostEqual(out["ebv"], 0.3, places=12)
        for label, target in LINES.items():
            self.assertAlmostEqual(out[label], INTRINSIC[target] / INTRINSIC["Hb"], places=10)
            self.assertEqual(out[f"{label}_reason"], "entered")

    def test_error_matches_finite_difference_propagation(self):
        out = run(self.flux, self.sigma)
        for label, target in LINES.items():
            point = np.array([self.flux[target], self.flux["Ha_Hb"], self.flux["Hb"]])
            errors = np.array([self.sigma[target], self.sigma["Ha_Hb"], self.sigma["Hb"]])
            gradient = []
            for index in range(3):
                step = np.zeros(3)
                step[index] = 1e-6 * point[index]
                plus = corrected_ln_ratio(*(point + step), target)
                minus = corrected_ln_ratio(*(point - step), target)
                gradient.append((plus - minus) / (2 * step[index]))
            expected = out[label] * np.sqrt(np.sum((np.array(gradient) * errors) ** 2))
            self.assertAlmostEqual(out[f"e{label}"] / expected, 1.0, places=6)

    def test_error_matches_monte_carlo(self):
        out = run(self.flux, self.sigma)
        rng = np.random.default_rng(20261222)
        draws = 200_000
        f_ha = self.flux["Ha_Hb"] + self.sigma["Ha_Hb"] * rng.standard_normal(draws)
        f_hb = self.flux["Hb"] + self.sigma["Hb"] * rng.standard_normal(draws)
        for label, target in LINES.items():
            f_line = self.flux[target] + self.sigma[target] * rng.standard_normal(draws)
            values = np.exp(corrected_ln_ratio(f_line, f_ha, f_hb, target))
            self.assertAlmostEqual(np.std(values) / out[f"e{label}"], 1.0, delta=0.02)

    def test_halpha_line_cancels_hbeta(self):
        a_nii = (K["NII6584_Hb"] - K["Hb"]) / (K["Hb"] - K["Ha_Hb"])
        self.assertAlmostEqual(a_nii, -1.0, delta=0.01)

    def test_decrement_below_intrinsic_clips_at_zero(self):
        flux = dict(INTRINSIC)
        flux["Ha_Hb"] = 270.0
        sigma = {name: 0.02 * value for name, value in flux.items()}
        out = run(flux, sigma)
        self.assertEqual(out["ebv"], 0.0)
        self.assertTrue(out["ebv_clipped_low"])
        expected = out["OII_3727"] * np.sqrt(0.02**2 + 0.02**2)
        self.assertAlmostEqual(out["eOII_3727"], expected, places=12)
        self.assertAlmostEqual(out["OII_3727"], 2.5, places=12)

    def test_snr_threshold_and_nonpositive_flux(self):
        sigma = dict(self.sigma)
        sigma["OIII5007_Hb"] = self.flux["OIII5007_Hb"] / 2.9
        flux = dict(self.flux)
        flux["NII6584_Hb"] = -5.0
        out = run(flux, sigma)
        for label in ("OIII_5007", "NII_6584"):
            self.assertEqual(out[label], 0.0)
            self.assertEqual(out[f"e{label}"], 0.0)
            self.assertEqual(out[f"{label}_reason"], "below_snr_or_nonpositive")
        self.assertAlmostEqual(out["OIII_5007_snr"], 2.9, places=12)

    def test_incomplete_sii_pair_enters_neither(self):
        sigma = dict(self.sigma)
        sigma["SII6731_Hb"] = self.flux["SII6731_Hb"]
        out = run(self.flux, sigma)
        self.assertEqual(out["SII_6717"], 0.0)
        self.assertEqual(out["SII_6717_reason"], "sii_pair_incomplete")
        self.assertEqual(out["SII_6731_reason"], "below_snr_or_nonpositive")

    def test_missing_halpha_marks_every_line_missing(self):
        flux = {name: value for name, value in self.flux.items() if name != "Ha_Hb"}
        out = run(flux, self.sigma)
        self.assertEqual(out["status"], "no_usable_halpha")
        self.assertTrue(all(out[label] == 0.0 for label in LINES))

    def test_line_absent_from_fit_is_missing(self):
        flux = {name: value for name, value in self.flux.items() if name != "OIII5007_Hb"}
        out = run(flux, self.sigma)
        self.assertEqual(out["OIII_5007_reason"], "not_in_ionrad_fit")
        self.assertEqual(out["OIII_5007"], 0.0)


SII_TARGETS = ("SII6717_Hb", "SII6731_Hb")


def corrected_sii_sum(f6717, f6731, f_ha, f_hb):
    return np.exp(corrected_ln_ratio(f6717, f_ha, f_hb, "SII6717_Hb")) + np.exp(
        corrected_ln_ratio(f6731, f_ha, f_hb, "SII6731_Hb")
    )


class SiiSumTests(unittest.TestCase):
    """HCm reads the [S II] sum; its error must count the shared Hbeta and attenuation terms once."""

    def setUp(self):
        self.flux = attenuate(INTRINSIC, 0.3)
        self.sigma = {name: 0.02 * value for name, value in self.flux.items()}

    def sum_for(self, flux, sigma):
        return deredden_sii_sum(flux, sigma, run(flux, sigma), SII_TARGETS)

    def test_sum_recovers_intrinsic_ratio(self):
        out = self.sum_for(self.flux, self.sigma)
        self.assertAlmostEqual(out["SII_6725"], (30.0 + 22.0) / 100.0, places=10)
        self.assertEqual(out["SII_6725_reason"], "entered")

    def test_error_matches_finite_difference(self):
        out = self.sum_for(self.flux, self.sigma)
        names = ["SII6717_Hb", "SII6731_Hb", "Ha_Hb", "Hb"]
        point = np.array([self.flux[name] for name in names])
        errors = np.array([self.sigma[name] for name in names])
        gradient = []
        for index in range(4):
            step = np.zeros(4)
            step[index] = 1e-6 * point[index]
            gradient.append((corrected_sii_sum(*(point + step)) - corrected_sii_sum(*(point - step))) / (2 * step[index]))
        expected = np.sqrt(np.sum((np.array(gradient) * errors) ** 2))
        self.assertAlmostEqual(out["eSII_6725"] / expected, 1.0, places=6)

    def test_error_matches_monte_carlo(self):
        out = self.sum_for(self.flux, self.sigma)
        rng = np.random.default_rng(20261222)
        draws = {name: self.flux[name] + self.sigma[name] * rng.standard_normal(200_000) for name in ("SII6717_Hb", "SII6731_Hb", "Ha_Hb", "Hb")}
        values = corrected_sii_sum(draws["SII6717_Hb"], draws["SII6731_Hb"], draws["Ha_Hb"], draws["Hb"])
        self.assertAlmostEqual(np.std(values) / out["eSII_6725"], 1.0, delta=0.02)

    def test_error_is_neither_quadrature_nor_linear_sum_of_line_errors(self):
        single = run(self.flux, self.sigma)
        out = self.sum_for(self.flux, self.sigma)
        quadrature = np.hypot(single["eSII_6717"], single["eSII_6731"])
        linear = single["eSII_6717"] + single["eSII_6731"]
        self.assertGreater(out["eSII_6725"], quadrature)
        self.assertLess(out["eSII_6725"], linear)

    def test_clipped_attenuation_keeps_only_own_and_hbeta_terms(self):
        flux = dict(INTRINSIC)
        flux["Ha_Hb"] = 270.0
        sigma = {name: 0.02 * value for name, value in flux.items()}
        out = self.sum_for(flux, sigma)
        r1, r2 = 0.30, 0.22
        expected = np.sqrt((0.02 * r1) ** 2 + (0.02 * r2) ** 2 + (0.02 * (r1 + r2)) ** 2)
        self.assertAlmostEqual(out["eSII_6725"], expected, places=12)

    def test_sum_needs_both_lines(self):
        sigma = dict(self.sigma)
        sigma["SII6731_Hb"] = self.flux["SII6731_Hb"]
        out = self.sum_for(self.flux, sigma)
        self.assertEqual((out["SII_6725"], out["eSII_6725"]), (0.0, 0.0))
        self.assertEqual(out["SII_6725_reason"], "pair_not_entered")


LIBRARY = """#Cloudy 17.00 models results grids
# fictional three-model library for a format test
12+log(O/H)     \t log(N/O)        \t log(U)          \t OII_3727
6.9000000 \t -2.0000000 \t -4.0000000 \t 0.3448000
6.9000000 \t -1.8750000 \t -1.5000000 \t 0.3909000
9.1000000 \t 0.0000000 \t -2.2500000 \t 0.1000000
"""


class HcmFormatTests(unittest.TestCase):
    def test_full_grid_template_keeps_every_model_and_parses_like_hcm(self):
        text, check = full_grid_template_text(LIBRARY)
        self.assertEqual((check["models"], check["models_kept"]), (3, 3))
        self.assertEqual(check["logU_limits"], [-4.0, -1.5])
        self.assertEqual(check["logNO_limits"], [-2.0, 0.0])
        self.assertTrue(text.startswith(TEMPLATE_HEADER + "\n"))
        parsed = np.genfromtxt(io.StringIO(text), dtype=None, names=True, encoding="ascii")
        self.assertEqual(parsed.dtype.names, ("12logOH", "logU_min", "logU_max", "logNO_min", "logNO_max"))
        self.assertEqual(list(parsed["12logOH"]), [6.9, 9.1])

    def rows(self):
        return pd.DataFrame(
            {"hcm_id": ["P0100", "A0003"], "OII_3727": [2.5, 0.0], "eOII_3727": [0.1, 0.0], "SII_6725": [0.52, 0.31], "eSII_6725": [0.02, 0.01]}
        )

    def test_input_text_round_trips_through_hcm_reader(self):
        table = hcm_table(self.rows(), ["OII_3727", "SII_6725"])
        parsed = np.genfromtxt(io.StringIO(hcm_dat_text(table)), dtype=None, names=True, encoding="ascii")
        self.assertEqual(parsed.dtype.names, ("ID", "OII_3727", "eOII_3727", "SII_6725", "eSII_6725"))
        self.assertEqual(list(parsed["ID"]), ["P0100", "A0003"])
        self.assertEqual(list(parsed["OII_3727"]), [2.5, 0.0])
        self.assertTrue(np.issubdtype(parsed["OII_3727"].dtype, np.floating))

    def test_table_rejects_inconsistent_lines(self):
        rows = self.rows()
        rows.loc[1, "eOII_3727"] = 0.2
        with self.assertRaises(ValueError):
            hcm_table(rows, ["OII_3727"])
        rows = self.rows()
        rows.loc[0, "hcm_id"] = "100"
        with self.assertRaises(ValueError):
            hcm_table(rows, ["OII_3727"])

    def test_output_parser_reads_results_and_failed_rows(self):
        text = "\n".join(
            [
                "# HII-CHI-mistry v.6.3 output file",
                "# Iterations for MonteCarlo: 25",
                "# Template used to constraint grid of models: template_OH.dat",
                "# ",
                "ID          OII_3727    eOII_3727   i            O/H          eO/H         S/H          eS/H         N/O          eN/O         logU*        elogU*",
                "P0100 2.500 0.100 2 8.71 0.12 0.00 0.00 -1.02 0.15 -3.10 0.20",
                "A0003 0.000 0.000 1 9999.00 9999.00 9999.00 9999.00 9999.00 9999.00 9999.00 9999.00",
            ]
        )
        parsed = parse_hcm_output(text)
        results = parsed["results"]
        self.assertEqual(parsed["echoed_columns"], ["OII_3727", "eOII_3727"])
        self.assertEqual(results.ID.tolist(), ["P0100", "A0003"])
        self.assertEqual(results.grid.tolist(), [2, 1])
        self.assertAlmostEqual(results.oh12.iloc[0], 8.71)
        self.assertEqual(results.logU.iloc[1], 9999.0)

    def test_progress_times_measure_each_galaxy(self):
        log = "\n".join(
            [
                "0.000\t[runner] started",
                "1.500\t(%)   ID    Grid  12+log(O/H)  12+log(S/H)  log(N/O)    log(U*)",
                "4.000\t50.0 % P0100 2  8.71 0.12  0.0 0.0  -1.02 0.15  -3.1 0.2",
                "9.000\t100.0 % A0003 1  8.1 0.1  0.0 0.0  -1.2 0.1  -2.6 0.1",
                "9.500\t[wrapper] HCm finished",
            ]
        )
        start, times, last = progress_times(log)
        self.assertEqual(start, 1.5)
        self.assertEqual(times, [("P0100", 2, 2.5), ("A0003", 1, 5.0)])
        self.assertEqual(last, 9.5)

    def test_predicted_grid_follows_hcm_rule(self):
        columns = ["OII_3727", "NeIII_3868", "OIII_4363", "OIII_5007", "HeI_5876", "NII_6584", "SII_6725", "ArIII_7135"]
        rows = pd.DataFrame(0.0, index=range(6), columns=columns)
        rows.loc[0, ["OIII_4363", "OIII_5007", "NII_6584"]] = 1.0  # auroral line with [O III]5007: grid 1
        rows.loc[1, ["NeIII_3868", "OIII_5007", "NII_6584"]] = 1.0  # [Ne III] with [O III]5007: grid 1
        rows.loc[2, ["OIII_4363", "NII_6584", "SII_6725"]] = 1.0  # auroral line without [O III]5007: grid 2
        rows.loc[3, ["NII_6584", "OII_3727"]] = 1.0  # [N II] with a strong line: grid 2
        rows.loc[4, ["NII_6584", "HeI_5876", "ArIII_7135"]] = 1.0  # [N II] without a strong line: grid 3
        rows.loc[5, ["OII_3727", "OIII_5007"]] = 1.0  # no [N II]: grid 3
        self.assertEqual(predicted_grid_index(rows, columns).tolist(), [1, 1, 2, 2, 3, 3])
        with self.assertRaises(ValueError):
            predicted_grid_index(rows, columns + ["NII_5755"])


class WrapperTests(unittest.TestCase):
    def test_answers_follow_the_plan(self):
        answers = ScriptedAnswers([["Choose SED of the models", "2"], ["Name of file", "template_full_grid_v424.dat"]])
        self.assertEqual(answers("Choose SED of the models: "), "2")
        self.assertEqual(answers("Name of file: "), "template_full_grid_v424.dat")
        self.assertEqual(answers.pending, [])

    def test_unexpected_or_extra_prompt_stops(self):
        answers = ScriptedAnswers([["Choose SED of the models", "2"]])
        with self.assertRaises(RuntimeError):
            answers("Choose constraint for the grids: ")
        answers = ScriptedAnswers([])
        with self.assertRaises(RuntimeError):
            answers("Insert input file name: ")


class ComparisonStatisticTests(unittest.TestCase):
    def massive(self, hcm_oh, hcm_u):
        return pd.DataFrame(
            {
                "hcm_oh12": hcm_oh,
                "high_map_oh12": [9.0, 8.9, 8.8, 9.0],
                "low_map_oh12": [7.7, 7.6, 7.8, 7.7],
                "hcm_logU": hcm_u,
                "high_map_logU": [-2.5] * 4,
                "low_map_logU": [-3.6] * 4,
            }
        )

    def test_massive_readout_classes(self):
        out = massive_readout(self.massive([8.95, 8.40, 7.70, 8.30], [-3.5, -3.4, -2.4, -2.6]), 0.2)
        self.assertEqual(out["fraction_nearer_high"], 0.5)
        self.assertEqual(out["fraction_nearer_low"], 0.5)
        self.assertEqual(out["three_way"]["near_high_only"], 0.25)
        self.assertEqual(out["three_way"]["near_low_only"], 0.25)
        self.assertEqual(out["three_way"]["neither"], 0.5)
        self.assertEqual(out["fraction_logU_nearer_high"], 0.5)

    def test_branch_reading_needs_sign_interval_and_fraction(self):
        massive = {"fraction_nearer_high": 0.8, "fraction_nearer_low": 0.2}
        self.assertEqual(branch_reading({"spearman": 0.3, "ci95": [0.2, 0.4]}, massive, 0.75), "high_solution_supported")
        self.assertEqual(branch_reading({"spearman": 0.3, "ci95": [-0.1, 0.4]}, massive, 0.75), "inconclusive")
        low = {"fraction_nearer_high": 0.1, "fraction_nearer_low": 0.9}
        self.assertEqual(branch_reading({"spearman": -0.5, "ci95": [-0.6, -0.4]}, low, 0.75), "low_solution_supported")
        self.assertEqual(branch_reading({"spearman": -0.5, "ci95": [-0.6, -0.4]}, massive, 0.75), "inconclusive")

    def test_panel_blocks_on_synthetic_galaxies_with_known_answers(self):
        settings = yaml.safe_load(Path("config/hcm_comparison_v424.yaml").read_text(encoding="utf-8"))
        settings["statistics"]["bootstrap_resamples"] = 200
        rng = np.random.default_rng(7)
        n = 60
        mass = np.concatenate([np.linspace(7.0, 11.5, n - 4), [-1.0, -1.0, 9.0, 10.5]])
        # Massive galaxies land at 8.65-9.03, above the 8.3 midpoint of the two solutions.
        hcm = 7.9 + 0.25 * (mass - 7.0) + rng.normal(0, 0.02, n)
        hcm[-1] = 9999.0  # one HCm failure, kept out of every statistic
        frame = pd.DataFrame(
            {
                "hcm_id": [f"P{100 + i:04d}" for i in range(n)],
                "hcm_oh12": hcm,
                "hcm_valid": hcm != 9999.0,
                "hcm_logNO": np.where(np.arange(n) % 10 == 0, -10.0, -1.2),
                "hcm_logU": np.full(n, -3.4),
                "hcm_grid": np.where(np.arange(n) % 7 == 0, 1, 2),
                "total_logMstar": mass,
                "oh12_q50": 8.6 - 0.1 * (mass - 7.0),
                "logNO_q50": np.full(n, -1.0),
                "logU_q50": np.full(n, -3.0),
                "mpa_cl01_oh12_median": hcm + 0.1,
                "pp04_o3n2_oh12": hcm + 0.05,
                "pp04_n2_oh12": hcm - 0.05,
                "high_map_oh12": np.full(n, 8.9),
                "low_map_oh12": np.full(n, 7.7),
                "high_map_logU": np.full(n, -2.5),
                "low_map_logU": np.full(n, -3.6),
                "o3hb_tertile": pd.Categorical(np.array(["o3hb_low", "o3hb_mid", "o3hb_high"])[np.arange(n) % 3]),
            }
        )
        block = probability_block(frame, settings)
        self.assertEqual((block["cases"], block["valid"]), (60, 59))
        self.assertEqual(block["failed_9999"], ["P0159"])
        self.assertEqual(block["spearman_with_mass"]["hcm"]["n"], 57)
        self.assertGreater(block["spearman_with_mass"]["hcm"]["ci95"][0], 0.9)
        self.assertAlmostEqual(block["spearman_with_mass"]["ionrad"]["spearman"], -1.0, places=12)
        self.assertEqual(block["massive"]["fraction_nearer_high"], 1.0)
        self.assertEqual(block["massive"]["fraction_logU_nearer_high"], 0.0)
        self.assertEqual(block["reading"], "high_solution_supported")
        self.assertEqual(block["hcm_minus_ionrad"]["logNO"]["n"], 59 - 6)
        self.assertIsNone(block["hcm_minus_ionrad"]["logU"]["spearman"])
        self.assertTrue(block["hcm_minus_ionrad"]["logU"]["spearman_undefined_constant_input"])
        self.assertAlmostEqual(block["hcm_minus_external_oh12"]["mpa_cl01"]["median"], -0.1, places=12)
        self.assertEqual(sum(stratum["n"] for name, stratum in block["strata"].items() if name.startswith(("below", "9_", "above"))), 57)
        self.assertEqual(set(block["oh12_spread_by_grid"]), {"1", "2"})

        direct = 8.0 + rng.normal(0, 0.15, 20)
        auroral = pd.DataFrame(
            {
                "hcm_id": [f"A{i:04d}" for i in range(20)],
                "hcm_oh12": direct + 0.05 + rng.normal(0, 0.03, 20),
                "hcm_valid": True,
                "hcm_logNO": np.full(20, -1.3),
                "hcm_grid": np.ones(20, dtype=int),
                "direct_valid": np.arange(20) >= 2,
                "direct_oh12_q50": direct,
                "direct_logNO_q50": np.full(20, -1.25),
                "ionrad_oh12_q50": direct + 0.3,
            }
        )
        result = auroral_block(auroral, settings)
        self.assertEqual(result["setup_check"], "passed")
        self.assertEqual(result["hcm_minus_direct"]["oh12"]["n"], 18)
        self.assertEqual([row["hcm_id"] for row in result["direct_failures"]], ["A0000", "A0001"])
        self.assertAlmostEqual(result["ionrad_minus_direct_same_galaxies"]["oh12"]["median"], 0.3, places=12)
        auroral["hcm_oh12"] = auroral.direct_oh12_q50 + 0.3
        self.assertEqual(auroral_block(auroral, settings)["setup_check"], "suspect")

    def test_paired_bootstrap_of_monotonic_series(self):
        x = np.arange(50.0)
        out = paired_spearman_bootstrap(x, {"up": 2 * x + 1, "down": -x}, 200, 20261222)
        self.assertAlmostEqual(out["up"]["spearman"], 1.0, places=12)
        np.testing.assert_allclose(out["up"]["ci95"], [1.0, 1.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(out["down"]["ci95"], [-1.0, -1.0], rtol=0, atol=1e-12)
        self.assertEqual(out["up"]["n"], 50)


if __name__ == "__main__":
    unittest.main()
