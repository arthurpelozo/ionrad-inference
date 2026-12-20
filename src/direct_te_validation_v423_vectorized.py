#!/usr/bin/env python
"""Vectorized execution of the preregistered v4.2.3 direct-Te validation.

This preserves the equations, seeds, selection, Monte Carlo size, gates, and
output schema in ``direct_te_validation_v423.py`` while evaluating PyNeb on
paired arrays instead of one scalar draw at a time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyneb as pn
import yaml

from direct_te_validation_v423 import (
    OBSERVED_LINES,
    WAVELENGTHS,
    atomic_json,
    comparison_summary,
    load_panel,
    make_figure,
    sha256,
    subset_summaries,
)
from inference_v3 import extinction_k


CHEMISTRY_REQUIRED_LINES = [
    "OII3726",
    "OII3729",
    "OIII4363",
    "Hb",
    "OIII5007",
    "Ha",
    "NII6584",
]


def as_vector(value, size: int) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        return np.full(size, float(array))
    return array.reshape(-1)


def draw_flux_arrays(
    panel: pd.DataFrame, base: dict, settings: dict
) -> dict[str, np.ndarray]:
    count = len(panel)
    draws = int(settings["method"]["monte_carlo_draws"])
    seed = int(settings["method"]["seed"])
    output = {line: np.empty((count, draws), dtype=float) for line in OBSERVED_LINES}
    scales = base["inference"]["formal_error_scale_by_line"]
    for index, (_, row) in enumerate(panel.iterrows()):
        rng = np.random.default_rng(seed + index)
        for line in OBSERVED_LINES:
            scale_key = "Hb" if line == "Hb" else f"{line}_Hb"
            center = float(row[f"{line}_flux"])
            sigma = float(row[f"{line}_err"]) * float(scales[scale_key])
            if np.isfinite(center) and np.isfinite(sigma) and sigma > 0:
                output[line][index] = rng.normal(center, sigma, draws)
            else:
                # MPA/JHU uses non-positive errors as invalid-measurement flags.
                # [S II] is optional here: density falls back to 100 cm^-3.
                output[line][index] = np.nan
    return {name: values.reshape(-1) for name, values in output.items()}


def solve_arrays(
    flux: dict[str, np.ndarray],
    intrinsic_balmer: np.ndarray,
    settings: dict,
    atoms: dict,
) -> dict[str, np.ndarray]:
    method = settings["method"]
    size = len(intrinsic_balmer)
    output_names = ["oh12", "logNO", "ebv", "te_o3", "te_o2", "ne"]
    output = {name: np.full(size, np.nan) for name in output_names}
    offsets = [float(value) for value in method["low_zone_sensitivity_offsets_K"]]
    sensitivity = {offset: np.full(size, np.nan) for offset in offsets}

    stacked = np.vstack([flux[name] for name in CHEMISTRY_REQUIRED_LINES])
    valid = np.isfinite(stacked).all(axis=0) & (stacked > 0).all(axis=0)
    valid &= np.isfinite(intrinsic_balmer) & (intrinsic_balmer > 0)
    indices = np.flatnonzero(valid)
    if not len(indices):
        output["low_zone_sensitivity"] = sensitivity
        return output

    f = {name: values[indices] for name, values in flux.items()}
    intrinsic = intrinsic_balmer[indices]
    k = atoms["k"]
    ebv = 2.5 * np.log10((f["Ha"] / f["Hb"]) / intrinsic) / (
        k["Hb"] - k["Ha"]
    )
    ebv = np.maximum(0.0, ebv)
    ratios = {
        line: (f[line] / f["Hb"])
        * 10.0 ** (0.4 * ebv * (k[line] - k["Hb"]))
        for line in OBSERVED_LINES
        if line != "Hb"
    }
    ratios["OIII4959"] = ratios["OIII5007"] / float(
        method["OIII5007_to_OIII4959_ratio"]
    )
    ratios["NII6548"] = ratios["NII6584"] / float(
        method["NII6584_to_NII6548_ratio"]
    )

    ne_low, ne_high = map(float, method["allowed_density_cm3"])
    ne = np.full(len(indices), float(method["default_electron_density_cm3"]))
    sii_ratio = ratios["SII6717"] / ratios["SII6731"]
    sii_valid = np.isfinite(sii_ratio) & (sii_ratio > 0)
    if sii_valid.any():
        candidate_ne = as_vector(
            atoms["S2"].getTemDen(
                sii_ratio[sii_valid], tem=10000.0, to_eval="L(6716)/L(6731)"
            ),
            int(sii_valid.sum()),
        )
        use_ne = np.isfinite(candidate_ne) & (candidate_ne >= ne_low) & (
            candidate_ne <= ne_high
        )
        destinations = np.flatnonzero(sii_valid)[use_ne]
        ne[destinations] = candidate_ne[use_ne]

    o3_ratio = (ratios["OIII4959"] + ratios["OIII5007"]) / ratios["OIII4363"]
    te_o3 = as_vector(
        atoms["O3"].getTemDen(
            o3_ratio, den=ne, to_eval="(L(4959)+L(5007))/L(4363)"
        ),
        len(indices),
    )
    te_low, te_high = map(float, method["allowed_temperature_K"])
    physical = np.isfinite(te_o3) & (te_o3 >= te_low) & (te_o3 <= te_high)

    sii_temperature_valid = sii_valid & physical
    if sii_temperature_valid.any():
        candidate_ne = as_vector(
            atoms["S2"].getTemDen(
                sii_ratio[sii_temperature_valid],
                tem=te_o3[sii_temperature_valid],
                to_eval="L(6716)/L(6731)",
            ),
            int(sii_temperature_valid.sum()),
        )
        use_ne = np.isfinite(candidate_ne) & (candidate_ne >= ne_low) & (
            candidate_ne <= ne_high
        )
        destinations = np.flatnonzero(sii_temperature_valid)[use_ne]
        ne[destinations] = candidate_ne[use_ne]
    te_o2 = 0.7 * te_o3 + 3000.0
    low_te_low, low_te_high = map(float, method["allowed_low_zone_temperature_K"])
    physical &= np.isfinite(te_o2) & (te_o2 >= low_te_low) & (te_o2 <= low_te_high)
    positions = np.flatnonzero(physical)
    if not len(positions):
        output["low_zone_sensitivity"] = sensitivity
        return output

    o3_int = 100.0 * (ratios["OIII4959"] + ratios["OIII5007"])
    o2_int = 100.0 * (ratios["OII3726"] + ratios["OII3729"])
    n2_int = 100.0 * (ratios["NII6548"] + ratios["NII6584"])
    opp = as_vector(
        atoms["O3"].getIonAbundance(
            o3_int[positions],
            tem=te_o3[positions],
            den=ne[positions],
            to_eval="L(4959)+L(5007)",
            Hbeta=100.0,
        ),
        len(positions),
    )
    op = as_vector(
        atoms["O2"].getIonAbundance(
            o2_int[positions],
            tem=te_o2[positions],
            den=ne[positions],
            to_eval="L(3726)+L(3729)",
            Hbeta=100.0,
        ),
        len(positions),
    )
    np_ = as_vector(
        atoms["N2"].getIonAbundance(
            n2_int[positions],
            tem=te_o2[positions],
            den=ne[positions],
            to_eval="L(6548)+L(6584)",
            Hbeta=100.0,
        ),
        len(positions),
    )
    abundance_valid = (
        np.isfinite(opp)
        & np.isfinite(op)
        & np.isfinite(np_)
        & (opp > 0)
        & (op > 0)
        & (np_ > 0)
    )
    positions = positions[abundance_valid]
    original = indices[positions]
    opp = opp[abundance_valid]
    op = op[abundance_valid]
    np_ = np_[abundance_valid]
    output["oh12"][original] = 12.0 + np.log10(opp + op)
    output["logNO"][original] = np.log10(np_ / op)
    output["ebv"][original] = ebv[positions]
    output["te_o3"][original] = te_o3[positions]
    output["te_o2"][original] = te_o2[positions]
    output["ne"][original] = ne[positions]

    for offset in offsets:
        alternate_te = te_o2[positions] + offset
        use = (
            np.isfinite(alternate_te)
            & (alternate_te >= low_te_low)
            & (alternate_te <= low_te_high)
        )
        if not use.any():
            continue
        alternate_op = as_vector(
            atoms["O2"].getIonAbundance(
                o2_int[positions][use],
                tem=alternate_te[use],
                den=ne[positions][use],
                to_eval="L(3726)+L(3729)",
                Hbeta=100.0,
            ),
            int(use.sum()),
        )
        alternate_valid = np.isfinite(alternate_op) & (alternate_op > 0)
        destination = original[use][alternate_valid]
        sensitivity[offset][destination] = 12.0 + np.log10(
            opp[use][alternate_valid] + alternate_op[alternate_valid]
        )
    output["low_zone_sensitivity"] = sensitivity
    return output


def build_result_frame(
    panel: pd.DataFrame,
    solved: dict[str, np.ndarray],
    intrinsic: np.ndarray,
    settings: dict,
) -> pd.DataFrame:
    draws = int(settings["method"]["monte_carlo_draws"])
    minimum = float(settings["method"]["minimum_valid_draw_fraction"])
    offsets = [float(value) for value in settings["method"]["low_zone_sensitivity_offsets_K"]]
    rows = []
    for index, (_, source) in enumerate(panel.iterrows()):
        slc = slice(index * draws, (index + 1) * draws)
        valid = np.isfinite(solved["oh12"][slc])
        count = int(valid.sum())
        row = {
            "analysis_order": int(source["analysis_order"]),
            "row_index": int(source["row_index"]),
            "source_row": int(source["source_row"]),
            "plate": int(source["plate"]),
            "mjd": int(source["mjd"]),
            "fiber": int(source["fiber"]),
            "selection_cell": str(source["selection_cell"]),
            "scaled_SN_OIII4363": float(source["scaled_SN_OIII4363"]),
            "mc_draws": draws,
            "mc_valid_draws": count,
            "mc_valid_fraction": count / draws,
            "direct_valid": bool(count / draws >= minimum),
        }
        for parameter in ("oh12", "logNO", "ebv"):
            for quantile in ("q16", "q50", "q84"):
                row[f"ionrad_{parameter}_{quantile}"] = float(
                    source[f"{parameter}_{quantile}"]
                )
        if count:
            for name in ("oh12", "logNO", "ebv", "te_o3", "te_o2", "ne"):
                values = solved[name][slc]
                values = values[np.isfinite(values)]
                q16, q50, q84 = np.quantile(values, [0.16, 0.50, 0.84])
                row[f"direct_{name}_q16"] = float(q16)
                row[f"direct_{name}_q50"] = float(q50)
                row[f"direct_{name}_q84"] = float(q84)
            case_b = intrinsic[slc][valid]
            q16, q50, q84 = np.quantile(case_b, [0.16, 0.50, 0.84])
            row["case_b_Ha_Hb_q16"] = float(q16)
            row["case_b_Ha_Hb_q50"] = float(q50)
            row["case_b_Ha_Hb_q84"] = float(q84)
            for offset in offsets:
                values = solved["low_zone_sensitivity"][offset][slc]
                values = values[np.isfinite(values)]
                label = "minus" if offset < 0 else "plus"
                q16, q50, q84 = np.quantile(values, [0.16, 0.50, 0.84])
                row[f"direct_oh12_t2_{label}{abs(int(offset))}K_q16"] = float(q16)
                row[f"direct_oh12_t2_{label}{abs(int(offset))}K_q50"] = float(q50)
                row[f"direct_oh12_t2_{label}{abs(int(offset))}K_q84"] = float(q84)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/direct_te_validation_v423.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    panel, base, checks = load_panel(settings)
    k_values = extinction_k(np.asarray(list(WAVELENGTHS.values()), float), base)
    atoms = {
        "O3": pn.Atom("O", 3),
        "O2": pn.Atom("O", 2),
        "N2": pn.Atom("N", 2),
        "S2": pn.Atom("S", 2),
        "H1": pn.RecAtom("H", 1),
        "k": dict(zip(WAVELENGTHS, k_values, strict=True)),
    }
    flux = draw_flux_arrays(panel, base, settings)
    size = len(panel) * int(settings["method"]["monte_carlo_draws"])
    initial_intrinsic = np.full(
        size, float(settings["method"]["initial_case_b_Ha_to_Hb"])
    )
    first = solve_arrays(flux, initial_intrinsic, settings, atoms)
    intrinsic = initial_intrinsic.copy()
    first_valid = np.isfinite(first["te_o3"]) & np.isfinite(first["ne"])
    if bool(settings["method"]["iterate_case_b_ratio_from_pyneb"]):
        ha_emissivity = atoms["H1"].getEmissivity(
            tem=first["te_o3"][first_valid],
            den=first["ne"][first_valid],
            label="3_2",
            product=False,
        )
        hb_emissivity = atoms["H1"].getEmissivity(
            tem=first["te_o3"][first_valid],
            den=first["ne"][first_valid],
            label="4_2",
            product=False,
        )
        candidate = np.asarray(ha_emissivity / hb_emissivity, dtype=float)
        acceptable = np.isfinite(candidate) & (candidate >= 2.6) & (candidate <= 3.2)
        destinations = np.flatnonzero(first_valid)[acceptable]
        intrinsic[destinations] = candidate[acceptable]
    solved = solve_arrays(flux, intrinsic, settings, atoms)
    frame = build_result_frame(panel, solved, intrinsic, settings)

    output_root = Path(settings["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    table_path = output_root / "direct_te_validation_v423.csv"
    figure_path = output_root / "direct_te_validation_v423.png"
    json_path = output_root / "direct_te_validation_v423.json"
    frame.to_csv(table_path, index=False)
    make_figure(frame, figure_path)

    comparisons = {
        parameter: comparison_summary(
            frame, parameter, settings, int(settings["method"]["seed"]) + offset
        )
        for parameter, offset in (("oh12", 1000), ("logNO", 2000), ("ebv", 3000))
    }
    thresholds = settings["decision_thresholds"]
    direct_valid = int(frame["direct_valid"].sum())
    gates = {
        "minimum_direct_valid_cases": direct_valid
        >= int(thresholds["minimum_direct_valid_cases"]),
        "oh12_median_bias": abs(comparisons["oh12"]["ionrad_minus_direct_median"])
        <= float(thresholds["maximum_absolute_median_bias_dex"]["oh12"]),
        "logNO_median_bias": abs(comparisons["logNO"]["ionrad_minus_direct_median"])
        <= float(thresholds["maximum_absolute_median_bias_dex"]["logNO"]),
        "oh12_interval_overlap": comparisons["oh12"][
            "direct_q50_inside_ionrad_68_fraction"
        ]
        >= float(thresholds["minimum_direct_q50_inside_ionrad_68_fraction"]),
        "logNO_interval_overlap": comparisons["logNO"][
            "direct_q50_inside_ionrad_68_fraction"
        ]
        >= float(thresholds["minimum_direct_q50_inside_ionrad_68_fraction"]),
        "ebv_median_bias": abs(comparisons["ebv"]["ionrad_minus_direct_median"])
        <= float(
            thresholds["maximum_absolute_balmer_minus_ionrad_ebv_median_mag"]
        ),
    }
    summary = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "prospective_direct_te_validation_complete",
        "implementation": "paired_array_vectorized_equivalent",
        "panel_cases": int(len(frame)),
        "direct_valid_cases": direct_valid,
        "prerequisite_checks": checks,
        "comparisons": comparisons,
        "signal_to_noise_subsets": subset_summaries(frame, settings),
        "gates": gates,
        "validation_passed": bool(all(gates.values())),
        "population_reporting_allowed": False,
        "full_catalog_authorized": False,
        "method": settings["method"],
        "interpretation_constraints": settings["interpretation_constraints"],
        "literature_basis": settings["literature_basis"],
        "artifacts": {"table": str(table_path), "figure": str(figure_path)},
        "provenance": {
            "config_sha256": sha256(config_path),
            "script_sha256": sha256(Path(__file__)),
            "scalar_reference_script_sha256": sha256(
                Path("src/direct_te_validation_v423.py")
            ),
            "exact_summaries_sha256": sha256(
                Path(settings["inputs"]["exact_summaries"])
            ),
            "stage_rows_sha256": sha256(Path(settings["inputs"]["stage_rows"])),
            "observation_table_sha256": sha256(
                Path(settings["inputs"]["observation_table"])
            ),
            "base_config_sha256": sha256(Path(settings["inputs"]["base_config"])),
            "requirements_validation_sha256": sha256(
                Path("requirements-validation-v423.txt")
            ),
            "pyneb_version": pn.__version__,
        },
    }
    atomic_json(summary, json_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
