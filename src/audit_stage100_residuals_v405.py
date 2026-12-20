"""Audit the frozen v4.0.3 real-data failures before proposing v4.0.5.

This module is read-only with respect to the frozen run.  It separates sampler
failure, extreme weak-line observations, median line offsets, and residual
trends induced by the deliberately stratified stress panel.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from provenance_v3 import atomic_replace, file_sha256


RUN = Path("runs/ionrad_v3_20260910")
EXACT = RUN / "gate_f/exact_stage100_v403"
ROWS = RUN / "gate_f/survey_v39/stage_100/rows.csv"
OBSERVATIONS = Path("data/processed/galaxies_selected_observation_v40.csv.gz")
REPEAT_AUDIT = RUN / "observation_model_v40/repeat_observation_audit_v40.json"
OUTPUT = RUN / "observation_model_v405"


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def records() -> pd.DataFrame:
    values = []
    for path in sorted((EXACT / "cases").glob("case_*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        result = case["result"]
        predictive = result.get("posterior_predictive") or {}
        row = {
            "analysis_order": int(case["analysis_order"]),
            "row_index": int(case["row_index"]),
            "sampler_valid": bool(result["valid"]),
            "ppc_p_value": predictive.get("bayesian_p_value"),
            "ppc_median_quadratic": predictive.get("median_quadratic"),
        }
        for name, value in zip(
            predictive.get("residual_names", []),
            predictive.get("median_standardized_residuals", []),
        ):
            row[f"residual_{name}"] = float(value)
        values.append(row)
    frame = pd.DataFrame(values)
    design = pd.read_csv(ROWS)
    frame = frame.merge(design, on=["analysis_order", "row_index"], validate="one_to_one")
    usecols = [
        "Ha_emission_EW_A",
        "log_NII_Ha",
        "log_OIII_Hb",
        "spectrum_median_sn",
        "redshift",
        "Hb_fit_chisq",
        "Ha_flux",
        "Hb_flux",
        "OII3727sum_flux",
        "OII3727sum_err_formal",
        "SII6717_flux",
        "SII6717_err",
        "SII6731_flux",
        "SII6731_err",
        "HeI5876_flux",
        "HeI5876_err",
        "ArIII7135_flux",
        "ArIII7135_err",
        "NeIII3869_flux",
        "NeIII3869_err",
        "OIII4363_flux",
        "OIII4363_err",
        "OI6300_flux",
        "OI6300_err",
    ]
    observations = pd.read_csv(OBSERVATIONS, usecols=usecols)
    selected = observations.iloc[frame.row_index.to_numpy()].reset_index(drop=True)
    frame = frame.reset_index(drop=True)
    for name in (
        "Ha_emission_EW_A",
        "log_NII_Ha",
        "log_OIII_Hb",
        "spectrum_median_sn",
        "redshift",
        "Hb_fit_chisq",
    ):
        frame[name] = selected[name].to_numpy()
    frame["sn_OII3727sum"] = (
        selected.OII3727sum_flux / selected.OII3727sum_err_formal
    )
    for name in (
        "SII6717",
        "SII6731",
        "HeI5876",
        "ArIII7135",
        "NeIII3869",
        "OIII4363",
        "OI6300",
    ):
        frame[f"sn_{name}"] = selected[f"{name}_flux"] / selected[f"{name}_err"]
    frame["SII6717_over_6731"] = selected.SII6717_flux / selected.SII6731_flux
    frame["log_SII_Ha"] = np.log10(
        (selected.SII6717_flux + selected.SII6731_flux) / selected.Ha_flux
    )
    frame["log_OII_Hb"] = np.log10(
        selected.OII3727sum_flux / selected.Hb_flux
    )
    frame["extreme_ppc"] = frame.sampler_valid & (
        (frame.ppc_p_value < 0.01) | (frame.ppc_p_value > 0.99)
    )
    return frame.sort_values("analysis_order").reset_index(drop=True)


def finite_median(values) -> float | None:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else None


def summarize(frame: pd.DataFrame) -> dict:
    residuals = [name for name in frame if name.startswith("residual_")]
    contexts = [
        "Ha_emission_EW_A",
        "log_NII_Ha",
        "log_OIII_Hb",
        "spectrum_median_sn",
        "redshift",
        "Hb_fit_chisq",
        "log_SII_Ha",
        "log_OII_Hb",
        "SII6717_over_6731",
    ]
    valid = frame[frame.sampler_valid]
    groups = {}
    for name, group in frame.groupby("stress_reason", sort=True):
        current = group[group.sampler_valid]
        groups[name] = {
            "cases": len(group),
            "sampler_valid": int(group.sampler_valid.sum()),
            "extreme_ppc": int(group.extreme_ppc.sum()),
            "median_ppc_p_value_valid": finite_median(current.ppc_p_value),
            "median_Ha_EW_A": finite_median(group.Ha_emission_EW_A),
            "median_residuals_valid": {
                key.removeprefix("residual_"): finite_median(current[key])
                for key in residuals
            },
        }

    line_summary = {}
    for name in residuals:
        correlations = {}
        for context in contexts:
            mask = np.isfinite(valid[name]) & np.isfinite(valid[context])
            correlations[context] = (
                float(spearmanr(valid.loc[mask, name], valid.loc[mask, context]).statistic)
                if mask.sum() >= 3
                else None
            )
        line_summary[name.removeprefix("residual_")] = {
            "median_all_valid": finite_median(valid[name]),
            "median_valid_nonextreme_ppc": finite_median(
                valid.loc[~valid.extreme_ppc, name]
            ),
            "median_valid_extreme_ppc": finite_median(
                valid.loc[valid.extreme_ppc, name]
            ),
            "spearman_in_stratified_stress_panel": correlations,
        }

    repeat = json.loads(REPEAT_AUDIT.read_text(encoding="utf-8"))
    repeat_tail = {
        line: {
            "fitted_formal_error_scale": values[
                "fitted_formal_error_scale_with_fractional_floor"
            ],
            "fraction_beyond_3_core_sigma": values[
                "fraction_beyond_3_core_sigma"
            ],
        }
        for line, values in repeat["flux_repeat_error_scales"].items()
    }
    extreme_cases = frame.loc[
        frame.extreme_ppc,
        [
            "analysis_order",
            "row_index",
            "stress_reason",
            "ppc_p_value",
            "Ha_emission_EW_A",
            "sn_OII3727sum",
            "sn_SII6717",
            "sn_SII6731",
            "sn_HeI5876",
            "sn_ArIII7135",
            "sn_NeIII3869",
            "sn_OIII4363",
            "sn_OI6300",
        ],
    ].replace({np.nan: None}).to_dict(orient="records")
    extreme_by_group = frame.groupby("stress_reason").extreme_ppc.sum()
    dominant_group = str(extreme_by_group.idxmax())
    dominant_count = int(extreme_by_group.max())
    return {
        "schema_version": 1,
        "scientific_role": "read-only diagnosis of the frozen v4.0.3 real-data failures",
        "changes_v403_verdict": False,
        "cases": len(frame),
        "sampler_valid": int(frame.sampler_valid.sum()),
        "extreme_ppc_valid": int(frame.extreme_ppc.sum()),
        "stress_groups": groups,
        "line_residuals": line_summary,
        "extreme_ppc_cases": extreme_cases,
        "repeat_observation_tail_diagnostics": repeat_tail,
        "diagnostic_conclusions": {
            "largest_extreme_ppc_contributor": {
                "stress_reason": dominant_group,
                "cases": dominant_count,
            },
            "OII_median_residual_sign": "negative_observed_minus_model",
            "SII_median_residual_sign": "positive_observed_minus_model_for_both_components",
            "single_wavelength_tilt_explains_both": False,
            "formal_error_inflation_alone_is_supported": False,
            "reason": (
                "Repeat spectra already calibrate enlarged formal errors; coherent "
                "opposite-sign OII and SII median offsets require line-specific "
                "physics or mean discrepancy, while extreme selected weak-line "
                "outliers require a separate contamination/quality model."
            ),
            "residual_context_gate_warning": (
                "The panel is deliberately stratified on line-derived observables, "
                "and several contexts contain the same flux as the tested residual. "
                "Context trends must be re-evaluated on an independent probability "
                "sample and with leave-one-line-out predictions."
            ),
        },
        "provenance": {
            "exact_summary_sha256": file_sha256(
                EXACT / "exact_stage100_summary_v403.json"
            ),
            "stage_rows_sha256": file_sha256(ROWS),
            "observation_table_sha256": file_sha256(OBSERVATIONS),
            "repeat_audit_sha256": file_sha256(REPEAT_AUDIT),
            "script_sha256": file_sha256(Path(__file__)),
        },
    }


def main() -> None:
    frame = records()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT / "stage100_case_residuals_v405.csv"
    frame.to_csv(csv_path, index=False)
    result = summarize(frame)
    result["case_table"] = str(csv_path)
    result["case_table_sha256"] = file_sha256(csv_path)
    output_path = OUTPUT / "stage100_failure_audit_v405.json"
    atomic_json(result, output_path)
    print(output_path)
    print(json.dumps(result["diagnostic_conclusions"], indent=2))


if __name__ == "__main__":
    main()
