"""Audit the frozen sample selection and recover Halpha-EW DIG context."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from utils import get_extinction_curve, kauffmann_cut


PRIMARY_ERROR_SCALES = {
    "H_ALPHA": 2.473,
    "H_BETA": 1.882,
    "OIII_5007": 1.566,
    "NII_6584": 2.039,
}

PRIMARY_WAVELENGTHS = {
    "H_ALPHA": 6562.8,
    "H_BETA": 4861.3,
    "OIII_5007": 5006.8,
    "NII_6584": 6583.4,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def safe_log_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full(len(numerator), np.nan)
    valid = (
        np.isfinite(numerator)
        & np.isfinite(denominator)
        & (numerator > 0)
        & (denominator > 0)
    )
    result[valid] = np.log10(numerator[valid] / denominator[valid])
    return result


def summarize_ratio(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    return {
        "finite": int(len(finite)),
        "median": float(np.median(finite)) if len(finite) else None,
        "q16": float(np.quantile(finite, 0.16)) if len(finite) else None,
        "q84": float(np.quantile(finite, 0.84)) if len(finite) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", default="data/raw/gal_line_dr7_v5_2.fit")
    parser.add_argument(
        "--selected-rows",
        default="runs/ionrad_v3_20260910/gate_a/sensitivity_selected_source_rows.csv.gz",
    )
    parser.add_argument(
        "--out-root", default="runs/ionrad_v3_20260910/validation/sample_context"
    )
    args = parser.parse_args()
    fits_path = Path(args.fits)
    selected_path = Path(args.selected_rows)
    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    selected = pd.read_csv(selected_path)
    indices = selected.source_row.to_numpy(np.int64)

    requested = [
        "H_ALPHA_EQW",
        "H_ALPHA_EQW_ERR",
        "H_ALPHA_CONT",
        "H_ALPHA_CONT_ERR",
        "H_ALPHA_FLUX",
        "H_ALPHA_FLUX_ERR",
        "H_BETA_FLUX",
        "H_BETA_FLUX_ERR",
        "OIII_5007_FLUX",
        "OIII_5007_FLUX_ERR",
        "NII_6584_FLUX",
        "NII_6584_FLUX_ERR",
        "SII_6717_FLUX",
        "SII_6731_FLUX",
        "OI_6300_FLUX",
    ]
    with fits.open(fits_path, memmap=True) as hdul:
        table = hdul[1].data
        missing = sorted(set(requested) - set(table.columns.names))
        if missing:
            raise RuntimeError(f"FITS columns required for the DIG audit are absent: {missing}")
        full = {name: np.asarray(table[name], dtype=float) for name in requested[:12]}
        extracted = {name: np.asarray(table[name][indices], dtype=float) for name in requested}

    quality = np.ones(len(full["H_ALPHA_FLUX"]), dtype=bool)
    for line in ("H_ALPHA", "H_BETA", "OIII_5007", "NII_6584"):
        flux = full[f"{line}_FLUX"]
        error = full[f"{line}_FLUX_ERR"]
        quality &= np.isfinite(flux) & np.isfinite(error) & (error > 0)
    quality &= (full["H_ALPHA_FLUX"] > 0) & (full["H_BETA_FLUX"] > 0)
    def sn(line: str) -> np.ndarray:
        flux = full[f"{line}_FLUX"]
        error = full[f"{line}_FLUX_ERR"]
        return np.divide(
            flux,
            error,
            out=np.full_like(flux, np.nan),
            where=np.isfinite(error) & (error != 0),
        )

    sn_ha = sn("H_ALPHA")
    sn_hb = sn("H_BETA")
    sn_o3 = sn("OIII_5007")
    sn_n2 = sn("NII_6584")
    balmer = quality & (sn_ha > 5) & (sn_hb > 5)
    plus_o3 = balmer & (sn_o3 > 5)
    four_line = plus_o3 & (sn_n2 > 5)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        balmer_ratio = full["H_ALPHA_FLUX"] / full["H_BETA_FLUX"]
        k_ha = get_extinction_curve(PRIMARY_WAVELENGTHS["H_ALPHA"])
        k_hb = get_extinction_curve(PRIMARY_WAVELENGTHS["H_BETA"])
        selection_ebv = (2.5 / (k_hb - k_ha)) * np.log10(
            np.maximum(balmer_ratio / 2.86, 1.0)
        )
        bpt_x = np.log10(full["NII_6584_FLUX"] / full["H_ALPHA_FLUX"])
        bpt_y = np.log10(full["OIII_5007_FLUX"] / full["H_BETA_FLUX"])
        bpt_x += 0.4 * selection_ebv * (
            get_extinction_curve(PRIMARY_WAVELENGTHS["NII_6584"])
            - get_extinction_curve(PRIMARY_WAVELENGTHS["H_ALPHA"])
        )
        bpt_y += 0.4 * selection_ebv * (
            get_extinction_curve(PRIMARY_WAVELENGTHS["OIII_5007"])
            - get_extinction_curve(PRIMARY_WAVELENGTHS["H_BETA"])
        )
    bpt_condition = (
        np.isfinite(bpt_x)
        & np.isfinite(bpt_y)
        & (bpt_x < 0.05)
        & (bpt_y < kauffmann_cut(bpt_x))
    )

    adjusted_selection = {}
    for threshold in (3.0, 5.0):
        adjusted = quality.copy()
        for line, scale in PRIMARY_ERROR_SCALES.items():
            adjusted &= sn(line) / scale > threshold
        adjusted_selection[f"effective_SN_gt_{int(threshold)}"] = {
            "four_line_rows": int(adjusted.sum()),
            "plus_Kauffmann_BPT_rows": int((adjusted & bpt_condition).sum()),
        }

    # The MPA/JHU convention stores emission equivalent widths as negative.
    ew = -extracted["H_ALPHA_EQW"]
    ew_error = extracted["H_ALPHA_EQW_ERR"]
    context = selected.copy()
    context["Ha_emission_EW_A"] = ew
    context["Ha_emission_EW_err_A"] = ew_error
    context["Ha_continuum"] = extracted["H_ALPHA_CONT"]
    context["Ha_continuum_err"] = extracted["H_ALPHA_CONT_ERR"]
    context["ew_gt_3A"] = ew > 3.0
    context["ew_gt_6A"] = ew > 6.0
    context["ew_gt_14A"] = ew > 14.0
    context["dig_risk_stratum"] = pd.cut(
        ew,
        bins=[-np.inf, 3.0, 14.0, np.inf],
        labels=["retired_or_nonstellar_risk", "mixed_DIG_risk", "HII_dominated_proxy"],
        right=True,
    ).astype(str)
    context_path = root / "selected_halpha_ew_context.csv.gz"
    context.to_csv(
        context_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )

    ratios = {
        "log_NII_Ha": safe_log_ratio(extracted["NII_6584_FLUX"], extracted["H_ALPHA_FLUX"]),
        "log_SII_Ha": safe_log_ratio(
            extracted["SII_6717_FLUX"] + extracted["SII_6731_FLUX"],
            extracted["H_ALPHA_FLUX"],
        ),
        "log_OI_Ha": safe_log_ratio(extracted["OI_6300_FLUX"], extracted["H_ALPHA_FLUX"]),
        "log_OIII_Hb": safe_log_ratio(extracted["OIII_5007_FLUX"], extracted["H_BETA_FLUX"]),
    }
    strata = {}
    for label in sorted(context.dig_risk_stratum.unique()):
        mask = context.dig_risk_stratum.to_numpy() == label
        strata[label] = {
            "rows": int(mask.sum()),
            "fraction": float(mask.mean()),
            "line_ratios": {name: summarize_ratio(values[mask]) for name, values in ratios.items()},
        }

    summary = {
        "schema_version": 1,
        "scientific_role": "sample-selection waterfall and Halpha-EW DIG-risk audit",
        "source_fits": str(fits_path),
        "source_fits_sha256": sha256(fits_path),
        "selected_rows": str(selected_path),
        "selected_rows_sha256": sha256(selected_path),
        "selection_waterfall": {
            "input_quality": int(quality.sum()),
            "Halpha_Hbeta_SN_gt_5": int(balmer.sum()),
            "plus_OIII5007_SN_gt_5": int(plus_o3.sum()),
            "plus_NII6584_SN_gt_5": int(four_line.sum()),
            "plus_Kauffmann_BPT": int((four_line & bpt_condition).sum()),
            "removed_by_OIII_after_Balmer": int(balmer.sum() - plus_o3.sum()),
            "removed_by_NII_after_OIII": int(plus_o3.sum() - four_line.sum()),
        },
        "formal_error_scaling_selection_sensitivity": {
            "primary_line_scale_factors": PRIMARY_ERROR_SCALES,
            "counts_if_global_repeat_spectrum_factors_are_applied_before_selection": adjusted_selection,
            "frozen_selection_definition": "S/N>5 uses raw MPA-JHU pipeline formal errors; the likelihood applies the recommended repeat-spectrum scale factors",
            "interpretation": "The primary analysis is conditional on this explicit historical selection and must not be presented as a complete star-forming-galaxy population.",
        },
        "selected_rows_count": len(context),
        "emission_EW_sign_conversion": "Ha_emission_EW_A = -H_ALPHA_EQW",
        "ew_counts": {
            "gt_3A": int((ew > 3).sum()),
            "gt_6A": int((ew > 6).sum()),
            "gt_14A": int((ew > 14).sum()),
            "le_3A": int((ew <= 3).sum()),
            "between_3A_and_14A": int(((ew > 3) & (ew <= 14)).sum()),
        },
        "ew_quantiles_A": {
            str(q): float(np.quantile(ew[np.isfinite(ew)], q))
            for q in [0.001, 0.01, 0.05, 0.1, 0.5, 0.9, 0.99]
        },
        "strata": strata,
        "recommended_primary_scope": (
            "Retain the checksum-pinned four-line+BPT selected population, add EW(Halpha)>14 A "
            "as the HII-dominated primary sample, and use all 200,974 selected objects as a declared sensitivity sample."
        ),
        "parent_population_claims_allowed": False,
        "context_output": str(context_path),
        "context_output_sha256": sha256(context_path),
    }
    (root / "selection_dig_audit.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
