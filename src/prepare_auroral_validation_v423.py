#!/usr/bin/env python
"""Build the prospective observable-stratified auroral validation panel."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def robust_matrix(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    columns = []
    for name in features:
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(float)
        median = np.nanmedian(values)
        q25, q75 = np.nanquantile(values, [0.25, 0.75])
        scale = q75 - q25
        if not np.isfinite(scale) or scale <= 0:
            scale = np.nanstd(values)
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        standardized = (np.where(np.isfinite(values), values, median) - median) / scale
        columns.append(np.clip(standardized, -5.0, 5.0))
    return np.column_stack(columns)


def maximin_indices(matrix: np.ndarray, count: int) -> list[int]:
    if len(matrix) < count:
        raise RuntimeError(f"Cell has {len(matrix)} candidates but needs {count}")
    centroid = np.median(matrix, axis=0)
    chosen = [int(np.argmin(np.sum((matrix - centroid) ** 2, axis=1)))]
    while len(chosen) < count:
        remaining = np.setdiff1d(np.arange(len(matrix)), np.asarray(chosen), assume_unique=True)
        distances = np.sqrt(((matrix[remaining, None, :] - matrix[np.asarray(chosen)][None, :, :]) ** 2).sum(axis=2))
        minimum = distances.min(axis=1)
        chosen.append(int(remaining[np.argmax(minimum)]))
    return chosen


def metric_summary(population: pd.Series, sample: pd.Series) -> dict:
    p = pd.to_numeric(population, errors="coerce").dropna().to_numpy(float)
    s = pd.to_numeric(sample, errors="coerce").dropna().to_numpy(float)
    pooled = np.sqrt(0.5 * (np.var(p, ddof=1) + np.var(s, ddof=1)))
    return {
        "candidate_n": int(len(p)),
        "selected_n": int(len(s)),
        "candidate_q16_q50_q84": [float(x) for x in np.quantile(p, [0.16, 0.50, 0.84])],
        "selected_q16_q50_q84": [float(x) for x in np.quantile(s, [0.16, 0.50, 0.84])],
        "standardized_mean_difference": float((np.mean(s) - np.mean(p)) / pooled) if pooled > 0 else 0.0,
        "ks_distance": float(stats.ks_2samp(p, s).statistic),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/auroral_validation_design_v423.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_path = Path(settings["inputs"]["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    canonical_path = Path(settings["inputs"]["canonical_targets"])
    observation_path = Path(settings["inputs"]["observation_table"])
    previous_path = Path(settings["inputs"]["previous_exact_stage"])
    canonical = pd.read_csv(canonical_path)
    obs = pd.read_csv(observation_path)
    previous = pd.read_csv(previous_path)
    frame = canonical.merge(obs, on=["source_row", "plate", "mjd", "fiber"], how="left", validate="one_to_one")
    if len(frame) != len(canonical):
        raise RuntimeError("Canonical/observation join changed row count")

    scales = base["inference"]["formal_error_scale_by_line"]
    frame["scaled_SN_OIII4363"] = frame["OIII4363_flux"] / (float(scales["OIII4363_Hb"]) * frame["OIII4363_err"])
    frame["scaled_SN_OIII5007"] = frame["OIII5007_flux"] / (float(scales["OIII5007_Hb"]) * frame["OIII5007_err"])
    frame["scaled_SN_Hb"] = frame["Hb_flux"] / (float(scales["Hb"]) * frame["Hb_err"])
    # Ratios are evaluated for the whole parent table before the validity mask.
    # Suppress only the expected warnings from non-positive, later-rejected fluxes.
    with np.errstate(divide="ignore", invalid="ignore"):
        frame["log_OIII5007_Hb"] = np.log10(frame["OIII5007_flux"] / frame["Hb_flux"])
        frame["log_NII6584_Ha"] = np.log10(frame["NII6584_flux"] / frame["Ha_flux"])
        frame["log_OIII5007_OII_sum"] = np.log10(frame["OIII5007_flux"] / (frame["OII3726_flux"] + frame["OII3729_flux"]))
        frame["log_scaled_SN_OIII4363"] = np.log10(frame["scaled_SN_OIII4363"])
    frame["scaled_SN_OII_sum"] = (
        (frame["OII3726_flux"] + frame["OII3729_flux"])
        / (2.41 * np.sqrt(frame["OII3726_err"] ** 2 + frame["OII3729_err"] ** 2))
    )
    frame.loc[frame["total_logMstar"] <= 0, "total_logMstar"] = np.nan

    rules = settings["candidate_requirements"]
    mask = (
        (frame["scaled_SN_OIII4363"] >= float(rules["OIII4363_scaled_signal_to_noise_minimum"]))
        & (frame["scaled_SN_OIII5007"] >= float(rules["OIII5007_scaled_signal_to_noise_minimum"]))
        & (frame["scaled_SN_Hb"] >= float(rules["Hb_scaled_signal_to_noise_minimum"]))
        & (frame["OII3726_err"] > 0)
        & (frame["OII3729_err"] > 0)
        & ((frame["OII3726_flux"] + frame["OII3729_flux"]) > 0)
        & (frame["scaled_SN_OII_sum"] >= float(rules["OII_sum_scaled_signal_to_noise_minimum"]))
        & frame["log_OIII5007_OII_sum"].between(*map(float, rules["allowed_log_OIII5007_OII_sum"]))
    )
    if bool(rules["exclude_previous_exact_targets"]):
        mask &= ~frame["source_row"].isin(previous["source_row"])
    candidates = frame.loc[mask].copy()
    finite_features = settings["stratification"]["maximin_features"]
    candidates = candidates.loc[np.isfinite(candidates[finite_features[:-1]]).all(axis=1)].copy()
    bins = int(settings["stratification"]["quantile_bins_per_axis"])
    candidates["excitation_bin"] = pd.qcut(candidates["log_OIII5007_Hb"], bins, labels=False, duplicates="raise")
    candidates["nitrogen_bin"] = pd.qcut(candidates["log_NII6584_Ha"], bins, labels=False, duplicates="raise")

    selected_parts = []
    per_cell = int(settings["stratification"]["targets_per_cell"])
    cell_counts = {}
    for excitation in range(bins):
        for nitrogen in range(bins):
            cell = candidates.loc[(candidates["excitation_bin"] == excitation) & (candidates["nitrogen_bin"] == nitrogen)].copy()
            cell = cell.sort_values("source_row").reset_index(drop=True)
            cell_counts[f"e{excitation}_n{nitrogen}"] = int(len(cell))
            matrix = robust_matrix(cell, finite_features)
            chosen = maximin_indices(matrix, per_cell)
            part = cell.iloc[chosen].copy()
            part["selection_cell"] = f"e{excitation}_n{nitrogen}"
            selected_parts.append(part)
    selected = pd.concat(selected_parts, ignore_index=True)
    selected = selected.sort_values(["selection_cell", "source_row"]).reset_index(drop=True)
    selected["analysis_order"] = np.arange(len(selected), dtype=int)
    selected["panel"] = "targeted_auroral_validation"
    selected["stress_reason"] = selected["selection_cell"].map(lambda value: f"observable_stratum_{value}")
    # This is deliberately not a probability sample. A finite zero prevents
    # non-standard NaN tokens from entering per-case JSON records.
    selected["inclusion_probability"] = 0.0
    selected["population_weight"] = 0.0
    expected = int(settings["stratification"]["expected_targets"])
    if len(selected) != expected or selected["source_row"].duplicated().any():
        raise RuntimeError("Selected auroral panel failed size/identity checks")

    output_columns = [
        "analysis_order", "row_index", "source_row", "plate", "mjd", "fiber",
        "object_group_id", "repeat_count", "panel", "stress_reason",
        "inclusion_probability", "population_weight", "selection_cell",
        "scaled_SN_OIII4363", "log_OIII5007_Hb", "log_NII6584_Ha",
        "log_OIII5007_OII_sum", "redshift", "total_logMstar",
    ]
    output_path = Path(settings["outputs"]["selected_rows"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected[output_columns].to_csv(output_path, index=False)

    metrics = {
        name: metric_summary(candidates[name], selected[name])
        for name in ["scaled_SN_OIII4363", "log_OIII5007_Hb", "log_NII6584_Ha", "log_OIII5007_OII_sum", "redshift", "total_logMstar"]
    }
    balance = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "candidate_cases": int(len(candidates)),
        "selected_cases": int(len(selected)),
        "cell_candidate_counts": cell_counts,
        "metrics": metrics,
        "interpretation": "coverage design for external validation, not population representativeness",
    }
    atomic_json(balance, Path(settings["outputs"]["balance"]))
    metadata = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": f"auroral_stage{expected}_design_complete",
        "candidate_cases": int(len(candidates)),
        "selected_cases": int(len(selected)),
        "selection_blind_to_new_ionrad_outputs": True,
        "population_reporting_allowed": False,
        "full_catalog_authorized": False,
        "prohibitions": settings["prohibitions"],
        "artifacts": settings["outputs"],
        "provenance": {
            "config_sha256": sha256(config_path),
            "base_config_sha256": sha256(base_path),
            "canonical_targets_sha256": sha256(canonical_path),
            "observation_table_sha256": sha256(observation_path),
            "previous_exact_stage_sha256": sha256(previous_path),
            "selected_rows_sha256": sha256(output_path),
        },
    }
    atomic_json(metadata, Path(settings["outputs"]["metadata"]))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
