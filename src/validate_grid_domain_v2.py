"""Validate the production grid against observed line-ratio space before training."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from inference_v2 import TARGET_OBSERVATIONS, ccm89_k, load_config, sha256_file
from provenance_v2 import verify_manifest


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def observed_target(frame: pd.DataFrame, target: str, ebv: np.ndarray) -> np.ndarray:
    flux_column, error_column, wavelength = TARGET_OBSERVATIONS[target]
    raw_flux = pd.to_numeric(frame[flux_column], errors="coerce").to_numpy(float)
    raw_error = pd.to_numeric(frame[error_column], errors="coerce").to_numpy(float)
    hb_flux = pd.to_numeric(frame["Hb_flux"], errors="coerce").to_numpy(float)
    hb_error = pd.to_numeric(frame["Hb_err"], errors="coerce").to_numpy(float)
    k_hb = float(ccm89_k(np.array([4861.32]))[0])
    delta_k = float(ccm89_k(np.array([wavelength]))[0]) - k_hb
    corrected_ratio = (raw_flux / hb_flux) * 10.0 ** (0.4 * ebv * delta_k)
    mask = (
        np.isfinite(raw_flux)
        & np.isfinite(raw_error)
        & np.isfinite(hb_flux)
        & np.isfinite(hb_error)
        & np.isfinite(corrected_ratio)
        & (corrected_ratio > 0)
        & (raw_error > 0)
        & (hb_error > 0)
        & (raw_flux / raw_error >= 3.0)
        & (hb_flux / hb_error >= 3.0)
    )
    result = np.full(len(frame), np.nan)
    result[mask] = np.log10(corrected_ratio[mask])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    code_ok, detail = verify_manifest(Path(config["paths"]["code_manifest"]))
    if not code_ok:
        raise RuntimeError(f"Code differs from the preflight freeze: {detail}")
    root = Path(config["paths"]["grid_root"])
    grid_path = root / "production_grid.csv.gz"
    grid_summary_path = root / "production_grid_summary.json"
    if not grid_path.exists() or not grid_summary_path.exists():
        raise FileNotFoundError("Aggregate the complete production grid first.")
    grid_summary = json.loads(grid_summary_path.read_text(encoding="utf-8"))
    if not grid_summary.get("full_design_complete") or not grid_summary.get("all_models_successful"):
        raise RuntimeError("The production grid completion gate is false.")
    if grid_summary.get("grid_sha256") != sha256_file(grid_path):
        raise RuntimeError("The production grid checksum differs from its summary.")
    if grid_summary.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError("The configuration changed after grid aggregation.")
    if grid_summary.get("code_manifest_sha256") != sha256_file(Path(config["paths"]["code_manifest"])):
        raise RuntimeError("The production code freeze changed after grid aggregation.")

    gate = config["observable_domain_gate"]
    targets = list(config["emulator"]["targets"])
    needed = {"Ha_flux", "Ha_err", "Hb_flux", "Hb_err"}
    for target in targets:
        flux, error, _ = TARGET_OBSERVATIONS[target]
        needed.update({flux, error})
    observation_path = Path(config["paths"]["selected_catalog"])
    if sha256_file(observation_path) != config["checksums"]["selected_catalog_sha256"]:
        raise RuntimeError("Selected observation checksum failed.")
    observed = pd.read_csv(observation_path, usecols=sorted(needed))
    if len(observed) != int(config["sample"]["expected_selected_rows"]):
        raise RuntimeError("Selected observation row count failed.")
    model = pd.read_csv(grid_path)
    ha = pd.to_numeric(observed["Ha_flux"], errors="coerce").to_numpy(float)
    hb = pd.to_numeric(observed["Hb_flux"], errors="coerce").to_numpy(float)
    k_ha = float(ccm89_k(np.array([6562.80]))[0])
    k_hb = float(ccm89_k(np.array([4861.32]))[0])
    balmer_ratio = ha / hb
    ebv = (2.5 / (k_hb - k_ha)) * np.log10(np.maximum(balmer_ratio / 2.86, 1.0))
    observation_values = {target: observed_target(observed, target, ebv) for target in targets}
    q_low, q_high = map(float, gate["observed_quantiles"])
    minimum_count = int(gate["minimum_high_snr_observations_per_target"])
    range_results = {}
    for target in targets:
        values = observation_values[target]
        values = values[np.isfinite(values)]
        model_values = pd.to_numeric(model[target], errors="coerce").to_numpy(float)
        enough = len(values) >= minimum_count
        observed_range = np.quantile(values, [q_low, q_high]) if enough else [np.nan, np.nan]
        model_range = [float(np.nanmin(model_values)), float(np.nanmax(model_values))]
        passed = bool(
            enough
            and np.isfinite(model_values).all()
            and model_range[0] <= observed_range[0]
            and model_range[1] >= observed_range[1]
        )
        range_results[target] = {
            "high_snr_observations": int(len(values)),
            "observed_log_ratio_quantiles": [float(value) for value in observed_range],
            "model_log_ratio_range": model_range,
            "passed": passed,
        }
    range_pass_fraction = float(np.mean([value["passed"] for value in range_results.values()]))

    core = list(gate["core_targets"])
    observed_core = np.column_stack([observation_values[target] for target in core])
    observed_core = observed_core[np.isfinite(observed_core).all(axis=1)]
    training = model[model["role"] == "training"][core].to_numpy(float)
    validation = model[
        (model["role"] == "validation")
        & (model["validation_purpose"] == "emulator_validation")
    ][core].to_numpy(float)
    center = np.mean(training, axis=0)
    scale = np.std(training, axis=0, ddof=1)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise RuntimeError("A core observable is constant or non-finite in the training grid.")
    nearest = NearestNeighbors(n_neighbors=1).fit((training - center) / scale)
    validation_distance = nearest.kneighbors((validation - center) / scale, return_distance=True)[0][:, 0]
    threshold = float(np.quantile(validation_distance, float(gate["validation_nn_quantile"]))) * float(
        gate["validation_nn_distance_multiplier"]
    )
    if len(observed_core):
        observed_distance = nearest.kneighbors((observed_core - center) / scale, return_distance=True)[0][:, 0]
        observed_in_domain = float(np.mean(observed_distance <= threshold))
        distance_quantiles = [float(value) for value in np.quantile(observed_distance, [0.5, 0.9, 0.95, 0.99])]
    else:
        observed_in_domain = 0.0
        distance_quantiles = [None, None, None, None]
    multivariate_passed = bool(
        len(observed_core) >= int(gate["minimum_core_complete_observations"])
        and observed_in_domain >= float(gate["minimum_core_observed_in_domain_fraction"])
    )
    range_passed = range_pass_fraction >= float(gate["minimum_target_range_pass_fraction"])
    passed = bool(range_passed and multivariate_passed)
    summary = {
        "observable_domain_gate_passed": passed,
        "range_gate_passed": range_passed,
        "range_target_pass_fraction": range_pass_fraction,
        "range_results": range_results,
        "multivariate_gate": {
            "core_targets": core,
            "core_complete_observations": int(len(observed_core)),
            "validation_to_training_nn_threshold": threshold,
            "observed_in_domain_fraction": observed_in_domain,
            "observed_nn_distance_quantiles_50_90_95_99": distance_quantiles,
            "passed": multivariate_passed,
        },
        "thresholds": gate,
        "grid_sha256": sha256_file(grid_path),
        "selected_catalog_sha256": sha256_file(observation_path),
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": sha256_file(Path(config["paths"]["code_manifest"])),
    }
    output_path = root / "observable_domain_validation.json"
    atomic_json(summary, output_path)
    grid_summary["observable_domain_gate_passed"] = passed
    grid_summary["observable_domain_validation_sha256"] = sha256_file(output_path)
    grid_summary["production_grid_authorized_for_emulator_training"] = passed
    atomic_json(grid_summary, grid_summary_path)
    print(json.dumps(summary, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
