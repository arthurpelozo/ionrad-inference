"""Validate the v3 grid in the same attenuated flux-ratio space as the data."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.neighbors import NearestNeighbors

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import extinction_k
from production_grid_v3 import sha256_file
from provenance_v3 import file_sha256, verify_manifest


def atomic_json(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def observed_log_ratio(frame, target):
    flux_column, error_column, _ = TARGET_OBSERVATIONS[target]
    flux = pd.to_numeric(frame[flux_column], errors="coerce").to_numpy(float)
    error = pd.to_numeric(frame[error_column], errors="coerce").to_numpy(float)
    hb = pd.to_numeric(frame.Hb_flux, errors="coerce").to_numpy(float)
    hb_error = pd.to_numeric(frame.Hb_err, errors="coerce").to_numpy(float)
    ratio = flux / hb
    mask = np.isfinite(ratio) & (ratio > 0) & (error > 0) & (hb_error > 0) & (flux / error >= 3) & (hb / hb_error >= 3)
    result = np.full(len(frame), np.nan)
    result[mask] = np.log10(ratio[mask])
    return result


def attenuated_model_cloud(frame, targets, ebv_values, config):
    wavelengths = np.asarray([TARGET_OBSERVATIONS[target][2] for target in targets])
    delta_k = extinction_k(wavelengths, config) - float(extinction_k(np.asarray([4861.32]), config)[0])
    intrinsic = frame[targets].to_numpy(float)
    blocks = [intrinsic - 0.4 * float(ebv) * delta_k for ebv in ebv_values]
    return np.vstack(blocks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    code_path = Path(config["paths"]["code_manifest"])
    ok, detail = verify_manifest(code_path)
    if not ok:
        raise RuntimeError(f"Code differs from preflight freeze: {detail}")
    root = Path(config["paths"]["grid_root"])
    grid_path, summary_path = root / "production_grid.csv.gz", root / "production_grid_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not summary.get("full_design_complete") or not summary.get("all_models_successful"):
        raise RuntimeError("Production grid completion gate is false.")
    if summary.get("grid_sha256") != sha256_file(grid_path) or summary.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError("Grid provenance checksum failed.")
    if summary.get("code_manifest_sha256") != file_sha256(code_path):
        raise RuntimeError("Grid code-freeze checksum failed.")
    gate, targets = config["observable_domain_gate"], list(config["emulator"]["targets"])
    needed = {"Hb_flux", "Hb_err", "primary_HII_EW"}
    for target in targets:
        flux, error, _ = TARGET_OBSERVATIONS[target]
        needed.update((flux, error))
    observation_path = Path(config["paths"]["selected_catalog"])
    if sha256_file(observation_path) != config["checksums"]["selected_catalog_sha256"]:
        raise RuntimeError("Observation-table checksum failed.")
    observed = pd.read_csv(observation_path, usecols=sorted(needed))
    primary_flag = observed.primary_HII_EW.astype(str).str.lower().isin(("true", "1", "yes"))
    observed = observed.loc[primary_flag].reset_index(drop=True)
    if len(observed) != int(config["sample"]["expected_primary_rows"]):
        raise RuntimeError("Primary observation row-count gate failed.")
    grid = pd.read_csv(grid_path)
    observed_values = {target: observed_log_ratio(observed, target) for target in targets}
    ebv_grid = list(map(float, gate["extinction_grid_ebv"]))
    model_cloud = attenuated_model_cloud(grid, targets, ebv_grid, config)
    q_low, q_high = map(float, gate["observed_quantiles"])
    ranges = {}
    for index, target in enumerate(targets):
        values = observed_values[target]
        values = values[np.isfinite(values)]
        observed_range = np.quantile(values, [q_low, q_high]) if len(values) >= int(gate["minimum_high_snr_observations_per_target"]) else [np.nan, np.nan]
        model_range = [float(model_cloud[:, index].min()), float(model_cloud[:, index].max())]
        passed = bool(np.isfinite(observed_range).all() and model_range[0] <= observed_range[0] and model_range[1] >= observed_range[1])
        ranges[target] = {"high_snr_observations": len(values), "observed_log_ratio_quantiles": list(map(float, observed_range)), "attenuated_model_log_ratio_range": model_range, "passed": passed}
    range_fraction = float(np.mean([value["passed"] for value in ranges.values()]))
    core = list(gate["core_targets"])
    core_indices = [targets.index(name) for name in core]
    observed_core = np.column_stack([observed_values[name] for name in core])
    observed_core = observed_core[np.isfinite(observed_core).all(axis=1)]
    training = grid[grid.role == "training"]
    validation = grid[(grid.role == "validation") & (grid.validation_purpose == "emulator_validation")]
    training_cloud = attenuated_model_cloud(training, core, ebv_grid, config)
    validation_cloud = attenuated_model_cloud(validation, core, ebv_grid, config)
    center, scale = training_cloud.mean(axis=0), training_cloud.std(axis=0, ddof=1)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise RuntimeError("A core observable is constant or invalid.")
    nearest = NearestNeighbors(n_neighbors=1).fit((training_cloud - center) / scale)
    validation_distance = nearest.kneighbors((validation_cloud - center) / scale, return_distance=True)[0][:, 0]
    threshold = float(np.quantile(validation_distance, float(gate["validation_nn_quantile"]))) * float(gate["validation_nn_distance_multiplier"])
    observed_distance = nearest.kneighbors((observed_core - center) / scale, return_distance=True)[0][:, 0]
    fraction = float(np.mean(observed_distance <= threshold)) if len(observed_distance) else 0.0
    multivariate_passed = len(observed_core) >= int(gate["minimum_core_complete_observations"]) and fraction >= float(gate["minimum_core_observed_in_domain_fraction"])
    range_passed = range_fraction >= float(gate["minimum_target_range_pass_fraction"])
    passed = bool(range_passed and multivariate_passed)
    result = {
        "observable_domain_gate_passed": passed,
        "comparison_space": gate["comparison_space"],
        "extinction_grid_ebv": ebv_grid,
        "range_gate_passed": range_passed,
        "range_target_pass_fraction": range_fraction,
        "range_results": ranges,
        "multivariate_gate": {
            "core_targets": core,
            "core_complete_observations": len(observed_core),
            "validation_to_training_nn_threshold": threshold,
            "observed_in_domain_fraction": fraction,
            "observed_nn_distance_quantiles_50_90_95_99": list(map(float, np.quantile(observed_distance, [0.5, 0.9, 0.95, 0.99]))),
            "passed": bool(multivariate_passed),
        },
        "thresholds": gate,
        "grid_sha256": sha256_file(grid_path),
        "selected_catalog_sha256": sha256_file(observation_path),
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": file_sha256(code_path),
    }
    output = root / "observable_domain_validation.json"
    atomic_json(result, output)
    summary["observable_domain_gate_passed"] = passed
    summary["observable_domain_validation_sha256"] = sha256_file(output)
    summary["production_grid_authorized_for_emulator_training"] = passed
    atomic_json(summary, summary_path)
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
