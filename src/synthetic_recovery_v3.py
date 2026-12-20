"""Resumable raw-flux posterior recovery for the independent v3 Cloudy pool."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import extinction_k, infer_row, load_artifacts, sha256_file
from provenance_v3 import file_sha256, verify_manifest


def initialize(path, metadata):
    connection = sqlite3.connect(path, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS cases (
        case_id INTEGER PRIMARY KEY, model_id TEXT NOT NULL, replicate INTEGER NOT NULL,
        status TEXT NOT NULL, valid INTEGER NOT NULL, truth_json TEXT NOT NULL,
        derived_truth_json TEXT NOT NULL,
        q025_json TEXT, q16_json TEXT, q50_json TEXT, q84_json TEXT, q975_json TEXT,
        information_json TEXT, derived_source_json TEXT, observation_pattern_json TEXT NOT NULL,
        elapsed_seconds REAL NOT NULL, failure_reason TEXT)"""
    )
    encoded = {key: json.dumps(value, sort_keys=True) for key, value in metadata.items()}
    existing = dict(connection.execute("SELECT key, value FROM metadata"))
    if existing and existing != encoded:
        raise RuntimeError("Recovery database metadata differs from this frozen run.")
    connection.executemany("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", encoded.items())
    connection.commit()
    return connection


def synthetic_row(
    grid_row,
    targets,
    ebv,
    log_amplitude,
    config,
    rng,
    structural_covariance=None,
):
    recovery, inference = config["recovery"], config["inference"]
    amplitude = 10.0 ** log_amplitude
    wavelengths = np.asarray([4861.32] + [TARGET_OBSERVATIONS[target][2] for target in targets])
    log_ratios = np.asarray([float(grid_row[target]) for target in targets])
    discrepancy = np.zeros(len(targets), dtype=float)
    if structural_covariance is not None:
        structural_covariance = np.asarray(structural_covariance, dtype=float)
        if structural_covariance.shape != (len(targets), len(targets)):
            raise ValueError("Structural-discrepancy covariance shape differs from the targets.")
        # Match the likelihood's mean-one correlated lognormal convention.
        # In dex units this mean shift makes E[10**delta] exactly one.
        discrepancy_mean = -0.5 * np.log(10.0) * np.diag(structural_covariance)
        discrepancy = rng.multivariate_normal(discrepancy_mean, structural_covariance)
        log_ratios = log_ratios + discrepancy
    intrinsic = np.asarray([1.0] + (10.0 ** log_ratios).tolist())
    true_flux = amplitude * intrinsic * 10.0 ** (-0.4 * ebv * extinction_k(wavelengths, config))
    scales = inference["formal_error_scale_by_line"]
    effective_sigma = [true_flux[0] / float(recovery["hbeta_signal_to_noise"])]
    for value in true_flux[1:]:
        effective_sigma.append(max(float(recovery["numerator_fractional_error"]) * abs(value), float(recovery["numerator_noise_floor_relative_to_hbeta"]) * true_flux[0]))
    effective_sigma = np.asarray(effective_sigma)
    floor = float(inference.get("calibration_fractional_floor", 0.0))
    simulated_sigma = np.sqrt(effective_sigma**2 + (floor * np.abs(true_flux)) ** 2)
    observed = rng.normal(true_flux, simulated_sigma)
    row = {
        "Hb_flux": observed[0],
        "Hb_err": effective_sigma[0] / float(scales.get("Hb", 1.0)),
        "plate": 0,
        "mjd": 0,
        "fiber": 0,
    }
    for index, target in enumerate(targets, start=1):
        flux_column, error_column, _ = TARGET_OBSERVATIONS[target]
        row[flux_column] = observed[index]
        row[error_column] = effective_sigma[index] / float(scales.get(target, 1.0))
    missing = rng.random(len(targets)) < float(recovery["missing_line_probability"])
    maximum_missing = len(targets) + 1 - int(inference["minimum_usable_lines"])
    if int(missing.sum()) > maximum_missing:
        indices = np.flatnonzero(missing)
        missing[indices[maximum_missing:]] = False
    for target, omit in zip(targets, missing):
        if omit:
            flux_column, error_column, _ = TARGET_OBSERVATIONS[target]
            row[flux_column], row[error_column] = np.nan, np.nan
    result = pd.Series(row)
    result.attrs["structural_discrepancy_dex"] = discrepancy.tolist()
    return result


def summarize(connection, config, root, config_path):
    survey_root = Path(config["paths"]["survey_root"])
    survey_root.mkdir(parents=True, exist_ok=True)
    ready_path = survey_root / "READY_FOR_SURVEY.json"
    if ready_path.exists():
        ready_path.unlink()
    rows = pd.read_sql_query("SELECT * FROM cases ORDER BY case_id", connection)
    expected = int(config["recovery"]["validation_models"]) * int(config["recovery"]["noise_replicates_per_model"])
    if len(rows) != expected or (rows.status != "success").any():
        raise RuntimeError(f"Recovery incomplete: {len(rows)}/{expected}; failures={int((rows.status != 'success').sum())}.")
    names = list(config["inference"]["parameter_order"])
    latent = set(config["inference"].get("latent_source_coordinates", []))
    arrays = {column: np.asarray([json.loads(value) for value in rows[column]], dtype=float) for column in ("truth_json", "q025_json", "q16_json", "q50_json", "q84_json", "q975_json")}
    truth, q025, q16, q50, q84, q975 = (arrays[name] for name in arrays)
    bias = np.median(q50 - truth, axis=0)
    coverage68 = np.mean((truth >= q16) & (truth <= q84), axis=0)
    coverage95 = np.mean((truth >= q025) & (truth <= q975), axis=0)
    information = [json.loads(value)["marginals"] for value in rows.information_json]
    median_kl = np.median([[case[index]["kl_to_prior_nats"] for index in range(len(names))] for case in information], axis=0)
    bounds68, bounds95 = config["recovery"]["coverage68_bounds"], config["recovery"]["coverage95_bounds"]
    gates = {}
    for index, name in enumerate(names):
        required = name not in latent
        gates[name] = {
            "median_bias": float(bias[index]),
            "maximum_absolute_median_bias": float(config["recovery"]["maximum_absolute_median_bias"][name]),
            "coverage68": float(coverage68[index]),
            "coverage95": float(coverage95[index]),
            "median_kl_to_prior_nats": float(median_kl[index]),
            "latent_source_generator_coordinate": bool(name in latent),
            "required_for_recovery_gate": bool(required),
            "bias_passed": abs(bias[index]) <= float(config["recovery"]["maximum_absolute_median_bias"][name]),
            "coverage68_passed": float(bounds68[0]) <= coverage68[index] <= float(bounds68[1]),
            "coverage95_passed": float(bounds95[0]) <= coverage95[index] <= float(bounds95[1]),
        }
    derived_names = list(config["inference"].get("derived_source_outputs", []))
    derived_truth = np.asarray(
        [json.loads(value) for value in rows.derived_truth_json], dtype=float
    )
    derived_results = [json.loads(value) for value in rows.derived_source_json]
    derived_arrays = {
        label: np.asarray([value[label] for value in derived_results], dtype=float)
        for label in ("q025", "q16", "q50", "q84", "q975")
    }
    derived_information = [value["information"] for value in derived_results]
    derived_gates = {}
    for index, name in enumerate(derived_names):
        median_bias_value = float(
            np.median(derived_arrays["q50"][:, index] - derived_truth[:, index])
        )
        coverage68_value = float(
            np.mean(
                (derived_truth[:, index] >= derived_arrays["q16"][:, index])
                & (derived_truth[:, index] <= derived_arrays["q84"][:, index])
            )
        )
        coverage95_value = float(
            np.mean(
                (derived_truth[:, index] >= derived_arrays["q025"][:, index])
                & (derived_truth[:, index] <= derived_arrays["q975"][:, index])
            )
        )
        median_derived_kl = float(
            np.median([value[index]["kl_to_prior_nats"] for value in derived_information])
        )
        median_shrinkage = float(
            np.median([value[index]["variance_shrinkage"] for value in derived_information])
        )
        identifiable = bool(
            median_derived_kl
            >= float(config["recovery"]["minimum_hardness_kl_nats_to_report"])
            and median_shrinkage
            >= float(
                config["recovery"]["minimum_hardness_variance_shrinkage_to_report"]
            )
        )
        maximum_bias = float(
            config["recovery"]["maximum_absolute_median_derived_hardness_bias"][name]
        )
        derived_gates[name] = {
            "median_bias": median_bias_value,
            "maximum_absolute_median_bias": maximum_bias,
            "coverage68": coverage68_value,
            "coverage95": coverage95_value,
            "median_kl_to_prior_nats": median_derived_kl,
            "median_variance_shrinkage": median_shrinkage,
            "identifiable_for_catalog_reporting": identifiable,
            "required_for_recovery_gate": identifiable,
            "bias_passed": abs(median_bias_value) <= maximum_bias,
            "coverage68_passed": float(bounds68[0]) <= coverage68_value <= float(bounds68[1]),
            "coverage95_passed": float(bounds95[0]) <= coverage95_value <= float(bounds95[1]),
        }
    sampler_ok = bool(rows.valid.astype(bool).all())
    numerical_ok = all(
        value[criterion]
        for value in gates.values()
        if value["required_for_recovery_gate"]
        for criterion in ("bias_passed", "coverage68_passed", "coverage95_passed")
    )
    numerical_ok &= all(
        value[criterion]
        for value in derived_gates.values()
        if value["required_for_recovery_gate"]
        for criterion in ("bias_passed", "coverage68_passed", "coverage95_passed")
    )
    systematic_path = root / "out_of_family/systematic_recovery_summary.json"
    systematic = json.loads(systematic_path.read_text(encoding="utf-8")) if systematic_path.exists() else {}
    systematic_ok = systematic.get("out_of_family_recovery_gate_passed") is True
    sbc_path = Path(config["paths"]["sbc_summary"])
    selection_path = Path(config["paths"]["selection_forward_summary"])
    sbc = json.loads(sbc_path.read_text(encoding="utf-8")) if sbc_path.exists() else {}
    selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.exists() else {}
    sbc_ok = sbc.get("sbc_gate_passed") is True
    selection_ok = selection.get("selection_forward_gate_passed") is True
    recovery_passed = sampler_ok and numerical_ok and systematic_ok and sbc_ok and selection_ok
    connection.commit()
    connection.execute("PRAGMA wal_checkpoint(FULL)")
    code_path = Path(config["paths"]["code_manifest"])
    summary = {
        "recovery_gate_passed": recovery_passed,
        "cases": expected,
        "all_sampler_diagnostics_passed": sampler_ok,
        "parameter_gates": gates,
        "derived_hardness_gates": derived_gates,
        "hardness_reporting_rule": "report each derived coordinate only when both KL information and variance shrinkage exceed their frozen thresholds",
        "out_of_family_recovery_gate_passed": systematic_ok,
        "out_of_family_recovery_summary_sha256": sha256_file(systematic_path) if systematic_path.exists() else None,
        "simulation_based_calibration_gate_passed": sbc_ok,
        "sbc_summary_sha256": sha256_file(sbc_path) if sbc_path.exists() else None,
        "selection_forward_gate_passed": selection_ok,
        "selection_forward_summary_sha256": sha256_file(selection_path) if selection_path.exists() else None,
        "database_sha256": sha256_file(root / "recovery.sqlite"),
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": file_sha256(code_path),
        "emulator_metrics_sha256": sha256_file(Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"),
    }
    summary_path = root / "recovery_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if recovery_passed:
        ready = {
            "ready": True,
            "config_sha256": sha256_file(config_path),
            "code_manifest_sha256": file_sha256(code_path),
            "emulator_metrics_sha256": summary["emulator_metrics_sha256"],
            "recovery_summary_sha256": sha256_file(summary_path),
            "out_of_family_recovery_summary_sha256": summary["out_of_family_recovery_summary_sha256"],
            "sbc_summary_sha256": summary["sbc_summary_sha256"],
            "selection_forward_summary_sha256": summary["selection_forward_summary_sha256"],
            "note": "Authorizes staged survey inference only; publication still requires every stage gate.",
        }
        temporary = ready_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(ready, indent=2), encoding="utf-8")
        os.replace(temporary, ready_path)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "status", "summarize"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    code_path = Path(config["paths"]["code_manifest"])
    ok, detail = verify_manifest(code_path)
    if not ok:
        raise RuntimeError(f"Code freeze failed: {detail}")
    artifacts = load_artifacts(config, config_path)
    root = Path(config["paths"]["recovery_root"])
    root.mkdir(parents=True, exist_ok=True)
    grid_path = Path(config["paths"]["grid_root"]) / "production_grid.csv.gz"
    grid = pd.read_csv(grid_path)
    validation = grid[(grid.role == "validation") & (grid.validation_purpose == "posterior_recovery")]
    rng = np.random.default_rng(int(config["recovery"]["seed"]))
    count = int(config["recovery"]["validation_models"])
    if len(validation) < count:
        raise RuntimeError(f"Need {count} reserved validation models; found {len(validation)}.")
    selected = validation.iloc[rng.choice(len(validation), count, replace=False)]
    cases, case_id = [], 0
    for _, grid_row in selected.iterrows():
        for replicate in range(int(config["recovery"]["noise_replicates_per_model"])):
            cases.append((case_id, grid_row, replicate))
            case_id += 1
    metadata = {
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": file_sha256(code_path),
        "grid_sha256": sha256_file(grid_path),
        "emulator_metrics_sha256": sha256_file(Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"),
        "expected_cases": len(cases),
    }
    connection = initialize(root / "recovery.sqlite", metadata)
    completed = {
        int(value[0])
        for value in connection.execute("SELECT case_id FROM cases WHERE status = 'success'")
    }
    if args.action == "status":
        states = dict(connection.execute("SELECT status, COUNT(*) FROM cases GROUP BY status"))
        print(json.dumps({"expected": len(cases), "successful": len(completed), "states": states}, indent=2))
        return
    if args.action == "summarize":
        result = summarize(connection, config, root, config_path)
        print(json.dumps(result, indent=2))
        if not result["recovery_gate_passed"]:
            raise SystemExit(2)
        return
    # Preserve successful deterministic cases, but retry interrupted or failed
    # cases when the same resumable command is launched again.
    pending = [case for case in cases if case[0] not in completed]
    if args.max_cases is not None:
        pending = pending[: args.max_cases]
    low, high = map(float, config["recovery"]["ebv_range"])
    for case_id, grid_row, replicate in pending:
        case_rng = np.random.default_rng(int(config["recovery"]["seed"]) + case_id)
        ebv, log_amplitude = float(case_rng.uniform(low, high)), 2.0
        truth = [float(grid_row[name]) for name in artifacts.features] + [ebv, log_amplitude]
        derived_truth = [
            float(grid_row[name]) for name in config["inference"]["derived_source_outputs"]
        ]
        row = synthetic_row(
            grid_row,
            artifacts.targets,
            ebv,
            log_amplitude,
            config,
            case_rng,
            structural_covariance=artifacts.structural_covariance,
        )
        usable, negative = 0, 0
        for target in artifacts.targets:
            flux_column, error_column, _ = TARGET_OBSERVATIONS[target]
            valid = np.isfinite(row[flux_column]) and np.isfinite(row[error_column]) and row[error_column] > 0
            usable += int(valid)
            negative += int(valid and row[flux_column] < 0)
        pattern = json.dumps({
            "usable_lines_including_Hbeta": usable + 1,
            "missing_lines": len(artifacts.targets) - usable,
            "negative_numerators": negative,
            "structural_discrepancy_dex": row.attrs.get("structural_discrepancy_dex", []),
        })
        started = time.perf_counter()
        try:
            result = infer_row(row, artifacts, config, int(config["recovery"]["seed"]) + 1000 + case_id, 1)
            values = (case_id, grid_row.model_id, replicate, "success", int(result["valid"]), json.dumps(truth), json.dumps(derived_truth), json.dumps(result["q025"]), json.dumps(result["q16"]), json.dumps(result["q50"]), json.dumps(result["q84"]), json.dumps(result["q975"]), json.dumps(result["information"]), json.dumps(result["derived_source"]), pattern, time.perf_counter() - started, "")
        except Exception as error:
            values = (case_id, grid_row.model_id, replicate, "failed", 0, json.dumps(truth), json.dumps(derived_truth), None, None, None, None, None, None, None, pattern, time.perf_counter() - started, f"{type(error).__name__}: {error}")
        connection.execute("INSERT OR REPLACE INTO cases VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", values)
        connection.commit()
        print(f"case={case_id} model={grid_row.model_id} status={values[3]} valid={values[4]} elapsed={values[15]:.1f}s", flush=True)
    connection.close()


if __name__ == "__main__":
    main()
