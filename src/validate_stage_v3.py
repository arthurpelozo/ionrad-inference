"""Fail-closed integrity and science validation for a completed v3 stage."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from inference_v3 import sha256_file
from provenance_v3 import file_sha256, verify_manifest


def atomic_json(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def decode_metadata(connection):
    return {key: json.loads(value) for key, value in connection.execute("SELECT key, value FROM run_metadata")}


def line_residual_checks(records, config):
    """Check per-line posterior residual levels and context trends."""

    path = Path(config["paths"]["selected_catalog"])
    if not path.exists() or sha256_file(path) != config["checksums"]["selected_catalog_sha256"]:
        return {"passed": False, "failure_reason": "selected catalog is absent or has a stale checksum"}
    columns = [
        "log_NII_Ha", "log_OIII_Hb", "Ha_emission_EW_A",
        "Ha_flux", "Ha_err", "Hb_flux", "Hb_err",
        "OIII5007_flux", "OIII5007_err", "NII6584_flux", "NII6584_err",
    ]
    frame = pd.read_csv(path, usecols=columns)
    by_line = {}
    parse_errors = 0
    for record in records:
        if record["status"] != "success" or not record.get("ppc_residual"):
            continue
        try:
            payload = json.loads(record["ppc_residual"])
            names = list(payload["names"])
            residuals = np.asarray(payload["standardized_residuals"], dtype=float)
            if len(names) != len(residuals) or not np.isfinite(residuals).all():
                raise ValueError("invalid residual vector")
            context = frame.iloc[int(record["row_index"])]
            primary_sn = min(
                float(context[f"{name}_flux"]) / float(context[f"{name}_err"])
                for name in ("Ha", "Hb", "OIII5007", "NII6584")
            )
            context_values = {
                "log_NII_Ha": float(context.log_NII_Ha),
                "log_OIII_Hb": float(context.log_OIII_Hb),
                "log_Ha_EW": float(np.log10(max(float(context.Ha_emission_EW_A), 1e-6))),
                "log_min_primary_SN": float(np.log10(max(primary_sn, 1e-6))),
            }
            for name, residual in zip(names, residuals):
                values = by_line.setdefault(name, {"residual": [], **{key: [] for key in context_values}})
                values["residual"].append(float(residual))
                for key, value in context_values.items():
                    values[key].append(value)
        except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError):
            parse_errors += 1

    gate = config["stage_gate"]
    minimum = int(gate["minimum_line_residual_pairs"])
    maximum_median = float(gate["maximum_absolute_median_standardized_line_residual"])
    maximum_correlation = float(gate["maximum_absolute_spearman_line_residual_context"])
    detail = {}
    for name, values in sorted(by_line.items()):
        residual = np.asarray(values.pop("residual"), dtype=float)
        correlations = {}
        for context_name, context_values in values.items():
            context_array = np.asarray(context_values, dtype=float)
            finite = np.isfinite(residual) & np.isfinite(context_array)
            correlation = float(spearmanr(residual[finite], context_array[finite]).statistic) if finite.sum() >= minimum else np.nan
            correlations[context_name] = correlation if np.isfinite(correlation) else None
        median = float(np.median(residual)) if len(residual) else np.nan
        correlation_passed = all(value is not None and abs(value) <= maximum_correlation for value in correlations.values())
        passed = bool(len(residual) >= minimum and abs(median) <= maximum_median and correlation_passed)
        detail[name] = {
            "pairs": len(residual),
            "median_standardized_residual": median if np.isfinite(median) else None,
            "absolute_standardized_residual_q95": float(np.quantile(np.abs(residual), 0.95)) if len(residual) else None,
            "spearman_by_context": correlations,
            "passed": passed,
        }
    expected_lines = {"Hb", *config["emulator"]["targets"]}
    failed_lines = sorted(name for name in expected_lines if not detail.get(name, {}).get("passed", False))
    failure_fraction = len(failed_lines) / len(expected_lines)
    passed = parse_errors == 0 and failure_fraction <= float(gate["maximum_line_residual_failure_fraction"])
    return {
        "passed": bool(passed),
        "parse_errors": parse_errors,
        "expected_lines": sorted(expected_lines),
        "failed_lines": failed_lines,
        "failure_fraction": failure_fraction,
        "thresholds": {
            "minimum_pairs": minimum,
            "maximum_absolute_median_standardized_residual": maximum_median,
            "maximum_absolute_spearman_with_context": maximum_correlation,
            "maximum_line_failure_fraction": float(gate["maximum_line_residual_failure_fraction"]),
        },
        "by_line": detail,
    }


def validate_stage(config_path, stage, write=True):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    code_path = Path(config["paths"]["code_manifest"])
    code_ok, code_detail = verify_manifest(code_path)
    root = Path(config["paths"]["survey_root"]) / f"stage_{stage}"
    rows_path, metadata_path = root / "rows.csv", root / "stage_metadata.json"
    if not rows_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Stage {stage} has not been prepared.")
    expected_indices = pd.read_csv(rows_path, usecols=["row_index"]).row_index.astype(int).tolist()
    if len(expected_indices) != len(set(expected_indices)):
        raise RuntimeError("Stage row list contains duplicates.")
    stage_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config_hash, row_hash = sha256_file(config_path), sha256_file(rows_path)
    preparation_ok = stage_metadata.get("stage") == stage and int(stage_metadata.get("rows", -1)) == len(expected_indices) and stage_metadata.get("rows_sha256") == row_hash and stage_metadata.get("config_sha256") == config_hash
    expected_paths = {
        "emulator_metrics_sha256": Path(config["paths"]["emulator_root"]) / "emulator_metrics.json",
        "recovery_summary_sha256": Path(config["paths"]["recovery_root"]) / "recovery_summary.json",
        "out_of_family_recovery_summary_sha256": Path(config["paths"]["recovery_root"]) / "out_of_family/systematic_recovery_summary.json",
        "sbc_summary_sha256": Path(config["paths"]["sbc_summary"]),
        "selection_forward_summary_sha256": Path(config["paths"]["selection_forward_summary"]),
        "survey_ready_sha256": Path(config["paths"]["survey_root"]) / "READY_FOR_SURVEY.json",
    }
    if stage == "1000":
        expected_paths["previous_sensitivity_100_sha256"] = Path(config["paths"]["survey_root"]) / "stage_100/sensitivity_summary.json"
    if stage in {"10000", "full"}:
        expected_paths["small_stage_sensitivity_summary_sha256"] = Path(config["paths"]["small_stage_sensitivity_summary"])
    expected_hashes = {key: sha256_file(path) if path.exists() else None for key, path in expected_paths.items()}
    databases, records, metadata_errors = sorted(root.glob("shard_*.sqlite")), [], []
    declared_shards, seen_shards = set(), set()
    for database in databases:
        try:
            connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=10)
            metadata = decode_metadata(connection)
            declared_shards.add(int(metadata.get("shards", -1)))
            shard = int(metadata.get("shard", -1))
            seen_shards.add(shard)
            checks = {
                "database_name": database.name == f"shard_{shard:03d}.sqlite",
                "run_id": metadata.get("run_id") == config["run_id"],
                "stage": str(metadata.get("stage")) == stage,
                "config_sha256": metadata.get("config_sha256") == config_hash,
                "code_manifest_sha256": metadata.get("code_manifest_sha256") == file_sha256(code_path),
                "row_list_sha256": metadata.get("row_list_sha256") == row_hash,
                **{key: metadata.get(key) == value for key, value in expected_hashes.items()},
            }
            failed = [name for name, passed in checks.items() if not passed]
            if failed:
                metadata_errors.append(f"{database.name}: {', '.join(failed)}")
            for row_index, status, valid, chi2, dof, pvalue, draws, residual, boundary, prior in connection.execute("SELECT row_index,status,valid,ppc_chi2,ppc_dof,ppc_pvalue,ppc_draws,ppc_residual_json,boundary_fraction_json,hardness_prior_dominated FROM results"):
                records.append({"row_index": int(row_index), "status": status, "valid": int(valid), "ppc_chi2": chi2, "ppc_dof": dof, "ppc_pvalue": pvalue, "ppc_draws": draws, "ppc_residual": residual, "boundary": boundary, "hardness_prior_dominated": int(prior)})
            connection.close()
        except (sqlite3.Error, ValueError, json.JSONDecodeError) as error:
            metadata_errors.append(f"{database.name}: {type(error).__name__}: {error}")
    layout_ok = False
    if len(declared_shards) == 1:
        declared = next(iter(declared_shards))
        layout_ok = declared >= 1 and len(databases) == declared and seen_shards == set(range(declared))
    indices = [row["row_index"] for row in records]
    missing, unexpected = sorted(set(expected_indices) - set(indices)), sorted(set(indices) - set(expected_indices))
    duplicates = len(indices) - len(set(indices))
    complete = preparation_ok and code_ok and not metadata_errors and layout_ok and not missing and not unexpected and duplicates == 0 and len(records) == len(expected_indices)
    total = len(expected_indices)
    failures = sum(row["status"] != "success" for row in records)
    valid_count = sum(row["status"] == "success" and row["valid"] == 1 for row in records)
    reduced_ppc = [float(row["ppc_chi2"]) / int(row["ppc_dof"]) for row in records if row["status"] == "success" and row["ppc_chi2"] is not None and int(row["ppc_dof"] or 0) > 0]
    ppc_pvalues = [float(row["ppc_pvalue"]) for row in records if row["status"] == "success" and row["ppc_pvalue"] is not None]
    high_boundary = []
    for row in records:
        if row["status"] == "success" and row["boundary"]:
            try:
                high_boundary.append(np.nanmax(np.asarray(json.loads(row["boundary"]), dtype=float)) > 0.5)
            except (ValueError, TypeError, json.JSONDecodeError):
                high_boundary.append(True)
    successes = [row for row in records if row["status"] == "success"]
    predictive_complete = bool(
        len(ppc_pvalues) == len(successes)
        and all(np.isfinite(value) and 0.0 <= value <= 1.0 for value in ppc_pvalues)
        and all(int(row.get("ppc_draws") or 0) == int(config["inference"]["posterior_predictive_draws"]) for row in successes)
    )
    prior_fraction = float(np.mean([row["hardness_prior_dominated"] for row in successes])) if successes else 1.0
    failed_fraction, valid_fraction = failures / total if total else 1.0, valid_count / total if total else 0.0
    median_ppc = float(np.median(reduced_ppc)) if reduced_ppc else None
    gate = config["stage_gate"]
    ppc_low, ppc_high = map(float, gate["posterior_predictive_p_value_bounds"])
    extreme_ppc_fraction = (
        float(np.mean([(value < ppc_low) or (value > ppc_high) for value in ppc_pvalues]))
        if ppc_pvalues else 1.0
    )
    boundary_fraction = float(np.mean(high_boundary)) if high_boundary else 1.0
    residual_checks = line_residual_checks(records, config)
    criteria = {
        "complete_and_integral": bool(complete),
        "failed_fraction": failed_fraction <= float(gate["maximum_failed_fraction"]),
        "valid_fraction": valid_fraction >= float(gate["minimum_valid_fraction"]),
        "median_reduced_ppc": median_ppc is not None and median_ppc <= float(gate["maximum_median_reduced_ppc_chi2"]),
        "posterior_predictive_complete": predictive_complete,
        "posterior_predictive_p_value_extremes": extreme_ppc_fraction <= float(gate["maximum_extreme_posterior_predictive_p_value_fraction"]),
        "per_line_residuals_and_context_trends": residual_checks["passed"],
        "high_boundary_fraction": boundary_fraction <= float(gate["maximum_high_boundary_fraction"]),
    }
    passed = all(criteria.values())
    hardness_population_reporting_allowed = prior_fraction <= float(
        gate["maximum_prior_dominated_hardness_fraction_for_population_claims"]
    )
    summary = {
        "stage": stage, "stage_gate_passed": passed, "criteria": criteria, "thresholds": gate,
        "counts": {"expected": total, "database_records": len(records), "success": len(successes), "failed": failures, "valid": valid_count, "missing": len(missing), "unexpected": len(unexpected), "duplicates": duplicates, "databases": len(databases)},
        "metrics": {"failed_fraction": failed_fraction, "valid_fraction": valid_fraction, "median_reduced_ppc_chi2": median_ppc, "extreme_posterior_predictive_p_value_fraction": extreme_ppc_fraction, "high_boundary_fraction": boundary_fraction, "prior_dominated_hardness_fraction": prior_fraction, "hardness_population_reporting_allowed": hardness_population_reporting_allowed},
        "line_residual_diagnostics": residual_checks,
        "integrity": {"preparation_metadata_passed": preparation_ok, "code_manifest_passed": code_ok, "code_manifest_detail": code_detail, "shard_layout_passed": layout_ok, "metadata_errors": metadata_errors, "first_missing_row_indices": missing[:20], "first_unexpected_row_indices": unexpected[:20], "config_sha256": config_hash, "rows_sha256": row_hash, **expected_hashes},
    }
    if write:
        summary_path, pass_path = root / "stage_validation.json", root / "STAGE_GATE_PASSED.json"
        atomic_json(summary, summary_path)
        if passed:
            atomic_json({"stage": stage, "passed": True, "stage_validation_sha256": sha256_file(summary_path), "config_sha256": config_hash, "rows_sha256": row_hash}, pass_path)
        elif pass_path.exists():
            pass_path.unlink()
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--stage", required=True, choices=["100", "1000", "10000", "full"])
    args = parser.parse_args()
    result = validate_stage(Path(args.config), args.stage)
    print(json.dumps(result, indent=2))
    if not result["stage_gate_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
