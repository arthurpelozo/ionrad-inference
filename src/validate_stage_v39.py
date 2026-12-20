"""Fail-closed integrity and scientific checks for v3.9 observed stages."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from production_grid_v2 import sha256_file
from provenance_v3 import file_sha256
from runtime_v39 import load_context
from prepare_survey_v39 import (
    PRIMARY_LINES,
    WEAK_LINES,
    add_diagnostics,
    balance_report,
)
from validate_stage_v3 import atomic_json, decode_metadata, line_residual_checks


def population_response_audit(
    config: dict,
    runtime: dict,
    stage_rows: pd.DataFrame,
    valid_indices: set[int],
) -> dict:
    survey = yaml.safe_load(Path(runtime["survey_amendment"]).read_text(encoding="utf-8"))
    settings = survey["population_response_gate"]
    probability = stage_rows[stage_rows.panel == "probability_sample"]
    stress = stage_rows[stage_rows.panel == "certainty_stress"]
    probability_valid = probability.row_index.isin(valid_indices)
    stress_valid = stress.row_index.isin(valid_indices)

    canonical = pd.read_csv(Path(survey["canonical_primary_rows"]))
    needed = [
        "source_row", "log_NII_Ha", "log_OIII_Hb", "Ha_emission_EW_A",
        "redshift", "total_logMstar", "fiber_logMstar", "total_logSFR",
        "spectrum_median_sn",
    ] + [
        f"{line}_{suffix}"
        for line in (*PRIMARY_LINES, *WEAK_LINES)
        for suffix in ("flux", "err")
    ]
    observations = pd.read_csv(
        Path(config["paths"]["selected_catalog"]), usecols=needed
    )
    population = observations.iloc[canonical.row_index.to_numpy(int)].copy()
    population.insert(0, "row_index", canonical.row_index.to_numpy(np.int64))
    if not np.array_equal(
        population.source_row.to_numpy(int), canonical.source_row.to_numpy(int)
    ):
        raise RuntimeError("Canonical targets no longer match the observation table.")
    population = add_diagnostics(population)
    responders = stage_rows[stage_rows.row_index.isin(valid_indices)].copy()
    balance = balance_report(population, responders, settings)
    probability_fraction = float(probability_valid.mean()) if len(probability) else 0.0
    stress_fraction = float(stress_valid.mean()) if len(stress) else 0.0
    passed = (
        probability_fraction
        >= float(settings["minimum_probability_panel_valid_fraction"])
        and balance["passed"]
    )
    return {
        "passed": bool(passed),
        "probability_panel_valid_fraction": probability_fraction,
        "stress_panel_valid_fraction": stress_fraction,
        "minimum_probability_panel_valid_fraction": float(
            settings["minimum_probability_panel_valid_fraction"]
        ),
        "valid_respondent_weight_sum_before_normalization": float(
            responders.population_weight.sum()
        ),
        "observable_balance_among_valid_respondents": balance,
        "interpretation": "Original inclusion weights are retained; balance metrics normalize over valid respondents. Failure blocks population reporting rather than treating sampler nonresponse as random.",
    }


def validate_stage(
    config_path: Path, runtime_path: Path, stage: str, write: bool = True
) -> dict:
    config, runtime = load_context(config_path, runtime_path)
    survey_root = Path("runs/ionrad_v3_20260910/gate_f/survey_v39")
    root = survey_root / f"stage_{stage}"
    rows_path, preparation_path = root / "rows.csv", root / "stage_metadata.json"
    if not rows_path.is_file() or not preparation_path.is_file():
        raise FileNotFoundError(f"Stage {stage} has not been prepared.")
    expected_indices = (
        pd.read_csv(rows_path, usecols=["row_index"]).row_index.astype(int).tolist()
    )
    stage_rows = pd.read_csv(rows_path)
    if len(expected_indices) != len(set(expected_indices)):
        raise RuntimeError("Stage row list contains duplicate physical targets.")
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    row_hash = sha256_file(rows_path)
    preparation_ok = (
        str(preparation.get("stage")) == stage
        and int(preparation.get("rows", -1)) == len(expected_indices)
        and preparation.get("rows_sha256") == row_hash
        and preparation.get("base_config_sha256") == sha256_file(config_path)
        and preparation.get("survey_amendment_sha256")
        == sha256_file(Path(runtime["survey_amendment"]))
        and preparation.get("unique_physical_targets") is True
    )
    prebatch_path = Path(runtime["outputs"]["prebatch_summary"])
    ready_path = survey_root / "READY_FOR_STAGE_100_V39.json"
    expected_hashes = {
        "runtime_v39_manifest_sha256": file_sha256(Path(runtime["runtime_manifest"])),
        "survey_amendment_sha256": sha256_file(Path(runtime["survey_amendment"])),
        "prebatch_summary_sha256": sha256_file(prebatch_path) if prebatch_path.is_file() else None,
        "survey_ready_sha256": sha256_file(ready_path) if ready_path.is_file() else None,
        "emulator_metrics_sha256": sha256_file(
            Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"
        ),
        "row_list_sha256": row_hash,
    }
    if stage == "1000":
        for key, path in {
            "stage_100_gate_sha256": survey_root / "stage_100/STAGE_GATE_PASSED_V39.json",
            "stage_100_sensitivity_sha256": survey_root / "stage_100/sensitivity_summary_v39.json",
        }.items():
            expected_hashes[key] = sha256_file(path) if path.is_file() else None

    databases = sorted(root.glob("shard_*.sqlite"))
    records, metadata_errors = [], []
    declared_shards, seen_shards = set(), set()
    for database in databases:
        try:
            connection = sqlite3.connect(
                f"file:{database}?mode=ro", uri=True, timeout=10
            )
            metadata = decode_metadata(connection)
            declared_shards.add(int(metadata.get("shards", -1)))
            shard = int(metadata.get("shard", -1))
            seen_shards.add(shard)
            checks = {
                "database_name": database.name == f"shard_{shard:03d}.sqlite",
                "run_id": metadata.get("run_id") == config["run_id"],
                "runtime": metadata.get("runtime") == "v3.9",
                "stage": str(metadata.get("stage")) == stage,
                "restarts": int(metadata.get("restarts", -1)) == 2,
                "base_config_sha256": metadata.get("base_config_sha256")
                == sha256_file(config_path),
                **{
                    key: metadata.get(key) == value
                    for key, value in expected_hashes.items()
                },
            }
            failed = [name for name, passed in checks.items() if not passed]
            if failed:
                metadata_errors.append(f"{database.name}: {', '.join(failed)}")
            query = (
                "SELECT row_index,status,valid,ppc_chi2,ppc_dof,ppc_pvalue,"
                "ppc_draws,ppc_residual_json,boundary_fraction_json,"
                "hardness_prior_dominated FROM results"
            )
            for values in connection.execute(query):
                records.append(
                    {
                        "row_index": int(values[0]),
                        "status": values[1],
                        "valid": int(values[2]),
                        "ppc_chi2": values[3],
                        "ppc_dof": values[4],
                        "ppc_pvalue": values[5],
                        "ppc_draws": values[6],
                        "ppc_residual": values[7],
                        "boundary": values[8],
                        "hardness_prior_dominated": int(values[9]),
                    }
                )
            connection.close()
        except (sqlite3.Error, ValueError, json.JSONDecodeError) as error:
            metadata_errors.append(
                f"{database.name}: {type(error).__name__}: {error}"
            )
    layout_ok = False
    if len(declared_shards) == 1:
        declared = next(iter(declared_shards))
        layout_ok = (
            declared >= 1
            and len(databases) == declared
            and seen_shards == set(range(declared))
        )
    indices = [row["row_index"] for row in records]
    missing = sorted(set(expected_indices) - set(indices))
    unexpected = sorted(set(indices) - set(expected_indices))
    duplicates = len(indices) - len(set(indices))
    complete = (
        preparation_ok
        and not metadata_errors
        and layout_ok
        and not missing
        and not unexpected
        and duplicates == 0
        and len(records) == len(expected_indices)
    )
    total = len(expected_indices)
    failures = sum(row["status"] != "success" for row in records)
    valid_records = [
        row
        for row in records
        if row["status"] == "success" and row["valid"] == 1
    ]
    valid_count = len(valid_records)
    reduced_ppc = [
        float(row["ppc_chi2"]) / int(row["ppc_dof"])
        for row in valid_records
        if row["ppc_chi2"] is not None and int(row["ppc_dof"] or 0) > 0
    ]
    ppc_pvalues = [
        float(row["ppc_pvalue"])
        for row in valid_records
        if row["ppc_pvalue"] is not None
    ]
    high_boundary = []
    for row in valid_records:
        try:
            values = np.asarray(json.loads(row["boundary"]), dtype=float)
            high_boundary.append(np.nanmax(values) > 0.5)
        except (ValueError, TypeError, json.JSONDecodeError):
            high_boundary.append(True)
    predictive_complete = bool(
        valid_records
        and len(ppc_pvalues) == len(valid_records)
        and all(np.isfinite(value) and 0.0 <= value <= 1.0 for value in ppc_pvalues)
        and all(
            int(row.get("ppc_draws") or 0)
            == int(config["inference"]["posterior_predictive_draws"])
            for row in valid_records
        )
    )
    prior_fraction = (
        float(np.mean([row["hardness_prior_dominated"] for row in valid_records]))
        if valid_records
        else 1.0
    )
    failed_fraction = failures / total if total else 1.0
    valid_fraction = valid_count / total if total else 0.0
    median_ppc = float(np.median(reduced_ppc)) if reduced_ppc else None
    gate = config["stage_gate"]
    ppc_low, ppc_high = map(float, gate["posterior_predictive_p_value_bounds"])
    extreme_ppc_fraction = (
        float(np.mean([(value < ppc_low) or (value > ppc_high) for value in ppc_pvalues]))
        if ppc_pvalues
        else 1.0
    )
    boundary_fraction = float(np.mean(high_boundary)) if high_boundary else 1.0
    residual_checks = line_residual_checks(valid_records, config)
    response_audit = (
        population_response_audit(
            config,
            runtime,
            stage_rows,
            {row["row_index"] for row in valid_records},
        )
        if stage == "1000"
        else None
    )
    criteria = {
        "complete_and_integral": bool(complete),
        "failed_fraction": failed_fraction <= float(gate["maximum_failed_fraction"]),
        "valid_fraction": valid_fraction >= float(gate["minimum_valid_fraction"]),
        "median_reduced_ppc": median_ppc is not None
        and median_ppc <= float(gate["maximum_median_reduced_ppc_chi2"]),
        "posterior_predictive_complete_for_valid_records": predictive_complete,
        "posterior_predictive_p_value_extremes": extreme_ppc_fraction
        <= float(gate["maximum_extreme_posterior_predictive_p_value_fraction"]),
        "per_line_residuals_and_context_trends": residual_checks["passed"],
        "high_boundary_fraction": boundary_fraction
        <= float(gate["maximum_high_boundary_fraction"]),
    }
    if stage == "1000":
        criteria["population_response_and_balance"] = response_audit["passed"]
    passed = all(criteria.values())
    summary = {
        "schema_version": 2,
        "stage": stage,
        "stage_gate_passed": bool(passed),
        "scientific_diagnostics_use_only_sampler_valid_records": True,
        "population_reporting_allowed_by_design": stage == "1000",
        "population_reporting_allowed_after_sampler_response": bool(
            stage == "1000" and response_audit and response_audit["passed"]
        ),
        "population_weights_required": stage == "1000",
        "criteria": criteria,
        "thresholds": gate,
        "counts": {
            "expected": total,
            "database_records": len(records),
            "success": sum(row["status"] == "success" for row in records),
            "failed": failures,
            "valid": valid_count,
            "invalid_success": sum(
                row["status"] == "success" and row["valid"] != 1 for row in records
            ),
            "missing": len(missing),
            "unexpected": len(unexpected),
            "duplicates": duplicates,
            "databases": len(databases),
        },
        "metrics": {
            "failed_fraction": failed_fraction,
            "valid_fraction": valid_fraction,
            "median_reduced_ppc_chi2": median_ppc,
            "extreme_posterior_predictive_p_value_fraction": extreme_ppc_fraction,
            "high_boundary_fraction": boundary_fraction,
            "prior_dominated_hardness_fraction": prior_fraction,
            "hardness_population_reporting_allowed": prior_fraction
            <= float(gate["maximum_prior_dominated_hardness_fraction_for_population_claims"]),
        },
        "line_residual_diagnostics": residual_checks,
        "population_response_audit": response_audit,
        "integrity": {
            "preparation_metadata_passed": preparation_ok,
            "shard_layout_passed": layout_ok,
            "metadata_errors": metadata_errors,
            "first_missing_row_indices": missing[:20],
            "first_unexpected_row_indices": unexpected[:20],
            **expected_hashes,
        },
    }
    if write:
        summary_path = root / "stage_validation_v39.json"
        pass_path = root / "STAGE_GATE_PASSED_V39.json"
        atomic_json(summary, summary_path)
        if passed:
            atomic_json(
                {
                    "stage": stage,
                    "passed": True,
                    "stage_validation_sha256": sha256_file(summary_path),
                    "rows_sha256": row_hash,
                    "runtime_v39_manifest_sha256": expected_hashes[
                        "runtime_v39_manifest_sha256"
                    ],
                },
                pass_path,
            )
        elif pass_path.exists():
            pass_path.unlink()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--runtime", default="config/runtime_v39.yaml")
    parser.add_argument("--stage", required=True, choices=["100", "1000"])
    args = parser.parse_args()
    result = validate_stage(Path(args.config), Path(args.runtime), args.stage)
    print(json.dumps(result, indent=2))
    if not result["stage_gate_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
