"""Fail-closed validation for a completed IonRad v2 survey stage."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from inference_v2 import load_config, sha256_file
from provenance_v2 import verify_manifest


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def decode_metadata(connection: sqlite3.Connection) -> dict:
    return {
        key: json.loads(value)
        for key, value in connection.execute("SELECT key, value FROM run_metadata")
    }


def validate_stage(config_path: Path, stage: str, write: bool = True) -> dict:
    config = load_config(config_path)
    code_manifest_path = Path(config["paths"]["code_manifest"])
    code_ok, code_detail = verify_manifest(code_manifest_path)
    root = Path(config["paths"]["survey_root"]) / f"stage_{stage}"
    rows_path = root / "rows.csv"
    metadata_path = root / "stage_metadata.json"
    if not rows_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Stage {stage} has not been prepared.")

    rows = pd.read_csv(rows_path, usecols=["row_index"])
    expected_indices = rows["row_index"].astype(int).tolist()
    if len(expected_indices) != len(set(expected_indices)):
        raise RuntimeError("Stage row list contains duplicate row indices.")
    stage_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config_hash = sha256_file(config_path)
    row_hash = sha256_file(rows_path)
    preparation_ok = bool(
        stage_metadata.get("stage") == stage
        and int(stage_metadata.get("rows", -1)) == len(expected_indices)
        and stage_metadata.get("rows_sha256") == row_hash
        and stage_metadata.get("config_sha256") == config_hash
    )

    databases = sorted(root.glob("shard_*.sqlite"))
    records: list[dict] = []
    metadata_errors: list[str] = []
    declared_shards: set[int] = set()
    seen_shard_numbers: set[int] = set()
    expected_metrics_path = Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"
    expected_metrics_hash = sha256_file(expected_metrics_path) if expected_metrics_path.exists() else None
    expected_recovery_path = Path(config["paths"]["recovery_root"]) / "recovery_summary.json"
    expected_recovery_hash = sha256_file(expected_recovery_path) if expected_recovery_path.exists() else None
    expected_dust_path = Path(config["dust_sensitivity"]["root"]) / "dust_depletion_summary.json"
    expected_dust_hash = sha256_file(expected_dust_path) if expected_dust_path.exists() else None
    expected_dust_parameter_path = Path(config["dust_sensitivity"]["parameter_root"]) / "dust_parameter_summary.json"
    expected_dust_parameter_hash = sha256_file(expected_dust_parameter_path) if expected_dust_parameter_path.exists() else None
    ready_path = Path(config["paths"]["survey_root"]) / "READY_FOR_SURVEY.json"
    expected_ready_hash = sha256_file(ready_path) if ready_path.exists() else None
    for database in databases:
        try:
            connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=10)
            metadata = decode_metadata(connection)
            declared_shards.add(int(metadata.get("shards", -1)))
            shard_number = int(metadata.get("shard", -1))
            seen_shard_numbers.add(shard_number)
            expected_name = f"shard_{shard_number:03d}.sqlite"
            checks = {
                "database_name": database.name == expected_name,
                "run_id": metadata.get("run_id") == config["run_id"],
                "stage": str(metadata.get("stage")) == stage,
                "config_sha256": metadata.get("config_sha256") == config_hash,
                "code_manifest_sha256": metadata.get("code_manifest_sha256") == sha256_file(code_manifest_path),
                "row_list_sha256": metadata.get("row_list_sha256") == row_hash,
                "emulator_metrics_sha256": metadata.get("emulator_metrics_sha256") == expected_metrics_hash,
                "recovery_summary_sha256": metadata.get("recovery_summary_sha256") == expected_recovery_hash,
                "dust_depletion_summary_sha256": metadata.get("dust_depletion_summary_sha256") == expected_dust_hash,
                "dust_parameter_summary_sha256": metadata.get("dust_parameter_summary_sha256") == expected_dust_parameter_hash,
                "survey_ready_sha256": metadata.get("survey_ready_sha256") == expected_ready_hash,
            }
            failed = [name for name, passed in checks.items() if not passed]
            if failed:
                metadata_errors.append(f"{database.name}: {', '.join(failed)}")
            cursor = connection.execute(
                """
                SELECT row_index, status, valid, ppc_chi2, ppc_dof,
                       boundary_fraction_json
                FROM results
                """
            )
            records.extend(
                {
                    "row_index": int(row_index),
                    "status": status,
                    "valid": int(valid),
                    "ppc_chi2": ppc_chi2,
                    "ppc_dof": ppc_dof,
                    "boundary_fraction_json": boundary,
                    "database": database.name,
                }
                for row_index, status, valid, ppc_chi2, ppc_dof, boundary in cursor
            )
            connection.close()
        except (sqlite3.Error, ValueError, json.JSONDecodeError) as error:
            metadata_errors.append(f"{database.name}: {type(error).__name__}: {error}")

    shard_layout_ok = False
    if len(declared_shards) == 1:
        declared = next(iter(declared_shards))
        shard_layout_ok = bool(
            declared >= 1
            and len(databases) == declared
            and seen_shard_numbers == set(range(declared))
        )
    indices = [record["row_index"] for record in records]
    duplicates = len(indices) - len(set(indices))
    missing = sorted(set(expected_indices) - set(indices))
    unexpected = sorted(set(indices) - set(expected_indices))
    complete = bool(
        preparation_ok
        and code_ok
        and not metadata_errors
        and shard_layout_ok
        and duplicates == 0
        and not missing
        and not unexpected
        and len(records) == len(expected_indices)
    )

    total = len(expected_indices)
    failures = sum(record["status"] != "success" for record in records)
    valid_count = sum(record["status"] == "success" and record["valid"] == 1 for record in records)
    reduced_ppc = [
        float(record["ppc_chi2"]) / int(record["ppc_dof"])
        for record in records
        if record["status"] == "success"
        and record["ppc_chi2"] is not None
        and record["ppc_dof"] is not None
        and int(record["ppc_dof"]) > 0
    ]
    high_boundary = []
    for record in records:
        if record["status"] != "success" or not record["boundary_fraction_json"]:
            continue
        try:
            fractions = np.asarray(json.loads(record["boundary_fraction_json"]), dtype=float)
            high_boundary.append(bool(len(fractions) and np.nanmax(fractions) > 0.5))
        except (ValueError, TypeError, json.JSONDecodeError):
            high_boundary.append(True)

    gate = config["stage_gate"]
    failed_fraction = failures / total if total else 1.0
    valid_fraction = valid_count / total if total else 0.0
    median_reduced_ppc = float(np.median(reduced_ppc)) if reduced_ppc else None
    high_boundary_fraction = float(np.mean(high_boundary)) if high_boundary else 1.0
    criteria = {
        "complete_and_integral": complete,
        "failed_fraction": failed_fraction <= float(gate["maximum_failed_fraction"]),
        "valid_fraction": valid_fraction >= float(gate["minimum_valid_fraction"]),
        "median_reduced_ppc": bool(
            median_reduced_ppc is not None
            and median_reduced_ppc <= float(gate["maximum_median_reduced_ppc_chi2"])
        ),
        "high_boundary_fraction": high_boundary_fraction
        <= float(gate["maximum_high_boundary_fraction"]),
    }
    passed = all(criteria.values())
    summary = {
        "stage": stage,
        "stage_gate_passed": passed,
        "criteria": criteria,
        "thresholds": gate,
        "counts": {
            "expected": total,
            "database_records": len(records),
            "success": sum(record["status"] == "success" for record in records),
            "failed": failures,
            "valid": valid_count,
            "missing": len(missing),
            "unexpected": len(unexpected),
            "duplicates": duplicates,
            "databases": len(databases),
        },
        "metrics": {
            "failed_fraction": failed_fraction,
            "valid_fraction": valid_fraction,
            "median_reduced_ppc_chi2": median_reduced_ppc,
            "high_boundary_fraction": high_boundary_fraction,
        },
        "integrity": {
            "preparation_metadata_passed": preparation_ok,
            "code_manifest_passed": code_ok,
            "code_manifest_detail": code_detail,
            "shard_layout_passed": shard_layout_ok,
            "metadata_errors": metadata_errors,
            "first_missing_row_indices": missing[:20],
            "first_unexpected_row_indices": unexpected[:20],
            "config_sha256": config_hash,
            "rows_sha256": row_hash,
            "emulator_metrics_sha256": expected_metrics_hash,
            "recovery_summary_sha256": expected_recovery_hash,
            "dust_depletion_summary_sha256": expected_dust_hash,
            "dust_parameter_summary_sha256": expected_dust_parameter_hash,
            "survey_ready_sha256": expected_ready_hash,
        },
    }
    if write:
        root.mkdir(parents=True, exist_ok=True)
        summary_path = root / "stage_validation.json"
        atomic_json(summary, summary_path)
        pass_path = root / "STAGE_GATE_PASSED.json"
        if passed:
            marker = {
                "stage": stage,
                "passed": True,
                "stage_validation_sha256": sha256_file(summary_path),
                "config_sha256": config_hash,
                "rows_sha256": row_hash,
            }
            atomic_json(marker, pass_path)
        elif pass_path.exists():
            pass_path.unlink()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy.yaml")
    parser.add_argument("--stage", required=True, choices=["100", "1000", "10000", "full"])
    args = parser.parse_args()
    result = validate_stage(Path(args.config), args.stage)
    print(json.dumps(result, indent=2))
    if not result["stage_gate_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
