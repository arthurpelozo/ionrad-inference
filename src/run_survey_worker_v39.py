"""Resumable exact-MCMC worker for the audited v3.9 stages 100 and 1000."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import inference_v3
from inference_v2 import TARGET_OBSERVATIONS
from production_grid_v2 import sha256_file
from provenance_v3 import atomic_replace, file_sha256
from runtime_v39 import activate_runtime, load_context


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def initialize_database(path: Path, metadata: dict) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS run_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        """CREATE TABLE IF NOT EXISTS results (
        row_index INTEGER PRIMARY KEY, source_row INTEGER NOT NULL, plate INTEGER, mjd INTEGER,
        fiber INTEGER, status TEXT NOT NULL, valid INTEGER NOT NULL,
        parameter_order_json TEXT NOT NULL, q025_json TEXT, q16_json TEXT, q50_json TEXT,
        q84_json TEXT, q975_json TEXT, targets_json TEXT, diagnostics_json TEXT,
        information_json TEXT, derived_source_json TEXT, hardness_reportability_json TEXT,
        hardness_prior_dominated INTEGER, ppc_chi2 REAL, ppc_dof INTEGER,
        ppc_pvalue REAL, ppc_draws INTEGER, ppc_residual_json TEXT,
        boundary_fraction_json TEXT, elapsed_seconds REAL NOT NULL, posterior_dtype TEXT,
        posterior_shape_json TEXT, posterior_zlib BLOB, failure_reason TEXT,
        completed_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"""
    )
    existing = dict(connection.execute("SELECT key, value FROM run_metadata"))
    encoded = {key: json.dumps(value, sort_keys=True) for key, value in metadata.items()}
    if existing and existing != encoded:
        raise RuntimeError("Shard metadata differs from this v3.9 run; use a new stage directory.")
    connection.executemany(
        "INSERT OR REPLACE INTO run_metadata(key, value) VALUES (?, ?)", encoded.items()
    )
    connection.commit()
    return connection


def insert_result(connection: sqlite3.Connection, record: dict) -> None:
    columns = list(record)
    connection.execute(
        f"INSERT OR REPLACE INTO results ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
        [record[name] for name in columns],
    )
    connection.commit()


def required_columns(targets: list[str]) -> list[str]:
    columns = {"source_row", "plate", "mjd", "fiber", "Hb_flux", "Hb_err"}
    for target in targets:
        flux, error, _ = TARGET_OBSERVATIONS[target]
        columns.update((flux, error))
    return sorted(columns)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--runtime", default="config/runtime_v39.yaml")
    parser.add_argument("--stage", required=True, choices=["100", "1000"])
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--restarts", type=int, default=2)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--retry-invalid", action="store_true")
    args = parser.parse_args()
    if args.shard < 0 or args.shard >= args.shards:
        raise ValueError("Shard index must satisfy 0 <= shard < shards.")
    if args.restarts != 2:
        raise ValueError("Stages 100 and 1000 require two independent ensembles.")

    config_path, runtime_path = Path(args.config), Path(args.runtime)
    config, runtime = load_context(config_path, runtime_path)
    activate_runtime()
    survey_root = Path("runs/ionrad_v3_20260910/gate_f/survey_v39")
    stage_root = survey_root / f"stage_{args.stage}"
    ready_path = survey_root / "READY_FOR_STAGE_100_V39.json"
    prebatch_path = Path(runtime["outputs"]["prebatch_summary"])
    rows_path = stage_root / "rows.csv"
    metadata_path = stage_root / "stage_metadata.json"
    for path in (ready_path, prebatch_path, rows_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required v3.9 stage artifact is absent: {path}")
    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    prebatch = json.loads(prebatch_path.read_text(encoding="utf-8"))
    if (
        ready.get("ready") is not True
        or ready.get("prebatch_summary_sha256") != sha256_file(prebatch_path)
        or prebatch.get("prebatch_validation_passed_for_observed_stages_100_and_1000") is not True
        or ready.get("full_catalog_authorized") is not False
    ):
        raise RuntimeError("The v3.9 pre-batch gate is false or stale.")
    if args.stage == "1000":
        prior_gate = survey_root / "stage_100/STAGE_GATE_PASSED_V39.json"
        prior_sensitivity = survey_root / "stage_100/sensitivity_summary_v39.json"
        if not prior_gate.is_file() or not prior_sensitivity.is_file():
            raise RuntimeError("Stage 100 validation and sensitivity must pass first.")
        if json.loads(prior_gate.read_text(encoding="utf-8")).get("passed") is not True:
            raise RuntimeError("Stage 100 gate is not passed.")
        if json.loads(prior_sensitivity.read_text(encoding="utf-8")).get("small_stage_sensitivity_gate_passed") is not True:
            raise RuntimeError("Stage 100 sensitivity gate is not passed.")

    stage_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if stage_metadata.get("rows_sha256") != sha256_file(rows_path):
        raise RuntimeError("The stage row list differs from its preparation metadata.")
    artifacts = inference_v3.load_artifacts(config, config_path)
    linked = {
        "runtime_v39_manifest_sha256": file_sha256(Path(runtime["runtime_manifest"])),
        "survey_amendment_sha256": sha256_file(Path(runtime["survey_amendment"])),
        "prebatch_summary_sha256": sha256_file(prebatch_path),
        "survey_ready_sha256": sha256_file(ready_path),
        "emulator_metrics_sha256": sha256_file(
            Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"
        ),
        "row_list_sha256": sha256_file(rows_path),
    }
    if args.stage == "1000":
        linked["stage_100_gate_sha256"] = sha256_file(
            survey_root / "stage_100/STAGE_GATE_PASSED_V39.json"
        )
        linked["stage_100_sensitivity_sha256"] = sha256_file(
            survey_root / "stage_100/sensitivity_summary_v39.json"
        )
    metadata = {
        "run_id": config["run_id"],
        "runtime": "v3.9",
        "stage": args.stage,
        "shard": args.shard,
        "shards": args.shards,
        "restarts": args.restarts,
        "base_config_sha256": sha256_file(config_path),
        **linked,
    }
    connection = initialize_database(
        stage_root / f"shard_{args.shard:03d}.sqlite", metadata
    )
    completed_query = "SELECT row_index,status,valid FROM results"
    completed = set()
    for row_index, status, valid in connection.execute(completed_query):
        keep = status == "success"
        if args.retry_failed and status != "success":
            keep = False
        if args.retry_invalid and status == "success" and int(valid) != 1:
            keep = False
        if keep:
            completed.add(int(row_index))
    stage_rows = pd.read_csv(rows_path).iloc[args.shard :: args.shards]
    stage_rows = stage_rows[~stage_rows.row_index.isin(completed)]
    selected_path = Path(config["paths"]["selected_catalog"])
    if sha256_file(selected_path) != config["checksums"]["selected_catalog_sha256"]:
        raise RuntimeError("Observation table checksum failed.")
    observations = pd.read_csv(
        selected_path, usecols=required_columns(artifacts.targets)
    )
    heartbeat = stage_root / f"heartbeat_{args.shard:03d}.json"
    stop_path = stage_root / "STOP_REQUESTED"
    processed = 0
    for item in stage_rows.to_dict(orient="records"):
        if stop_path.exists():
            break
        row_index = int(item["row_index"])
        row = observations.iloc[row_index]
        started = time.perf_counter()
        identity = {
            "row_index": row_index,
            "source_row": int(row.source_row),
            "plate": int(row.plate),
            "mjd": int(row.mjd),
            "fiber": int(row.fiber),
        }
        try:
            result = inference_v3.infer_row(
                row,
                artifacts,
                config,
                int(config["emulator"]["seed"]) + row_index,
                args.restarts,
            )
            samples = np.ascontiguousarray(result.pop("samples"), dtype=np.float32)
            derived = result["derived_source"]
            kl_threshold = float(config["recovery"]["minimum_hardness_kl_nats_to_report"])
            shrinkage_threshold = float(
                config["recovery"]["minimum_hardness_variance_shrinkage_to_report"]
            )
            reportability = {
                value["name"]: bool(
                    value["kl_to_prior_nats"] >= kl_threshold
                    and value["variance_shrinkage"] >= shrinkage_threshold
                )
                for value in derived["information"]
            }
            record = {
                **identity,
                "status": "success",
                "valid": int(result["valid"]),
                "parameter_order_json": json.dumps(result["parameter_names"]),
                "q025_json": json.dumps(result["q025"]),
                "q16_json": json.dumps(result["q16"]),
                "q50_json": json.dumps(result["q50"]),
                "q84_json": json.dumps(result["q84"]),
                "q975_json": json.dumps(result["q975"]),
                "targets_json": json.dumps(result["targets_used"]),
                "diagnostics_json": json.dumps(
                    {
                        "ensembles": result["diagnostics"],
                        "restart_max_median_difference_sigma": result[
                            "restart_max_median_difference_sigma"
                        ],
                        "restart_consistency_passed": result[
                            "restart_consistency_passed"
                        ],
                    }
                ),
                "information_json": json.dumps(result["information"]),
                "derived_source_json": json.dumps(derived),
                "hardness_reportability_json": json.dumps(reportability),
                "hardness_prior_dominated": int(not all(reportability.values())),
                "ppc_chi2": result["posterior_predictive_chi2"],
                "ppc_dof": result["posterior_predictive_dof"],
                "ppc_pvalue": result["posterior_predictive_p_value"],
                "ppc_draws": result["posterior_predictive_draws"],
                "ppc_residual_json": json.dumps(
                    {
                        "names": result["posterior_predictive_residual_names"],
                        "standardized_residuals": result[
                            "posterior_predictive_standardized_residuals"
                        ],
                    }
                ),
                "boundary_fraction_json": json.dumps(result["boundary_fraction"]),
                "elapsed_seconds": time.perf_counter() - started,
                "posterior_dtype": "float32",
                "posterior_shape_json": json.dumps(list(samples.shape)),
                "posterior_zlib": zlib.compress(samples.tobytes(), level=6),
                "failure_reason": "",
            }
        except Exception as error:
            record = {
                **identity,
                "status": "failed",
                "valid": 0,
                "parameter_order_json": json.dumps(config["inference"]["parameter_order"]),
                "q025_json": None,
                "q16_json": None,
                "q50_json": None,
                "q84_json": None,
                "q975_json": None,
                "targets_json": None,
                "diagnostics_json": None,
                "information_json": None,
                "derived_source_json": None,
                "hardness_reportability_json": None,
                "hardness_prior_dominated": 1,
                "ppc_chi2": None,
                "ppc_dof": None,
                "ppc_pvalue": None,
                "ppc_draws": None,
                "ppc_residual_json": None,
                "boundary_fraction_json": None,
                "elapsed_seconds": time.perf_counter() - started,
                "posterior_dtype": None,
                "posterior_shape_json": None,
                "posterior_zlib": None,
                "failure_reason": f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=3)}",
            }
        insert_result(connection, record)
        processed += 1
        atomic_json(
            {
                "shard": args.shard,
                "pid": os.getpid(),
                "last_row_index": row_index,
                "last_status": record["status"],
                "last_valid": bool(record["valid"]),
                "processed_this_session": processed,
                "remaining_this_shard": len(stage_rows) - processed,
                "last_elapsed_seconds": record["elapsed_seconds"],
                "updated_unix": time.time(),
                "stop_requested": stop_path.exists(),
            },
            heartbeat,
        )
        print(
            f"shard={args.shard} row={row_index} status={record['status']} "
            f"valid={record['valid']} elapsed={record['elapsed_seconds']:.1f}s",
            flush=True,
        )
    connection.close()
    atomic_json(
        {
            "shard": args.shard,
            "pid": os.getpid(),
            "session_complete": not stop_path.exists(),
            "processed_this_session": processed,
            "updated_unix": time.time(),
        },
        heartbeat,
    )


if __name__ == "__main__":
    main()
