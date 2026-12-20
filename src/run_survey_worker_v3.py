"""Resumable raw-flux IonRad v3 survey worker using transactional shards."""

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
import yaml

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import infer_row, load_artifacts, sha256_file
from provenance_v3 import atomic_replace, file_sha256, verify_manifest


def atomic_json(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def initialize_database(path, metadata):
    connection = sqlite3.connect(path, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("CREATE TABLE IF NOT EXISTS run_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS results (
        row_index INTEGER PRIMARY KEY, source_row INTEGER NOT NULL, plate INTEGER, mjd INTEGER,
        fiber INTEGER, status TEXT NOT NULL, valid INTEGER NOT NULL,
        parameter_order_json TEXT NOT NULL, q025_json TEXT, q16_json TEXT, q50_json TEXT,
        q84_json TEXT, q975_json TEXT, targets_json TEXT, diagnostics_json TEXT,
        information_json TEXT, derived_source_json TEXT, hardness_reportability_json TEXT,
        hardness_prior_dominated INTEGER, ppc_chi2 REAL, ppc_dof INTEGER,
        ppc_pvalue REAL, ppc_draws INTEGER, ppc_residual_json TEXT, boundary_fraction_json TEXT, elapsed_seconds REAL NOT NULL, posterior_dtype TEXT,
        posterior_shape_json TEXT, posterior_zlib BLOB, failure_reason TEXT,
        completed_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"""
    )
    existing = dict(connection.execute("SELECT key, value FROM run_metadata"))
    encoded = {key: json.dumps(value, sort_keys=True) for key, value in metadata.items()}
    if existing and existing != encoded:
        raise RuntimeError("Shard metadata differs from this frozen run; use a new stage directory.")
    connection.executemany("INSERT OR REPLACE INTO run_metadata(key, value) VALUES (?, ?)", encoded.items())
    connection.commit()
    return connection


def insert_result(connection, record):
    columns = list(record)
    connection.execute(
        f"INSERT OR REPLACE INTO results ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
        [record[name] for name in columns],
    )
    connection.commit()


def required_columns(targets):
    columns = {"source_row", "plate", "mjd", "fiber", "Hb_flux", "Hb_err"}
    for target in targets:
        flux, error, _ = TARGET_OBSERVATIONS[target]
        columns.update((flux, error))
    return sorted(columns)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--stage", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--restarts", type=int, default=1)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--confirm-full-run", default="")
    args = parser.parse_args()
    if args.shard < 0 or args.shard >= args.shards:
        raise ValueError("Shard index must satisfy 0 <= shard < shards.")
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.stage == "full" and args.confirm_full_run != str(config["inference"]["full_launch_confirmation"]):
        raise RuntimeError("The full survey stage requires the configured literal launch confirmation.")
    code_path = Path(config["paths"]["code_manifest"])
    ok, detail = verify_manifest(code_path)
    if not ok:
        raise RuntimeError(f"Code-freeze gate failed: {detail}")
    survey_root = Path(config["paths"]["survey_root"])
    stage_root = survey_root / f"stage_{args.stage}"
    ready_path, rows_path = survey_root / "READY_FOR_SURVEY.json", stage_root / "rows.csv"
    if not ready_path.exists() or not rows_path.exists():
        raise RuntimeError("Survey-ready marker or stage row list is absent.")
    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    if ready.get("ready") is not True or ready.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError("Survey-ready gate is false or stale.")
    linked = {
        "emulator_metrics_sha256": Path(config["paths"]["emulator_root"]) / "emulator_metrics.json",
        "recovery_summary_sha256": Path(config["paths"]["recovery_root"]) / "recovery_summary.json",
        "out_of_family_recovery_summary_sha256": Path(config["paths"]["recovery_root"]) / "out_of_family/systematic_recovery_summary.json",
        "sbc_summary_sha256": Path(config["paths"]["sbc_summary"]),
        "selection_forward_summary_sha256": Path(config["paths"]["selection_forward_summary"]),
    }
    if args.stage == "1000":
        linked["previous_sensitivity_100_sha256"] = survey_root / "stage_100/sensitivity_summary.json"
    if args.stage in {"10000", "full"}:
        linked["small_stage_sensitivity_summary_sha256"] = Path(config["paths"]["small_stage_sensitivity_summary"])
    for key, path in linked.items():
        if not path.exists() or ready.get(key) != sha256_file(path):
            if key in {"previous_sensitivity_100_sha256", "small_stage_sensitivity_summary_sha256"}:
                value = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
                passed = value.get("small_stage_sensitivity_gate_passed") is True
                if not passed:
                    raise RuntimeError(f"Required small-stage sensitivity gate failed or is absent: {path}")
            else:
                raise RuntimeError(f"Survey-ready linked artifact failed: {path}")
    artifacts = load_artifacts(config, config_path)
    metadata = {
        "run_id": config["run_id"], "stage": args.stage, "shard": args.shard, "shards": args.shards,
        "restarts": args.restarts, "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": file_sha256(code_path),
        "emulator_metrics_sha256": sha256_file(linked["emulator_metrics_sha256"]),
        "recovery_summary_sha256": sha256_file(linked["recovery_summary_sha256"]),
        "out_of_family_recovery_summary_sha256": sha256_file(linked["out_of_family_recovery_summary_sha256"]),
        "sbc_summary_sha256": sha256_file(linked["sbc_summary_sha256"]),
        "selection_forward_summary_sha256": sha256_file(linked["selection_forward_summary_sha256"]),
        "survey_ready_sha256": sha256_file(ready_path), "row_list_sha256": sha256_file(rows_path),
    }
    for key in ("previous_sensitivity_100_sha256", "small_stage_sensitivity_summary_sha256"):
        if key in linked:
            metadata[key] = sha256_file(linked[key])
    stage_root.mkdir(parents=True, exist_ok=True)
    connection = initialize_database(stage_root / f"shard_{args.shard:03d}.sqlite", metadata)
    query = "SELECT row_index FROM results" + (" WHERE status='success'" if args.retry_failed else "")
    completed = {int(value[0]) for value in connection.execute(query)}
    stage_rows = pd.read_csv(rows_path).iloc[args.shard :: args.shards]
    stage_rows = stage_rows[~stage_rows.row_index.isin(completed)]
    selected_path = Path(config["paths"]["selected_catalog"])
    if sha256_file(selected_path) != config["checksums"]["selected_catalog_sha256"]:
        raise RuntimeError("Observation table checksum failed.")
    observations = pd.read_csv(selected_path, usecols=required_columns(artifacts.targets))
    heartbeat, stop_path = stage_root / f"heartbeat_{args.shard:03d}.json", stage_root / "STOP_REQUESTED"
    processed = 0
    for item in stage_rows.to_dict(orient="records"):
        if stop_path.exists():
            break
        row_index = int(item["row_index"])
        row = observations.iloc[row_index]
        started = time.perf_counter()
        identity = {"row_index": row_index, "source_row": int(row.source_row), "plate": int(row.plate), "mjd": int(row.mjd), "fiber": int(row.fiber)}
        try:
            result = infer_row(row, artifacts, config, int(config["emulator"]["seed"]) + row_index, args.restarts)
            samples = np.ascontiguousarray(result.pop("samples"), dtype=np.float32)
            information = result["information"]
            names = result["parameter_names"]
            derived_source = result["derived_source"]
            kl_threshold = float(config["recovery"]["minimum_hardness_kl_nats_to_report"])
            shrinkage_threshold = float(
                config["recovery"]["minimum_hardness_variance_shrinkage_to_report"]
            )
            reportability = {
                value["name"]: bool(
                    value["kl_to_prior_nats"] >= kl_threshold
                    and value["variance_shrinkage"] >= shrinkage_threshold
                )
                for value in derived_source["information"]
            }
            record = {
                **identity, "status": "success", "valid": int(result["valid"]),
                "parameter_order_json": json.dumps(names), "q025_json": json.dumps(result["q025"]),
                "q16_json": json.dumps(result["q16"]), "q50_json": json.dumps(result["q50"]),
                "q84_json": json.dumps(result["q84"]), "q975_json": json.dumps(result["q975"]),
                "targets_json": json.dumps(result["targets_used"]),
                "diagnostics_json": json.dumps({"ensembles": result["diagnostics"], "restart_max_median_difference_sigma": result["restart_max_median_difference_sigma"], "restart_consistency_passed": result["restart_consistency_passed"]}),
                "information_json": json.dumps(information),
                "derived_source_json": json.dumps(derived_source),
                "hardness_reportability_json": json.dumps(reportability),
                "hardness_prior_dominated": int(not all(reportability.values())),
                "ppc_chi2": result["posterior_predictive_chi2"], "ppc_dof": result["posterior_predictive_dof"],
                "ppc_pvalue": result["posterior_predictive_p_value"], "ppc_draws": result["posterior_predictive_draws"],
                "ppc_residual_json": json.dumps({
                    "names": result["posterior_predictive_residual_names"],
                    "standardized_residuals": result["posterior_predictive_standardized_residuals"],
                }),
                "boundary_fraction_json": json.dumps(result["boundary_fraction"]), "elapsed_seconds": time.perf_counter() - started,
                "posterior_dtype": "float32", "posterior_shape_json": json.dumps(list(samples.shape)),
                "posterior_zlib": zlib.compress(samples.tobytes(), level=6), "failure_reason": "",
            }
        except Exception as error:
            record = {
                **identity, "status": "failed", "valid": 0, "parameter_order_json": json.dumps(config["inference"]["parameter_order"]),
                "q025_json": None, "q16_json": None, "q50_json": None, "q84_json": None, "q975_json": None,
                "targets_json": None, "diagnostics_json": None, "information_json": None,
                "derived_source_json": None, "hardness_reportability_json": None,
                "hardness_prior_dominated": 1,
                "ppc_chi2": None, "ppc_dof": None, "ppc_pvalue": None, "ppc_draws": None, "ppc_residual_json": None, "boundary_fraction_json": None,
                "elapsed_seconds": time.perf_counter() - started, "posterior_dtype": None,
                "posterior_shape_json": None, "posterior_zlib": None,
                "failure_reason": f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=3)}",
            }
        insert_result(connection, record)
        processed += 1
        atomic_json({"shard": args.shard, "pid": os.getpid(), "last_row_index": row_index, "last_status": record["status"], "processed_this_session": processed, "remaining_this_shard": len(stage_rows) - processed, "last_elapsed_seconds": record["elapsed_seconds"], "updated_unix": time.time(), "stop_requested": stop_path.exists()}, heartbeat)
        print(f"shard={args.shard} row={row_index} status={record['status']} valid={record['valid']} elapsed={record['elapsed_seconds']:.1f}s", flush=True)
    connection.close()
    atomic_json({"shard": args.shard, "pid": os.getpid(), "session_complete": not stop_path.exists(), "processed_this_session": processed, "updated_unix": time.time()}, heartbeat)


if __name__ == "__main__":
    main()
