"""Resumable IonRad v2 survey worker with one transactional SQLite shard."""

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

from inference_v2 import (
    TARGET_OBSERVATIONS,
    infer_row,
    load_artifacts,
    load_config,
    sha256_file,
)


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def initialize_database(path: Path, metadata: dict) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS run_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS results (
            row_index INTEGER PRIMARY KEY,
            source_row INTEGER NOT NULL,
            plate INTEGER,
            fiber INTEGER,
            status TEXT NOT NULL,
            valid INTEGER NOT NULL,
            parameter_order_json TEXT NOT NULL,
            q025_json TEXT,
            q16_json TEXT,
            q50_json TEXT,
            q84_json TEXT,
            q975_json TEXT,
            targets_json TEXT,
            diagnostics_json TEXT,
            ppc_chi2 REAL,
            ppc_dof INTEGER,
            boundary_fraction_json TEXT,
            elapsed_seconds REAL NOT NULL,
            posterior_dtype TEXT,
            posterior_shape_json TEXT,
            posterior_zlib BLOB,
            failure_reason TEXT,
            completed_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    existing = dict(connection.execute("SELECT key, value FROM run_metadata"))
    encoded = {key: json.dumps(value, sort_keys=True) for key, value in metadata.items()}
    if existing and existing != encoded:
        raise RuntimeError("Shard metadata differs from the requested run; use a new stage directory.")
    connection.executemany(
        "INSERT OR REPLACE INTO run_metadata(key, value) VALUES (?, ?)",
        encoded.items(),
    )
    connection.commit()
    return connection


def insert_result(connection: sqlite3.Connection, record: dict) -> None:
    columns = list(record)
    placeholders = ",".join("?" for _ in columns)
    connection.execute(
        f"INSERT OR REPLACE INTO results ({','.join(columns)}) VALUES ({placeholders})",
        [record[name] for name in columns],
    )
    connection.commit()


def required_columns(targets: list[str]) -> list[str]:
    columns = {"plate", "fiber", "Hb_flux", "Hb_err"}
    for target in targets:
        flux, error, _ = TARGET_OBSERVATIONS[target]
        columns.update([flux, error])
    return sorted(columns)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy.yaml")
    parser.add_argument("--stage", required=True, help="100, 1000, 10000, or full")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--restarts", type=int, default=1)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.shard < 0 or args.shard >= args.shards:
        raise ValueError("Shard index must satisfy 0 <= shard < shards.")

    config_path = Path(args.config)
    config = load_config(config_path)
    survey_root = Path(config["paths"]["survey_root"])
    stage_name = f"stage_{args.stage}"
    stage_root = survey_root / stage_name
    ready_path = survey_root / "READY_FOR_SURVEY.json"
    rows_path = stage_root / "rows.csv"
    if not ready_path.exists():
        raise RuntimeError("READY_FOR_SURVEY.json is absent; Gates B--D have not passed.")
    if not rows_path.exists():
        raise FileNotFoundError("Stage row list is absent; run prepare_survey_v2.py first.")
    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    if ready.get("ready") is not True or ready.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError("Survey-ready gate is false or belongs to a different configuration.")
    linked_artifacts = {
        "emulator_metrics_sha256": Path(config["paths"]["emulator_root"]) / "emulator_metrics.json",
        "recovery_summary_sha256": Path(config["paths"]["recovery_root"]) / "recovery_summary.json",
        "dust_depletion_summary_sha256": Path(config["dust_sensitivity"]["root"]) / "dust_depletion_summary.json",
        "dust_parameter_summary_sha256": Path(config["dust_sensitivity"]["parameter_root"]) / "dust_parameter_summary.json",
    }
    for hash_name, artifact_path in linked_artifacts.items():
        if not artifact_path.exists() or ready.get(hash_name) != sha256_file(artifact_path):
            raise RuntimeError(f"Survey-ready linked artifact failed: {artifact_path}")

    artifacts = load_artifacts(config, config_path)
    metadata = {
        "run_id": config["run_id"],
        "stage": args.stage,
        "shard": args.shard,
        "shards": args.shards,
        "restarts": args.restarts,
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": sha256_file(Path(config["paths"]["code_manifest"])),
        "emulator_metrics_sha256": sha256_file(
            Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"
        ),
        "recovery_summary_sha256": sha256_file(
            Path(config["paths"]["recovery_root"]) / "recovery_summary.json"
        ),
        "dust_depletion_summary_sha256": sha256_file(
            Path(config["dust_sensitivity"]["root"]) / "dust_depletion_summary.json"
        ),
        "dust_parameter_summary_sha256": sha256_file(
            Path(config["dust_sensitivity"]["parameter_root"]) / "dust_parameter_summary.json"
        ),
        "survey_ready_sha256": sha256_file(ready_path),
        "row_list_sha256": sha256_file(rows_path),
    }
    stage_root.mkdir(parents=True, exist_ok=True)
    database_path = stage_root / f"shard_{args.shard:03d}.sqlite"
    connection = initialize_database(database_path, metadata)
    completed = {
        int(value[0])
        for value in connection.execute(
            "SELECT row_index FROM results" + (" WHERE status='success'" if args.retry_failed else "")
        )
    }

    stage_rows = pd.read_csv(rows_path)
    stage_rows = stage_rows.iloc[args.shard :: args.shards]
    stage_rows = stage_rows[~stage_rows["row_index"].isin(completed)]
    selected_path = Path(config["paths"]["selected_catalog"])
    if sha256_file(selected_path) != config["checksums"]["selected_catalog_sha256"]:
        raise RuntimeError("Selected observation table checksum failed.")
    observations = pd.read_csv(selected_path, usecols=required_columns(artifacts.targets))
    identities = pd.read_csv(config["paths"]["selected_rows"], usecols=["source_row", "plate", "fiber"])
    if len(observations) != len(identities):
        raise RuntimeError("Observation and source-row ledgers have different lengths.")
    if not (
        observations["plate"].to_numpy() == identities["plate"].to_numpy()
    ).all() or not (
        observations["fiber"].to_numpy() == identities["fiber"].to_numpy()
    ).all():
        raise RuntimeError("Observation-to-ledger identity check failed.")

    heartbeat_path = stage_root / f"heartbeat_{args.shard:03d}.json"
    stop_path = stage_root / "STOP_REQUESTED"
    processed_this_session = 0
    for item in stage_rows.to_dict(orient="records"):
        if stop_path.exists():
            break
        row_index = int(item["row_index"])
        source_row = int(identities.iloc[row_index]["source_row"])
        row = observations.iloc[row_index]
        started = time.perf_counter()
        try:
            result = infer_row(
                row,
                artifacts,
                config,
                seed=int(config["emulator"]["seed"]) + row_index,
                restarts=args.restarts,
            )
            samples = np.ascontiguousarray(result.pop("samples"), dtype=np.float32)
            record = {
                "row_index": row_index,
                "source_row": source_row,
                "plate": int(row["plate"]),
                "fiber": int(row["fiber"]),
                "status": "success",
                "valid": int(result["valid"]),
                "parameter_order_json": json.dumps(config["inference"]["parameter_order"]),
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
                "ppc_chi2": result["posterior_predictive_chi2"],
                "ppc_dof": result["posterior_predictive_dof"],
                "boundary_fraction_json": json.dumps(result["boundary_fraction"]),
                "elapsed_seconds": time.perf_counter() - started,
                "posterior_dtype": "float32",
                "posterior_shape_json": json.dumps(list(samples.shape)),
                "posterior_zlib": zlib.compress(samples.tobytes(), level=6),
                "failure_reason": "",
            }
        except Exception as error:
            record = {
                "row_index": row_index,
                "source_row": source_row,
                "plate": int(row["plate"]),
                "fiber": int(row["fiber"]),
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
                "ppc_chi2": None,
                "ppc_dof": None,
                "boundary_fraction_json": None,
                "elapsed_seconds": time.perf_counter() - started,
                "posterior_dtype": None,
                "posterior_shape_json": None,
                "posterior_zlib": None,
                "failure_reason": f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=3)}",
            }
        insert_result(connection, record)
        processed_this_session += 1
        atomic_json(
            {
                "shard": args.shard,
                "pid": os.getpid(),
                "last_row_index": row_index,
                "last_status": record["status"],
                "processed_this_session": processed_this_session,
                "remaining_this_shard": int(len(stage_rows) - processed_this_session),
                "last_elapsed_seconds": record["elapsed_seconds"],
                "updated_unix": time.time(),
                "stop_requested": stop_path.exists(),
            },
            heartbeat_path,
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
            "processed_this_session": processed_this_session,
            "updated_unix": time.time(),
        },
        heartbeat_path,
    )


if __name__ == "__main__":
    main()
