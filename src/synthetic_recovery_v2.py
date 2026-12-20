"""Run resumable off-design synthetic posterior-recovery tests for Gate D."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inference_v2 import (
    TARGET_OBSERVATIONS,
    ccm89_k,
    infer_row,
    load_artifacts,
    load_config,
    sha256_file,
)


def initialize(path: Path, metadata: dict) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cases (
            case_id INTEGER PRIMARY KEY,
            model_id TEXT NOT NULL,
            replicate INTEGER NOT NULL,
            status TEXT NOT NULL,
            valid INTEGER NOT NULL,
            truth_json TEXT NOT NULL,
            q025_json TEXT,
            q16_json TEXT,
            q50_json TEXT,
            q84_json TEXT,
            q975_json TEXT,
            observation_pattern_json TEXT NOT NULL,
            elapsed_seconds REAL NOT NULL,
            failure_reason TEXT
        )
        """
    )
    encoded = {key: json.dumps(value, sort_keys=True) for key, value in metadata.items()}
    existing = dict(connection.execute("SELECT key, value FROM metadata"))
    if existing and existing != encoded:
        raise RuntimeError("Recovery database metadata differs from this run.")
    connection.executemany(
        "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", encoded.items()
    )
    connection.commit()
    return connection


def synthetic_row(grid_row, targets: list[str], ebv: float, config: dict, rng) -> pd.Series:
    recovery = config["recovery"]
    hb_true = 100.0
    hb_sigma = hb_true / float(recovery["hbeta_signal_to_noise"])
    hb_observed = rng.normal(hb_true, hb_sigma)
    values = {"Hb_flux": hb_observed, "Hb_err": hb_sigma, "plate": 0, "fiber": 0}
    k_hb = float(ccm89_k(np.array([4861.32]))[0])
    for target in targets:
        flux_column, error_column, wavelength = TARGET_OBSERVATIONS[target]
        intrinsic_ratio = 10.0 ** float(grid_row[target])
        attenuation = 10.0 ** (-0.4 * ebv * (float(ccm89_k(np.array([wavelength]))[0]) - k_hb))
        true_flux = hb_true * intrinsic_ratio * attenuation
        sigma = max(
            float(recovery["numerator_fractional_error"]) * abs(true_flux),
            float(recovery["numerator_noise_floor_relative_to_hbeta"]) * hb_true,
        )
        values[flux_column] = rng.normal(true_flux, sigma)
        values[error_column] = sigma
    missing = rng.random(len(targets)) < float(recovery["missing_line_probability"])
    maximum_missing = len(targets) - int(config["inference"]["minimum_usable_ratios"])
    if int(missing.sum()) > maximum_missing:
        missing_indices = np.flatnonzero(missing)
        missing[missing_indices[maximum_missing:]] = False
    for target, omit in zip(targets, missing):
        if omit:
            flux_column, error_column, _ = TARGET_OBSERVATIONS[target]
            values[flux_column] = np.nan
            values[error_column] = np.nan
    return pd.Series(values)


def summarize(connection: sqlite3.Connection, config: dict, root: Path, config_path: Path) -> dict:
    survey_root = Path(config["paths"]["survey_root"])
    survey_root.mkdir(parents=True, exist_ok=True)
    ready_path = survey_root / "READY_FOR_SURVEY.json"
    if ready_path.exists():
        ready_path.unlink()
    rows = pd.read_sql_query("SELECT * FROM cases ORDER BY case_id", connection)
    expected = int(config["recovery"]["validation_models"]) * int(
        config["recovery"]["noise_replicates_per_model"]
    )
    if len(rows) != expected or (rows["status"] != "success").any():
        raise RuntimeError(
            f"Recovery is incomplete: {len(rows)}/{expected} cases, "
            f"failures={int((rows['status'] != 'success').sum())}."
        )
    parameter_order = list(config["inference"]["parameter_order"])
    truth = np.asarray([json.loads(value) for value in rows["truth_json"]], dtype=float)
    q025 = np.asarray([json.loads(value) for value in rows["q025_json"]], dtype=float)
    q16 = np.asarray([json.loads(value) for value in rows["q16_json"]], dtype=float)
    q50 = np.asarray([json.loads(value) for value in rows["q50_json"]], dtype=float)
    q84 = np.asarray([json.loads(value) for value in rows["q84_json"]], dtype=float)
    q975 = np.asarray([json.loads(value) for value in rows["q975_json"]], dtype=float)
    patterns = [json.loads(value) for value in rows["observation_pattern_json"]]
    bias = np.median(q50 - truth, axis=0)
    coverage68 = np.mean((truth >= q16) & (truth <= q84), axis=0)
    coverage95 = np.mean((truth >= q025) & (truth <= q975), axis=0)
    maximum_bias = config["recovery"]["maximum_absolute_median_bias"]
    lower68, upper68 = map(float, config["recovery"]["coverage68_bounds"])
    lower95, upper95 = map(float, config["recovery"]["coverage95_bounds"])
    gates = {}
    for index, name in enumerate(parameter_order):
        gates[name] = {
            "median_bias": float(bias[index]),
            "maximum_absolute_median_bias": float(maximum_bias[name]),
            "coverage68": float(coverage68[index]),
            "coverage95": float(coverage95[index]),
            "bias_passed": abs(bias[index]) <= float(maximum_bias[name]),
            "coverage68_passed": lower68 <= coverage68[index] <= upper68,
            "coverage95_passed": lower95 <= coverage95[index] <= upper95,
        }
    dust_summary_path = Path(config["dust_sensitivity"]["root"]) / "dust_depletion_summary.json"
    dust_parameter_path = Path(config["dust_sensitivity"]["parameter_root"]) / "dust_parameter_summary.json"
    dust_summary = (
        json.loads(dust_summary_path.read_text(encoding="utf-8"))
        if dust_summary_path.exists()
        else {}
    )
    dust_gate_passed = bool(
        dust_summary.get("all_models_successful") is True
        and dust_summary.get("config_sha256") == sha256_file(config_path)
    )
    dust_parameter_summary = (
        json.loads(dust_parameter_path.read_text(encoding="utf-8"))
        if dust_parameter_path.exists()
        else {}
    )
    dust_parameter_gate_passed = bool(
        dust_parameter_summary.get("dust_parameter_sensitivity_complete") is True
        and dust_parameter_summary.get("config_sha256") == sha256_file(config_path)
        and dust_parameter_summary.get("emulator_metrics_sha256")
        == sha256_file(Path(config["paths"]["emulator_root"]) / "emulator_metrics.json")
    )
    recovery_passed = bool(
        rows["valid"].astype(bool).all()
        and dust_gate_passed
        and dust_parameter_gate_passed
        and all(
            item["bias_passed"]
            and item["coverage68_passed"]
            and item["coverage95_passed"]
            for item in gates.values()
        )
    )
    # Force WAL content into the main database before its provenance hash is taken.
    connection.commit()
    connection.execute("PRAGMA wal_checkpoint(FULL)")
    summary = {
        "recovery_gate_passed": recovery_passed,
        "cases": expected,
        "all_sampler_diagnostics_passed": bool(rows["valid"].astype(bool).all()),
        "observation_patterns": {
            "cases_with_negative_numerators": int(sum(value["negative_numerators"] > 0 for value in patterns)),
            "cases_with_missing_lines": int(sum(value["missing_lines"] > 0 for value in patterns)),
            "total_negative_numerators": int(sum(value["negative_numerators"] for value in patterns)),
            "total_missing_lines": int(sum(value["missing_lines"] for value in patterns)),
        },
        "dust_depletion_sensitivity_gate_passed": dust_gate_passed,
        "dust_depletion_summary_sha256": (
            sha256_file(dust_summary_path) if dust_summary_path.exists() else None
        ),
        "dust_parameter_sensitivity_gate_passed": dust_parameter_gate_passed,
        "dust_parameter_summary_sha256": (
            sha256_file(dust_parameter_path) if dust_parameter_path.exists() else None
        ),
        "parameter_gates": gates,
        "database_sha256": sha256_file(root / "recovery.sqlite"),
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": sha256_file(Path(config["paths"]["code_manifest"])),
        "emulator_metrics_sha256": sha256_file(
            Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"
        ),
    }
    (root / "recovery_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if recovery_passed:
        ready = {
            "ready": True,
            "config_sha256": sha256_file(config_path),
            "emulator_metrics_sha256": summary["emulator_metrics_sha256"],
            "recovery_summary_sha256": sha256_file(root / "recovery_summary.json"),
            "dust_depletion_summary_sha256": summary["dust_depletion_summary_sha256"],
            "dust_parameter_summary_sha256": summary["dust_parameter_summary_sha256"],
            "note": "This authorizes staged survey tests, not publication of results.",
        }
        temporary = survey_root / "READY_FOR_SURVEY.json.tmp"
        temporary.write_text(json.dumps(ready, indent=2), encoding="utf-8")
        os.replace(temporary, ready_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "status", "summarize"])
    parser.add_argument("--config", default="config/galaxy.yaml")
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    artifacts = load_artifacts(config, config_path)
    root = Path(config["paths"]["recovery_root"])
    root.mkdir(parents=True, exist_ok=True)
    grid_path = Path(config["paths"]["grid_root"]) / "production_grid.csv.gz"
    grid = pd.read_csv(grid_path)
    validation = grid[
        (grid["role"] == "validation")
        & (grid["validation_purpose"] == "posterior_recovery")
    ].copy()
    rng = np.random.default_rng(int(config["recovery"]["seed"]))
    count = int(config["recovery"]["validation_models"])
    if len(validation) < count:
        raise RuntimeError(f"Need {count} validation models, found {len(validation)}.")
    selected = validation.iloc[rng.choice(len(validation), size=count, replace=False)]
    cases = []
    case_id = 0
    for _, grid_row in selected.iterrows():
        for replicate in range(int(config["recovery"]["noise_replicates_per_model"])):
            cases.append((case_id, grid_row, replicate))
            case_id += 1
    metadata = {
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": sha256_file(Path(config["paths"]["code_manifest"])),
        "grid_sha256": sha256_file(grid_path),
        "emulator_metrics_sha256": sha256_file(
            Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"
        ),
        "expected_cases": len(cases),
    }
    connection = initialize(root / "recovery.sqlite", metadata)
    existing = {int(value[0]) for value in connection.execute("SELECT case_id FROM cases")}
    if args.action == "status":
        states = dict(connection.execute("SELECT status, COUNT(*) FROM cases GROUP BY status"))
        print(json.dumps({"expected": len(cases), "completed": len(existing), "states": states}, indent=2))
        connection.close()
        return
    if args.action == "summarize":
        result = summarize(connection, config, root, config_path)
        connection.close()
        print(json.dumps(result, indent=2))
        if not result["recovery_gate_passed"]:
            raise SystemExit(2)
        return

    pending = [value for value in cases if value[0] not in existing]
    if args.max_cases is not None:
        pending = pending[: args.max_cases]
    ebv_low, ebv_high = map(float, config["recovery"]["ebv_range"])
    for case_id, grid_row, replicate in pending:
        case_rng = np.random.default_rng(int(config["recovery"]["seed"]) + case_id)
        ebv = float(case_rng.uniform(ebv_low, ebv_high))
        truth = [float(grid_row[name]) for name in artifacts.features] + [ebv]
        row = synthetic_row(grid_row, artifacts.targets, ebv, config, case_rng)
        usable = []
        negative = 0
        for target in artifacts.targets:
            flux_column, error_column, _ = TARGET_OBSERVATIONS[target]
            is_usable = bool(
                np.isfinite(row[flux_column])
                and np.isfinite(row[error_column])
                and row[error_column] > 0
            )
            usable.append(is_usable)
            negative += int(is_usable and row[flux_column] < 0)
        pattern = json.dumps(
            {
                "usable_ratios": int(sum(usable)),
                "missing_lines": int(len(usable) - sum(usable)),
                "negative_numerators": negative,
            }
        )
        started = time.perf_counter()
        try:
            result = infer_row(
                row,
                artifacts,
                config,
                seed=int(config["recovery"]["seed"]) + 1000 + case_id,
                restarts=1,
            )
            values = (
                case_id,
                grid_row["model_id"],
                replicate,
                "success",
                int(result["valid"]),
                json.dumps(truth),
                json.dumps(result["q025"]),
                json.dumps(result["q16"]),
                json.dumps(result["q50"]),
                json.dumps(result["q84"]),
                json.dumps(result["q975"]),
                pattern,
                time.perf_counter() - started,
                "",
            )
        except Exception as error:
            values = (
                case_id,
                grid_row["model_id"],
                replicate,
                "failed",
                0,
                json.dumps(truth),
                None,
                None,
                None,
                None,
                None,
                pattern,
                time.perf_counter() - started,
                f"{type(error).__name__}: {error}",
            )
        connection.execute(
            """
            INSERT OR REPLACE INTO cases(
                case_id, model_id, replicate, status, valid, truth_json,
                q025_json, q16_json, q50_json, q84_json, q975_json,
                observation_pattern_json,
                elapsed_seconds, failure_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )
        connection.commit()
        print(
            f"case={case_id} model={grid_row['model_id']} status={values[3]} "
            f"valid={values[4]} elapsed={values[12]:.1f}s",
            flush=True,
        )
    connection.close()


if __name__ == "__main__":
    main()
