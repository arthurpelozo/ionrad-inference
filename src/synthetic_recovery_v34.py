"""Fast, memory-stable same-family recovery under the accepted v3.4 runtime.

Each recovery case runs in a fresh subprocess.  Several cases may run in
parallel, while every individual posterior retains the frozen v3.3 70,000-step
ceiling and convergence requirements.  The likelihood is evaluated in a
numerically validated batch across walkers.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import psutil
import yaml

import inference_v3
from inference_sampler_v34 import (
    VectorizedFluxPosterior,
    one_ensemble_vectorized,
)
from inference_v2 import TARGET_OBSERVATIONS
from production_grid_v2 import sha256_file
from provenance_v3 import atomic_replace, file_sha256
from run_pipeline_v3 import atomic_state
import sbc_v33
import synthetic_recovery_v3 as frozen


def atomic_json(value: dict | list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def verify_runtime_manifest(path: Path, files: list[str]) -> tuple[bool, dict]:
    if not path.is_file():
        return False, {"missing_runtime_manifest": str(path)}
    value = json.loads(path.read_text(encoding="utf-8"))
    differences = {}
    for name in files:
        item = Path(name)
        actual = file_sha256(item) if item.is_file() else None
        expected = value.get("files", {}).get(name)
        if actual != expected:
            differences[name] = {"expected": expected, "actual": actual}
    extra = sorted(set(value.get("files", {})) - set(files))
    return not differences and not extra, {
        "differences": differences,
        "extra": extra,
    }


def load_context(
    config_path: Path, runtime_path: Path
) -> tuple[dict, dict, Path]:
    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    if Path(runtime["base_config"]) != config_path:
        raise RuntimeError("Runtime amendment points to another base config.")
    sampler_path = Path(runtime["sampler_amendment"])
    config, _, _, _, _ = sbc_v33.load_context(config_path, sampler_path)
    manifest_path = Path(runtime["runtime_manifest"])
    files = list(runtime["frozen_files"])
    ok, detail = verify_runtime_manifest(manifest_path, files)
    if not ok:
        raise RuntimeError(f"v3.4 runtime provenance failed: {detail}")
    diagnostic_path = Path(runtime["vectorization_diagnostic"])
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    if diagnostic.get("accepted_for_use") is not True:
        raise RuntimeError("Vectorized sampler equivalence was not accepted.")
    return config, runtime, manifest_path


def activate_runtime() -> None:
    inference_v3.FluxPosterior = VectorizedFluxPosterior
    inference_v3.one_ensemble = one_ensemble_vectorized


def provenance(
    config: dict,
    config_path: Path,
    runtime_path: Path,
    runtime: dict,
    manifest_path: Path,
) -> dict:
    return {
        "base_config_sha256": sha256_file(config_path),
        "base_code_manifest_sha256": file_sha256(
            Path(config["paths"]["code_manifest"])
        ),
        "sampler_amendment_sha256": sha256_file(
            Path(runtime["sampler_amendment"])
        ),
        "sampler_manifest_sha256": file_sha256(
            Path(runtime["sampler_manifest"])
        ),
        "runtime_amendment_sha256": sha256_file(runtime_path),
        "runtime_manifest_sha256": file_sha256(manifest_path),
        "vectorization_diagnostic_sha256": sha256_file(
            Path(runtime["vectorization_diagnostic"])
        ),
    }


def recovery_cases(config: dict) -> tuple[pd.DataFrame, list[tuple]]:
    grid_path = Path(config["paths"]["grid_root"]) / "production_grid.csv.gz"
    grid = pd.read_csv(grid_path)
    validation = grid[
        (grid.role == "validation")
        & (grid.validation_purpose == "posterior_recovery")
    ]
    rng = np.random.default_rng(int(config["recovery"]["seed"]))
    count = int(config["recovery"]["validation_models"])
    if len(validation) < count:
        raise RuntimeError(
            f"Need {count} reserved validation models; found {len(validation)}."
        )
    selected = validation.iloc[rng.choice(len(validation), count, replace=False)]
    cases = []
    case_id = 0
    for _, grid_row in selected.iterrows():
        for replicate in range(
            int(config["recovery"]["noise_replicates_per_model"])
        ):
            cases.append((case_id, grid_row, replicate))
            case_id += 1
    return grid, cases


def database_metadata(
    config: dict,
    config_path: Path,
    runtime_path: Path,
    runtime: dict,
    manifest_path: Path,
    expected: int,
) -> dict:
    grid_path = Path(config["paths"]["grid_root"]) / "production_grid.csv.gz"
    return {
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": file_sha256(
            Path(config["paths"]["code_manifest"])
        ),
        "grid_sha256": sha256_file(grid_path),
        "emulator_metrics_sha256": sha256_file(
            Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"
        ),
        "expected_cases": expected,
        "v34_runtime": provenance(
            config, config_path, runtime_path, runtime, manifest_path
        ),
        "sampler_backend": "preallocated_vectorized_v34",
        "process_lifetime": "one_case",
    }


def initialize_database(
    config: dict,
    config_path: Path,
    runtime_path: Path,
    runtime: dict,
    manifest_path: Path,
) -> tuple[Path, int]:
    _, cases = recovery_cases(config)
    root = Path(config["paths"]["recovery_root"])
    root.mkdir(parents=True, exist_ok=True)
    database = root / "recovery.sqlite"
    connection = frozen.initialize(
        database,
        database_metadata(
            config,
            config_path,
            runtime_path,
            runtime,
            manifest_path,
            len(cases),
        ),
    )
    connection.close()
    return database, len(cases)


def run_case(case_id: int, config_path: Path, runtime_path: Path) -> None:
    config, runtime, manifest_path = load_context(config_path, runtime_path)
    activate_runtime()
    artifacts = inference_v3.load_artifacts(config, config_path)
    _, cases = recovery_cases(config)
    if case_id < 0 or case_id >= len(cases):
        raise ValueError(f"Invalid same-family case id {case_id}.")
    _, grid_row, replicate = cases[case_id]
    database, _ = initialize_database(
        config, config_path, runtime_path, runtime, manifest_path
    )
    case_root = Path(config["paths"]["recovery_root"]) / "cases_v34"
    case_root.mkdir(parents=True, exist_ok=True)
    case_path = case_root / f"case_{case_id:04d}.json"
    expected_provenance = provenance(
        config, config_path, runtime_path, runtime, manifest_path
    )
    connection = sqlite3.connect(database, timeout=120)
    existing = connection.execute(
        "SELECT status FROM cases WHERE case_id=?", (case_id,)
    ).fetchone()
    reusable_sidecar = False
    if case_path.exists():
        try:
            previous = json.loads(case_path.read_text(encoding="utf-8"))
            reusable_sidecar = (
                previous.get("status") == "success"
                and previous.get("provenance") == expected_provenance
            )
        except (json.JSONDecodeError, OSError):
            reusable_sidecar = False
    if existing and existing[0] == "success" and reusable_sidecar:
        connection.close()
        print(f"case={case_id} already_successful", flush=True)
        return

    case_rng = np.random.default_rng(int(config["recovery"]["seed"]) + case_id)
    low, high = map(float, config["recovery"]["ebv_range"])
    ebv = float(case_rng.uniform(low, high))
    log_amplitude = 2.0
    truth = [float(grid_row[name]) for name in artifacts.features] + [
        ebv,
        log_amplitude,
    ]
    derived_truth = [
        float(grid_row[name])
        for name in config["inference"]["derived_source_outputs"]
    ]
    row = frozen.synthetic_row(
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
        valid = (
            np.isfinite(row[flux_column])
            and np.isfinite(row[error_column])
            and row[error_column] > 0
        )
        usable += int(valid)
        negative += int(valid and row[flux_column] < 0)
    pattern = json.dumps(
        {
            "usable_lines_including_Hbeta": usable + 1,
            "missing_lines": len(artifacts.targets) - usable,
            "negative_numerators": negative,
            "structural_discrepancy_dex": row.attrs.get(
                "structural_discrepancy_dex", []
            ),
        }
    )
    started = time.perf_counter()
    failure = None
    case_record = None
    try:
        result = inference_v3.infer_row(
            row,
            artifacts,
            config,
            int(config["recovery"]["seed"]) + 1000 + case_id,
            1,
        )
        case_record = {
            "schema_version": 1,
            "case_id": case_id,
            "model_id": str(grid_row.model_id),
            "replicate": int(replicate),
            "status": "success",
            "valid": bool(result["valid"]),
            "truth": truth,
            "derived_truth": derived_truth,
            "sampler_diagnostics": result["diagnostics"],
            "restart_max_median_difference_sigma": result[
                "restart_max_median_difference_sigma"
            ],
            "restart_consistency_passed": result[
                "restart_consistency_passed"
            ],
            "provenance": expected_provenance,
        }
        values = (
            case_id,
            grid_row.model_id,
            replicate,
            "success",
            int(result["valid"]),
            json.dumps(truth),
            json.dumps(derived_truth),
            json.dumps(result["q025"]),
            json.dumps(result["q16"]),
            json.dumps(result["q50"]),
            json.dumps(result["q84"]),
            json.dumps(result["q975"]),
            json.dumps(result["information"]),
            json.dumps(result["derived_source"]),
            pattern,
            time.perf_counter() - started,
            "",
        )
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        case_record = {
            "schema_version": 1,
            "case_id": case_id,
            "model_id": str(grid_row.model_id),
            "replicate": int(replicate),
            "status": "failed",
            "valid": False,
            "truth": truth,
            "derived_truth": derived_truth,
            "failure_reason": failure,
            "provenance": expected_provenance,
        }
        values = (
            case_id,
            grid_row.model_id,
            replicate,
            "failed",
            0,
            json.dumps(truth),
            json.dumps(derived_truth),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            pattern,
            time.perf_counter() - started,
            failure,
        )
    connection.execute(
        "INSERT OR REPLACE INTO cases VALUES "
        "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        values,
    )
    connection.commit()
    connection.close()
    case_record["elapsed_seconds"] = float(values[15])
    atomic_json(case_record, case_path)
    print(
        f"case={case_id} model={grid_row.model_id} status={values[3]} "
        f"valid={values[4]} elapsed={values[15]:.1f}s",
        flush=True,
    )
    if failure is not None:
        raise SystemExit(2)


def process_rss_bytes(process: subprocess.Popen) -> int:
    try:
        root = psutil.Process(process.pid)
        values = [root, *root.children(recursive=True)]
        return int(sum(item.memory_info().rss for item in values if item.is_running()))
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0


def orchestrate(
    config_path: Path,
    runtime_path: Path,
    state_path: Path,
    workers: int,
    max_cases: int | None,
) -> None:
    if not 1 <= workers <= 6:
        raise ValueError("workers must be between 1 and 6")
    config, runtime, manifest_path = load_context(config_path, runtime_path)
    database, expected = initialize_database(
        config, config_path, runtime_path, runtime, manifest_path
    )
    connection = sqlite3.connect(database)
    completed = {
        int(value[0])
        for value in connection.execute(
            "SELECT case_id FROM cases WHERE status='success'"
        )
    }
    connection.close()
    queue = [case_id for case_id in range(expected) if case_id not in completed]
    if max_cases is not None:
        queue = queue[:max_cases]
    initial_queue = len(queue)
    root = Path(config["paths"]["recovery_root"])
    logs = root / "logs_v34"
    logs.mkdir(parents=True, exist_ok=True)
    metrics_path = root / "runtime_metrics_v34.json"
    metrics = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else {"schema_version": 1, "cases": {}}
    )
    active = {}
    failures = []
    atomic_state(
        state_path,
        state="running",
        phase="same_family_recovery_v34",
        active_workers=0,
        pending_cases=len(queue),
        completed_cases=len(completed),
        active_case_ids=[],
        pause_reason=None,
    )
    try:
        while queue or active:
            while queue and len(active) < workers:
                case_id = queue.pop(0)
                stdout = (logs / f"case_{case_id:04d}.out.log").open(
                    "a", encoding="utf-8"
                )
                stderr = (logs / f"case_{case_id:04d}.err.log").open(
                    "a", encoding="utf-8"
                )
                command = [
                    sys.executable,
                    "-u",
                    str(Path(__file__)),
                    "run-case",
                    "--case-id",
                    str(case_id),
                    "--config",
                    str(config_path),
                    "--runtime-amendment",
                    str(runtime_path),
                ]
                process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
                active[case_id] = {
                    "process": process,
                    "stdout": stdout,
                    "stderr": stderr,
                    "started": time.time(),
                    "peak_rss_bytes": 0,
                }
            for item in active.values():
                item["peak_rss_bytes"] = max(
                    item["peak_rss_bytes"],
                    process_rss_bytes(item["process"]),
                )
            atomic_state(
                state_path,
                state="running",
                phase="same_family_recovery_v34",
                active_workers=len(active),
                active_case_ids=sorted(active),
                pending_cases=len(queue),
                completed_cases=expected - len(queue) - len(active),
            )
            time.sleep(1.0)
            for case_id, item in list(active.items()):
                returncode = item["process"].poll()
                if returncode is None:
                    continue
                item["stdout"].close()
                item["stderr"].close()
                elapsed = time.time() - item["started"]
                metrics["cases"][str(case_id)] = {
                    "elapsed_wall_seconds": elapsed,
                    "peak_process_tree_rss_bytes": item["peak_rss_bytes"],
                    "returncode": returncode,
                }
                atomic_json(metrics, metrics_path)
                del active[case_id]
                if returncode:
                    failures.append(
                        {"case_id": case_id, "returncode": returncode}
                    )
            if failures:
                for item in active.values():
                    item["process"].terminate()
                    item["process"].wait()
                    item["stdout"].close()
                    item["stderr"].close()
                active.clear()
                atomic_state(
                    state_path,
                    state="failed",
                    phase="same_family_recovery_v34",
                    active_workers=0,
                    failed_cases=failures,
                )
                raise SystemExit(
                    max(value["returncode"] for value in failures)
                )
    except KeyboardInterrupt:
        for item in active.values():
            item["process"].terminate()
            item["process"].wait()
            item["stdout"].close()
            item["stderr"].close()
        atomic_state(
            state_path,
            state="paused",
            phase="same_family_recovery_v34",
            active_workers=0,
        )
        raise

    complete = initial_queue == 0 or max_cases is None
    atomic_state(
        state_path,
        state="ready" if complete else "paused",
        phase=(
            "same_family_recovery_v34_waiting_for_summary"
            if complete
            else "same_family_recovery_v34_pilot_complete"
        ),
        active_workers=0,
        active_case_ids=[],
        pending_cases=max(expected - len(completed) - initial_queue, 0)
        if not complete
        else 0,
        exit_code=0,
    )


def status(config_path: Path, runtime_path: Path) -> dict:
    config, runtime, manifest_path = load_context(config_path, runtime_path)
    database, expected = initialize_database(
        config, config_path, runtime_path, runtime, manifest_path
    )
    connection = sqlite3.connect(database)
    states = dict(
        connection.execute("SELECT status, COUNT(*) FROM cases GROUP BY status")
    )
    valid = int(
        connection.execute(
            "SELECT COUNT(*) FROM cases WHERE status='success' AND valid=1"
        ).fetchone()[0]
    )
    invalid = int(
        connection.execute(
            "SELECT COUNT(*) FROM cases WHERE status='success' AND valid=0"
        ).fetchone()[0]
    )
    elapsed = [
        float(value[0])
        for value in connection.execute(
            "SELECT elapsed_seconds FROM cases WHERE status='success'"
        )
    ]
    connection.close()
    completed = int(sum(states.values()))
    value = {
        "expected": expected,
        "completed": completed,
        "successful": int(states.get("success", 0)),
        "valid": valid,
        "invalid": invalid,
        "failed": int(states.get("failed", 0)),
        "pending": expected - completed,
        "median_case_seconds": float(np.median(elapsed)) if elapsed else None,
    }
    print(json.dumps(value, indent=2))
    return value


def summarize(config_path: Path, runtime_path: Path) -> dict:
    config, runtime, manifest_path = load_context(config_path, runtime_path)
    database, expected = initialize_database(
        config, config_path, runtime_path, runtime, manifest_path
    )
    connection = sqlite3.connect(database, timeout=120)
    base = frozen.summarize(
        connection,
        config,
        Path(config["paths"]["recovery_root"]),
        config_path,
    )
    connection.close()
    parameter_ok = all(
        all(
            item[name]
            for name in (
                "bias_passed",
                "coverage68_passed",
                "coverage95_passed",
            )
        )
        for item in base["parameter_gates"].values()
        if item["required_for_recovery_gate"]
    )
    derived_ok = all(
        all(
            item[name]
            for name in (
                "bias_passed",
                "coverage68_passed",
                "coverage95_passed",
            )
        )
        for item in base["derived_hardness_gates"].values()
        if item["required_for_recovery_gate"]
    )
    passed = bool(
        base["all_sampler_diagnostics_passed"]
        and parameter_ok
        and derived_ok
    )
    summary = {
        "schema_version": 1,
        "same_family_recovery_gate_passed": passed,
        "cases": expected,
        "all_sampler_diagnostics_passed": base[
            "all_sampler_diagnostics_passed"
        ],
        "parameter_gates": base["parameter_gates"],
        "derived_hardness_gates": base["derived_hardness_gates"],
        "v34_runtime_provenance": provenance(
            config, config_path, runtime_path, runtime, manifest_path
        ),
        "database_sha256": sha256_file(database),
    }
    path = (
        Path(config["paths"]["recovery_root"])
        / "same_family_recovery_summary_v34.json"
    )
    atomic_json(summary, path)
    print(json.dumps(summary, indent=2))
    if not passed:
        raise SystemExit(2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=["orchestrate", "run-case", "status", "summarize"],
    )
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument(
        "--runtime-amendment", default="config/runtime_v34.yaml"
    )
    parser.add_argument(
        "--state", default="runs/ionrad_v3_20260910/PIPELINE_STATE.json"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--case-id", type=int)
    args = parser.parse_args()
    config_path = Path(args.config)
    runtime_path = Path(args.runtime_amendment)
    if args.action == "orchestrate":
        orchestrate(
            config_path,
            runtime_path,
            Path(args.state),
            args.workers,
            args.max_cases,
        )
    elif args.action == "run-case":
        if args.case_id is None:
            parser.error("run-case requires --case-id")
        run_case(args.case_id, config_path, runtime_path)
    elif args.action == "status":
        status(config_path, runtime_path)
    else:
        summarize(config_path, runtime_path)


if __name__ == "__main__":
    main()
