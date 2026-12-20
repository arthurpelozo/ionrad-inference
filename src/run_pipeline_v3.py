"""Resume the complete fail-closed v3 pipeline after explicit user launch."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from provenance_v3 import atomic_replace


def atomic_state(path, **values):
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    current.update(values)
    current["updated_unix"] = time.time()
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(current, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def run_checked(command, state_path, phase):
    atomic_state(state_path, state="running", phase=phase, command=command)
    completed = subprocess.run(command, check=False)
    if completed.returncode:
        atomic_state(state_path, state="failed", phase=phase, exit_code=completed.returncode)
        raise SystemExit(completed.returncode)
    atomic_state(state_path, state="running", last_completed_phase=phase)


def run_stage(python, config_path, config, stage, shards, state_path, confirmation):
    root = Path(config["paths"]["survey_root"]) / f"stage_{stage}"
    log_root = root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    stop_path = root / "STOP_REQUESTED"
    if stop_path.exists():
        stop_path.unlink()
    restarts = 2 if stage in {"100", "1000"} else 1
    processes, streams = [], []
    atomic_state(state_path, state="running", phase=f"survey_stage_{stage}", active_workers=shards)
    for shard in range(shards):
        stdout = (log_root / f"shard_{shard:03d}.out.log").open("a", encoding="utf-8")
        stderr = (log_root / f"shard_{shard:03d}.err.log").open("a", encoding="utf-8")
        streams.extend((stdout, stderr))
        processes.append(
            subprocess.Popen(
                [python, "src/run_survey_worker_v3.py", "--config", str(config_path), "--stage", stage, "--shard", str(shard), "--shards", str(shards), "--restarts", str(restarts), "--retry-failed", "--confirm-full-run", confirmation],
                stdout=stdout,
                stderr=stderr,
            )
        )
    pid_path = root / "worker_processes.json"
    pid_path.write_text(json.dumps([{"shard": index, "pid": process.pid} for index, process in enumerate(processes)], indent=2), encoding="utf-8")
    exit_codes = [process.wait() for process in processes]
    for stream in streams:
        stream.close()
    if any(exit_codes):
        atomic_state(state_path, state="failed", phase=f"survey_stage_{stage}", worker_exit_codes=exit_codes)
        raise SystemExit(max(exit_codes))
    run_checked([python, "src/validate_stage_v3.py", "--config", str(config_path), "--stage", stage], state_path, f"validate_stage_{stage}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--shards", type=int, default=12)
    parser.add_argument("--confirm-full-run", default="")
    args = parser.parse_args()
    if args.shards < 1:
        raise ValueError("At least one survey shard is required.")
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    expected_confirmation = str(config["inference"]["full_launch_confirmation"])
    if args.confirm_full_run != expected_confirmation:
        raise RuntimeError(
            f"The complete pipeline requires --confirm-full-run {expected_confirmation}."
        )
    run_root = Path(config["paths"]["run_root"])
    run_root.mkdir(parents=True, exist_ok=True)
    state_path = run_root / "PIPELINE_STATE.json"
    python = sys.executable
    atomic_state(state_path, state="running", phase="starting", pid=os.getpid(), config=str(config_path))
    commands = [
        ("preflight", [python, "src/preflight_v3.py", "--config", str(config_path)]),
        ("prepare_grid", [python, "src/production_grid_v3.py", "prepare", "--config", str(config_path)]),
        ("run_grid", [python, "-u", "src/production_grid_v3.py", "run", "--config", str(config_path), "--confirm-full-run", expected_confirmation]),
        ("aggregate_grid", [python, "src/production_grid_v3.py", "aggregate", "--config", str(config_path)]),
        ("validate_observable_domain", [python, "src/validate_grid_domain_v3.py", "--config", str(config_path)]),
        ("train_emulator", [python, "-u", "src/train_emulator_v3.py", "--config", str(config_path)]),
        ("run_sbc", [python, "-u", "src/sbc_v31.py", "run", "--config", str(config_path)]),
        ("summarize_sbc", [python, "src/sbc_v31.py", "summarize", "--config", str(config_path)]),
        ("run_recovery", [python, "-u", "src/synthetic_recovery_v3.py", "run", "--config", str(config_path)]),
        ("run_out_of_family_recovery", [python, "-u", "src/systematic_recovery_v3.py", "run", "--config", str(config_path)]),
        ("summarize_out_of_family_recovery", [python, "src/systematic_recovery_v3.py", "summarize", "--config", str(config_path)]),
        ("prepare_selection_forward", [python, "src/selection_forward_v31.py", "prepare", "--config", str(config_path)]),
        ("run_selection_forward", [python, "-u", "src/selection_forward_v31.py", "run", "--config", str(config_path)]),
        ("summarize_selection_forward", [python, "src/selection_forward_v31.py", "summarize", "--config", str(config_path)]),
        ("summarize_recovery", [python, "src/synthetic_recovery_v3.py", "summarize", "--config", str(config_path)]),
        ("prepare_survey", [python, "src/prepare_survey_v3.py", "--config", str(config_path)]),
    ]
    for phase, command in commands:
        run_checked(command, state_path, phase)
    for stage in ("100", "1000", "10000", "full"):
        run_stage(python, config_path, config, stage, args.shards, state_path, expected_confirmation)
        if stage in {"100", "1000"}:
            run_checked([python, "src/small_stage_sensitivity_v31.py", "run", "--config", str(config_path), "--stage", stage], state_path, f"small_stage_sensitivity_{stage}")
        if stage == "1000":
            run_checked([python, "src/small_stage_sensitivity_v31.py", "consolidate", "--config", str(config_path)], state_path, "consolidate_small_stage_sensitivity")
    run_checked([python, "src/export_survey_v3.py", "--config", str(config_path), "--stage", "full"], state_path, "export_full_catalog")
    atomic_state(state_path, state="complete", phase="complete", active_workers=0)


if __name__ == "__main__":
    main()
