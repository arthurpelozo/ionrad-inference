"""Resume the frozen v3.1 pipeline after the completed grid using its v3.2 domain amendment.

The original grid and code freeze remain intact.  This launcher begins at the
post-grid gate, never reruns CLOUDY, and adds line-specific checks after the
100- and 1000-object stages before the large survey can proceed.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import yaml

from provenance_v3 import verify_manifest
from run_pipeline_v3 import atomic_state, run_checked, run_stage
from validate_grid_domain_v32 import verify_amendment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amendment", default="config/observable_domain_v32.yaml")
    parser.add_argument("--shards", type=int, default=12)
    parser.add_argument("--confirm-full-run", default="")
    args = parser.parse_args()
    if args.shards < 1:
        raise ValueError("At least one shard is required.")
    amendment_path = Path(args.amendment)
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    config_path = Path(amendment["base_config"])
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    expected = str(config["inference"]["full_launch_confirmation"])
    if args.confirm_full_run != expected:
        raise RuntimeError(f"Explicit --confirm-full-run {expected} is required.")
    base_ok, base_detail = verify_manifest(Path(config["paths"]["code_manifest"]))
    amendment_ok, amendment_detail = verify_amendment(Path(amendment["amendment_manifest"]))
    if not base_ok or not amendment_ok:
        raise RuntimeError(f"Frozen-code provenance failed: {base_detail}; {amendment_detail}")
    python = sys.executable
    state_path = Path(config["paths"]["run_root"]) / "PIPELINE_STATE.json"
    atomic_state(state_path, state="running", phase="post_grid_v32_starting", pid=os.getpid(), config=str(config_path))
    commands = [
        ("preflight", [python, "src/preflight_v3.py", "--config", str(config_path)]),
        ("validate_observable_domain_v32", [python, "src/validate_grid_domain_v32.py", "--amendment", str(amendment_path), "--authorize-emulator"]),
        ("train_emulator", [python, "-u", "src/train_calibrated_emulator_v32.py", "--config", str(config_path)]),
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
        run_stage(python, config_path, config, stage, args.shards, state_path, expected)
        if stage in {"100", "1000"}:
            run_checked(
                [python, "src/check_line_diagnostics_v32.py", "--stage", stage, "--amendment", str(amendment_path)],
                state_path, f"v32_discrepant_line_gate_{stage}",
            )
            run_checked(
                [python, "src/small_stage_sensitivity_v31.py", "run", "--config", str(config_path), "--stage", stage],
                state_path, f"small_stage_sensitivity_{stage}",
            )
        if stage == "1000":
            run_checked(
                [python, "src/small_stage_sensitivity_v31.py", "consolidate", "--config", str(config_path)],
                state_path, "consolidate_small_stage_sensitivity",
            )
    run_checked(
        [python, "src/export_survey_v3.py", "--config", str(config_path), "--stage", "full"],
        state_path, "export_full_catalog",
    )
    atomic_state(state_path, state="complete", phase="complete", active_workers=0)


if __name__ == "__main__":
    main()
