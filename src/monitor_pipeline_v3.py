"""Show the master pipeline state plus detailed active-grid or survey progress."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from monitor_survey_v3 import snapshot as survey_snapshot
from production_grid_v3 import status as grid_status


def snapshot(config, config_path):
    path = Path(config["paths"]["run_root"]) / "PIPELINE_STATE.json"
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"state": "not_started", "phase": "not_started"}
    phase = str(state.get("phase", ""))
    if "grid" in phase:
        state["grid"] = grid_status(config_path)
    if phase.startswith("survey_stage_"):
        state["survey"] = survey_snapshot(config, phase.removeprefix("survey_stage_"))
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    while True:
        value = snapshot(config, config_path)
        print(json.dumps(value, indent=2), flush=True)
        if not args.watch or value.get("state") in {"complete", "failed"}:
            break
        time.sleep(max(args.interval, 5))


if __name__ == "__main__":
    main()

