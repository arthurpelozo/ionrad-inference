"""Train the frozen emulator, then apply the prespecified v3.2 uncertainty gate."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from inference_v3 import load_artifacts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--calibration", default="config/emulator_calibration_v32.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    train = [sys.executable, "-u", "src/train_emulator_v3.py", "--config", str(config_path)]
    first = subprocess.run(train, check=False)
    metrics_path = Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"
    if first.returncode:
        if not metrics_path.exists():
            raise SystemExit(first.returncode)
        failed = json.loads(metrics_path.read_text(encoding="utf-8"))
        if failed.get("scientific_use_allowed") is not False:
            raise SystemExit(first.returncode)
        calibration = subprocess.run(
            [sys.executable, "src/calibrate_emulator_uncertainty_v32.py", "--calibration", args.calibration],
            check=False,
        )
        if calibration.returncode:
            raise SystemExit(calibration.returncode)
    second = subprocess.run(train, check=False)
    if second.returncode:
        raise SystemExit(second.returncode)
    artifacts = load_artifacts(config, config_path)
    print(json.dumps({
        "scientific_use_allowed": True,
        "targets": artifacts.targets,
        "uncertainty_calibration_v32": artifacts.metrics.get("uncertainty_calibration_v32"),
    }, indent=2))


if __name__ == "__main__":
    main()
