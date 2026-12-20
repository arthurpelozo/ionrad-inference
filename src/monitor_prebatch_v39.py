"""One-shot or live progress monitor for the v3.9 pre-batch validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import selection_forward_v39
import systematic_recovery_v39


def snapshot(config: Path, runtime: Path) -> dict:
    return {
        "out_of_family": systematic_recovery_v39.status(config, runtime),
        "selection_forward": selection_forward_v39.status(config, runtime),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--runtime", default="config/runtime_v39.yaml")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=30.0)
    args = parser.parse_args()
    config, runtime = Path(args.config), Path(args.runtime)
    while True:
        value = snapshot(config, runtime)
        print(json.dumps(value, indent=2), flush=True)
        if not args.watch:
            return
        total = sum(item["expected"] for item in value.values())
        done = sum(item["completed"] for item in value.values())
        if done >= total:
            return
        time.sleep(max(args.interval, 5.0))


if __name__ == "__main__":
    main()
