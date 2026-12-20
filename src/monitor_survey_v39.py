"""Progress monitor for v3.9 exact-MCMC observed stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from monitor_survey_v3 import display, snapshot
from runtime_v39 import load_context


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--runtime", default="config/runtime_v39.yaml")
    parser.add_argument("--stage", required=True, choices=["100", "1000"])
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    config, _ = load_context(Path(args.config), Path(args.runtime))
    config["paths"]["survey_root"] = "runs/ionrad_v3_20260910/gate_f/survey_v39"
    while True:
        value = snapshot(config, args.stage)
        print(json.dumps(value, indent=2)) if args.json else display(value)
        if not args.watch or (value["total"] > 0 and value["remaining"] == 0):
            break
        time.sleep(max(args.interval, 5))


if __name__ == "__main__":
    main()
