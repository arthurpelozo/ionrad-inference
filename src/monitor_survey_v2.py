"""Report or continuously watch IonRad v2 stage progress."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inference_v2 import load_config


def snapshot(config: dict, stage: str) -> dict:
    root = Path(config["paths"]["survey_root"]) / f"stage_{stage}"
    rows_path = root / "rows.csv"
    total = len(pd.read_csv(rows_path, usecols=["row_index"])) if rows_path.exists() else 0
    status_counts: dict[str, int] = {}
    valid = 0
    elapsed = []
    databases = sorted(root.glob("shard_*.sqlite")) if root.exists() else []
    for path in databases:
        try:
            connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
            for state, count in connection.execute(
                "SELECT status, COUNT(*) FROM results GROUP BY status"
            ):
                status_counts[state] = status_counts.get(state, 0) + int(count)
            valid += int(connection.execute("SELECT COUNT(*) FROM results WHERE valid=1").fetchone()[0])
            elapsed.extend(
                float(value[0])
                for value in connection.execute(
                    "SELECT elapsed_seconds FROM results WHERE status='success'"
                )
                if value[0] is not None
            )
            connection.close()
        except sqlite3.Error:
            continue
    completed = sum(status_counts.values())
    remaining = max(total - completed, 0)
    heartbeats = []
    now = time.time()
    for path in sorted(root.glob("heartbeat_*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            value["age_seconds"] = now - float(value["updated_unix"])
            heartbeats.append(value)
        except (OSError, ValueError, KeyError):
            continue
    heartbeat_active = sum(
        1
        for value in heartbeats
        if value.get("session_complete") is not True and value.get("age_seconds", np.inf) < 180
    )
    alive_pids = 0
    pid_path = root / "worker_processes.json"
    if pid_path.exists():
        try:
            processes = json.loads(pid_path.read_text(encoding="utf-8-sig"))
            if isinstance(processes, dict):
                processes = [processes]
            for process in processes:
                try:
                    os.kill(int(process["pid"]), 0)
                    alive_pids += 1
                except (OSError, ValueError, KeyError):
                    pass
        except (OSError, ValueError, TypeError):
            pass
    active = max(heartbeat_active, alive_pids)
    median = float(np.median(elapsed)) if elapsed else None
    eta = remaining * median / active if median is not None and active else None
    return {
        "stage": stage,
        "stage_root": str(root),
        "total": total,
        "completed": completed,
        "remaining": remaining,
        "percent": 100.0 * completed / total if total else 0.0,
        "status_counts": status_counts,
        "valid_results": valid,
        "invalid_or_failed": completed - valid,
        "shard_databases": len(databases),
        "active_heartbeats": heartbeat_active,
        "active_workers": active,
        "worker_pids_alive": alive_pids,
        "median_seconds_per_galaxy": median,
        "estimated_remaining_wall_seconds": eta,
        "stop_requested": (root / "STOP_REQUESTED").exists(),
        "heartbeats": heartbeats,
    }


def display(value: dict) -> None:
    eta = value["estimated_remaining_wall_seconds"]
    eta_text = "unknown" if eta is None else f"{eta / 3600:.2f} h"
    print(
        f"Stage {value['stage']}: {value['completed']}/{value['total']} "
        f"({value['percent']:.2f}%), remaining={value['remaining']}, "
        f"valid={value['valid_results']}, active_shards={value['active_workers']}, "
        f"ETA={eta_text}, states={value['status_counts']}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy.yaml")
    parser.add_argument("--stage", required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    while True:
        value = snapshot(config, args.stage)
        print(json.dumps(value, indent=2) if args.json else "", end="" if args.json else "")
        if not args.json:
            display(value)
        elif args.watch:
            print()
        if not args.watch or (value["total"] > 0 and value["remaining"] == 0):
            break
        time.sleep(max(args.interval, 5))


if __name__ == "__main__":
    main()
