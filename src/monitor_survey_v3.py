"""Report or continuously watch IonRad v3 stage progress."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def process_is_alive(pid):
    """Check process liveness without sending a signal on Windows."""

    pid = int(pid)
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    synchronize = 0x00100000
    wait_timeout = 0x00000102
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(synchronize, False, pid)
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(handle, 0) == wait_timeout
    finally:
        kernel32.CloseHandle(handle)


def snapshot(config, stage):
    root = Path(config["paths"]["survey_root"]) / f"stage_{stage}"
    rows_path = root / "rows.csv"
    total = len(pd.read_csv(rows_path, usecols=["row_index"])) if rows_path.exists() else 0
    counts, valid, elapsed, databases = {}, 0, [], sorted(root.glob("shard_*.sqlite")) if root.exists() else []
    for path in databases:
        try:
            connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
            for state, count in connection.execute("SELECT status,COUNT(*) FROM results GROUP BY status"):
                counts[state] = counts.get(state, 0) + int(count)
            valid += int(connection.execute("SELECT COUNT(*) FROM results WHERE valid=1").fetchone()[0])
            elapsed.extend(float(value[0]) for value in connection.execute("SELECT elapsed_seconds FROM results WHERE status='success'") if value[0] is not None)
            connection.close()
        except sqlite3.Error:
            continue
    completed, remaining = sum(counts.values()), max(total - sum(counts.values()), 0)
    now, heartbeats = time.time(), []
    for path in sorted(root.glob("heartbeat_*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            value["age_seconds"] = now - float(value["updated_unix"])
            heartbeats.append(value)
        except (OSError, ValueError, KeyError):
            pass
    active_heartbeats = sum(value.get("session_complete") is not True and value.get("age_seconds", np.inf) < 180 for value in heartbeats)
    alive = 0
    pid_path = root / "worker_processes.json"
    if pid_path.exists():
        try:
            processes = json.loads(pid_path.read_text(encoding="utf-8-sig"))
            processes = processes if isinstance(processes, list) else [processes]
            for process in processes:
                try:
                    alive += int(process_is_alive(process["pid"]))
                except (OSError, ValueError, KeyError, TypeError):
                    pass
        except (OSError, ValueError, TypeError):
            pass
    active = max(active_heartbeats, alive)
    median = float(np.median(elapsed)) if elapsed else None
    return {
        "stage": stage, "stage_root": str(root), "total": total, "completed": completed,
        "remaining": remaining, "percent": 100 * completed / total if total else 0.0,
        "status_counts": counts, "valid_results": valid, "invalid_or_failed": completed - valid,
        "shard_databases": len(databases), "active_heartbeats": active_heartbeats,
        "active_workers": active, "worker_pids_alive": alive, "median_seconds_per_galaxy": median,
        "estimated_remaining_wall_seconds": remaining * median / active if median is not None and active else None,
        "stop_requested": (root / "STOP_REQUESTED").exists(), "heartbeats": heartbeats,
    }


def display(value):
    eta = value["estimated_remaining_wall_seconds"]
    eta_text = "unknown" if eta is None else f"{eta / 3600:.2f} h"
    print(f"Stage {value['stage']}: {value['completed']}/{value['total']} ({value['percent']:.2f}%), remaining={value['remaining']}, valid={value['valid_results']}, active={value['active_workers']}, ETA={eta_text}, states={value['status_counts']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--stage", required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    while True:
        value = snapshot(config, args.stage)
        print(json.dumps(value, indent=2)) if args.json else display(value)
        if not args.watch or (value["total"] > 0 and value["remaining"] == 0):
            break
        time.sleep(max(args.interval, 5))


if __name__ == "__main__":
    main()
