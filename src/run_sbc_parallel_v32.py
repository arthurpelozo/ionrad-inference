"""Parallel execution wrapper for the v3.2 convergence-ceiling SBC.

The scientific calculation remains in :mod:`sbc_v32`. This wrapper only
launches independent case-ID shards and bounds concurrent memory use.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import sbc_v32
from run_pipeline_v3 import atomic_state


DEFAULT_SAMPLER_AMENDMENT = Path("config/sampler_v32.yaml")
DEFAULT_STATE = Path("runs/ionrad_v3_20260910/PIPELINE_STATE.json")


def load_and_verify(
    config_path: Path, sampler_amendment_path: Path
) -> tuple[dict, Path]:
    config, _, sampler_manifest_path = sbc_v32.load_context(
        config_path, sampler_amendment_path
    )
    return config, sampler_manifest_path


def run_worker(
    config: dict,
    config_path: Path,
    sampler_amendment_path: Path,
    sampler_manifest_path: Path,
    worker_index: int,
    worker_count: int,
) -> None:
    sbc_v32.run(
        config,
        config_path,
        sampler_amendment_path,
        sampler_manifest_path,
        max_cases=None,
        worker_index=worker_index,
        worker_count=worker_count,
    )


def orchestrate(
    config_path: Path,
    sampler_amendment_path: Path,
    state_path: Path,
    workers: int,
) -> None:
    config, _ = load_and_verify(config_path, sampler_amendment_path)
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8 for bounded memory use.")

    sbc_root = Path(config["paths"]["sbc_summary"]).parent
    log_root = sbc_root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    processes: list[subprocess.Popen] = []
    streams = []
    command_base = [
        sys.executable,
        "-u",
        str(Path(__file__)),
        "worker",
        "--config",
        str(config_path),
        "--sampler-amendment",
        str(sampler_amendment_path),
        "--worker-count",
        str(workers),
    ]
    try:
        for worker_index in range(workers):
            stdout = (log_root / f"worker_{worker_index:02d}.out.log").open(
                "a", encoding="utf-8"
            )
            stderr = (log_root / f"worker_{worker_index:02d}.err.log").open(
                "a", encoding="utf-8"
            )
            streams.extend((stdout, stderr))
            command = command_base + ["--worker-index", str(worker_index)]
            processes.append(subprocess.Popen(command, stdout=stdout, stderr=stderr))

        process_records = [
            {"worker_index": index, "pid": process.pid}
            for index, process in enumerate(processes)
        ]
        (sbc_root / "worker_processes.json").write_text(
            json.dumps(process_records, indent=2), encoding="utf-8"
        )
        atomic_state(
            state_path,
            state="running",
            phase="run_sbc_parallel_v32",
            command=command_base,
            pid=None,
            active_workers=workers,
            worker_processes=process_records,
        )
        exit_codes = [process.wait() for process in processes]
    except KeyboardInterrupt:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()
        atomic_state(
            state_path,
            state="paused",
            phase="run_sbc_parallel_v32",
            active_workers=0,
        )
        raise
    finally:
        for stream in streams:
            stream.close()

    if any(exit_codes):
        atomic_state(
            state_path,
            state="failed",
            phase="run_sbc_parallel_v32",
            active_workers=0,
            worker_exit_codes=exit_codes,
        )
        raise SystemExit(max(exit_codes))
    atomic_state(
        state_path,
        state="ready",
        phase="sbc_complete_waiting_for_summary",
        last_completed_phase="run_sbc_parallel_v32",
        exit_code=0,
        active_workers=0,
        worker_exit_codes=exit_codes,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["orchestrate", "worker"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument(
        "--sampler-amendment", default=str(DEFAULT_SAMPLER_AMENDMENT)
    )
    parser.add_argument("--state", default=str(DEFAULT_STATE))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--worker-count", type=int)
    args = parser.parse_args()

    config_path = Path(args.config)
    sampler_amendment_path = Path(args.sampler_amendment)
    if args.action == "worker":
        if args.worker_index is None or args.worker_count is None:
            parser.error("worker requires --worker-index and --worker-count")
        config, sampler_manifest_path = load_and_verify(
            config_path, sampler_amendment_path
        )
        run_worker(
            config,
            config_path,
            sampler_amendment_path,
            sampler_manifest_path,
            args.worker_index,
            args.worker_count,
        )
    else:
        orchestrate(
            config_path,
            sampler_amendment_path,
            Path(args.state),
            args.workers,
        )


if __name__ == "__main__":
    main()
