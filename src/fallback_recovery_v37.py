"""Run an audited multimodal fallback only for exhausted v3.5 cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

import inference_v3
from inference_sampler_v34 import VectorizedFluxPosterior
from inference_sampler_v37 import one_ensemble_multimodal
from production_grid_v2 import sha256_file
from provenance_v3 import file_sha256
from run_pipeline_v3 import atomic_state
import synthetic_recovery_v34 as controller
import synthetic_recovery_v35 as runtime_v35


def load_context(config_path: Path, fallback_path: Path):
    settings = yaml.safe_load(fallback_path.read_text(encoding="utf-8"))
    if Path(settings["base_config"]) != config_path:
        raise RuntimeError("Fallback amendment points to another base config.")
    runtime_path = Path(settings["runtime_v35_amendment"])
    config, runtime, runtime_manifest = runtime_v35.load_context(
        config_path, runtime_path
    )
    sampler = config["inference"]["sampler"]
    sampler["maximum_steps"] = int(settings["sampler"]["maximum_steps"])
    sampler["dense_autocorr_checks_until_steps"] = int(
        settings["sampler"]["dense_autocorr_checks_until_steps"]
    )
    sampler["late_autocorr_check_interval_steps"] = int(
        settings["sampler"]["late_autocorr_check_interval_steps"]
    )
    manifest_path = Path(settings["fallback_manifest"])
    ok, detail = controller.verify_runtime_manifest(
        manifest_path, list(settings["frozen_files"])
    )
    if not ok:
        raise RuntimeError(f"v3.7 fallback provenance failed: {detail}")
    return config, settings, manifest_path, runtime, runtime_manifest


def provenance(
    config: dict,
    config_path: Path,
    fallback_path: Path,
    settings: dict,
    manifest_path: Path,
    runtime_manifest: Path,
) -> dict:
    return {
        "base_config_sha256": sha256_file(config_path),
        "base_code_manifest_sha256": file_sha256(
            Path(config["paths"]["code_manifest"])
        ),
        "runtime_v35_manifest_sha256": file_sha256(runtime_manifest),
        "fallback_v37_amendment_sha256": sha256_file(fallback_path),
        "fallback_v37_manifest_sha256": file_sha256(manifest_path),
    }


def run_case(case_id: int, config_path: Path, fallback_path: Path) -> None:
    config, settings, manifest_path, runtime, runtime_manifest = load_context(
        config_path, fallback_path
    )
    eligible = [int(value) for value in settings["eligible_case_ids"]]
    if case_id not in eligible:
        raise RuntimeError(f"Case {case_id} is not an exhausted primary case.")
    runtime_path = Path(settings["runtime_v35_amendment"])
    primary_provenance = runtime_v35.provenance(
        config, config_path, runtime_path, runtime, runtime_manifest
    )
    root = Path(config["paths"]["recovery_root"])
    primary_path = root / "cases_v34" / f"case_{case_id:04d}.json"
    primary = json.loads(primary_path.read_text(encoding="utf-8"))
    if (
        primary.get("status") != "success"
        or primary.get("valid") is not False
        or primary.get("provenance") != primary_provenance
    ):
        raise RuntimeError("Fallback eligibility or primary provenance failed.")

    inference_v3.FluxPosterior = VectorizedFluxPosterior
    inference_v3.one_ensemble = one_ensemble_multimodal
    artifacts = inference_v3.load_artifacts(config, config_path)
    _, cases = controller.recovery_cases(config)
    _, grid_row, replicate = cases[case_id]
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
    row = controller.frozen.synthetic_row(
        grid_row,
        artifacts.targets,
        ebv,
        log_amplitude,
        config,
        case_rng,
        structural_covariance=artifacts.structural_covariance,
    )
    started = time.perf_counter()
    output_root = root / "fallback_cases_v37"
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / f"case_{case_id:04d}.json"
    fallback_provenance = provenance(
        config,
        config_path,
        fallback_path,
        settings,
        manifest_path,
        runtime_manifest,
    )
    try:
        result = inference_v3.infer_row(
            row,
            artifacts,
            config,
            int(config["recovery"]["seed"]) + 1000 + case_id,
            int(settings["sampler"]["independent_ensembles"]),
        )
        result.pop("samples")
        record = {
            "schema_version": 1,
            "case_id": case_id,
            "model_id": str(grid_row.model_id),
            "replicate": int(replicate),
            "status": "success",
            "valid": bool(result["valid"]),
            "truth": truth,
            "derived_truth": derived_truth,
            "result": result,
            "primary_case_sha256": sha256_file(primary_path),
            "provenance": fallback_provenance,
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        record = {
            "schema_version": 1,
            "case_id": case_id,
            "status": "failed",
            "valid": False,
            "failure_reason": f"{type(error).__name__}: {error}",
            "primary_case_sha256": sha256_file(primary_path),
            "provenance": fallback_provenance,
            "elapsed_seconds": time.perf_counter() - started,
        }
    controller.atomic_json(record, output)
    print(
        f"fallback={case_id} status={record['status']} "
        f"valid={record['valid']} elapsed={record['elapsed_seconds']:.1f}s",
        flush=True,
    )
    if record["status"] != "success":
        raise SystemExit(2)


def status(config_path: Path, fallback_path: Path) -> dict:
    config, settings, manifest_path, runtime, runtime_manifest = load_context(
        config_path, fallback_path
    )
    expected_provenance = provenance(
        config,
        config_path,
        fallback_path,
        settings,
        manifest_path,
        runtime_manifest,
    )
    root = Path(config["paths"]["recovery_root"]) / "fallback_cases_v37"
    records = []
    for case_id in settings["eligible_case_ids"]:
        path = root / f"case_{int(case_id):04d}.json"
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            if value.get("provenance") == expected_provenance:
                records.append(value)
    result = {
        "expected": len(settings["eligible_case_ids"]),
        "completed": len(records),
        "successful": sum(value.get("status") == "success" for value in records),
        "valid": sum(value.get("valid") is True for value in records),
        "invalid": sum(
            value.get("status") == "success" and value.get("valid") is False
            for value in records
        ),
        "failed": sum(value.get("status") == "failed" for value in records),
    }
    print(json.dumps(result, indent=2))
    return result


def orchestrate(
    config_path: Path,
    fallback_path: Path,
    state_path: Path,
) -> None:
    config, settings, _, _, _ = load_context(config_path, fallback_path)
    current = status(config_path, fallback_path)
    output_root = Path(config["paths"]["recovery_root"]) / "fallback_cases_v37"
    queue = []
    for case_id in settings["eligible_case_ids"]:
        path = output_root / f"case_{int(case_id):04d}.json"
        if not path.exists():
            queue.append(int(case_id))
    workers = int(settings["parallel_workers"])
    logs = Path(config["paths"]["recovery_root"]) / "fallback_logs_v37"
    logs.mkdir(parents=True, exist_ok=True)
    active = {}
    failures = []
    atomic_state(
        state_path,
        state="running",
        phase="same_family_multimodal_fallback_v37",
        active_workers=0,
        pending_cases=len(queue),
        completed_cases=current["completed"],
        active_case_ids=[],
    )
    while queue or active:
        while queue and len(active) < workers:
            case_id = queue.pop(0)
            stdout = (logs / f"case_{case_id:04d}.out.log").open(
                "a", encoding="utf-8"
            )
            stderr = (logs / f"case_{case_id:04d}.err.log").open(
                "a", encoding="utf-8"
            )
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__)),
                    "run-case",
                    "--case-id",
                    str(case_id),
                    "--config",
                    str(config_path),
                    "--fallback-amendment",
                    str(fallback_path),
                ],
                stdout=stdout,
                stderr=stderr,
            )
            active[case_id] = (process, stdout, stderr)
        atomic_state(
            state_path,
            state="running",
            phase="same_family_multimodal_fallback_v37",
            active_workers=len(active),
            pending_cases=len(queue),
            active_case_ids=sorted(active),
        )
        time.sleep(2.0)
        for case_id, (process, stdout, stderr) in list(active.items()):
            returncode = process.poll()
            if returncode is None:
                continue
            stdout.close()
            stderr.close()
            del active[case_id]
            if returncode:
                failures.append({"case_id": case_id, "returncode": returncode})
        if failures:
            for process, stdout, stderr in active.values():
                process.terminate()
                process.wait()
                stdout.close()
                stderr.close()
            atomic_state(
                state_path,
                state="failed",
                phase="same_family_multimodal_fallback_v37",
                active_workers=0,
                failed_cases=failures,
            )
            raise SystemExit(max(value["returncode"] for value in failures))
    final = status(config_path, fallback_path)
    atomic_state(
        state_path,
        state="ready",
        phase="same_family_multimodal_fallback_v37_complete",
        active_workers=0,
        pending_cases=0,
        completed_cases=final["completed"],
        active_case_ids=[],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["orchestrate", "run-case", "status"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument(
        "--fallback-amendment", default="config/fallback_v37.yaml"
    )
    parser.add_argument(
        "--state", default="runs/ionrad_v3_20260910/PIPELINE_STATE.json"
    )
    parser.add_argument("--case-id", type=int)
    args = parser.parse_args()
    config_path = Path(args.config)
    fallback_path = Path(args.fallback_amendment)
    if args.action == "run-case":
        if args.case_id is None:
            parser.error("run-case requires --case-id")
        run_case(args.case_id, config_path, fallback_path)
    elif args.action == "status":
        status(config_path, fallback_path)
    else:
        orchestrate(config_path, fallback_path, Path(args.state))


if __name__ == "__main__":
    main()
