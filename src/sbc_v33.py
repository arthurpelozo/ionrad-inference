"""Memory-stable, resumable v3.3 SBC continuation.

This amendment extends only the sampler ceiling and replaces emcee's repeated
in-memory chain growth with a numerically identical preallocated backend.  A
fresh subprocess is used for every SBC case so temporary allocator state cannot
accumulate across galaxies.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

import inference_v3
import sbc_v32
from inference_sampler_v33 import one_ensemble_preallocated
from production_grid_v2 import sha256_file
from provenance_v3 import file_sha256
from run_pipeline_v3 import atomic_state


V33_FILES = (
    "config/sampler_v33.yaml",
    "src/inference_sampler_v33.py",
    "src/diagnose_sampler_backend_v33.py",
    "src/sbc_v33.py",
    "tests/test_sampler_v33.py",
    "runs/ionrad_v3_20260910/recovery/sbc/diagnostics/sbc_0000_preallocated_v33.json",
    "runs/ionrad_v3_20260910/recovery/sbc/diagnostics/sbc_0004_extended_ceiling.json",
    "runs/ionrad_v3_20260910/recovery/sbc/diagnostics/sbc_0004_preallocated_v33.json",
)


def verify_v33_manifest(path: Path) -> tuple[bool, dict]:
    if not path.is_file():
        return False, {"missing_v33_manifest": str(path)}
    frozen = json.loads(path.read_text(encoding="utf-8"))
    differences = {}
    for name in V33_FILES:
        item = Path(name)
        actual = file_sha256(item) if item.is_file() else None
        expected = frozen.get("files", {}).get(name)
        if actual != expected:
            differences[name] = {"frozen": expected, "actual": actual}
    extra = sorted(set(frozen.get("files", {})) - set(V33_FILES))
    return not differences and not extra, {
        "differences": differences,
        "extra": extra,
    }


def load_context(
    config_path: Path,
    amendment_path: Path,
) -> tuple[dict, dict, Path, dict, Path]:
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    if Path(amendment["base_config"]) != config_path:
        raise RuntimeError("v3.3 amendment does not point to the base config.")
    v32_path = Path(amendment["sampler_v32_amendment"])
    v32_config, _, v32_manifest_path = sbc_v32.load_context(
        config_path, v32_path
    )
    v33_manifest_path = Path(amendment["sampler_manifest"])
    v33_ok, v33_detail = verify_v33_manifest(v33_manifest_path)
    if not v33_ok:
        raise RuntimeError(f"v3.3 sampler provenance failed: {v33_detail}")
    v32_ceiling = int(v32_config["inference"]["sampler"]["maximum_steps"])
    expected_v32 = int(amendment["diagnostic_basis"]["v32_maximum_steps"])
    if v32_ceiling != expected_v32:
        raise RuntimeError("Verified v3.2 ceiling differs from the v3.3 basis.")
    v33_config = copy.deepcopy(v32_config)
    v33_ceiling = int(amendment["sampler_override"]["maximum_steps"])
    if v33_ceiling <= v32_ceiling:
        raise RuntimeError("v3.3 must extend, not reduce, the v3.2 ceiling.")
    v33_config["inference"]["sampler"]["maximum_steps"] = v33_ceiling
    return v33_config, amendment, v33_manifest_path, v32_config, v32_manifest_path


def provenance_v33(
    config: dict,
    config_path: Path,
    amendment_path: Path,
    manifest_path: Path,
) -> dict:
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    return {
        "base_config_sha256": sha256_file(config_path),
        "base_code_manifest_sha256": file_sha256(
            Path(config["paths"]["code_manifest"])
        ),
        "emulator_metrics_sha256": sha256_file(
            Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"
        ),
        "structural_envelope_sha256": sha256_file(
            Path(config["paths"]["structural_systematics_covariance"])
        ),
        "sampler_v32_amendment_sha256": sha256_file(
            Path(amendment["sampler_v32_amendment"])
        ),
        "sampler_v32_manifest_sha256": file_sha256(
            Path(amendment["sampler_v32_manifest"])
        ),
        "sampler_v33_amendment_sha256": sha256_file(amendment_path),
        "sampler_v33_manifest_sha256": file_sha256(manifest_path),
        "backend_equivalence_artifact_sha256": sha256_file(
            Path(amendment["diagnostic_basis"]["backend_equivalence_artifact"])
        ),
    }


def expected_v32_provenance(
    v32_config: dict,
    config_path: Path,
    amendment: dict,
    v32_manifest_path: Path,
) -> dict:
    return sbc_v32.provenance_record(
        v32_config,
        config_path,
        Path(amendment["sampler_v32_amendment"]),
        v32_manifest_path,
    )


def promote_valid_v32_cases(
    config: dict,
    config_path: Path,
    amendment_path: Path,
    amendment: dict,
    manifest_path: Path,
    v32_config: dict,
    v32_manifest_path: Path,
) -> int:
    cases_root = Path(config["paths"]["sbc_summary"]).parent / "cases"
    source_provenance = expected_v32_provenance(
        v32_config, config_path, amendment, v32_manifest_path
    )
    target_provenance = provenance_v33(
        config, config_path, amendment_path, manifest_path
    )
    promoted = 0
    for path in sorted(cases_root.glob("sbc_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record.get("schema_version") == 3
            and record.get("status") == "success"
            and record.get("provenance") == target_provenance
        ):
            continue
        if not (
            record.get("schema_version") == 2
            and record.get("status") == "success"
            and record.get("valid") is True
            and record.get("provenance") == source_provenance
        ):
            continue
        source_hash = sha256_file(path)
        record["schema_version"] = 3
        record["provenance"] = target_provenance
        record["v33_reuse"] = {
            "source_record_sha256": source_hash,
            "source_sampler_maximum_steps": record.get("sampler_maximum_steps"),
            "v33_sampler_maximum_steps": int(
                config["inference"]["sampler"]["maximum_steps"]
            ),
            "reason": (
                "The case already satisfied the unchanged early-stop rule; "
                "a larger unused ceiling and storage backend cannot alter it."
            ),
        }
        sbc_v32.atomic_json(record, path)
        promoted += 1
    return promoted


def run_case(
    case_id: int,
    config_path: Path,
    amendment_path: Path,
) -> dict:
    config, amendment, manifest_path, _, _ = load_context(
        config_path, amendment_path
    )
    expected = int(config["v31_validation"]["sbc"]["cases"])
    if not 0 <= case_id < expected:
        raise ValueError(f"case-id must be between 0 and {expected - 1}")
    inference_v3.one_ensemble = one_ensemble_preallocated
    original_provenance = sbc_v32.provenance_record
    sbc_v32.provenance_record = provenance_v33
    try:
        sbc_v32.run(
            config,
            config_path,
            amendment_path,
            manifest_path,
            max_cases=1,
            worker_index=case_id,
            worker_count=expected,
        )
    finally:
        sbc_v32.provenance_record = original_provenance

    path = (
        Path(config["paths"]["sbc_summary"]).parent
        / "cases"
        / f"sbc_{case_id:04d}.json"
    )
    record = json.loads(path.read_text(encoding="utf-8"))
    record["schema_version"] = 3
    record["sampler_backend"] = "preallocated_memory_v33"
    record["process_lifetime"] = "one_case"
    sbc_v32.atomic_json(record, path)
    if record.get("status") != "success":
        raise SystemExit(2)
    return record


def pending_case_ids(config: dict, provenance: dict) -> list[int]:
    cases_root = Path(config["paths"]["sbc_summary"]).parent / "cases"
    expected = int(config["v31_validation"]["sbc"]["cases"])
    pending = []
    for case_id in range(expected):
        path = cases_root / f"sbc_{case_id:04d}.json"
        reusable = False
        if path.exists():
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                reusable = (
                    record.get("schema_version") == 3
                    and record.get("status") == "success"
                    and record.get("provenance") == provenance
                )
            except (json.JSONDecodeError, OSError):
                pass
        if not reusable:
            pending.append(case_id)
    return pending


def orchestrate(
    config_path: Path,
    amendment_path: Path,
    state_path: Path,
    workers: int,
) -> None:
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    config, amendment, manifest_path, v32_config, v32_manifest_path = load_context(
        config_path, amendment_path
    )
    promoted = promote_valid_v32_cases(
        config,
        config_path,
        amendment_path,
        amendment,
        manifest_path,
        v32_config,
        v32_manifest_path,
    )
    provenance = provenance_v33(config, config_path, amendment_path, manifest_path)
    queue = pending_case_ids(config, provenance)
    root = Path(config["paths"]["sbc_summary"]).parent
    log_root = root / "logs_v33"
    log_root.mkdir(parents=True, exist_ok=True)
    active: dict[int, tuple[subprocess.Popen, object, object]] = {}
    failures = []

    atomic_state(
        state_path,
        state="running",
        phase="run_sbc_v33_memory_stable",
        active_workers=0,
        promoted_v32_cases=promoted,
        pending_cases=len(queue),
        pause_reason=None,
    )
    try:
        while queue or active:
            while queue and len(active) < workers:
                case_id = queue.pop(0)
                stdout = (log_root / f"case_{case_id:04d}.out.log").open(
                    "a", encoding="utf-8"
                )
                stderr = (log_root / f"case_{case_id:04d}.err.log").open(
                    "a", encoding="utf-8"
                )
                command = [
                    sys.executable,
                    "-u",
                    str(Path(__file__)),
                    "run-case",
                    "--case-id",
                    str(case_id),
                    "--config",
                    str(config_path),
                    "--sampler-amendment",
                    str(amendment_path),
                ]
                process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
                active[case_id] = (process, stdout, stderr)
            atomic_state(
                state_path,
                state="running",
                phase="run_sbc_v33_memory_stable",
                active_workers=len(active),
                active_case_ids=sorted(active),
                pending_cases=len(queue),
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
                active.clear()
                atomic_state(
                    state_path,
                    state="failed",
                    phase="run_sbc_v33_memory_stable",
                    active_workers=0,
                    failed_cases=failures,
                )
                raise SystemExit(max(item["returncode"] for item in failures))
    except KeyboardInterrupt:
        for process, stdout, stderr in active.values():
            process.terminate()
            process.wait()
            stdout.close()
            stderr.close()
        atomic_state(
            state_path,
            state="paused",
            phase="run_sbc_v33_memory_stable",
            active_workers=0,
        )
        raise

    atomic_state(
        state_path,
        state="ready",
        phase="sbc_v33_complete_waiting_for_summary",
        last_completed_phase="run_sbc_v33_memory_stable",
        active_workers=0,
        pending_cases=0,
        exit_code=0,
    )


def summarize(
    config_path: Path,
    amendment_path: Path,
) -> None:
    config, _, manifest_path, _, _ = load_context(config_path, amendment_path)
    original_provenance = sbc_v32.provenance_record
    sbc_v32.provenance_record = provenance_v33
    failure = None
    try:
        sbc_v32.summarize(
            config,
            config_path,
            amendment_path,
            manifest_path,
        )
    except SystemExit as error:
        failure = error
    finally:
        sbc_v32.provenance_record = original_provenance
    summary_path = Path(config["paths"]["sbc_summary"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["schema_version"] = 3
    summary["sampler_backend"] = "preallocated_memory_v33"
    summary["process_lifetime"] = "one_case"
    sbc_v32.atomic_json(summary, summary_path)
    if failure is not None:
        raise failure


def status(config_path: Path, amendment_path: Path) -> None:
    config, _, manifest_path, _, _ = load_context(config_path, amendment_path)
    provenance = provenance_v33(config, config_path, amendment_path, manifest_path)
    root = Path(config["paths"]["sbc_summary"]).parent / "cases"
    records = []
    for path in root.glob("sbc_*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if record.get("schema_version") == 3 and record.get("provenance") == provenance:
            records.append(record)
    print(
        json.dumps(
            {
                "expected": int(config["v31_validation"]["sbc"]["cases"]),
                "completed": len(records),
                "valid": sum(bool(record.get("valid")) for record in records),
                "invalid": sum(not bool(record.get("valid")) for record in records),
                "failed": sum(record.get("status") == "failed" for record in records),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=["orchestrate", "run-case", "promote", "summarize", "status"],
    )
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--sampler-amendment", default="config/sampler_v33.yaml")
    parser.add_argument(
        "--state", default="runs/ionrad_v3_20260910/PIPELINE_STATE.json"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--case-id", type=int)
    args = parser.parse_args()
    config_path = Path(args.config)
    amendment_path = Path(args.sampler_amendment)

    if args.action == "orchestrate":
        orchestrate(config_path, amendment_path, Path(args.state), args.workers)
    elif args.action == "run-case":
        if args.case_id is None:
            parser.error("run-case requires --case-id")
        run_case(args.case_id, config_path, amendment_path)
    elif args.action == "promote":
        config, amendment, manifest, v32_config, v32_manifest = load_context(
            config_path, amendment_path
        )
        count = promote_valid_v32_cases(
            config,
            config_path,
            amendment_path,
            amendment,
            manifest,
            v32_config,
            v32_manifest,
        )
        print(json.dumps({"promoted": count}, indent=2))
    elif args.action == "summarize":
        summarize(config_path, amendment_path)
    else:
        status(config_path, amendment_path)


if __name__ == "__main__":
    main()
