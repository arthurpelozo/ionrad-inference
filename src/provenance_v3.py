"""Freeze and verify the exact IonRad v3 scientific pipeline."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


CODE_FILES = [
    "config/galaxy_v3.yaml",
    "config/scientific_validation_v3.yaml",
    "requirements-v3.txt",
    "src/utils.py",
    "src/build_sample_ledger_v2.py",
    "src/build_observation_table_v2.py",
    "src/inference_v2.py",
    "src/production_grid_v2.py",
    "src/provenance_v2.py",
    "src/build_observation_table_v3.py",
    "src/analyze_bpass_hardness_v3.py",
    "src/build_bpass_composite_v3.py",
    "src/audit_selection_dig_v3.py",
    "src/run_scientific_pilots_v3.py",
    "src/validate_sed_collisions_v31.py",
    "src/run_supplemental_pilots_v31.py",
    "src/summarize_scientific_validation_v3.py",
    "src/validate_flux_mapping_v31.py",
    "src/inference_v3.py",
    "src/source_hardness_v3.py",
    "src/production_grid_v3.py",
    "src/validate_grid_domain_v3.py",
    "src/train_emulator_v3.py",
    "src/synthetic_recovery_v3.py",
    "src/sbc_v31.py",
    "src/systematic_recovery_v3.py",
    "src/selection_forward_v31.py",
    "src/prepare_survey_v3.py",
    "src/run_survey_worker_v3.py",
    "src/validate_stage_v3.py",
    "src/small_stage_sensitivity_v31.py",
    "src/export_survey_v3.py",
    "src/monitor_survey_v3.py",
    "src/preflight_v3.py",
    "src/run_pipeline_v3.py",
    "src/monitor_pipeline_v3.py",
    "scripts/start_grid_v3.ps1",
    "scripts/stop_grid_v3.ps1",
    "scripts/start_ionrad_v3.ps1",
    "scripts/stop_ionrad_v3.ps1",
    "scripts/start_pipeline_v3.ps1",
]


def atomic_replace(
    temporary: Path,
    destination: Path,
    *,
    attempts: int = 120,
    initial_delay_seconds: float = 0.05,
    maximum_delay_seconds: float = 0.5,
) -> None:
    """Replace a file atomically, tolerating transient Windows reader locks.

    The pipeline monitors read manifests, state files, and heartbeats while the
    corresponding worker updates them.  On Windows a reader can briefly prevent
    ``os.replace`` even though both paths are valid.  Retrying only that specific
    error preserves atomic publication without hiding other filesystem failures.
    """

    if attempts < 1:
        raise ValueError("attempts must be at least one")
    delay = max(float(initial_delay_seconds), 0.0)
    for attempt in range(attempts):
        try:
            os.replace(temporary, destination)
            return
        except PermissionError:
            if attempt + 1 == attempts:
                raise
            time.sleep(delay)
            delay = min(max(delay * 1.5, 0.001), float(maximum_delay_seconds))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def current_manifest(project_root: Path = Path.cwd()) -> dict:
    missing = [name for name in CODE_FILES if not (project_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Code manifest inputs are missing: {missing}")
    return {
        "schema_version": 1,
        "scientific_role": "exact IonRad v3 production-code freeze",
        "files": {name: file_sha256(project_root / name) for name in CODE_FILES},
    }


def write_manifest(path: Path, project_root: Path = Path.cwd()) -> dict:
    value = current_manifest(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)
    return value


def verify_manifest(path: Path, project_root: Path = Path.cwd()) -> tuple[bool, dict]:
    if not path.exists():
        return False, {"missing_manifest": str(path)}
    frozen = json.loads(path.read_text(encoding="utf-8"))
    current = current_manifest(project_root)
    differences = {
        name: {"frozen": frozen.get("files", {}).get(name), "current": checksum}
        for name, checksum in current["files"].items()
        if frozen.get("files", {}).get(name) != checksum
    }
    extra = sorted(set(frozen.get("files", {})) - set(current["files"]))
    return not differences and not extra, {"differences": differences, "extra": extra}


__all__ = [
    "CODE_FILES",
    "atomic_replace",
    "current_manifest",
    "file_sha256",
    "verify_manifest",
    "write_manifest",
]
