"""Freeze and verify the exact code used by the IonRad v2 pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path


CODE_FILES = [
    "config/galaxy.yaml",
    "requirements-v2.txt",
    "src/build_observation_table_v2.py",
    "src/dust_parameter_sensitivity_v2.py",
    "src/export_survey_v2.py",
    "src/inference_v2.py",
    "src/monitor_survey_v2.py",
    "src/preflight_v2.py",
    "src/prepare_survey_v2.py",
    "src/production_grid_v2.py",
    "src/provenance_v2.py",
    "src/run_cloudy_dust_sensitivity_v2.py",
    "src/run_cloudy_bpass_pilot_v2.py",
    "src/run_cloudy_pilot_v2.py",
    "src/run_survey_worker_v2.py",
    "src/synthetic_recovery_v2.py",
    "src/train_emulator_v2.py",
    "src/validate_grid_domain_v2.py",
    "src/validate_stage_v2.py",
    "scripts/start_ionrad_v2.ps1",
    "scripts/stop_grid_v2.ps1",
    "scripts/stop_ionrad_v2.ps1",
]


def file_sha256(path: Path) -> str:
    import hashlib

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
        "scientific_role": "exact IonRad v2 production code freeze",
        "files": {
            name: file_sha256(project_root / name)
            for name in CODE_FILES
        },
    }


def write_manifest(path: Path, project_root: Path = Path.cwd()) -> dict:
    value = current_manifest(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)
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
