"""Audited v3.9 runtime layered over the frozen v3 scientific model."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

import inference_v3
from inference_sampler_v34 import VectorizedFluxPosterior
from inference_sampler_v35 import one_ensemble_extended
from production_grid_v2 import sha256_file
from provenance_v3 import file_sha256, verify_manifest
import synthetic_recovery_v35


def manifest_hashes(files: list[str]) -> dict[str, str | None]:
    return {
        name: file_sha256(Path(name)) if Path(name).is_file() else None
        for name in files
    }


def verify_runtime_manifest(path: Path, files: list[str]) -> tuple[bool, dict]:
    if not path.is_file():
        return False, {"missing": str(path)}
    value = json.loads(path.read_text(encoding="utf-8"))
    actual = manifest_hashes(files)
    expected = value.get("files", {})
    differences = {
        name: {"expected": expected.get(name), "actual": digest}
        for name, digest in actual.items()
        if expected.get(name) != digest
    }
    extra = sorted(set(expected) - set(actual))
    return not differences and not extra, {"differences": differences, "extra": extra}


def load_context(
    config_path: Path = Path("config/galaxy_v3.yaml"),
    runtime_path: Path = Path("config/runtime_v39.yaml"),
    require_v39_manifest: bool = True,
) -> tuple[dict, dict]:
    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    if Path(runtime["base_config"]) != config_path:
        raise RuntimeError("v3.9 runtime points to another base configuration.")
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ok, detail = verify_manifest(Path(base["paths"]["code_manifest"]))
    if not ok:
        raise RuntimeError(f"Frozen v3 scientific code failed verification: {detail}")

    # Reuse the already-audited v3.5 loader so its vectorization diagnostic and
    # inherited sampler provenance are checked before applying the lower v3.9
    # operational ceiling.
    config, _, _ = synthetic_recovery_v35.load_context(
        config_path, Path(runtime["inherited_runtime"])
    )
    config = copy.deepcopy(config)
    sampler = config["inference"]["sampler"]
    for key in (
        "maximum_steps",
        "dense_autocorr_checks_until_steps",
        "late_autocorr_check_interval_steps",
    ):
        sampler[key] = int(runtime["sampler_override"][key])

    survey_path = Path(runtime["survey_amendment"])
    survey = yaml.safe_load(survey_path.read_text(encoding="utf-8"))
    if Path(survey["base_config"]) != config_path:
        raise RuntimeError("Survey and runtime amendments refer to different base configs.")
    if int(survey["sampler_runtime"]["maximum_steps"]) != sampler["maximum_steps"]:
        raise RuntimeError("Survey and runtime amendments disagree on the sampler ceiling.")

    if require_v39_manifest:
        manifest_path = Path(runtime["runtime_manifest"])
        valid, manifest_detail = verify_runtime_manifest(
            manifest_path, list(runtime["frozen_files"])
        )
        if not valid:
            raise RuntimeError(f"v3.9 runtime provenance failed: {manifest_detail}")
    return config, runtime


def activate_runtime() -> None:
    """Substitute only the numerically tested sampler implementation."""
    inference_v3.FluxPosterior = VectorizedFluxPosterior
    inference_v3.one_ensemble = one_ensemble_extended


def provenance(config: dict, config_path: Path, runtime_path: Path, runtime: dict) -> dict:
    survey_path = Path(runtime["survey_amendment"])
    inherited = Path(runtime["inherited_runtime"])
    return {
        "base_config_sha256": sha256_file(config_path),
        "base_code_manifest_sha256": file_sha256(Path(config["paths"]["code_manifest"])),
        "survey_amendment_sha256": sha256_file(survey_path),
        "inherited_runtime_sha256": sha256_file(inherited),
        "runtime_v39_sha256": sha256_file(runtime_path),
        "runtime_v39_manifest_sha256": file_sha256(Path(runtime["runtime_manifest"])),
        "emulator_metrics_sha256": sha256_file(
            Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"
        ),
        "structural_envelope_sha256": sha256_file(
            Path(config["paths"]["structural_systematics_covariance"])
        ),
        "sampler_backend": "preallocated_vectorized_extended_v35",
        "maximum_steps": int(config["inference"]["sampler"]["maximum_steps"]),
    }


__all__ = [
    "activate_runtime",
    "load_context",
    "manifest_hashes",
    "provenance",
    "verify_runtime_manifest",
]
