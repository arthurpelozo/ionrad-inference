"""v3.5 entry point for extended same-family recovery.

This thin audited layer reuses the transactional v3.4 case controller while
substituting only the measured extended ceiling and conservative late-chain
autocorrelation-check schedule.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import yaml

import inference_v3
from inference_sampler_v34 import VectorizedFluxPosterior
from inference_sampler_v35 import one_ensemble_extended
from production_grid_v2 import sha256_file
from provenance_v3 import file_sha256
import sbc_v33
import synthetic_recovery_v34 as controller


def load_context(config_path: Path, runtime_path: Path):
    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    if Path(runtime["base_config"]) != config_path:
        raise RuntimeError("Runtime amendment points to another base config.")
    config, _, _, _, _ = sbc_v33.load_context(
        config_path, Path(runtime["sampler_amendment"])
    )
    sampler = config["inference"]["sampler"]
    sampler["maximum_steps"] = int(runtime["sampler_override"]["maximum_steps"])
    sampler["dense_autocorr_checks_until_steps"] = int(
        runtime["sampler_override"]["dense_autocorr_checks_until_steps"]
    )
    sampler["late_autocorr_check_interval_steps"] = int(
        runtime["sampler_override"]["late_autocorr_check_interval_steps"]
    )
    manifest_path = Path(runtime["runtime_manifest"])
    ok, detail = controller.verify_runtime_manifest(
        manifest_path, list(runtime["frozen_files"])
    )
    if not ok:
        raise RuntimeError(f"v3.5 runtime provenance failed: {detail}")
    diagnostic = json.loads(
        Path(runtime["vectorization_diagnostic"]).read_text(encoding="utf-8")
    )
    if diagnostic.get("accepted_for_use") is not True:
        raise RuntimeError("Vectorized likelihood equivalence is not accepted.")
    return config, runtime, manifest_path


def activate_runtime() -> None:
    inference_v3.FluxPosterior = VectorizedFluxPosterior
    inference_v3.one_ensemble = one_ensemble_extended


def provenance(
    config: dict,
    config_path: Path,
    runtime_path: Path,
    runtime: dict,
    manifest_path: Path,
) -> dict:
    return {
        "base_config_sha256": sha256_file(config_path),
        "base_code_manifest_sha256": file_sha256(
            Path(config["paths"]["code_manifest"])
        ),
        "sampler_v33_amendment_sha256": sha256_file(
            Path(runtime["sampler_amendment"])
        ),
        "sampler_v33_manifest_sha256": file_sha256(
            Path(runtime["sampler_manifest"])
        ),
        "runtime_v34_manifest_sha256": file_sha256(
            Path(runtime["runtime_v34_manifest"])
        ),
        "runtime_v35_amendment_sha256": sha256_file(runtime_path),
        "runtime_v35_manifest_sha256": file_sha256(manifest_path),
        "vectorization_diagnostic_sha256": sha256_file(
            Path(runtime["vectorization_diagnostic"])
        ),
        "maximum_steps": int(
            config["inference"]["sampler"]["maximum_steps"]
        ),
    }


def main() -> None:
    controller.load_context = load_context
    controller.activate_runtime = activate_runtime
    controller.provenance = provenance
    # The controller uses its module filename when creating one-case child
    # processes.  Point it to this audited entry point so children apply v3.5.
    controller.__file__ = __file__
    if "--runtime-amendment" not in sys.argv:
        sys.argv.extend(
            ["--runtime-amendment", "config/runtime_v35.yaml"]
        )
    controller.main()


if __name__ == "__main__":
    main()
