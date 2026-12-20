"""Final audited runtime extension of the v3.7 multimodal fallback.

The posterior, move mixture, initialization, and convergence requirements are
unchanged.  This layer only raises the hard ceiling to 800,000 steps, reduces
late-chain IAT evaluation overhead, and runs one case at a time to bound RAM.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from production_grid_v2 import sha256_file
from provenance_v3 import file_sha256
import synthetic_recovery_v34 as recovery_controller
import fallback_recovery_v37 as controller


_load_v37_context = controller.load_context


def load_context(config_path: Path, fallback_path: Path):
    settings = yaml.safe_load(fallback_path.read_text(encoding="utf-8"))
    if Path(settings["base_config"]) != config_path:
        raise RuntimeError("v3.8 amendment points to another base config.")

    v37_path = Path(settings["fallback_v37_amendment"])
    config, _, v37_manifest, runtime, runtime_manifest = _load_v37_context(
        config_path, v37_path
    )
    declared_v37_manifest = Path(settings["fallback_v37_manifest"])
    if v37_manifest != declared_v37_manifest:
        raise RuntimeError("v3.8 does not reference the verified v3.7 manifest.")

    sampler = config["inference"]["sampler"]
    sampler["maximum_steps"] = int(settings["sampler"]["maximum_steps"])
    sampler["dense_autocorr_checks_until_steps"] = int(
        settings["sampler"]["dense_autocorr_checks_until_steps"]
    )
    sampler["late_autocorr_check_interval_steps"] = int(
        settings["sampler"]["late_autocorr_check_interval_steps"]
    )

    manifest_path = Path(settings["fallback_manifest"])
    ok, detail = recovery_controller.verify_runtime_manifest(
        manifest_path, list(settings["frozen_files"])
    )
    if not ok:
        raise RuntimeError(f"v3.8 fallback provenance failed: {detail}")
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
        "fallback_v37_amendment_sha256": sha256_file(
            Path(settings["fallback_v37_amendment"])
        ),
        "fallback_v37_manifest_sha256": file_sha256(
            Path(settings["fallback_v37_manifest"])
        ),
        "fallback_v38_amendment_sha256": sha256_file(fallback_path),
        "fallback_v38_manifest_sha256": file_sha256(manifest_path),
        "maximum_steps": int(config["inference"]["sampler"]["maximum_steps"]),
    }


def main() -> None:
    controller.load_context = load_context
    controller.provenance = provenance
    # The v3.7 controller launches its own filename for one-case children.
    # Point it to this entry point so every child applies and verifies v3.8.
    controller.__file__ = __file__
    if "--fallback-amendment" not in sys.argv:
        sys.argv.extend(["--fallback-amendment", "config/fallback_v38.yaml"])
    controller.main()


if __name__ == "__main__":
    main()
