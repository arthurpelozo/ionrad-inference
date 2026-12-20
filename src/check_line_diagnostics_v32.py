"""Require the previously discrepant lines to pass each small-survey PPC gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from provenance_v3 import file_sha256, verify_manifest
from validate_grid_domain_v32 import verify_amendment


def check_stage(stage: str, amendment_path: Path) -> dict:
    if stage not in {"100", "1000"}:
        raise ValueError("The v3.2 line guard is defined for stages 100 and 1000 only.")
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    config_path = Path(amendment["base_config"])
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_ok, base_detail = verify_manifest(Path(config["paths"]["code_manifest"]))
    amendment_ok, amendment_detail = verify_amendment(Path(amendment["amendment_manifest"]))
    if not base_ok or not amendment_ok:
        raise RuntimeError(f"Frozen-code provenance failed: {base_detail}; {amendment_detail}")
    root = Path(config["paths"]["survey_root"]) / f"stage_{stage}"
    stage_path, pass_path = root / "stage_validation.json", root / "STAGE_GATE_PASSED.json"
    if not stage_path.is_file() or not pass_path.is_file():
        raise RuntimeError(f"The original stage {stage} has not passed its scientific gate.")
    result = json.loads(stage_path.read_text(encoding="utf-8"))
    marker = json.loads(pass_path.read_text(encoding="utf-8"))
    if not (
        result.get("stage_gate_passed") is True
        and marker.get("passed") is True
        and marker.get("stage_validation_sha256") == file_sha256(stage_path)
        and marker.get("config_sha256") == file_sha256(config_path)
    ):
        raise RuntimeError(f"Stage {stage} validation/marker integrity failed.")
    required = amendment["balmer_diagnostics"]["unresolved_lines_required_to_pass_stage_100_and_1000"]
    per_line = result["line_residual_diagnostics"]["by_line"]
    detail = {name: per_line.get(name, {}) for name in required}
    passed = all(item.get("passed") is True for item in detail.values())
    return {
        "stage": stage,
        "v32_discrepant_line_guard_passed": passed,
        "required_lines": required,
        "per_line": detail,
        "stage_validation_sha256": file_sha256(stage_path),
        "amendment_manifest_sha256": file_sha256(Path(amendment["amendment_manifest"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["100", "1000"])
    parser.add_argument("--amendment", default="config/observable_domain_v32.yaml")
    args = parser.parse_args()
    result = check_stage(args.stage, Path(args.amendment))
    print(json.dumps(result, indent=2))
    if not result["v32_discrepant_line_guard_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
