"""Validate the memory-stable v3.3 backend on an exact SBC reproduction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import inference_v3
from diagnose_sbc_case_v32 import atomic_json, reproduce_case
from inference_sampler_v33 import one_ensemble_preallocated
from sbc_v32 import load_context


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--sampler-amendment", default="config/sampler_v32.yaml")
    parser.add_argument("--case-id", type=int, default=0)
    parser.add_argument("--maximum-steps", type=int, default=20000)
    parser.add_argument("--output")
    args = parser.parse_args()

    config_path = Path(args.config)
    config, _, _ = load_context(config_path, Path(args.sampler_amendment))
    if args.maximum_steps < int(config["inference"]["sampler"]["maximum_steps"]):
        raise ValueError("maximum-steps cannot reduce the verified v3.2 ceiling")
    config["inference"]["sampler"]["maximum_steps"] = args.maximum_steps
    inference_v3.one_ensemble = one_ensemble_preallocated
    result = reproduce_case(config, config_path, args.case_id)
    result["sampler_backend_amendment"] = {
        "backend": "preallocated_memory_v33",
        "maximum_steps": args.maximum_steps,
        "posterior_or_proposal_changed": False,
    }
    output = Path(args.output) if args.output else Path(
        "runs/ionrad_v3_20260910/recovery/sbc/diagnostics"
    ) / f"sbc_{args.case_id:04d}_preallocated_v33.json"
    atomic_json(result, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "case_id": args.case_id,
                "valid": result["valid"],
                "diagnostics": result["diagnostics"],
                "reproduction_checks": result.get("reproduction_checks"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
