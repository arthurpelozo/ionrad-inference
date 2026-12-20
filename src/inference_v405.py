"""Prospective v4.0.5 line-ablation candidates built on frozen v4.0 physics."""

from __future__ import annotations

from copy import deepcopy

from inference_v40 import candidate_config


def candidate_config_v405(base: dict, amendment: dict, candidate: str) -> dict:
    """Configure one preregistered ablation without modifying v4.0 code."""
    config = candidate_config(base, amendment, candidate)
    selected = amendment["candidates"][candidate]
    diagnostics = list(config["inference"].get("diagnostic_only_lines", []))
    for name in selected.get("diagnostic_only_additions", []):
        if name not in diagnostics:
            diagnostics.append(name)
    combined = deepcopy(config["inference"].get("combined_likelihood_lines", {}))
    for name in selected.get("remove_combined_likelihood_lines", []):
        if name not in combined:
            raise RuntimeError(
                f"Candidate {candidate!r} removes absent combined line {name!r}."
            )
        combined.pop(name)
    for output_name, settings in combined.items():
        overlap = set(settings["members"]) & set(diagnostics)
        if overlap:
            raise RuntimeError(
                f"Candidate {candidate!r} fits {output_name!r} but marks "
                f"members diagnostic-only: {sorted(overlap)}"
            )
    config["inference"]["diagnostic_only_lines"] = diagnostics
    config["inference"]["combined_likelihood_lines"] = combined
    config["inference"]["v405_candidate"] = candidate
    return config


__all__ = ["candidate_config_v405"]
