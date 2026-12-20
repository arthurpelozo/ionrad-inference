"""Correct v4.2.0 by using weighted empirical-CDF ranks for Spearman rho."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

import audit_selection_positivity_v420 as engine
from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


def weighted_midrank(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return midpoints of the weighted empirical CDF, including ties."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    sorted_weights = weights[order]
    ranks = np.empty(len(values), dtype=float)
    cumulative = 0.0
    start = 0
    total = float(np.sum(sorted_weights))
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        group_weight = float(np.sum(sorted_weights[start:stop]))
        ranks[order[start:stop]] = (cumulative + 0.5 * group_weight) / total
        cumulative += group_weight
        start = stop
    return ranks


def weighted_spearman(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    weights = weights / np.sum(weights)
    rx = weighted_midrank(x, weights)
    ry = weighted_midrank(y, weights)
    rx -= np.sum(weights * rx)
    ry -= np.sum(weights * ry)
    return float(
        np.sum(weights * rx * ry)
        / np.sqrt(np.sum(weights * rx**2) * np.sum(weights * ry**2))
    )


def analyze(config_path: Path) -> dict:
    engine.weighted_spearman = weighted_spearman
    result = engine.analyze(config_path)
    result["schema_version"] = 2
    result["status"] = "corrected_weighted_rank_selection_positivity_audit_complete"
    result["metric_correction"] = {
        "supersedes": "runs/ionrad_v3_20260910/selection_positivity_v420/selection_positivity_audit_v420.json",
        "error": "v4.2.0 applied ordinary ranks before inverse-propensity weighting",
        "correction": "v4.2.0.1 uses weighted empirical-CDF midranks before the weighted Pearson step",
        "effect_on_equal_weight_results": "none",
        "effect_on_inverse_propensity_results": "material; all v4.2.0 corrected-correlation values are withdrawn",
    }
    result["provenance"]["metric_wrapper_sha256"] = file_sha256(Path(__file__))
    result["provenance"]["engine_sha256"] = file_sha256(Path(engine.__file__))
    root = Path(yaml.safe_load(config_path.read_text(encoding="utf-8"))["output_root"])
    output = root / "selection_positivity_audit_v4201.json"
    atomic_json(result, output)
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="config/selection_positivity_audit_v4201.yaml"
    )
    args = parser.parse_args()
    analyze(Path(args.config))


if __name__ == "__main__":
    main()

