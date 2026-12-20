"""Apply the frozen v4.0.2 reported-interval calibration to posterior summaries."""

from __future__ import annotations

import json
from pathlib import Path

from calibrate_reported_intervals_v402 import scaled_bounds


DEFAULT_CALIBRATION = Path(
    "runs/ionrad_v3_20260910/observation_model_v40/"
    "reported_interval_calibration_v402.json"
)


def load_calibration(path: Path = DEFAULT_CALIBRATION) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("reported_interval_calibration_gate_passed") is not True:
        raise RuntimeError("The v4.0.2 reported-interval calibration gate is false.")
    if value.get("v401_independent_confirmation_gate_remains_failed") is not True:
        raise RuntimeError("The superseded v4.0.1 failure was not preserved.")
    if value.get("catalog_recipe", {}).get("not_a_Bayesian_credible_interval") is not True:
        raise RuntimeError("The calibrated-interval interpretation is absent.")
    return value


def _summary_for(result: dict, name: str, kind: str) -> tuple[dict, int]:
    if kind == "physical_parameter":
        source = result
        index = result["parameter_names"].index(name)
    elif kind == "derived_hardness":
        source = result["derived_source"]
        names = [item["name"] for item in source["information"]]
        index = names.index(name)
    else:
        raise ValueError(f"Unknown calibrated output kind: {kind}")
    return source, index


def apply_calibration(result: dict, calibration: dict) -> dict:
    outputs = {}
    factors = calibration["catalog_recipe"]["scale_factors"]
    for name, specification in calibration["outputs"].items():
        source, index = _summary_for(result, name, specification["kind"])
        median = float(source["q50"][index])
        support = tuple(map(float, specification["support"]))
        low68, high68 = scaled_bounds(
            median,
            float(source["q16"][index]),
            float(source["q84"][index]),
            float(factors[name]["0.68"]),
            support,
        )
        low95, high95 = scaled_bounds(
            median,
            float(source["q025"][index]),
            float(source["q975"][index]),
            float(factors[name]["0.95"]),
            support,
        )
        outputs[name] = {
            "kind": specification["kind"],
            "median": median,
            "raw_equal_tail_posterior": {
                "q025": float(source["q025"][index]),
                "q16": float(source["q16"][index]),
                "q84": float(source["q84"][index]),
                "q975": float(source["q975"][index]),
            },
            "cross_validated_conformal_marginal_coverage_interval": {
                "coverage68": [low68, high68],
                "coverage95": [low95, high95],
            },
            "support": list(support),
            "scale_factors": factors[name],
        }
    return {
        "schema_version": 1,
        "interval_label": "cross-validated conformal marginal-coverage interval",
        "not_a_Bayesian_credible_interval": True,
        "posterior_medians_unchanged": True,
        "outputs": outputs,
    }


__all__ = ["DEFAULT_CALIBRATION", "apply_calibration", "load_calibration"]
