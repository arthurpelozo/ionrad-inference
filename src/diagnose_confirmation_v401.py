"""Combine independent CLOUDY units after the failed v4.0.1 confirmation.

The output is diagnostic only.  It preserves both failed gates and never
changes their thresholds or statuses.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
import yaml

from confirm_hardness_v401 import collect_records as collect_confirmation
from provenance_v3 import atomic_replace, file_sha256
from recovery_v40 import collect_records as collect_calibration


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def coverage_summary(values: np.ndarray, nominal: float) -> dict:
    count, total = int(np.sum(values)), len(values)
    test = binomtest(count, total, nominal)
    interval = test.proportion_ci(confidence_level=0.95, method="exact")
    return {
        "covered": count,
        "total": total,
        "fraction": count / total,
        "exact_95pct_interval": [float(interval.low), float(interval.high)],
        "two_sided_pvalue_against_nominal": float(test.pvalue),
        "one_sided_pvalue_below_nominal": float(
            binomtest(count, total, nominal, alternative="less").pvalue
        ),
        "one_sided_pvalue_above_nominal": float(
            binomtest(count, total, nominal, alternative="greater").pvalue
        ),
    }


def diagnose(settings_path: Path) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    recovery_settings, _, calibration_records = collect_calibration(
        Path(settings["recovery_config"])
    )
    _, _, _, confirmation_records = collect_confirmation(settings_path)
    first = [
        record
        for record in calibration_records
        if record["status"] == "success"
        and record["valid"]
        and int(record["replicate"]) == 0
    ]
    second = [
        record
        for record in confirmation_records
        if record["status"] == "success" and record["valid"]
    ]
    first_ids = {record["model_id"] for record in first}
    second_ids = {record["model_id"] for record in second}
    if first_ids & second_ids:
        raise RuntimeError("Independent diagnostic halves overlap.")

    physical_names = first[0]["result"]["parameter_names"]
    physical = {}
    for index, name in enumerate(physical_names):
        halves = {}
        pooled_values = {"68": [], "95": []}
        pooled_bias = []
        for label, records in (("calibration_replicate0", first), ("confirmation", second)):
            truth = np.asarray([record["truth"][index] for record in records])
            result = {
                key: np.asarray([record["result"][key][index] for record in records])
                for key in ("q025", "q16", "q50", "q84", "q975")
            }
            covered68 = (truth >= result["q16"]) & (truth <= result["q84"])
            covered95 = (truth >= result["q025"]) & (truth <= result["q975"])
            halves[label] = {
                "median_bias": float(np.median(result["q50"] - truth)),
                "coverage68": coverage_summary(covered68, 0.68),
                "coverage95": coverage_summary(covered95, 0.95),
            }
            pooled_values["68"].extend(covered68.tolist())
            pooled_values["95"].extend(covered95.tolist())
            pooled_bias.extend((result["q50"] - truth).tolist())
        physical[name] = {
            "halves": halves,
            "pooled_independent_models": {
                "median_bias": float(np.median(pooled_bias)),
                "coverage68": coverage_summary(np.asarray(pooled_values["68"]), 0.68),
                "coverage95": coverage_summary(np.asarray(pooled_values["95"]), 0.95),
            },
        }

    derived_names = first[0]["derived_names"]
    hardness = {}
    for index, name in enumerate(derived_names):
        halves = {}
        pooled_values = {"68": [], "95": []}
        pooled_bias = []
        for label, records in (("calibration_replicate0", first), ("confirmation", second)):
            truth = np.asarray([record["derived_truth"][index] for record in records])
            source = [record["result"]["derived_source"] for record in records]
            result = {
                key: np.asarray([value[key][index] for value in source])
                for key in ("q025", "q16", "q50", "q84", "q975")
            }
            covered68 = (truth >= result["q16"]) & (truth <= result["q84"])
            covered95 = (truth >= result["q025"]) & (truth <= result["q975"])
            halves[label] = {
                "median_bias": float(np.median(result["q50"] - truth)),
                "raw_coverage68": coverage_summary(covered68, 0.68),
                "raw_coverage95": coverage_summary(covered95, 0.95),
            }
            pooled_values["68"].extend(covered68.tolist())
            pooled_values["95"].extend(covered95.tolist())
            pooled_bias.extend((result["q50"] - truth).tolist())
        hardness[name] = {
            "halves": halves,
            "pooled_independent_models_raw_intervals": {
                "median_bias": float(np.median(pooled_bias)),
                "coverage68": coverage_summary(np.asarray(pooled_values["68"]), 0.68),
                "coverage95": coverage_summary(np.asarray(pooled_values["95"]), 0.95),
            },
        }

    output = {
        "schema_version": 1,
        "diagnostic_only_does_not_reverse_failed_gates": True,
        "independent_models": {
            "calibration_replicate0_valid": len(first),
            "confirmation_valid": len(second),
            "pooled": len(first) + len(second),
            "overlap": len(first_ids & second_ids),
        },
        "physical_parameters_raw_intervals": physical,
        "derived_hardness_raw_intervals": hardness,
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "recovery_summary_sha256": file_sha256(
                Path(recovery_settings["output_root"])
                / "same_family_recovery_summary_v40.json"
            ),
            "confirmation_summary_sha256": file_sha256(
                Path(settings["confirmation"]["output_root"])
                / "hardness_confirmation_summary_v401.json"
            ),
            "diagnostic_code_sha256": file_sha256(Path("src/diagnose_confirmation_v401.py")),
        },
    }
    destination = (
        Path(settings["confirmation"]["output_root"])
        / "confirmation_diagnostic_v401.json"
    )
    atomic_json(output, destination)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/hardness_calibration_v401.yaml")
    args = parser.parse_args()
    print(json.dumps(diagnose(Path(args.config)), indent=2))


if __name__ == "__main__":
    main()
