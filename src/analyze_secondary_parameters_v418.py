"""Audit information in exact posteriors without changing the frozen scope."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc
import yaml

from provenance_v3 import file_sha256
from run_reference_stage1000_v410 import collect, load_context
from screen_observation_model_v405 import atomic_json
from source_hardness_v3 import HardnessInterpolator


HARDNESS_NAMES = ["h_He", "h_Oplus", "h_Neplus", "h_Heplus"]


def histogram_information(
    values: np.ndarray, edges: np.ndarray, prior_probabilities: np.ndarray
) -> float:
    counts, _ = np.histogram(values, bins=edges)
    posterior = counts.astype(float)
    posterior /= max(float(np.sum(posterior)), 1.0)
    prior = np.maximum(np.asarray(prior_probabilities, dtype=float), 1e-12)
    prior /= np.sum(prior)
    positive = posterior > 0
    return float(np.sum(posterior[positive] * np.log(posterior[positive] / prior[positive])))


def weighted_fraction(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weights * values.astype(float)) / np.sum(weights))


def audit(config_path: Path) -> dict:
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    reference_path = Path(settings["reference_settings"])
    reference, rows, provenance, records = collect(reference_path)
    if len(records) != 1000 or not all(
        item.get("status") == "success" and item.get("valid") is True
        for item in records
    ):
        raise RuntimeError("The exact reference stage is not 1000/1000 valid.")
    scope_path = Path(settings["scientific_scope"])
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    if scope.get("scientific_scope_frozen") is not True:
        raise RuntimeError("The v4.1.0 scientific scope is not frozen.")
    recovery_path = Path(settings["same_family_recovery"])
    recovery = json.loads(recovery_path.read_text(encoding="utf-8"))
    if recovery.get("numerical_bias_and_coverage_gate_passed") is not True:
        raise RuntimeError("Same-family numerical recovery evidence is absent.")

    _, _, base, _, _, _, _, _, _, _ = load_context(reference_path)
    source_path = Path(settings["source_hardness_table"])
    interpolator = HardnessInterpolator.from_csv(source_path, "binary_burst")
    sobol = qmc.Sobol(d=2, scramble=True, seed=int(settings["seed"]))
    unit = sobol.random_base2(int(settings["prior_sobol_power"]))
    age_bounds = base["grid"]["axes"]["source_logAgeYr"]
    metallicity_bounds = base["grid"]["axes"]["stellar_logZ_absolute"]
    prior_age = float(age_bounds[0]) + unit[:, 0] * (
        float(age_bounds[1]) - float(age_bounds[0])
    )
    prior_metallicity = float(metallicity_bounds[0]) + unit[:, 1] * (
        float(metallicity_bounds[1]) - float(metallicity_bounds[0])
    )
    prior_hardness = interpolator.evaluate(prior_age, prior_metallicity)
    bins = int(settings["histogram_bins"])
    prior_specification: dict[str, dict] = {}
    direct_bounds = {
        "logU": base["grid"]["axes"]["logU"],
        "lognH": base["grid"]["axes"]["lognH"],
    }
    for name, bounds in direct_bounds.items():
        edges = np.linspace(float(bounds[0]), float(bounds[1]), bins + 1)
        prior_specification[name] = {
            "edges": edges,
            "probabilities": np.full(bins, 1.0 / bins),
            "variance": (float(bounds[1]) - float(bounds[0])) ** 2 / 12.0,
        }
    table_hardness = pd.read_csv(source_path)
    table_hardness = table_hardness[table_hardness.family == "binary_burst"]
    for name in HARDNESS_NAMES:
        values = prior_hardness[name].to_numpy(float)
        low = min(float(np.min(values)), float(table_hardness[name].min()))
        high = max(float(np.max(values)), float(table_hardness[name].max()))
        margin = max((high - low) * 1e-9, 1e-12)
        edges = np.linspace(low - margin, high + margin, bins + 1)
        counts, _ = np.histogram(values, bins=edges)
        probabilities = np.maximum(counts.astype(float), 1.0)
        probabilities /= np.sum(probabilities)
        prior_specification[name] = {
            "edges": edges,
            "probabilities": probabilities,
            "variance": float(np.var(values, ddof=1)),
        }

    threshold_kl = float(settings["minimum_information_gain_nats"])
    threshold_shrinkage = float(settings["minimum_variance_shrinkage"])
    output_rows = []
    sorted_records = sorted(records, key=lambda value: int(value["analysis_order"]))
    for record in sorted_records:
        sample_path = Path(record["sample_file"])
        if not sample_path.is_file() or file_sha256(sample_path) != record["sample_file_sha256"]:
            raise RuntimeError(f"Posterior sample checksum failed: {sample_path}")
        samples = np.asarray(np.load(sample_path)["samples"], dtype=float)
        names = list(record["posterior"]["parameter_names"])
        derived = interpolator.evaluate(
            samples[:, names.index("source_logAgeYr")],
            samples[:, names.index("stellar_logZ_absolute")],
        )
        values_by_name = {
            "logU": samples[:, names.index("logU")],
            "lognH": samples[:, names.index("lognH")],
            **{name: derived[name].to_numpy(float) for name in HARDNESS_NAMES},
        }
        row = {
            "analysis_order": int(record["analysis_order"]),
            "row_index": int(record["row_index"]),
            "object_group_id": int(record["object_group_id"]),
            "panel": str(record["panel"]),
            "population_weight": float(record["population_weight"]),
        }
        for name, values in values_by_name.items():
            specification = prior_specification[name]
            variance = float(np.var(values, ddof=1))
            shrinkage = 1.0 - variance / float(specification["variance"])
            information = histogram_information(
                values,
                np.asarray(specification["edges"]),
                np.asarray(specification["probabilities"]),
            )
            q16, q50, q84 = np.quantile(values, [0.16, 0.50, 0.84])
            informative = information >= threshold_kl and shrinkage >= threshold_shrinkage
            row.update(
                {
                    f"{name}_q16": float(q16),
                    f"{name}_q50": float(q50),
                    f"{name}_q84": float(q84),
                    f"{name}_kl_to_prior_nats": information,
                    f"{name}_variance_shrinkage": shrinkage,
                    f"{name}_information_gate_passed": bool(informative),
                }
            )
        output_rows.append(row)

    frame = pd.DataFrame(output_rows).sort_values("analysis_order").reset_index(drop=True)
    probability = frame.panel.eq("probability_sample").to_numpy()
    stress = frame.panel.eq("certainty_stress").to_numpy()
    weights = frame.population_weight.to_numpy(float)
    summary = {}
    for name in ["logU", "lognH", *HARDNESS_NAMES]:
        informative = frame[f"{name}_information_gate_passed"].to_numpy(bool)
        kl = frame[f"{name}_kl_to_prior_nats"].to_numpy(float)
        shrinkage = frame[f"{name}_variance_shrinkage"].to_numpy(float)
        summary[name] = {
            "probability_cases": int(np.sum(probability)),
            "unweighted_probability_information_gate_fraction": float(
                np.mean(informative[probability])
            ),
            "design_weighted_probability_information_gate_fraction": weighted_fraction(
                informative[probability], weights[probability]
            ),
            "stress_information_gate_fraction": float(np.mean(informative[stress])),
            "probability_median_kl_to_prior_nats": float(np.median(kl[probability])),
            "probability_median_variance_shrinkage": float(
                np.median(shrinkage[probability])
            ),
            "information_is_not_recoverability": True,
        }

    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    table_path = root / "secondary_parameter_information_v418.csv.gz"
    frame.to_csv(table_path, index=False, compression="gzip")
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "secondary_parameter_information_audit_complete",
        "cases": len(frame),
        "probability_cases": int(np.sum(probability)),
        "stress_cases": int(np.sum(stress)),
        "thresholds": {
            "minimum_information_gain_nats": threshold_kl,
            "minimum_variance_shrinkage": threshold_shrinkage,
        },
        "summary": summary,
        "scope_verdict": {
            "logU_population_reportable": False,
            "logU_reason": "out-of-family DIG recovery bias 0.325 dex exceeds the frozen robustness gate",
            "lognH_population_reportable": False,
            "lognH_reason": "out-of-family recovery bias 0.621 dex exceeds the frozen robustness gate",
            "hardness_unconditional_population_reportable": False,
            "hardness_reason": "information in real-data posteriors is necessary but does not replace out-of-family robustness, prior stability, or the failed universal-mode confirmation",
            "hardness_per_object_conditional_outputs_allowed": True,
            "latent_source_age_or_stellar_Z_reportable": False,
            "scope_changed": False,
        },
        "same_family_context": {
            "numerical_bias_and_coverage_gate_passed": recovery[
                "numerical_bias_and_coverage_gate_passed"
            ],
            "complete_same_family_gate_passed": recovery[
                "same_family_recovery_gate_passed"
            ],
            "note": "Same-family recovery is necessary but not sufficient for real-galaxy population reporting.",
        },
        "provenance": {
            "settings_sha256": file_sha256(config_path),
            "reference_settings_sha256": file_sha256(reference_path),
            "reference_summary_sha256": file_sha256(
                Path(reference["output_root"]) / "reference_stage1000_summary_v410.json"
            ),
            "scientific_scope_sha256": file_sha256(scope_path),
            "same_family_recovery_sha256": file_sha256(recovery_path),
            "source_hardness_table_sha256": file_sha256(source_path),
            "output_table_sha256": file_sha256(table_path),
            "runner_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(result, root / "secondary_parameter_audit_v418.json")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/secondary_parameter_audit_v418.yaml")
    args = parser.parse_args()
    audit(Path(args.config))


if __name__ == "__main__":
    main()
