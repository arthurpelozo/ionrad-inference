"""Post-gate diagnostic for v4 same-family CLOUDY recovery.

This script is read-only with respect to case results.  It quantifies finite-
sample and clustered uncertainty without changing any frozen gate or rerunning
noise realizations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
import yaml

from inference_v3 import load_artifacts
from inference_v40 import load_v40_amendment
from provenance_v3 import atomic_replace, file_sha256
from recovery_v40 import collect_records
from sbc_v40 import configure_candidate


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def exact_coverage(count: int, total: int, nominal: float) -> dict:
    result = binomtest(count, total, nominal)
    interval = result.proportion_ci(confidence_level=0.95, method="exact")
    return {
        "covered": count,
        "total": total,
        "fraction": count / total,
        "exact_95pct_interval": [float(interval.low), float(interval.high)],
        "one_sided_pvalue_below_nominal": float(
            binomtest(count, total, nominal, alternative="less").pvalue
        ),
        "two_sided_pvalue_against_nominal": float(result.pvalue),
    }


def clustered_interval(
    values: np.ndarray,
    model_ids: np.ndarray,
    seed: int,
    draws: int = 20_000,
) -> list[float]:
    unique = np.unique(model_ids)
    grouped = {name: values[model_ids == name] for name in unique}
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws, dtype=float)
    for index in range(draws):
        chosen = rng.choice(unique, len(unique), replace=True)
        numerator = sum(float(np.sum(grouped[name])) for name in chosen)
        denominator = sum(len(grouped[name]) for name in chosen)
        estimates[index] = numerator / denominator
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def grouped_coverage(values: np.ndarray, labels: np.ndarray) -> dict:
    output = {}
    for label in sorted(set(labels.tolist())):
        selected = labels == label
        output[str(label)] = {
            "cases": int(np.sum(selected)),
            "coverage": float(np.mean(values[selected])),
        }
    return output


def quantile_labels(values: np.ndarray) -> np.ndarray:
    boundaries = np.quantile(values, [0.25, 0.5, 0.75])
    return np.asarray(
        [f"q{index + 1}" for index in np.digitize(values, boundaries)],
        dtype=object,
    )


def diagnose(config_path: Path) -> dict:
    settings, _, records = collect_records(config_path)
    valid = [record for record in records if record["status"] == "success" and record["valid"]]
    invalid = [record for record in records if record["status"] == "success" and not record["valid"]]
    base_path = Path(settings["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    amendment = load_v40_amendment(Path(settings["likelihood_amendment"]))
    configured = configure_candidate(base, amendment, settings)
    artifacts = load_artifacts(configured, base_path)

    model_ids = np.asarray([record["model_id"] for record in valid], dtype=object)
    physical = np.asarray(
        [record["truth"][: len(artifacts.features)] for record in valid], dtype=float
    )
    scaled = artifacts.x_scaler.transform(physical)
    nearest_distance = np.asarray(
        artifacts.local_feature_tree.query(scaled, k=1)[0], dtype=float
    )
    distance_quartile = quantile_labels(nearest_distance)
    line_counts = np.asarray(
        [record["observation_pattern"]["likelihood_fluxes_including_Hbeta"] for record in valid],
        dtype=int,
    )
    line_groups = np.asarray(
        ["le9" if value <= 9 else "10" if value == 10 else "ge11" for value in line_counts],
        dtype=object,
    )
    acceptance_warning = np.asarray(
        [record["result"]["legacy_acceptance_interval_warning"] for record in valid],
        dtype=bool,
    )

    derived_names = valid[0]["derived_names"]
    derived_truth = np.asarray([record["derived_truth"] for record in valid], dtype=float)
    derived = {}
    coverage_matrix = []
    for index, name in enumerate(derived_names):
        q025 = np.asarray([record["result"]["derived_source"]["q025"][index] for record in valid])
        q16 = np.asarray([record["result"]["derived_source"]["q16"][index] for record in valid])
        q50 = np.asarray([record["result"]["derived_source"]["q50"][index] for record in valid])
        q84 = np.asarray([record["result"]["derived_source"]["q84"][index] for record in valid])
        q975 = np.asarray([record["result"]["derived_source"]["q975"][index] for record in valid])
        truth = derived_truth[:, index]
        covered68 = (truth >= q16) & (truth <= q84)
        covered95 = (truth >= q025) & (truth <= q975)
        coverage_matrix.append(covered68)
        hardness_quartile = quantile_labels(truth)
        widths68 = q84 - q16
        outside68 = np.where(~covered68)[0]
        missing_flags = {}
        for line in ("HeI5876_Hb", "ArIII7135_Hb", "NeIII3869_Hb", "OII3726_Hb", "OII3729_Hb"):
            selected = np.asarray(
                [line in record["observation_pattern"]["missing_individual_lines"] for record in valid],
                dtype=bool,
            )
            if np.any(selected):
                missing_flags[line] = {
                    "cases": int(np.sum(selected)),
                    "coverage68": float(np.mean(covered68[selected])),
                }
        derived[name] = {
            "coverage68": exact_coverage(int(np.sum(covered68)), len(valid), 0.68),
            "coverage95": exact_coverage(int(np.sum(covered95)), len(valid), 0.95),
            "model_cluster_bootstrap_95pct_interval_for_coverage68": clustered_interval(
                covered68.astype(float), model_ids, 20261030 + index
            ),
            "median_bias": float(np.median(q50 - truth)),
            "median_68pct_interval_width": float(np.median(widths68)),
            "coverage68_by_hardness_quartile": grouped_coverage(covered68, hardness_quartile),
            "coverage68_by_training_distance_quartile": grouped_coverage(covered68, distance_quartile),
            "coverage68_by_likelihood_line_count": grouped_coverage(covered68, line_groups),
            "coverage68_by_legacy_acceptance_warning": {
                "warning": {
                    "cases": int(np.sum(acceptance_warning)),
                    "coverage": float(np.mean(covered68[acceptance_warning])) if np.any(acceptance_warning) else None,
                },
                "no_warning": {
                    "cases": int(np.sum(~acceptance_warning)),
                    "coverage": float(np.mean(covered68[~acceptance_warning])),
                },
            },
            "coverage68_when_specific_line_missing": missing_flags,
            "outside_68_case_ids": [int(valid[position]["case_id"]) for position in outside68],
        }

    coverage_matrix = np.asarray(coverage_matrix, dtype=bool).T
    overlap = {}
    for left in range(len(derived_names)):
        for right in range(left + 1, len(derived_names)):
            left_fail = ~coverage_matrix[:, left]
            right_fail = ~coverage_matrix[:, right]
            overlap[f"{derived_names[left]}__{derived_names[right]}"] = {
                "both_fail_68": int(np.sum(left_fail & right_fail)),
                "either_fails_68": int(np.sum(left_fail | right_fail)),
                "phi_correlation": float(
                    np.corrcoef(left_fail.astype(float), right_fail.astype(float))[0, 1]
                ),
            }

    invalid_details = []
    for record in invalid:
        diagnostics = record["result"]["diagnostics"]
        invalid_details.append(
            {
                "case_id": int(record["case_id"]),
                "model_id": record["model_id"],
                "steps": int(diagnostics["steps"]),
                "iat_ess_converged": bool(diagnostics["iat_ess_converged"]),
                "acceptance_fraction": float(diagnostics["acceptance_fraction"]),
                "maximum_tau": float(np.max(diagnostics["tau"])),
                "minimum_ess": float(np.min(diagnostics["ess"])),
            }
        )

    output = {
        "schema_version": 1,
        "diagnostic_only_no_gate_or_threshold_change": True,
        "cases_valid": len(valid),
        "cases_invalid": len(invalid),
        "unique_cloudy_models_among_valid": len(np.unique(model_ids)),
        "derived_hardness": derived,
        "coverage_failure_overlap": overlap,
        "invalid_sampler_cases": invalid_details,
        "interpretation_guards": {
            "do_not_rerun_with_a_new_noise_seed_to_seek_a_pass": True,
            "do_not_relax_the_frozen_coverage_bound": True,
            "diagnose_before_any_model_change": True,
        },
        "provenance": {
            "recovery_config_sha256": file_sha256(config_path),
            "recovery_summary_sha256": file_sha256(
                Path(settings["output_root"]) / "same_family_recovery_summary_v40.json"
            ),
            "diagnostic_code_sha256": file_sha256(Path("src/diagnose_recovery_v40.py")),
        },
    }
    output_path = Path(settings["output_root"]) / "recovery_diagnostic_v40.json"
    atomic_json(output, output_path)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/recovery_v40.yaml")
    args = parser.parse_args()
    print(json.dumps(diagnose(Path(args.config)), indent=2))


if __name__ == "__main__":
    main()
