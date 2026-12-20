"""Truth-level selection correction and positivity audit for O/H--N/O.

This is deliberately an identifiability audit, not a production correction.
It learns a low-dimensional selection response under the declared simulator
population, verifies it on an independent half-sample, and then demonstrates
how sensitive a real-posterior correction is to inverse-propensity choices.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
import yaml

import inference_v3
from diagnose_population_association_v4191 import (
    load_exact_probability_sample,
    interval,
)
from provenance_v3 import file_sha256
from runtime_v39 import load_context
from screen_observation_model_v405 import atomic_json
import selection_forward_v31 as legacy_selection
from selection_forward_v39 import simulate_scenario


def weighted_spearman(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    weights = weights / np.sum(weights)
    rx = rankdata(np.asarray(x, dtype=float))
    ry = rankdata(np.asarray(y, dtype=float))
    rx -= np.sum(weights * rx)
    ry -= np.sum(weights * ry)
    return float(
        np.sum(weights * rx * ry)
        / np.sqrt(np.sum(weights * rx**2) * np.sum(weights * ry**2))
    )


def effective_sample_size(weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    return float(np.sum(weights) ** 2 / np.sum(weights**2))


def gaussian_copula_density(
    oh12: np.ndarray, logno: np.ndarray, rho: float, bounds: tuple[float, float, float, float]
) -> np.ndarray:
    oh_low, oh_high, no_low, no_high = bounds
    u = np.clip((oh12 - oh_low) / (oh_high - oh_low), 1e-8, 1.0 - 1e-8)
    v = np.clip((logno - no_low) / (no_high - no_low), 1e-8, 1.0 - 1e-8)
    if abs(rho) < 1e-12:
        return np.ones_like(u)
    z1, z2 = ndtri(u), ndtri(v)
    exponent = (
        2.0 * rho * z1 * z2 - rho**2 * (z1**2 + z2**2)
    ) / (2.0 * (1.0 - rho**2))
    return np.exp(exponent) / np.sqrt(1.0 - rho**2)


def bin_indices(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(values, edges) - 1, 0, len(edges) - 2)


def lookup_propensity(
    oh12: np.ndarray,
    logno: np.ndarray,
    surface: np.ndarray,
    oh_edges: np.ndarray,
    no_edges: np.ndarray,
) -> np.ndarray:
    return surface[bin_indices(oh12, oh_edges), bin_indices(logno, no_edges)]


def capped_inverse_weights(
    propensity: np.ndarray, floor: float, cap_quantile: float | None
) -> np.ndarray:
    weights = 1.0 / np.maximum(np.asarray(propensity, dtype=float), float(floor))
    if cap_quantile is not None:
        weights = np.minimum(weights, np.quantile(weights, float(cap_quantile)))
    return weights


def simulate_parent(settings: dict) -> tuple[object, dict, Path, Path]:
    base_path = Path(settings["base_config"])
    runtime_path = Path(settings["runtime_context"])
    config, _ = load_context(base_path, runtime_path)
    config = deepcopy(config)
    simulation = settings["simulation"]
    config["v31_validation"]["robustness"][
        "selection_parent_draws_per_correlation"
    ] = int(simulation["parent_draws"])
    artifacts = inference_v3.load_artifacts(config, base_path)
    raw_path = Path(config["paths"]["raw_line_catalog"])
    templates = legacy_selection.raw_templates(raw_path, artifacts.targets)
    frame, summary = simulate_scenario(
        config,
        artifacts,
        templates,
        float(simulation["parent_oh12_logU_latent_correlation"]),
        int(simulation["seed"]),
    )
    frame = frame[
        frame.Ha_emission_EW_A
        > float(simulation["condition_on_Halpha_EW_above_A"])
    ].reset_index(drop=True)
    return frame, summary, base_path, raw_path


def validate_truth_level(
    frame,
    training: np.ndarray,
    surface: np.ndarray,
    oh_edges: np.ndarray,
    no_edges: np.ndarray,
    settings: dict,
) -> dict:
    validation = ~training
    selected = validation & frame.selected.to_numpy(bool)
    oh = frame.truth_oh12.to_numpy(float)
    no = frame.truth_logNO.to_numpy(float)
    propensity = lookup_propensity(oh, no, surface, oh_edges, no_edges)
    bounds = (oh_edges[0], oh_edges[-1], no_edges[0], no_edges[-1])
    cap = float(settings["propensity_surface"]["inverse_weight_cap_quantile"])
    outputs = {}
    maximum_error = float(
        settings["synthetic_validation"]["maximum_absolute_spearman_recovery_error"]
    )
    minimum_ess = float(
        settings["synthetic_validation"]["minimum_corrected_effective_sample_size"]
    )
    for rho in settings["synthetic_validation"][
        "gaussian_copula_latent_correlations"
    ]:
        rho = float(rho)
        target = gaussian_copula_density(oh, no, rho, bounds)
        parent_rho = weighted_spearman(oh[validation], no[validation], target[validation])
        selected_rho = weighted_spearman(oh[selected], no[selected], target[selected])
        inverse = capped_inverse_weights(propensity[selected], 1e-8, cap)
        corrected_weights = target[selected] * inverse
        corrected_rho = weighted_spearman(
            oh[selected], no[selected], corrected_weights
        )
        error = corrected_rho - parent_rho
        ess = effective_sample_size(corrected_weights)
        key = f"latent_rho_{rho:+.1f}".replace("+", "p").replace("-", "m").replace(".", "p")
        outputs[key] = {
            "latent_gaussian_copula_correlation": rho,
            "parent_weighted_spearman": parent_rho,
            "selected_weighted_spearman": selected_rho,
            "inverse_propensity_corrected_spearman": corrected_rho,
            "correction_error": error,
            "corrected_effective_sample_size": ess,
            "passed": bool(abs(error) <= maximum_error and ess >= minimum_ess),
        }
    return outputs


def real_posterior_diagnostic(
    settings: dict,
    surface: np.ndarray,
    oh_edges: np.ndarray,
    no_edges: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray]:
    samples, metadata = load_exact_probability_sample(
        Path(settings["reference_settings"]), "probability_sample"
    )
    rng = np.random.default_rng(int(settings["real_posterior_diagnostic"]["seed"]))
    replicates = int(settings["real_posterior_diagnostic"]["replicates"])
    survey_weights = metadata.population_weight.to_numpy(float)
    policies = settings["real_posterior_diagnostic"]["policies"]
    correlations = {policy["name"]: np.empty(replicates) for policy in policies}
    ess_values = {policy["name"]: np.empty(replicates) for policy in policies}
    draws = samples.shape[1]
    for replicate in range(replicates):
        chosen = rng.integers(0, draws, len(samples))
        values = samples[np.arange(len(samples)), chosen]
        propensity = lookup_propensity(
            values[:, 0], values[:, 1], surface, oh_edges, no_edges
        )
        for policy in policies:
            weights = survey_weights * capped_inverse_weights(
                propensity,
                float(policy["propensity_floor"]),
                policy["cap_quantile"],
            )
            correlations[policy["name"]][replicate] = weighted_spearman(
                values[:, 0], values[:, 1], weights
            )
            ess_values[policy["name"]][replicate] = effective_sample_size(weights)
    summary = {
        policy["name"]: {
            "spearman": interval(correlations[policy["name"]]),
            "effective_sample_size": interval(ess_values[policy["name"]]),
            "propensity_floor": float(policy["propensity_floor"]),
            "cap_quantile": policy["cap_quantile"],
        }
        for policy in policies
    }
    return summary, samples, survey_weights


def plot_audit(
    surface: np.ndarray,
    oh_edges: np.ndarray,
    no_edges: np.ndarray,
    synthetic: dict,
    real: dict,
    output: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)
    axis = axes[0]
    image = axis.pcolormesh(
        oh_edges,
        no_edges,
        surface.T,
        cmap="magma",
        shading="auto",
        vmin=0.0,
        vmax=np.quantile(surface, 0.98),
    )
    figure.colorbar(image, ax=axis, label="Selection probability")
    axis.set_xlabel("True 12+log(O/H)")
    axis.set_ylabel("True log(N/O)")
    axis.set_title("A. Simulator-marginalized selection")

    axis = axes[1]
    labels, parent, selected, corrected = [], [], [], []
    for value in synthetic.values():
        labels.append(f"{value['latent_gaussian_copula_correlation']:+.1f}")
        parent.append(value["parent_weighted_spearman"])
        selected.append(value["selected_weighted_spearman"])
        corrected.append(value["inverse_propensity_corrected_spearman"])
    positions = np.arange(len(labels))
    axis.plot(parent, positions, "o-", label="Parent truth")
    axis.plot(selected, positions, "o-", label="After selection")
    axis.plot(corrected, positions, "o-", label="Truth-level correction")
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_yticks(positions, labels)
    axis.set_ylabel("Latent Gaussian-copula correlation")
    axis.set_xlabel("O/H--N/O Spearman correlation")
    axis.set_title("B. Independent truth-level validation")
    axis.legend(frameon=False, fontsize=8)

    axis = axes[2]
    names = list(real)
    points = np.asarray([real[name]["spearman"]["q50"] for name in names])
    lower = np.asarray([real[name]["spearman"]["q025"] for name in names])
    upper = np.asarray([real[name]["spearman"]["q975"] for name in names])
    positions = np.arange(len(names))
    axis.errorbar(
        points,
        positions,
        xerr=np.vstack((points - lower, upper - points)),
        fmt="o",
        color="#2d3748",
        ecolor="#718096",
        capsize=3,
    )
    axis.set_yticks(positions, names)
    axis.invert_yaxis()
    axis.set_xlim(-1.02, 0.25)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Diagnostic corrected Spearman")
    axis.set_title("C. Real result is policy-sensitive")

    figure.suptitle(
        "Selection positivity audit (real-data correction is not authorized)",
        fontsize=13,
    )
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def analyze(config_path: Path) -> dict:
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    frame, original_summary, base_path, raw_path = simulate_parent(settings)
    rng = np.random.default_rng(int(settings["simulation"]["seed"]) + 1)
    training = rng.random(len(frame)) < float(settings["simulation"]["training_fraction"])
    oh_edges = np.asarray(settings["propensity_surface"]["oh12_edges"], dtype=float)
    no_edges = np.asarray(settings["propensity_surface"]["logNO_edges"], dtype=float)
    total = np.histogram2d(
        frame.loc[training, "truth_oh12"],
        frame.loc[training, "truth_logNO"],
        bins=[oh_edges, no_edges],
    )[0]
    success = np.histogram2d(
        frame.loc[training & frame.selected.to_numpy(bool), "truth_oh12"],
        frame.loc[training & frame.selected.to_numpy(bool), "truth_logNO"],
        bins=[oh_edges, no_edges],
    )[0]
    surface = (
        success
        + float(settings["propensity_surface"]["beta_binomial_pseudocount_success"])
    ) / (
        total
        + float(settings["propensity_surface"]["beta_binomial_pseudocount_total"])
    )
    synthetic = validate_truth_level(
        frame, training, surface, oh_edges, no_edges, settings
    )
    real, _, _ = real_posterior_diagnostic(settings, surface, oh_edges, no_edges)

    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    surface_path = root / "selection_propensity_surface_v420.npz"
    np.savez_compressed(
        surface_path,
        propensity=surface,
        training_total=total,
        training_selected=success,
        oh12_edges=oh_edges,
        logNO_edges=no_edges,
    )
    figure_path = root / "selection_positivity_audit_v420.png"
    plot_audit(surface, oh_edges, no_edges, synthetic, real, figure_path)

    truth_gate = all(value["passed"] for value in synthetic.values())
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "selection_positivity_audit_complete",
        "simulated_parent": {
            "draws_before_EW_condition": int(settings["simulation"]["parent_draws"]),
            "draws_after_EW_condition": len(frame),
            "selected_after_EW_condition": int(frame.selected.sum()),
            "conditional_selection_fraction": float(frame.selected.mean()),
            "original_full_parent_summary": original_summary,
        },
        "propensity_surface": {
            "shape": list(surface.shape),
            "minimum": float(np.min(surface)),
            "median": float(np.median(surface)),
            "maximum": float(np.max(surface)),
            "training_bins_with_at_least_30_parents": int(np.sum(total >= 30)),
            "such_bins_with_zero_selected": int(np.sum((total >= 30) & (success == 0))),
            "interpretation": "Selection has near-zero support over a material part of O/H--N/O space; correction depends on extrapolation and weight regularization.",
        },
        "independent_truth_level_validation": synthetic,
        "truth_level_gate_passed": truth_gate,
        "real_posterior_diagnostic_only": real,
        "scientific_verdict": {
            "real_parent_relation_authorized": False,
            "reason": "Truth-level correction works only under the declared uniform-nuisance simulator population. Real-data results require final-model posterior-level recovery and nuisance-distribution sensitivity, and remain dependent on inverse-weight regularization.",
            "next_required_test": "final-v4.0.6 joint-posterior selection-forward recovery for null, negative, and positive O/H--N/O parent relations",
        },
        "artifacts": {
            "surface": str(surface_path),
            "figure": str(figure_path),
        },
        "provenance": {
            "settings_sha256": file_sha256(config_path),
            "runner_sha256": file_sha256(Path(__file__)),
            "base_config_sha256": file_sha256(base_path),
            "raw_line_catalog_sha256": file_sha256(raw_path),
            "reference_settings_sha256": file_sha256(Path(settings["reference_settings"])),
            "surface_sha256": file_sha256(surface_path),
            "figure_sha256": file_sha256(figure_path),
        },
    }
    atomic_json(result, root / "selection_positivity_audit_v420.json")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/selection_positivity_audit_v420.yaml")
    args = parser.parse_args()
    analyze(Path(args.config))


if __name__ == "__main__":
    main()
