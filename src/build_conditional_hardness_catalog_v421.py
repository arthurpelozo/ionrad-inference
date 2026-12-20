"""Build masked, per-object BPASS-conditional hardness outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from equivalent_blackbody_temperature import EquivalentTemperatureInterpolator
from provenance_v3 import file_sha256
from run_reference_stage1000_v410 import collect
from screen_observation_model_v405 import atomic_json


def interval(values: np.ndarray) -> dict:
    q025, q16, q50, q84, q975 = np.quantile(
        np.asarray(values, dtype=float), [0.025, 0.16, 0.50, 0.84, 0.975]
    )
    return {
        "q025": float(q025),
        "q16": float(q16),
        "q50": float(q50),
        "q84": float(q84),
        "q975": float(q975),
    }


def detection_columns(observations: pd.DataFrame, lines: list[str], threshold: float) -> pd.DataFrame:
    output = pd.DataFrame(index=observations.index)
    for line in lines:
        if line == "OII3727sum":
            flux, error = "OII3727sum_flux", "OII3727sum_err_formal"
        else:
            flux, error = f"{line}_flux", f"{line}_err"
        sn = observations[flux].to_numpy(float) / observations[error].to_numpy(float)
        output[f"{line}_sn"] = sn
        output[f"{line}_detected"] = np.isfinite(sn) & (sn >= threshold)
    return output


def line_gate_diagnostics(frame: pd.DataFrame, hardness_names: list[str], lines: list[str]) -> dict:
    result = {}
    for hardness in hardness_names:
        gate = frame[f"{hardness}_information_gate_passed"].to_numpy(bool)
        current = {}
        for line in lines:
            detected = frame[f"{line}_detected"].to_numpy(bool)
            current[line] = {
                "detection_fraction_if_informative": float(np.mean(detected[gate])),
                "detection_fraction_if_not_informative": float(np.mean(detected[~gate])),
                "information_fraction_if_detected": float(np.mean(gate[detected]))
                if np.any(detected)
                else None,
                "information_fraction_if_not_detected": float(np.mean(gate[~detected]))
                if np.any(~detected)
                else None,
            }
        result[hardness] = current
    return result


def build_release_catalog(
    frame: pd.DataFrame,
    hardness_names: list[str],
    lines: list[str],
    temperature_prefix: str,
) -> pd.DataFrame:
    """Return the scoped public table and mask every non-informative estimate.

    The upstream information table also contains logU, lognH, and population
    weights.  Those fields are intentionally excluded here: neither gas
    parameter passed the out-of-family population-reporting gate, and hardness
    is not authorized for an unconditional population estimate.
    """
    identifier_columns = [
        "analysis_order",
        "source_row",
        "plate",
        "mjd",
        "fiber",
        "row_index",
        "object_group_id",
        "panel",
    ]
    hardness_columns = []
    for name in hardness_names:
        hardness_columns.extend(
            [
                f"{name}_q16",
                f"{name}_q50",
                f"{name}_q84",
                f"{name}_kl_to_prior_nats",
                f"{name}_variance_shrinkage",
                f"{name}_information_gate_passed",
            ]
        )
    line_columns = [column for line in lines for column in (f"{line}_sn", f"{line}_detected")]
    temperature_columns = [
        f"{temperature_prefix}_q16",
        f"{temperature_prefix}_q50",
        f"{temperature_prefix}_q84",
        f"{temperature_prefix}_information_gate_passed",
    ]
    interpretation_columns = ["hardness_interpretation", "Teff_eq_interpretation"]
    release = frame[
        identifier_columns
        + hardness_columns
        + line_columns
        + temperature_columns
        + interpretation_columns
    ].copy()

    for name in hardness_names:
        failed = ~release[f"{name}_information_gate_passed"].to_numpy(bool)
        for quantile in ("q16", "q50", "q84"):
            release.loc[failed, f"{name}_{quantile}"] = np.nan
    failed_temperature = ~release[
        f"{temperature_prefix}_information_gate_passed"
    ].to_numpy(bool)
    for quantile in ("q16", "q50", "q84"):
        release.loc[failed_temperature, f"{temperature_prefix}_{quantile}"] = np.nan

    prohibited_prefixes = ("logU_", "lognH_")
    if any(column.startswith(prohibited_prefixes) for column in release.columns):
        raise RuntimeError("A non-reportable gas parameter leaked into the release catalog.")
    if "population_weight" in release.columns:
        raise RuntimeError("Population weights are prohibited in the conditional-hardness release.")
    return release


def plot_catalog(frame: pd.DataFrame, hardness_names: list[str], lines: list[str], output: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(2, 2, figsize=(11.8, 8.5), constrained_layout=True)

    axis = axes[0, 0]
    fractions = [frame[f"{name}_information_gate_passed"].mean() for name in hardness_names]
    labels = ["He (24.6 eV)", "O+ (35.1 eV)", "Ne+ (41.0 eV)", "He+ (54.4 eV)"]
    axis.bar(labels, fractions, color=["#2b6cb0", "#319795", "#dd6b20", "#805ad5"])
    axis.set_ylim(0, 0.6)
    axis.set_ylabel("Fraction passing information mask")
    axis.set_title("A. Conditional-output availability")
    axis.tick_params(axis="x", rotation=20)

    axis = axes[0, 1]
    axis.scatter(
        frame.h_Oplus_kl_to_prior_nats,
        frame.h_Oplus_variance_shrinkage,
        c=frame.h_Oplus_information_gate_passed.map({True: "#2f855a", False: "#a0aec0"}),
        s=18,
        alpha=0.55,
        edgecolors="none",
    )
    axis.axvline(0.1, color="black", linestyle="--", linewidth=1)
    axis.axhline(0.1, color="black", linestyle="--", linewidth=1)
    axis.set_xlabel("KL to prior [nats]")
    axis.set_ylabel("Variance shrinkage")
    axis.set_title("B. h(O+) information gate")

    axis = axes[1, 0]
    heat = np.empty((len(hardness_names), len(lines)))
    for i, hardness in enumerate(hardness_names):
        gate = frame[f"{hardness}_information_gate_passed"].to_numpy(bool)
        for j, line in enumerate(lines):
            detected = frame[f"{line}_detected"].to_numpy(bool)
            heat[i, j] = (
                np.mean(gate[detected]) - np.mean(gate[~detected])
                if np.any(detected) and np.any(~detected)
                else np.nan
            )
    colormap = plt.get_cmap("coolwarm").copy()
    colormap.set_bad("#e2e8f0")
    image = axis.imshow(heat, cmap=colormap, vmin=-0.5, vmax=0.5, aspect="auto")
    axis.set_xticks(np.arange(len(lines)), lines, rotation=35, ha="right")
    axis.set_yticks(np.arange(len(hardness_names)), hardness_names)
    axis.set_title("C. Information-fraction lift for S/N>=3")
    figure.colorbar(image, ax=axis, label="Detected minus non-detected")

    axis = axes[1, 1]
    informative = frame.h_Oplus_information_gate_passed.to_numpy(bool)
    order = np.argsort(frame.loc[informative, "Teff_eq_Oplus_K_q50"].to_numpy())
    selected = frame.loc[informative].iloc[order]
    x = np.arange(len(selected))
    axis.fill_between(
        x,
        selected.Teff_eq_Oplus_K_q16 / 1000.0,
        selected.Teff_eq_Oplus_K_q84 / 1000.0,
        color="#2b6cb0",
        alpha=0.25,
        label="68% interval",
    )
    axis.plot(x, selected.Teff_eq_Oplus_K_q50 / 1000.0, color="#2b6cb0", linewidth=1.2)
    axis.set_xlabel("Informative objects, ordered by median")
    axis.set_ylabel(r"$T_{\rm eff}^{eq}$ [kK]")
    axis.set_title("D. Equivalent hardness temperature")
    axis.legend(frameon=False)

    figure.suptitle(
        "BPASS-conditional hardness outputs (masked; not a population SED distribution)",
        fontsize=13,
    )
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def build(config_path: Path) -> dict:
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    audit_path = Path(settings["secondary_audit"])
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("scope_verdict", {}).get("hardness_per_object_conditional_outputs_allowed") is not True:
        raise RuntimeError("The frozen scientific scope does not allow conditional hardness outputs.")
    scope_path = Path(settings["scientific_scope"])
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    if scope.get("scientific_scope_frozen") is not True:
        raise RuntimeError("The v4.1.0 scientific scope is not frozen.")

    information_path = Path(settings["secondary_information_table"])
    frame = pd.read_csv(information_path)
    frame = frame[frame.panel == settings["primary_panel"]].copy()
    if len(frame) != 900:
        raise RuntimeError(f"Expected 900 probability-sample cases, found {len(frame)}.")

    reference_path = Path(settings["reference_settings"])
    reference, _, _, records = collect(reference_path)
    identifiers = pd.DataFrame(
        [
            {
                "analysis_order": int(record["analysis_order"]),
                "source_row": int(record["source_row"]),
                "plate": int(record["plate"]),
                "mjd": int(record["mjd"]),
                "fiber": int(record["fiber"]),
            }
            for record in records
            if record["panel"] == settings["primary_panel"]
        ]
    )
    frame = identifiers.merge(frame, on="analysis_order", how="inner", validate="one_to_one")

    observation_path = Path(settings["observation_table"])
    needed = ["source_row"]
    for line in settings["line_information_diagnostics"]["lines"]:
        if line == "OII3727sum":
            needed.extend(["OII3727sum_flux", "OII3727sum_err_formal"])
        else:
            needed.extend([f"{line}_flux", f"{line}_err"])
    observations = pd.read_csv(observation_path, usecols=needed)
    observations = observations.set_index("source_row").loc[frame.source_row].reset_index()
    detections = detection_columns(
        observations,
        list(settings["line_information_diagnostics"]["lines"]),
        float(settings["line_information_diagnostics"]["signal_to_noise_threshold"]),
    )
    frame = pd.concat([frame.reset_index(drop=True), detections.reset_index(drop=True)], axis=1)

    equivalent = settings["equivalent_temperature"]
    hardness = equivalent["source_hardness_name"]
    converter = EquivalentTemperatureInterpolator(
        float(settings["hardness_definitions_ev"][hardness]),
        float(settings["denominator_threshold_ev"]),
        float(equivalent["minimum_temperature_k"]),
        float(equivalent["maximum_temperature_k"]),
        int(equivalent["grid_points"]),
    )
    prefix = equivalent["output_name"]
    for quantile in ("q16", "q50", "q84"):
        frame[f"{prefix}_{quantile}"] = converter.evaluate(
            frame[f"{hardness}_{quantile}"].to_numpy(float)
        )
    frame[f"{prefix}_information_gate_passed"] = frame[
        f"{hardness}_information_gate_passed"
    ]
    frame["hardness_interpretation"] = "BPASS-binary-burst conditional"
    frame["Teff_eq_interpretation"] = "equivalent blackbody hardness; not stellar Teff"

    hardness_names = list(settings["hardness_names"])
    lines = list(settings["line_information_diagnostics"]["lines"])
    diagnostics = line_gate_diagnostics(frame, hardness_names, lines)
    joint = frame[[f"{name}_information_gate_passed" for name in hardness_names]]

    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    audit_table_path = root / "conditional_hardness_unmasked_audit_v421.csv.gz"
    frame.to_csv(audit_table_path, index=False, compression="gzip")
    release = build_release_catalog(frame, hardness_names, lines, prefix)
    table_path = root / "conditional_hardness_catalog_v421.csv.gz"
    release.to_csv(table_path, index=False, compression="gzip")
    figure_path = root / "conditional_hardness_information_v421.png"
    plot_catalog(frame, hardness_names, lines, figure_path)

    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "conditional_hardness_catalog_complete",
        "cases": len(frame),
        "information_mask_counts": {
            name: int(frame[f"{name}_information_gate_passed"].sum())
            for name in hardness_names
        },
        "any_hardness_informative": int(joint.any(axis=1).sum()),
        "all_hardness_informative": int(joint.all(axis=1).sum()),
        "equivalent_temperature": {
            "definition": equivalent["interpretation"],
            "informative_cases": int(frame[f"{prefix}_information_gate_passed"].sum()),
            "informative_q50_K_summary": interval(
                frame.loc[frame[f"{prefix}_information_gate_passed"], f"{prefix}_q50"]
            ),
            "median_informative_68_width_K": float(
                np.median(
                    frame.loc[frame[f"{prefix}_information_gate_passed"], f"{prefix}_q84"]
                    - frame.loc[frame[f"{prefix}_information_gate_passed"], f"{prefix}_q16"]
                )
            ),
        },
        "line_information_diagnostics": diagnostics,
        "scientific_scope": {
            "per_object_conditional_outputs_allowed": True,
            "unconditional_population_distribution_allowed": False,
            "literal_stellar_temperature_interpretation_allowed": False,
            "latent_age_or_stellar_metallicity_reported": False,
        },
        "artifacts": {
            "masked_release_catalog": str(table_path),
            "unmasked_audit_table": str(audit_table_path),
            "figure": str(figure_path),
        },
        "provenance": {
            "settings_sha256": file_sha256(config_path),
            "runner_sha256": file_sha256(Path(__file__)),
            "equivalent_temperature_code_sha256": file_sha256(
                Path(__file__).with_name("equivalent_blackbody_temperature.py")
            ),
            "secondary_audit_sha256": file_sha256(audit_path),
            "secondary_information_table_sha256": file_sha256(information_path),
            "reference_settings_sha256": file_sha256(reference_path),
            "observation_table_sha256": file_sha256(observation_path),
            "source_hardness_table_sha256": file_sha256(Path(settings["source_hardness_table"])),
            "scientific_scope_sha256": file_sha256(scope_path),
            "catalog_sha256": file_sha256(table_path),
            "unmasked_audit_table_sha256": file_sha256(audit_table_path),
            "figure_sha256": file_sha256(figure_path),
        },
    }
    atomic_json(result, root / "conditional_hardness_catalog_v421.json")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/conditional_hardness_catalog_v421.yaml")
    args = parser.parse_args()
    build(Path(args.config))


if __name__ == "__main__":
    main()

