"""Derive transparent physical diagnostics from the v4.0.3 MAP sample.

The output separates direct line-ratio measurements, MAP-attenuation-corrected
ratios, model-dependent density, and model-implied (not identified) hardness.
It never changes the running inference or promotes these diagnostics to
posterior measurements.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import yaml

from inference_v3 import extinction_k
from inference_v40 import candidate_config
from provenance_v3 import atomic_replace, file_sha256
from source_hardness_v3 import HardnessInterpolator


LINE_DEFINITIONS = {
    "Ha": ("Ha_flux", "Ha_err", 6562.80),
    "Hb": ("Hb_flux", "Hb_err", 4861.32),
    "Hg": ("Hg_flux", "Hg_err", 4340.46),
    "Hd": ("Hd_flux", "Hd_err", 4101.73),
    "OIII5007": ("OIII5007_flux", "OIII5007_err", 5006.84),
    "OIII4363": ("OIII4363_flux", "OIII4363_err", 4363.21),
    "NII6584": ("NII6584_flux", "NII6584_err", 6583.45),
    "SII6717": ("SII6717_flux", "SII6717_err", 6716.44),
    "SII6731": ("SII6731_flux", "SII6731_err", 6730.82),
    "OI6300": ("OI6300_flux", "OI6300_err", 6300.30),
    "HeI5876": ("HeI5876_flux", "HeI5876_err", 5875.62),
    "ArIII7135": ("ArIII7135_flux", "ArIII7135_err", 7135.79),
    "NeIII3869": ("NeIII3869_flux", "NeIII3869_err", 3868.76),
}


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def log_ratio(
    numerator: float,
    numerator_error: float,
    denominator: float,
    denominator_error: float,
) -> tuple[float, float]:
    values = (numerator, numerator_error, denominator, denominator_error)
    if not all(np.isfinite(values)) or numerator <= 0 or denominator <= 0:
        return float("nan"), float("nan")
    if numerator_error <= 0 or denominator_error <= 0:
        return float("nan"), float("nan")
    value = float(np.log10(numerator / denominator))
    sigma = float(
        np.hypot(numerator_error / numerator, denominator_error / denominator)
        / np.log(10.0)
    )
    return value, sigma


def map_values(record: dict) -> dict[str, float]:
    return {
        name: float(value)
        for name, value in zip(record["parameter_names"], record["map"])
    }


def load_records(map_root: Path, fingerprint: str) -> list[dict]:
    records = []
    for path in sorted((map_root / "cases").glob("case_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record.get("run_fingerprint") == fingerprint
            and record.get("status") == "success"
        ):
            records.append(record)
    return records


def line_component(
    row: pd.Series, name: str, effective_scales: dict[str, float]
) -> tuple[float, float, float]:
    if name == "OII3727sum":
        return (
            float(row["OII3727sum_flux"]),
            float(row["OII3727sum_err_formal"])
            * float(effective_scales["OII3727sum"]),
            3727.42,
        )
    flux_column, error_column, wavelength = LINE_DEFINITIONS[name]
    scale_name = {
        "Ha": "Ha_Hb",
        "Hg": "Hg_Hb",
        "Hd": "Hd_Hb",
        "OIII5007": "OIII5007_Hb",
        "OIII4363": "OIII4363_Hb",
        "NII6584": "NII6584_Hb",
        "SII6717": "SII6717_Hb",
        "SII6731": "SII6731_Hb",
        "OI6300": "OI6300_Hb",
        "HeI5876": "HeI5876_Hb",
        "ArIII7135": "ArIII7135_Hb",
        "NeIII3869": "NeIII3869_Hb",
        "Hb": "Hb",
    }.get(name, name)
    return (
        float(row[flux_column]),
        float(row[error_column]) * float(effective_scales.get(scale_name, 1.0)),
        wavelength,
    )


def combined_component(
    row: pd.Series, names: list[str], effective_scales: dict[str, float]
) -> tuple[float, float, float]:
    components = [line_component(row, name, effective_scales) for name in names]
    flux = float(sum(value[0] for value in components))
    error = float(np.sqrt(sum(value[1] ** 2 for value in components)))
    if flux > 0:
        wavelength = float(sum(value[0] * value[2] for value in components) / flux)
    else:
        wavelength = float(np.mean([value[2] for value in components]))
    return flux, error, wavelength


def diagnostic_values(
    row: pd.Series,
    record: dict,
    diagnostics: dict,
    effective_scales: dict[str, float],
    base: dict,
    minimum_sn: float,
) -> dict:
    maps = map_values(record)
    output = {}
    for name, definition in diagnostics.items():
        numerator = combined_component(row, definition["numerator"], effective_scales)
        denominator = combined_component(
            row, definition["denominator"], effective_scales
        )
        value, sigma = log_ratio(
            numerator[0], numerator[1], denominator[0], denominator[1]
        )
        numerator_sn = (
            numerator[0] / numerator[1]
            if np.isfinite(numerator[1]) and numerator[1] > 0
            else float("nan")
        )
        denominator_sn = (
            denominator[0] / denominator[1]
            if np.isfinite(denominator[1]) and denominator[1] > 0
            else float("nan")
        )
        high_confidence = bool(
            np.isfinite(value)
            and numerator_sn >= minimum_sn
            and denominator_sn >= minimum_sn
        )
        if np.isfinite(value):
            k_values = extinction_k(
                np.asarray([numerator[2], denominator[2]], dtype=float), base
            )
            corrected = float(value + 0.4 * maps["ebv"] * (k_values[0] - k_values[1]))
        else:
            corrected = float("nan")
        output[f"{name}_observed"] = value
        output[f"{name}_measurement_sigma_approx"] = sigma
        output[f"{name}_numerator_sn"] = float(numerator_sn)
        output[f"{name}_denominator_sn"] = float(denominator_sn)
        output[f"{name}_high_confidence"] = high_confidence
        output[f"{name}_MAP_attenuation_corrected"] = corrected
    return output


def weighted_spearman(
    frame: pd.DataFrame, x: str, y: str, quality_flag: str | None = None
) -> float:
    if quality_flag is not None:
        frame = frame[frame[quality_flag].astype(bool)]
    chosen = frame[[x, y, "population_weight"]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(chosen) < 3:
        return float("nan")
    rx = chosen[x].rank().to_numpy(float)
    ry = chosen[y].rank().to_numpy(float)
    weights = chosen.population_weight.to_numpy(float)
    weights /= weights.sum()
    dx = rx - np.sum(weights * rx)
    dy = ry - np.sum(weights * ry)
    denominator = np.sqrt(np.sum(weights * dx**2) * np.sum(weights * dy**2))
    return float(np.sum(weights * dx * dy) / denominator)


def make_figure(frame: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), constrained_layout=True)
    plots = [
        (
            "map_oh12",
            "map_logU",
            "log_Ne3O2_MAP_attenuation_corrected",
            r"$12+\log(\mathrm{O/H})$",
            r"$\log U$",
            "Ne3O2 (MAP dust-corrected)",
            "log_Ne3O2_high_confidence",
        ),
        (
            "map_lognH_model_dependent",
            "log_S2_density_observed",
            "map_oh12",
            r"model $\log n_\mathrm{H}$",
            r"$\log([\mathrm{SII}]6717/6731)$",
            r"$12+\log(\mathrm{O/H})$",
            "log_S2_density_high_confidence",
        ),
        (
            "model_implied_h_Oplus_not_identified",
            "log_Ne3O2_MAP_attenuation_corrected",
            "map_logU",
            r"model-implied $h_{\mathrm{O^+}}$",
            "Ne3O2 (MAP dust-corrected)",
            r"$\log U$",
            "log_Ne3O2_high_confidence",
        ),
        (
            "Ha_emission_EW_A",
            "OI6300_standardized_residual_diagnostic_only",
            "map_oh12",
            r"EW(H$\alpha$) [A]",
            r"[O I] standardized residual",
            r"$12+\log(\mathrm{O/H})$",
            "log_OIHa_high_confidence",
        ),
    ]
    for axis, (x, y, color, xlabel, ylabel, color_label, quality) in zip(axes.flat, plots):
        chosen = frame[frame[quality].astype(bool)][[x, y, color]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        artist = axis.scatter(
            chosen[x], chosen[y], c=chosen[color], s=12, alpha=0.65, cmap="viridis"
        )
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        fig.colorbar(artist, ax=axis, label=color_label)
    axes[1, 1].set_xscale("log")
    fig.suptitle(
        "IonRad v4.0.3 exploratory physics diagnostics\n"
        "MAP and model-implied quantities are not posterior measurements",
        fontsize=13,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def run(settings_path: Path, allow_partial: bool) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    base_path = Path(settings["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    likelihood_path = Path(settings["likelihood_amendment"])
    amendment = yaml.safe_load(likelihood_path.read_text(encoding="utf-8"))
    map_settings_path = Path(settings["map_config"])
    map_settings = yaml.safe_load(map_settings_path.read_text(encoding="utf-8"))
    map_root = Path(settings["map_root"])
    manifest = json.loads(
        (map_root / "run_manifest_v403.json").read_text(encoding="utf-8")
    )
    fingerprint = manifest["provenance"]["run_fingerprint"]
    records = load_records(map_root, fingerprint)
    stage_rows = pd.read_csv(Path(settings["stage_rows"]))
    expected = len(stage_rows)
    if len(records) != expected and not allow_partial:
        raise RuntimeError(
            f"MAP batch is incomplete ({len(records)}/{expected}); use --allow-partial only for development."
        )
    if not records:
        raise RuntimeError("No successful MAP cases are available.")

    config = candidate_config(base, amendment, map_settings["candidate"])
    effective_scales = dict(config["inference"]["formal_error_scale_by_line"])
    effective_scales["OII3727sum"] = float(
        amendment["common_amendments"]["combined_likelihood_lines"][
            "OII3727sum_Hb"
        ]["formal_error_scale"]
    )
    diagnostics = settings["diagnostics"]
    required_lines = sorted(
        {
            line
            for definition in diagnostics.values()
            for side in ("numerator", "denominator")
            for line in definition[side]
        }
    )
    columns = {"source_row", "Ha_emission_EW_A", "OII3727sum_flux", "OII3727sum_err_formal"}
    for name in required_lines:
        if name == "OII3727sum":
            continue
        flux, error, _ = LINE_DEFINITIONS[name]
        columns.update((flux, error))
    observation_path = Path(amendment["observation_table"]["output"])
    observations = pd.read_csv(observation_path, usecols=sorted(columns))

    hardness_path = Path(base["paths"]["source_hardness_table"])
    if file_sha256(hardness_path) != base["checksums"]["source_hardness_table_sha256"]:
        raise RuntimeError("The BPASS hardness table changed after the model freeze.")
    hardness_interpolator = HardnessInterpolator.from_csv(hardness_path, "binary_burst")
    output_rows = []
    minimum_sn = float(
        settings["measurement_policy"][
            "minimum_component_signal_to_noise_for_high_confidence"
        ]
    )
    for record in records:
        design = record["design"]
        row = observations.iloc[int(design["row_index"])]
        if int(row.source_row) != int(design["source_row"]):
            raise RuntimeError("Observation/source row mismatch in physics extension.")
        maps = map_values(record)
        hardness = hardness_interpolator.evaluate(
            np.asarray([maps["source_logAgeYr"]]),
            np.asarray([maps["stellar_logZ_absolute"]]),
        ).iloc[0]
        residuals = dict(zip(record["residual_names"], record["standardized_residuals_at_map"]))
        value = {
            **design,
            "map_oh12": maps["oh12"],
            "map_logU": maps["logU"],
            "map_logNO": maps["logNO"],
            "map_ebv": maps["ebv"],
            "map_lognH_model_dependent": maps["lognH"],
            "model_implied_h_He_not_identified": float(hardness.h_He),
            "model_implied_h_Oplus_not_identified": float(hardness.h_Oplus),
            "model_implied_h_Neplus_not_identified": float(hardness.h_Neplus),
            "model_implied_h_Heplus_not_identified": float(hardness.h_Heplus),
            "Ha_emission_EW_A": float(row.Ha_emission_EW_A),
            "Hd_standardized_residual_diagnostic_only": float(
                residuals.get("Hd_Hb", np.nan)
            ),
            "OI6300_standardized_residual_diagnostic_only": float(
                residuals.get("OI6300_Hb", np.nan)
            ),
            "nominal_reduced_quadratic_at_map": record[
                "nominal_reduced_quadratic_at_map"
            ],
        }
        value.update(
            diagnostic_values(
                row, record, diagnostics, effective_scales, base, minimum_sn
            )
        )
        output_rows.append(value)

    frame = pd.DataFrame(output_rows).sort_values("analysis_order")
    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    table_path = root / "physical_diagnostics_v403.csv.gz"
    frame.to_csv(table_path, index=False, compression="gzip")
    figure_path = root / "physical_diagnostics_exploratory_v403.png"
    make_figure(frame, figure_path)

    valid_fractions = {
        name: float(frame[f"{name}_high_confidence"].mean()) for name in diagnostics
    }
    associations = {
        "logU_vs_O32": weighted_spearman(
            frame,
            "map_logU",
            "log_O32_5007_MAP_attenuation_corrected",
            "log_O32_5007_high_confidence",
        ),
        "logU_vs_Ne3O2": weighted_spearman(
            frame,
            "map_logU",
            "log_Ne3O2_MAP_attenuation_corrected",
            "log_Ne3O2_high_confidence",
        ),
        "model_lognH_vs_S2_ratio": weighted_spearman(
            frame,
            "map_lognH_model_dependent",
            "log_S2_density_observed",
            "log_S2_density_high_confidence",
        ),
        "model_hOplus_vs_Ne3O2": weighted_spearman(
            frame,
            "model_implied_h_Oplus_not_identified",
            "log_Ne3O2_MAP_attenuation_corrected",
            "log_Ne3O2_high_confidence",
        ),
        "oh12_vs_O3auroral": weighted_spearman(
            frame,
            "map_oh12",
            "log_O3_auroral_observed",
            "log_O3_auroral_high_confidence",
        ),
    }
    result = {
        "schema_version": 1,
        "status": "complete" if len(records) == expected else "partial_development_only",
        "objects": len(frame),
        "expected": expected,
        "direct_diagnostic_high_confidence_fractions": valid_fractions,
        "selected_sample_descriptive_weighted_spearman": associations,
        "interpretation": settings["interpretation"],
        "reporting_prohibitions": settings["reporting_prohibitions"],
        "outputs": {"table": str(table_path), "figure": str(figure_path)},
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "base_config_sha256": file_sha256(base_path),
            "likelihood_amendment_sha256": file_sha256(likelihood_path),
            "map_settings_sha256": file_sha256(map_settings_path),
            "map_run_fingerprint": fingerprint,
            "stage_rows_sha256": file_sha256(Path(settings["stage_rows"])),
            "observation_table_sha256": file_sha256(observation_path),
            "hardness_table_sha256": file_sha256(hardness_path),
            "script_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(result, root / "physical_diagnostics_summary_v403.json")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/physics_extension_v403.yaml")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    run(Path(args.config), args.allow_partial)


if __name__ == "__main__":
    main()
