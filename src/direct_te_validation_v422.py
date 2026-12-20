#!/usr/bin/env python
"""Preliminary PyNeb direct-Te comparison for the exact probability panel."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyneb as pn
import yaml
from scipy import stats

from inference_v3 import extinction_k


WAVELENGTHS = {
    "Hb": 4861.33,
    "OIII4363": 4363.21,
    "OIII4959": 4958.91,
    "OIII5007": 5006.84,
    "OII3726": 3726.03,
    "OII3729": 3728.82,
    "SII6717": 6716.44,
    "SII6731": 6730.82,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_panel(settings: dict) -> tuple[pd.DataFrame, dict]:
    exact = pd.read_csv(settings["inputs"]["exact_probability_summaries"])
    stage = pd.read_csv(settings["inputs"]["stage_rows"])
    stage = stage.loc[stage["panel"].eq("probability_sample")].copy()
    needed = ["source_row", "plate", "mjd", "fiber"]
    for line in WAVELENGTHS:
        if line == "OIII4959":
            continue
        needed.extend([f"{line}_flux", f"{line}_err"])
    obs = pd.read_csv(settings["inputs"]["observation_table"], usecols=needed)
    frame = exact.merge(
        stage[["analysis_order", "row_index", "source_row"]],
        on=["analysis_order", "row_index"],
        how="left",
        validate="one_to_one",
    ).merge(obs, on="source_row", how="left", validate="one_to_one")
    if len(frame) != 900 or not frame["valid"].all():
        raise RuntimeError("Expected 900 valid probability-panel records")
    base = yaml.safe_load(Path(settings["inputs"]["base_config"]).read_text(encoding="utf-8"))
    return frame, base


def scaled_sn(frame: pd.DataFrame, base: dict, line: str) -> pd.Series:
    scale_key = "Hb" if line == "Hb" else f"{line}_Hb"
    scale = float(base["inference"]["formal_error_scale_by_line"][scale_key])
    return frame[f"{line}_flux"] / (scale * frame[f"{line}_err"])


def summarize(values: np.ndarray) -> tuple[float, float, float]:
    return tuple(float(x) for x in np.quantile(values, [0.16, 0.50, 0.84]))


def analyze_object(row: pd.Series, base: dict, settings: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    draws = int(settings["method"]["monte_carlo_draws"])
    ratio_5007_4959 = float(settings["method"]["OIII5007_to_OIII4959_ratio"])
    default_ne = float(settings["method"]["default_electron_density_cm3"])
    te_low, te_high = map(float, settings["method"]["allowed_temperature_K"])
    ne_low, ne_high = map(float, settings["method"]["allowed_density_cm3"])
    scales = base["inference"]["formal_error_scale_by_line"]

    flux_draws: dict[str, np.ndarray] = {}
    for line in WAVELENGTHS:
        if line == "OIII4959":
            continue
        scale_key = "Hb" if line == "Hb" else f"{line}_Hb"
        sigma = float(row[f"{line}_err"]) * float(scales[scale_key])
        center = float(row[f"{line}_flux"])
        if np.isfinite(center) and np.isfinite(sigma) and sigma > 0:
            flux_draws[line] = rng.normal(center, sigma, draws)
        else:
            flux_draws[line] = np.full(draws, np.nan)
    flux_draws["OIII4959"] = flux_draws["OIII5007"] / ratio_5007_4959

    ebv_sigma = max(1e-4, 0.5 * float(row["ebv_q84"] - row["ebv_q16"]))
    ebv = np.clip(rng.normal(float(row["ebv_q50"]), ebv_sigma, draws), 0.0, 1.5)
    waves = np.array([WAVELENGTHS[name] for name in WAVELENGTHS], float)
    k_values = extinction_k(waves, base)
    for line, k_value in zip(WAVELENGTHS, k_values, strict=True):
        flux_draws[line] = flux_draws[line] * 10.0 ** (0.4 * ebv * k_value)

    O3 = pn.Atom("O", 3)
    O2 = pn.Atom("O", 2)
    S2 = pn.Atom("S", 2)
    output_te: list[float] = []
    output_ne: list[float] = []
    output_oh: list[float] = []

    for i in range(draws):
        required = [flux_draws[name][i] for name in ["Hb", "OIII4363", "OIII4959", "OIII5007", "OII3726", "OII3729"]]
        if not np.all(np.isfinite(required)) or np.any(np.asarray(required) <= 0):
            continue
        ne = default_ne
        s1, s2 = flux_draws["SII6717"][i], flux_draws["SII6731"][i]
        if np.isfinite(s1) and np.isfinite(s2) and s1 > 0 and s2 > 0:
            candidate = S2.getTemDen(s1 / s2, tem=10000.0, to_eval="L(6716)/L(6731)")
            if np.isfinite(candidate) and ne_low <= candidate <= ne_high:
                ne = float(candidate)
        o3_ratio = (flux_draws["OIII4959"][i] + flux_draws["OIII5007"][i]) / flux_draws["OIII4363"][i]
        te_o3 = O3.getTemDen(o3_ratio, den=ne, to_eval="(L(4959)+L(5007))/L(4363)")
        if not np.isfinite(te_o3) or not te_low <= te_o3 <= te_high:
            continue
        if np.isfinite(s1) and np.isfinite(s2) and s1 > 0 and s2 > 0:
            candidate = S2.getTemDen(s1 / s2, tem=te_o3, to_eval="L(6716)/L(6731)")
            if np.isfinite(candidate) and ne_low <= candidate <= ne_high:
                ne = float(candidate)
        te_o2 = 0.7 * float(te_o3) + 3000.0
        hb = flux_draws["Hb"][i]
        o3_int = 100.0 * (flux_draws["OIII4959"][i] + flux_draws["OIII5007"][i]) / hb
        o2_int = 100.0 * (flux_draws["OII3726"][i] + flux_draws["OII3729"][i]) / hb
        opp = O3.getIonAbundance(o3_int, tem=te_o3, den=ne, to_eval="L(4959)+L(5007)", Hbeta=100.0)
        op = O2.getIonAbundance(o2_int, tem=te_o2, den=ne, to_eval="L(3726)+L(3729)", Hbeta=100.0)
        total = float(opp + op)
        if np.isfinite(total) and total > 0:
            output_te.append(float(te_o3))
            output_ne.append(float(ne))
            output_oh.append(float(12.0 + np.log10(total)))

    valid_fraction = len(output_oh) / draws
    result = {
        "analysis_order": int(row["analysis_order"]),
        "row_index": int(row["row_index"]),
        "source_row": int(row["source_row"]),
        "plate": int(row["plate"]),
        "mjd": int(row["mjd"]),
        "fiber": int(row["fiber"]),
        "mc_draws": draws,
        "mc_valid_draws": len(output_oh),
        "mc_valid_fraction": valid_fraction,
        "direct_valid": bool(valid_fraction >= float(settings["method"]["minimum_valid_draw_fraction"])),
        "ionrad_oh12_q16": float(row["oh12_q16"]),
        "ionrad_oh12_q50": float(row["oh12_q50"]),
        "ionrad_oh12_q84": float(row["oh12_q84"]),
    }
    if output_oh:
        result["direct_oh12_q16"], result["direct_oh12_q50"], result["direct_oh12_q84"] = summarize(np.asarray(output_oh))
        result["te_o3_K_q16"], result["te_o3_K_q50"], result["te_o3_K_q84"] = summarize(np.asarray(output_te))
        result["ne_cm3_q16"], result["ne_cm3_q50"], result["ne_cm3_q84"] = summarize(np.asarray(output_ne))
    return result


def comparison_summary(frame: pd.DataFrame) -> dict:
    use = frame["direct_valid"] & np.isfinite(frame["direct_oh12_q50"]) & np.isfinite(frame["ionrad_oh12_q50"])
    subset = frame.loc[use]
    if len(subset) < 3:
        return {"n": int(len(subset))}
    residual = subset["ionrad_oh12_q50"] - subset["direct_oh12_q50"]
    rho, pvalue = stats.spearmanr(subset["direct_oh12_q50"], subset["ionrad_oh12_q50"])
    covered = (subset["direct_oh12_q50"] >= subset["ionrad_oh12_q16"]) & (subset["direct_oh12_q50"] <= subset["ionrad_oh12_q84"])
    return {
        "n": int(len(subset)),
        "ionrad_minus_direct_mean_dex": float(residual.mean()),
        "ionrad_minus_direct_median_dex": float(residual.median()),
        "residual_mad_dex": float(np.median(np.abs(residual - np.median(residual)))),
        "rmse_dex": float(np.sqrt(np.mean(residual**2))),
        "direct_q50_inside_ionrad_68_fraction": float(covered.mean()),
        "spearman_rho": float(rho),
        "spearman_pvalue": float(pvalue),
    }


def make_figure(frame: pd.DataFrame, output: Path) -> None:
    use = frame["direct_valid"]
    d = frame.loc[use]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    axes[0].errorbar(
        d["direct_oh12_q50"], d["ionrad_oh12_q50"],
        xerr=[d["direct_oh12_q50"] - d["direct_oh12_q16"], d["direct_oh12_q84"] - d["direct_oh12_q50"]],
        yerr=[d["ionrad_oh12_q50"] - d["ionrad_oh12_q16"], d["ionrad_oh12_q84"] - d["ionrad_oh12_q50"]],
        fmt="o", ms=4, alpha=0.65, color="#3366cc", ecolor="#9aa9d8",
    )
    axes[0].plot([7.0, 9.3], [7.0, 9.3], "k--", lw=1)
    axes[0].set(xlim=(7.0, 9.3), ylim=(7.0, 9.3), xlabel="Direct-Te 12+log(O/H)", ylabel="IonRad 12+log(O/H)")
    residual = d["ionrad_oh12_q50"] - d["direct_oh12_q50"]
    axes[1].scatter(d["te_o3_K_q50"], residual, c=d["direct_oh12_q50"], cmap="viridis", s=28, alpha=0.8)
    axes[1].axhline(0, color="black", linestyle="--", lw=1)
    axes[1].set(xlabel="Direct Te([O III]) [K]", ylabel="IonRad minus direct O/H [dex]")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("Preliminary auroral-line validation (selected 4363 subset)")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/direct_te_validation_v422.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    panel, base = load_panel(settings)
    select = (
        (scaled_sn(panel, base, "OIII4363") >= float(settings["selection"]["OIII4363_scaled_signal_to_noise_minimum"]))
        & (scaled_sn(panel, base, "OIII5007") >= float(settings["selection"]["OIII5007_scaled_signal_to_noise_minimum"]))
        & (scaled_sn(panel, base, "Hb") >= float(settings["selection"]["Hb_scaled_signal_to_noise_minimum"]))
    )
    selected = panel.loc[select].copy()
    records = [analyze_object(row, base, settings, int(settings["method"]["seed"]) + i) for i, (_, row) in enumerate(selected.iterrows())]
    result = pd.DataFrame(records)
    output_root = Path(settings["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    table_path = output_root / "direct_te_validation_v422.csv"
    json_path = output_root / "direct_te_validation_v422.json"
    figure_path = output_root / "direct_te_validation_v422.png"
    result.to_csv(table_path, index=False)
    make_figure(result, figure_path)
    summary = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "preliminary_direct_te_validation_complete",
        "probability_panel_cases": int(len(panel)),
        "auroral_selection_cases": int(select.sum()),
        "direct_valid_cases": int(result["direct_valid"].sum()) if len(result) else 0,
        "comparison": comparison_summary(result) if len(result) else {"n": 0},
        "method": settings["method"],
        "interpretation_constraints": settings["interpretation_constraints"],
        "artifacts": {"table": str(table_path), "figure": str(figure_path)},
        "provenance": {
            "config_sha256": sha256(config_path),
            "base_config_sha256": sha256(Path(settings["inputs"]["base_config"])),
            "pyneb_version": pn.__version__,
        },
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
