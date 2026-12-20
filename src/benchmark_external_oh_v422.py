#!/usr/bin/env python
"""External-scale benchmark for the exact IonRad probability panel.

The comparison is deliberately descriptive.  MPA/JHU CL01/Tremonti, PP04 N2,
and PP04 O3N2 are model or empirical calibration scales, not truth labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from astropy.io import fits
from scipy import stats


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def finite_summary(reference: pd.Series, comparison: pd.Series) -> dict:
    x = pd.to_numeric(reference, errors="coerce").to_numpy(float)
    y = pd.to_numeric(comparison, errors="coerce").to_numpy(float)
    use = np.isfinite(x) & np.isfinite(y)
    x = x[use]
    y = y[use]
    residual = y - x
    if x.size < 3:
        return {"n": int(x.size)}
    rho, pvalue = stats.spearmanr(x, y)
    return {
        "n": int(x.size),
        "comparison_minus_ionrad_mean_dex": float(np.mean(residual)),
        "comparison_minus_ionrad_median_dex": float(np.median(residual)),
        "residual_mad_dex": float(np.median(np.abs(residual - np.median(residual)))),
        "rmse_dex": float(np.sqrt(np.mean(residual**2))),
        "absolute_residual_gt_0p2_fraction": float(np.mean(np.abs(residual) > 0.2)),
        "spearman_rho": float(rho),
        "spearman_pvalue": float(pvalue),
    }


def residual_vs_logno(frame: pd.DataFrame, column: str) -> dict:
    x = pd.to_numeric(frame["logNO_q50"], errors="coerce").to_numpy(float)
    residual = (
        pd.to_numeric(frame[column], errors="coerce")
        - pd.to_numeric(frame["oh12_q50"], errors="coerce")
    ).to_numpy(float)
    use = np.isfinite(x) & np.isfinite(residual)
    if use.sum() < 3:
        return {"n": int(use.sum())}
    rho, pvalue = stats.spearmanr(x[use], residual[use])
    return {"n": int(use.sum()), "spearman_rho": float(rho), "spearman_pvalue": float(pvalue)}


def load_frame(settings: dict) -> pd.DataFrame:
    paths = {key: Path(value) for key, value in settings["inputs"].items() if not key.endswith(("sha256", "url", "documentation"))}
    expected = settings["inputs"]["mpa_jhu_oh_sha256"].upper()
    observed = sha256(paths["mpa_jhu_oh"])
    if observed != expected:
        raise RuntimeError(f"MPA/JHU O/H checksum mismatch: {observed} != {expected}")

    exact = pd.read_csv(paths["exact_probability_summaries"])
    stage = pd.read_csv(paths["stage_rows"])
    stage = stage.loc[stage["panel"].eq("probability_sample")].copy()
    obs = pd.read_csv(
        paths["observation_table"],
        usecols=[
            "source_row", "plate", "mjd", "fiber", "Ha_flux", "Hb_flux",
            "OIII5007_flux", "NII6584_flux", "redshift", "total_logMstar",
            "total_logSFR",
        ],
    )

    if len(exact) != 900 or not exact["valid"].all():
        raise RuntimeError("Expected 900 valid exact probability-panel records")
    if len(stage) != 900:
        raise RuntimeError("Expected 900 probability-panel rows")

    frame = exact.merge(
        stage[["analysis_order", "row_index", "source_row", "plate", "mjd", "fiber"]],
        on=["analysis_order", "row_index"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_stage"),
    )
    frame = frame.merge(obs, on="source_row", how="left", validate="one_to_one", suffixes=("_stage", ""))
    if frame["source_row"].isna().any():
        raise RuntimeError("Incomplete source-row join")

    with fits.open(paths["mpa_jhu_oh"], memmap=False) as hdul:
        table = hdul[1].data
        source_rows = frame["source_row"].to_numpy(np.int64)
        if source_rows.min() < 0 or source_rows.max() >= len(table):
            raise RuntimeError("source_row outside MPA/JHU table")
        frame["mpa_cl01_oh12_median"] = np.asarray(table["MEDIAN"][source_rows], float)
        frame["mpa_cl01_oh12_p16"] = np.asarray(table["P16"][source_rows], float)
        frame["mpa_cl01_oh12_p84"] = np.asarray(table["P84"][source_rows], float)
    for column in ["mpa_cl01_oh12_median", "mpa_cl01_oh12_p16", "mpa_cl01_oh12_p84"]:
        frame.loc[frame[column] <= 0, column] = np.nan

    n2 = np.log10(frame["NII6584_flux"] / frame["Ha_flux"])
    o3n2 = np.log10(
        (frame["OIII5007_flux"] / frame["Hb_flux"])
        / (frame["NII6584_flux"] / frame["Ha_flux"])
    )
    frame["n2_index"] = n2
    frame["o3n2_index"] = o3n2
    frame["pp04_n2_oh12"] = 8.90 + 0.57 * n2
    frame["pp04_o3n2_oh12"] = 8.73 - 0.32 * o3n2

    n2_lo, n2_hi = settings["calibrations"]["pp04_n2"]["valid_index_range"]
    o3_lo, o3_hi = settings["calibrations"]["pp04_o3n2"]["valid_index_range"]
    frame.loc[~n2.between(n2_lo, n2_hi), "pp04_n2_oh12"] = np.nan
    frame.loc[~o3n2.between(o3_lo, o3_hi), "pp04_o3n2_oh12"] = np.nan
    return frame


def make_figure(frame: pd.DataFrame, output: Path) -> None:
    comparisons = [
        ("mpa_cl01_oh12_median", "MPA/JHU CL01", "#3366cc"),
        ("pp04_o3n2_oh12", "PP04 O3N2", "#dd8a00"),
        ("pp04_n2_oh12", "PP04 N2", "#198f55"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    low, high = 7.25, 9.25
    for column, label, color in comparisons:
        use = np.isfinite(frame["oh12_q50"]) & np.isfinite(frame[column])
        axes[0].scatter(frame.loc[use, "oh12_q50"], frame.loc[use, column], s=10, alpha=0.35, label=label, color=color)
        residual = frame.loc[use, column] - frame.loc[use, "oh12_q50"]
        axes[1].scatter(frame.loc[use, "logNO_q50"], residual, s=10, alpha=0.30, label=label, color=color)
        axes[2].hist(residual, bins=np.linspace(-1.5, 1.5, 46), histtype="step", linewidth=1.8, label=label, color=color)

    axes[0].plot([low, high], [low, high], color="black", linestyle="--", linewidth=1)
    axes[0].set(xlim=(low, high), ylim=(low, high), xlabel="IonRad posterior median 12+log(O/H)", ylabel="Comparison scale 12+log(O/H)")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set(xlabel="IonRad posterior median log(N/O)", ylabel="Comparison minus IonRad O/H [dex]", ylim=(-1.55, 1.55))
    axes[2].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[2].set(xlabel="Comparison minus IonRad O/H [dex]", ylabel="Objects", xlim=(-1.55, 1.55))
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("External-scale benchmark: calibration disagreement is not ground truth", fontsize=13)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_external_v422.yaml")
    args = parser.parse_args()

    config_path = Path(args.config)
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_root = Path(settings["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    frame = load_frame(settings)

    columns = ["mpa_cl01_oh12_median", "pp04_o3n2_oh12", "pp04_n2_oh12"]
    summary = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "external_scale_benchmark_complete",
        "probability_panel_cases": int(len(frame)),
        "comparisons": {column: finite_summary(frame["oh12_q50"], frame[column]) for column in columns},
        "residual_association_with_inferred_logNO": {column: residual_vs_logno(frame, column) for column in columns},
        "interpretation_constraints": settings["interpretation_constraints"],
        "provenance": {
            "config_sha256": sha256(config_path),
            "mpa_jhu_oh_sha256": sha256(Path(settings["inputs"]["mpa_jhu_oh"])),
            "mpa_jhu_documentation": settings["inputs"]["mpa_jhu_documentation"],
        },
    }

    table_path = output_root / "external_oh_benchmark_v422.csv.gz"
    json_path = output_root / "external_oh_benchmark_v422.json"
    figure_path = output_root / "external_oh_benchmark_v422.png"
    frame.to_csv(table_path, index=False, compression="gzip")
    make_figure(frame, figure_path)
    summary["artifacts"] = {"table": str(table_path), "figure": str(figure_path)}
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
