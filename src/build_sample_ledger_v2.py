"""Build the immutable Gate-A selection ledger directly from the source FITS.

This script records every source row and every sequential selection flag. It
does not discard low-S/N or negative measurements from the source record. The
selected-row product is an index, not a replacement for the source flux table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

try:
    from src.utils import get_extinction_curve, kauffmann_cut
except ModuleNotFoundError:  # Support direct execution: python src/...
    from utils import get_extinction_curve, kauffmann_cut


PRIMARY = {
    "ha": ("H_ALPHA_FLUX", "H_ALPHA_FLUX_ERR", 6562.8),
    "hb": ("H_BETA_FLUX", "H_BETA_FLUX_ERR", 4861.3),
    "oiii5007": ("OIII_5007_FLUX", "OIII_5007_FLUX_ERR", 5006.8),
    "nii6584": ("NII_6584_FLUX", "NII_6584_FLUX_ERR", 6583.4),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def native_float(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def build_ledger(source: Path, sn_threshold: float) -> tuple[pd.DataFrame, dict]:
    with fits.open(source, memmap=True) as hdul:
        table = hdul[1].data
        columns = set(table.columns.names)
        required = {"PLATEID", "FIBERID"}
        required.update(value for pair in PRIMARY.values() for value in pair[:2])
        missing = sorted(required - columns)
        if missing:
            raise ValueError(f"Source FITS lacks required columns: {missing}")

        n_rows = len(table)
        plate = np.asarray(table["PLATEID"], dtype=np.int32)
        fiber = np.asarray(table["FIBERID"], dtype=np.int32)
        flux = {name: native_float(table[fields[0]]) for name, fields in PRIMARY.items()}
        error = {name: native_float(table[fields[1]]) for name, fields in PRIMARY.items()}

    finite_primary = np.ones(n_rows, dtype=bool)
    positive_errors = np.ones(n_rows, dtype=bool)
    for name in PRIMARY:
        finite_primary &= np.isfinite(flux[name]) & np.isfinite(error[name])
        positive_errors &= error[name] > 0
    positive_balmer = (flux["ha"] > 0) & (flux["hb"] > 0)
    quality_inputs = finite_primary & positive_errors & positive_balmer

    sn = {}
    for name in PRIMARY:
        sn[name] = np.divide(
            flux[name],
            error[name],
            out=np.full(n_rows, np.nan),
            where=error[name] != 0,
        )
    sn_gt = quality_inputs.copy()
    for name in PRIMARY:
        sn_gt &= sn[name] > sn_threshold

    # Reproduce the legacy Cardelli/ Balmer-decrement calculation exactly for
    # audit continuity. The ledger retains E(B-V), making this choice testable.
    ebv = np.full(n_rows, np.nan)
    bpt_x = np.full(n_rows, np.nan)
    bpt_y = np.full(n_rows, np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        balmer = flux["ha"][quality_inputs] / flux["hb"][quality_inputs]
        k_ha = get_extinction_curve(PRIMARY["ha"][2])
        k_hb = get_extinction_curve(PRIMARY["hb"][2])
        ebv[quality_inputs] = (2.5 / (k_hb - k_ha)) * np.log10(
            np.maximum(balmer / 2.86, 1.0)
        )
        correction = {
            name: 10 ** (0.4 * ebv * get_extinction_curve(fields[2]))
            for name, fields in PRIMARY.items()
        }
        valid_ratios = sn_gt & (flux["nii6584"] > 0) & (flux["oiii5007"] > 0)
        bpt_x[valid_ratios] = np.log10(
            (flux["nii6584"][valid_ratios] * correction["nii6584"][valid_ratios])
            / (flux["ha"][valid_ratios] * correction["ha"][valid_ratios])
        )
        bpt_y[valid_ratios] = np.log10(
            (flux["oiii5007"][valid_ratios] * correction["oiii5007"][valid_ratios])
            / (flux["hb"][valid_ratios] * correction["hb"][valid_ratios])
        )

    bpt_finite = np.isfinite(bpt_x) & np.isfinite(bpt_y)
    bpt_star_forming = (
        sn_gt
        & bpt_finite
        & (bpt_x < 0.05)
        & (bpt_y < kauffmann_cut(bpt_x))
    )

    ledger = pd.DataFrame(
        {
            "source_row": np.arange(n_rows, dtype=np.int64),
            "plate": plate,
            "fiber": fiber,
            "mjd_available": False,
            "finite_primary_flux_error": finite_primary,
            "positive_primary_errors": positive_errors,
            "positive_balmer_flux": positive_balmer,
            "passes_input_quality": quality_inputs,
            "passes_primary_sn_gt_threshold": sn_gt,
            "ebv_cardelli_clipped": ebv,
            "log_NII_Ha": bpt_x,
            "log_OIII_Hb": bpt_y,
            "passes_kauffmann_bpt": bpt_star_forming,
        }
    )
    ledger["duplicate_plate_fiber"] = ledger.duplicated(
        ["plate", "fiber"], keep=False
    )
    ledger["selected_pre_dedup"] = bpt_star_forming

    selected = ledger["selected_pre_dedup"]
    summary = {
        "schema_version": 2,
        "source_path": str(source),
        "source_sha256": sha256_file(source),
        "source_rows": int(n_rows),
        "source_columns": 239,
        "mjd_available_in_source": False,
        "sn_rule": f"all Ha, Hb, OIII5007, NII6584 S/N > {sn_threshold:g}",
        "bpt_rule": "x < 0.05 and y < 0.61/(x-0.05)+1.3",
        "counts": {
            "passes_input_quality": int(quality_inputs.sum()),
            "passes_primary_sn": int(sn_gt.sum()),
            "passes_kauffmann_bpt": int(bpt_star_forming.sum()),
            "selected_pre_dedup": int(selected.sum()),
            "selected_duplicate_plate_fiber_rows": int(
                (selected & ledger["duplicate_plate_fiber"]).sum()
            ),
        },
    }
    return ledger, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build IonRad v2 Gate-A sample ledger")
    parser.add_argument("--source", default="data/raw/gal_line_dr7_v5_2.fit")
    parser.add_argument("--outdir", default="runs/ionrad_v2_20260825/gate_a")
    parser.add_argument("--sn-threshold", type=float, default=5.0)
    parser.add_argument("--expected-selected", type=int, default=200974)
    parser.add_argument(
        "--legacy-working-table",
        default="data/processed/galaxies_science_ready_dereddened.csv",
        help="Optional existing table used only for positional identity verification.",
    )
    args = parser.parse_args()

    source = Path(args.source)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ledger, summary = build_ledger(source, args.sn_threshold)

    ledger_path = outdir / "sample_ledger.csv.gz"
    selected_path = outdir / "selected_source_rows.csv.gz"
    summary_path = outdir / "sample_summary.json"
    ledger.to_csv(ledger_path, index=False, compression="gzip")
    ledger.loc[
        ledger["selected_pre_dedup"],
        ["source_row", "plate", "fiber", "duplicate_plate_fiber"],
    ].to_csv(selected_path, index=False, compression="gzip")
    summary["outputs"] = {
        "ledger": {
            "path": str(ledger_path),
            "sha256": sha256_file(ledger_path),
        },
        "selected_rows": {
            "path": str(selected_path),
            "sha256": sha256_file(selected_path),
        },
    }

    legacy_path = Path(args.legacy_working_table)
    if legacy_path.exists():
        legacy_ids = pd.read_csv(legacy_path, usecols=["plate", "fiber"])
        selected_ids = ledger.loc[
            ledger["selected_pre_dedup"], ["plate", "fiber"]
        ].reset_index(drop=True)
        comparable = len(legacy_ids) == len(selected_ids)
        matching = 0
        if comparable:
            matching = int(
                (
                    (legacy_ids["plate"].to_numpy() == selected_ids["plate"].to_numpy())
                    & (legacy_ids["fiber"].to_numpy() == selected_ids["fiber"].to_numpy())
                ).sum()
            )
        summary["legacy_working_table_comparison"] = {
            "path": str(legacy_path),
            "sha256": sha256_file(legacy_path),
            "rows": int(len(legacy_ids)),
            "same_row_count": bool(comparable),
            "positional_plate_fiber_matches": matching,
            "all_plate_fiber_positions_match": bool(comparable and matching == len(selected_ids)),
        }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    observed = summary["counts"]["selected_pre_dedup"]
    if observed != args.expected_selected:
        raise RuntimeError(
            f"Gate-A count mismatch: got {observed:,}, expected "
            f"{args.expected_selected:,}. Outputs retained for diagnosis."
        )


if __name__ == "__main__":
    main()
