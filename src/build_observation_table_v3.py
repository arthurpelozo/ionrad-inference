"""Build the v3 raw-flux table with Halpha-EW context and scope flags."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from build_observation_table_v2 import COLUMN_MAP as V2_COLUMN_MAP
from build_sample_ledger_v2 import build_ledger


COLUMN_MAP = {
    **V2_COLUMN_MAP,
    "H_ALPHA_EQW": "Ha_EQW_catalog_A",
    "H_ALPHA_EQW_ERR": "Ha_EQW_err_A",
    "H_ALPHA_CONT": "Ha_continuum",
    "H_ALPHA_CONT_ERR": "Ha_continuum_err",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/raw/gal_line_dr7_v5_2.fit")
    parser.add_argument("--info", default="data/raw/gal_info_dr7_v5_2.fit.gz")
    parser.add_argument("--total-mass", default="data/raw/totlgm_dr7_v5_2.fit.gz")
    parser.add_argument("--fiber-mass", default="data/raw/fiblgm_dr7_v5_2.fit.gz")
    parser.add_argument("--total-sfr", default="data/raw/gal_totsfr_dr7_v5_2.fits.gz")
    parser.add_argument(
        "--output", default="data/processed/galaxies_selected_raw_v3.csv.gz"
    )
    parser.add_argument("--outdir", default="runs/ionrad_v3_20260910/gate_a")
    parser.add_argument("--primary-ew-min", type=float, default=14.0)
    parser.add_argument("--sn-threshold", type=float, default=5.0)
    parser.add_argument("--expected-selected", type=int, default=200974)
    args = parser.parse_args()
    source_path = Path(args.source)
    info_path = Path(args.info)
    total_mass_path = Path(args.total_mass)
    fiber_mass_path = Path(args.fiber_mass)
    total_sfr_path = Path(args.total_sfr)
    output_path = Path(args.output)
    outdir = Path(args.outdir)
    ledger, selection_summary = build_ledger(source_path, args.sn_threshold)
    rows = ledger.loc[
        ledger.selected_pre_dedup,
        ["source_row", "plate", "fiber", "duplicate_plate_fiber"],
    ].reset_index(drop=True)
    if len(rows) != args.expected_selected:
        raise RuntimeError(
            f"Independent v3 selection returned {len(rows):,} rows; expected {args.expected_selected:,}."
        )
    if rows.source_row.duplicated().any():
        raise RuntimeError("Selected source_row keys are not unique.")
    indices = rows.source_row.to_numpy(np.int64)
    with fits.open(source_path, memmap=True) as hdul:
        table = hdul[1].data
        missing = sorted(set(COLUMN_MAP) - set(table.columns.names))
        if missing:
            raise RuntimeError(f"Source FITS lacks v3 columns: {missing}")
        extracted = {}
        for source, destination in COLUMN_MAP.items():
            value = np.asarray(table[source][indices])
            extracted[destination] = value.astype(value.dtype.newbyteorder("="), copy=False)
    with fits.open(info_path, memmap=False) as hdul:
        info = hdul[1].data
        if len(info) <= int(indices.max()):
            raise RuntimeError("gal_info is not row-aligned with the selected source indices.")
        info_plate = np.asarray(info["PLATEID"][indices], dtype=np.int64)
        info_fiber = np.asarray(info["FIBERID"][indices], dtype=np.int64)
        context = {
            "mjd": np.asarray(info["MJD"][indices], dtype=np.int64),
            "redshift": np.asarray(info["Z"][indices], dtype=float),
            "redshift_err": np.asarray(info["Z_ERR"][indices], dtype=float),
            "redshift_warning": np.asarray(info["Z_WARNING"][indices], dtype=np.int64),
            "ra_deg": np.asarray(info["RA"][indices], dtype=float),
            "dec_deg": np.asarray(info["DEC"][indices], dtype=float),
            "spectrum_median_sn": np.asarray(info["SN_MEDIAN"][indices], dtype=float),
            "foreground_ebv_sfd": np.asarray(info["E_BV_SFD"][indices], dtype=float),
        }
    for path, prefix in ((total_mass_path, "total_logMstar"), (fiber_mass_path, "fiber_logMstar")):
        with fits.open(path, memmap=False) as hdul:
            values = hdul[1].data
            if len(values) <= int(indices.max()):
                raise RuntimeError(f"{path} is not row-aligned with the source table.")
            context[prefix] = np.asarray(values["MEDIAN"][indices], dtype=float)
            context[f"{prefix}_p16"] = np.asarray(values["P16"][indices], dtype=float)
            context[f"{prefix}_p84"] = np.asarray(values["P84"][indices], dtype=float)
    with fits.open(total_sfr_path, memmap=False) as hdul:
        values = hdul[1].data
        if len(values) <= int(indices.max()):
            raise RuntimeError(f"{total_sfr_path} is not row-aligned with the source table.")
        context["total_logSFR"] = np.asarray(values["MEDIAN"][indices], dtype=float)
        context["total_logSFR_p16"] = np.asarray(values["P16"][indices], dtype=float)
        context["total_logSFR_p84"] = np.asarray(values["P84"][indices], dtype=float)
        context["total_SFR_flag"] = np.asarray(values["FLAG"][indices], dtype=float)
    frame = pd.DataFrame(extracted)
    for name, values in context.items():
        frame[name] = values
    frame.insert(0, "duplicate_plate_fiber", rows.duplicate_plate_fiber.astype(bool).to_numpy())
    frame.insert(0, "source_row", indices)
    if not np.array_equal(frame.plate.to_numpy(), rows.plate.to_numpy()) or not np.array_equal(
        frame.fiber.to_numpy(), rows.fiber.to_numpy()
    ):
        raise RuntimeError("FITS identities do not match the selected-row ledger.")
    if not np.array_equal(frame.plate.to_numpy(), info_plate) or not np.array_equal(
        frame.fiber.to_numpy(), info_fiber
    ):
        raise RuntimeError("gal_info and gal_line are not positionally aligned.")
    if frame.duplicated(["plate", "mjd", "fiber"]).any():
        raise RuntimeError("Recovered plate-MJD-fiber external identifiers are not unique.")
    frame["Ha_emission_EW_A"] = -frame["Ha_EQW_catalog_A"]
    frame["primary_HII_EW"] = frame["Ha_emission_EW_A"] > float(args.primary_ew_min)
    frame["sensitivity_selected_sample"] = True
    with np.errstate(divide="ignore", invalid="ignore"):
        frame["log_NII_Ha"] = np.log10(frame.NII6584_flux / frame.Ha_flux)
        frame["log_OIII_Hb"] = np.log10(frame.OIII5007_flux / frame.Hb_flux)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        output_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    outdir.mkdir(parents=True, exist_ok=True)
    ledger_path = outdir / "sample_ledger_v3.csv.gz"
    ledger.to_csv(
        ledger_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    primary_path = outdir / "primary_hii_source_rows.csv.gz"
    sensitivity_path = outdir / "sensitivity_selected_source_rows.csv.gz"
    identity_columns = ["source_row", "plate", "mjd", "fiber", "duplicate_plate_fiber"]
    frame.loc[frame.primary_HII_EW, identity_columns].to_csv(
        primary_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    frame[identity_columns].to_csv(
        sensitivity_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    metadata = {
        "schema_version": 1,
        "scientific_role": "raw measured flux/error table with Halpha-EW scope flags for IonRad v3",
        "parent_scope": "checksum-pinned four-line S/N>5 plus Kauffmann-BPT selected population",
        "primary_scope": f"parent scope plus emission EW(Halpha) > {args.primary_ew_min:g} Angstrom",
        "parent_population_claims_allowed": False,
        "rows": len(frame),
        "primary_rows": int(frame.primary_HII_EW.sum()),
        "sensitivity_rows": len(frame),
        "columns": len(frame.columns),
        "source_fits": str(source_path),
        "source_fits_sha256": sha256(source_path),
        "source_info": str(info_path),
        "source_info_sha256": sha256(info_path),
        "gal_info_gal_line_positionally_aligned": True,
        "source_total_mass": str(total_mass_path),
        "source_total_mass_sha256": sha256(total_mass_path),
        "source_fiber_mass": str(fiber_mass_path),
        "source_fiber_mass_sha256": sha256(fiber_mass_path),
        "source_total_sfr": str(total_sfr_path),
        "source_total_sfr_sha256": sha256(total_sfr_path),
        "selection_rebuilt_directly_from_raw_fits": True,
        "selection_summary": selection_summary,
        "sample_ledger": str(ledger_path),
        "sample_ledger_sha256": sha256(ledger_path),
        "output": str(output_path),
        "output_sha256": sha256(output_path),
        "primary_rows_output": str(primary_path),
        "primary_rows_sha256": sha256(primary_path),
        "sensitivity_rows_output": str(sensitivity_path),
        "sensitivity_rows_sha256": sha256(sensitivity_path),
        "negative_weak_fluxes_retained": bool(
            (frame[[name for name in frame if name.endswith("_flux") and name != "Hb_flux"]] < 0)
            .any()
            .any()
        ),
        "line_flux_foreground_reddening_status": "already corrected by MPA-JHU with O'Donnell (1994)",
        "Ha_EW_catalog_sign": "negative values denote emission; Ha_emission_EW_A is sign-flipped",
        "mjd_available": True,
        "external_identity_key": ["plate", "mjd", "fiber"],
        "external_identity_unique": True,
    }
    metadata_path = outdir / "observation_table_v3.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
