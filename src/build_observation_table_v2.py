"""Build the raw-flux v2 observation table from immutable FITS source rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from inference_v2 import sha256_file


COLUMN_MAP = {
    "PLATEID": "plate",
    "FIBERID": "fiber",
    "H_ALPHA_FLUX": "Ha_flux",
    "H_ALPHA_FLUX_ERR": "Ha_err",
    "H_BETA_FLUX": "Hb_flux",
    "H_BETA_FLUX_ERR": "Hb_err",
    "H_GAMMA_FLUX": "Hg_flux",
    "H_GAMMA_FLUX_ERR": "Hg_err",
    "H_DELTA_FLUX": "Hd_flux",
    "H_DELTA_FLUX_ERR": "Hd_err",
    "OIII_5007_FLUX": "OIII5007_flux",
    "OIII_5007_FLUX_ERR": "OIII5007_err",
    "OIII_4363_FLUX": "OIII4363_flux",
    "OIII_4363_FLUX_ERR": "OIII4363_err",
    "NII_6584_FLUX": "NII6584_flux",
    "NII_6584_FLUX_ERR": "NII6584_err",
    "OII_3726_FLUX": "OII3726_flux",
    "OII_3726_FLUX_ERR": "OII3726_err",
    "OII_3729_FLUX": "OII3729_flux",
    "OII_3729_FLUX_ERR": "OII3729_err",
    "SII_6717_FLUX": "SII6717_flux",
    "SII_6717_FLUX_ERR": "SII6717_err",
    "SII_6731_FLUX": "SII6731_flux",
    "SII_6731_FLUX_ERR": "SII6731_err",
    "OI_6300_FLUX": "OI6300_flux",
    "OI_6300_FLUX_ERR": "OI6300_err",
    "HEI_5876_FLUX": "HeI5876_flux",
    "HEI_5876_FLUX_ERR": "HeI5876_err",
    "ARIII7135_FLUX": "ArIII7135_flux",
    "ARIII7135_FLUX_ERR": "ArIII7135_err",
    "NEIII_3869_FLUX": "NeIII3869_flux",
    "NEIII_3869_FLUX_ERR": "NeIII3869_err",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/raw/gal_line_dr7_v5_2.fit")
    parser.add_argument("--rows", default="runs/ionrad_v2_20260825/gate_a/selected_source_rows.csv.gz")
    parser.add_argument("--output", default="data/processed/galaxies_selected_raw_v2.csv.gz")
    parser.add_argument("--metadata", default="runs/ionrad_v2_20260825/gate_a/observation_table_v2.json")
    args = parser.parse_args()
    source_path = Path(args.source)
    rows_path = Path(args.rows)
    output_path = Path(args.output)
    rows = pd.read_csv(rows_path)
    if rows["source_row"].duplicated().any():
        raise RuntimeError("Selected source_row keys are not unique.")
    indices = rows["source_row"].to_numpy(np.int64)
    with fits.open(source_path, memmap=True) as hdul:
        data = hdul[1].data
        available = set(data.columns.names)
        missing = sorted(set(COLUMN_MAP) - available)
        if missing:
            raise RuntimeError(f"Source FITS lacks required columns: {missing}")
        if np.any(indices < 0) or np.any(indices >= len(data)):
            raise RuntimeError("A selected source_row lies outside the FITS table.")
        extracted = {}
        for source, destination in COLUMN_MAP.items():
            values = np.asarray(data[source][indices])
            extracted[destination] = values.astype(values.dtype.newbyteorder("="), copy=False)
    frame = pd.DataFrame(extracted)
    frame.insert(0, "duplicate_plate_fiber", rows["duplicate_plate_fiber"].astype(bool).to_numpy())
    frame.insert(0, "source_row", indices)
    if not np.array_equal(frame["plate"].to_numpy(), rows["plate"].to_numpy()) or not np.array_equal(
        frame["fiber"].to_numpy(), rows["fiber"].to_numpy()
    ):
        raise RuntimeError("FITS identities do not match the selected-row ledger.")
    frame["log_NII_Ha"] = np.log10(frame["NII6584_flux"] / frame["Ha_flux"])
    frame["log_OIII_Hb"] = np.log10(frame["OIII5007_flux"] / frame["Hb_flux"])
    numeric = frame.drop(columns=["duplicate_plate_fiber"]).to_numpy()
    if not np.isfinite(numeric[:, :3]).all():
        raise RuntimeError("Internal identities are non-finite.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        output_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    metadata = {
        "scientific_role": "raw measured flux/error table for IonRad v2 likelihood",
        "rows": len(frame),
        "columns": len(frame.columns),
        "source_fits": str(source_path),
        "source_fits_sha256": sha256_file(source_path),
        "selected_rows": str(rows_path),
        "selected_rows_sha256": sha256_file(rows_path),
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
        "identity_match": f"{len(frame)}/{len(frame)} source_row/plate/fiber",
        "contains_raw_negative_numerators": bool(
            (frame[[name for name in frame if name.endswith("_flux") and name != "Hb_flux"]] < 0).any().any()
        ),
        "mjd_available": False,
    }
    metadata_path = Path(args.metadata)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
