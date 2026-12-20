"""Create the v4 observation overlay without changing the frozen selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd
import yaml

from production_grid_v2 import sha256_file
from provenance_v3 import atomic_replace, file_sha256


def corrected_hbeta(
    flux: np.ndarray,
    error: np.ndarray,
    continuum: np.ndarray,
    continuum_error: np.ndarray,
    correction_angstrom: float,
    propagate_continuum_error: bool,
) -> tuple[np.ndarray, np.ndarray]:
    corrected_flux = flux + correction_angstrom * continuum
    corrected_error = error.copy()
    if propagate_continuum_error:
        corrected_error = np.hypot(
            error, correction_angstrom * np.abs(continuum_error)
        )
    return corrected_flux, corrected_error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amendment", default="config/likelihood_v40.yaml")
    args = parser.parse_args()
    amendment_path = Path(args.amendment)
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    config_path = Path(amendment["base_config"])
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    audit_path = Path(amendment["observation_audit"])
    stage_path = Path(amendment["stage_100_validation"])
    input_path = Path(amendment["observation_table"]["input"])
    output_path = Path(amendment["observation_table"]["output"])
    metadata_path = Path(amendment["observation_table"]["metadata"])

    if file_sha256(input_path) != config["checksums"]["selected_catalog_sha256"]:
        raise RuntimeError("Frozen selected observation table checksum failed.")
    for path in (audit_path, stage_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    stage = json.loads(stage_path.read_text(encoding="utf-8"))
    if stage.get("stage_gate_passed") is not False:
        raise RuntimeError("The v4 amendment is only defined for the failed v3.9 stage gate.")
    if audit.get("diagnostic_only_no_likelihood_change") is not True:
        raise RuntimeError("The required repeat-observation audit is incompatible.")

    frame = pd.read_csv(input_path)
    source_rows = frame.source_row.to_numpy(np.int64)
    raw_path = Path(config["paths"]["raw_line_catalog"])
    if file_sha256(raw_path) != config["checksums"]["raw_line_catalog_sha256"]:
        raise RuntimeError("Raw line-catalog checksum failed.")
    with fits.open(raw_path, memmap=True) as handle:
        raw = handle[1].data
        continuum = np.asarray(raw["H_BETA_CONT"][source_rows], dtype=float)
        continuum_error = np.asarray(
            raw["H_BETA_CONT_ERR"][source_rows], dtype=float
        )
        hbeta_chisq = np.asarray(raw["H_BETA_CHISQ"][source_rows], dtype=float)

    original_flux = frame.Hb_flux.to_numpy(float)
    original_error = frame.Hb_err.to_numpy(float)
    coefficient = float(
        amendment["common_amendments"][
            "hbeta_equivalent_width_correction_angstrom"
        ]
    )
    corrected_flux, corrected_error = corrected_hbeta(
        original_flux,
        original_error,
        continuum,
        continuum_error,
        coefficient,
        bool(
            amendment["common_amendments"][
                "propagate_hbeta_continuum_formal_error"
            ]
        ),
    )
    if not np.isfinite(corrected_flux).all() or not np.isfinite(corrected_error).all():
        raise RuntimeError("The Hbeta observation amendment produced non-finite values.")

    frame["Hb_flux_catalog"] = original_flux
    frame["Hb_err_catalog"] = original_error
    frame["Hb_cont"] = continuum
    frame["Hb_cont_err"] = continuum_error
    frame["Hb_fit_chisq"] = hbeta_chisq
    frame["Hb_flux"] = corrected_flux
    frame["Hb_err"] = corrected_error
    frame["Hb_flux_correction"] = corrected_flux - original_flux
    frame["OII3727sum_flux"] = frame.OII3726_flux + frame.OII3729_flux
    frame["OII3727sum_err_formal"] = np.hypot(
        frame.OII3726_err, frame.OII3729_err
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    frame.to_csv(
        temporary,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    atomic_replace(temporary, output_path)
    positive = original_flux > 0
    metadata = {
        "schema_version": 1,
        "rows": len(frame),
        "row_order_unchanged": bool(
            np.array_equal(source_rows, frame.source_row.to_numpy(np.int64))
        ),
        "selection_recomputed": False,
        "selection_columns_remain_based_on_catalog_flux": True,
        "hbeta_correction_angstrom": coefficient,
        "median_fractional_hbeta_change_where_catalog_flux_positive": float(
            np.median((corrected_flux[positive] - original_flux[positive]) / original_flux[positive])
        ),
        "input": str(input_path),
        "input_sha256": file_sha256(input_path),
        "output": str(output_path),
        "output_sha256": file_sha256(output_path),
        "raw_line_catalog_sha256": file_sha256(raw_path),
        "observation_audit_sha256": file_sha256(audit_path),
        "failed_stage_100_validation_sha256": file_sha256(stage_path),
        "amendment_sha256": file_sha256(amendment_path),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_metadata = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    temporary_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    atomic_replace(temporary_metadata, metadata_path)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
