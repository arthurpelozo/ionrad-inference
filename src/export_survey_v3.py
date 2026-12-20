"""Export a gate-validated v3 stage with per-object hardness reportability."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd
import yaml

from inference_v3 import sha256_file
from validate_stage_v3 import validate_stage


def unpack_quantiles(record, names):
    output = {}
    for label in ("q025", "q16", "q50", "q84", "q975"):
        encoded = record.pop(f"{label}_json")
        values = json.loads(encoded) if encoded else [None] * len(names)
        if len(values) != len(names):
            raise ValueError(f"{label} length differs from the frozen parameter order.")
        output.update({f"{name}_{label}": value for name, value in zip(names, values)})
    return output


def unpack_derived_source(record):
    encoded = record.pop("derived_source_json")
    if not encoded:
        return {}
    value = json.loads(encoded)
    names = value.get("names", [])
    output = {}
    for label in ("q025", "q16", "q50", "q84", "q975"):
        values = value.get(label, [])
        if len(values) != len(names):
            raise ValueError(f"Derived {label} length differs from its name list.")
        output.update(
            {f"{name}_{label}": item for name, item in zip(names, values)}
        )
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--stage", default="full", choices=["100", "1000", "10000", "full"])
    parser.add_argument("--output")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validation = validate_stage(config_path, args.stage, write=True)
    if not validation["stage_gate_passed"]:
        raise RuntimeError("Stage validation failed; export is blocked.")
    root = Path(config["paths"]["survey_root"]) / f"stage_{args.stage}"
    names = list(config["inference"]["parameter_order"])
    query = """SELECT row_index,source_row,plate,mjd,fiber,status,valid,q025_json,q16_json,
    q50_json,q84_json,q975_json,targets_json,diagnostics_json,information_json,
    derived_source_json,hardness_reportability_json,hardness_prior_dominated,
    ppc_chi2,ppc_dof,ppc_pvalue,ppc_draws,ppc_residual_json,boundary_fraction_json,elapsed_seconds,
    failure_reason FROM results"""
    records = []
    for database in sorted(root.glob("shard_*.sqlite")):
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        columns = [item[0] for item in connection.execute(query).description]
        for values in connection.execute(query):
            record = dict(zip(columns, values))
            record.update(unpack_quantiles(record, names))
            record.update(unpack_derived_source(record))
            records.append(record)
        connection.close()
    catalog = pd.DataFrame(records).sort_values("row_index").reset_index(drop=True)
    # Generator age and stellar metallicity are coordinates of the adopted
    # BPASS library, not measurements of a galaxy.  They are retained in the
    # shard database for reproducibility but deliberately excluded from the
    # scientific catalog.
    latent_names = list(config["inference"].get("latent_source_coordinates", []))
    latent_columns = [
        f"{name}_{label}"
        for name in latent_names
        for label in ("q025", "q16", "q50", "q84", "q975")
    ]
    catalog.drop(columns=[name for name in latent_columns if name in catalog], inplace=True)
    derived_names = list(config["inference"]["derived_source_outputs"])
    for name in derived_names:
        catalog[f"{name}_reportable"] = catalog.hardness_reportability_json.map(
            lambda encoded: bool(json.loads(encoded).get(name, False)) if encoded else False
        )
        for label in ("q025", "q16", "q50", "q84", "q975"):
            column = f"{name}_{label}"
            catalog.loc[~catalog[f"{name}_reportable"], column] = pd.NA
    output = Path(args.output) if args.output else root / f"ionrad_v3_{args.stage}_catalog.csv.gz"
    catalog.to_csv(output, index=False, compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
    technical_release_eligible = args.stage == "full" and bool(config["sample"]["external_identity_complete"])
    summary = {
        "stage": args.stage, "rows": len(catalog), "catalog": str(output),
        "catalog_sha256": sha256_file(output), "stage_validation_sha256": sha256_file(root / "stage_validation.json"),
        "hardness_values_masked_individually_when_prior_dominated": True,
        "latent_bpass_generator_coordinates_excluded_from_catalog": latent_names,
        "hardness_reportable_rows_by_coordinate": {
            name: int(catalog[f"{name}_reportable"].sum()) for name in derived_names
        },
        "hardness_population_reporting_allowed": bool(validation["metrics"]["hardness_population_reporting_allowed"]),
        "external_identity_key": config["sample"]["identity_key"],
        "technical_release_eligible": technical_release_eligible,
        "public_catalog_release_allowed": False,
        "release_note": "The fully gated catalog is technically eligible for author review; public release and population claims still require manuscript-level interpretation, sensitivity review, and data-policy approval." if technical_release_eligible else "Only the fully gated stage can become technically release-eligible.",
    }
    summary_path = output.with_name(output.name.replace(".csv.gz", "_summary.json"))
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
