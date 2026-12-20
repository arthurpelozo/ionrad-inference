"""Merge a gated IonRad v2 stage into an internal, auditable summary catalog."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

from inference_v2 import load_config, sha256_file
from validate_stage_v2 import validate_stage


def unpack_quantiles(record: dict, names: list[str]) -> dict:
    output = {}
    for label in ("q025", "q16", "q50", "q84", "q975"):
        encoded = record.pop(f"{label}_json")
        values = json.loads(encoded) if encoded else [None] * len(names)
        if len(values) != len(names):
            raise ValueError(f"{label} has {len(values)} values; expected {len(names)}.")
        output.update({f"{name}_{label}": value for name, value in zip(names, values)})
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy.yaml")
    parser.add_argument("--stage", default="full", choices=["100", "1000", "10000", "full"])
    parser.add_argument("--output")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    validation = validate_stage(config_path, args.stage, write=True)
    if not validation["stage_gate_passed"]:
        raise RuntimeError("Stage validation failed; export is blocked.")

    stage_root = Path(config["paths"]["survey_root"]) / f"stage_{args.stage}"
    parameter_order = list(config["inference"]["parameter_order"])
    records = []
    query = """
        SELECT row_index, source_row, plate, fiber, status, valid,
               q025_json, q16_json, q50_json, q84_json, q975_json, targets_json,
               diagnostics_json, ppc_chi2, ppc_dof,
               boundary_fraction_json, elapsed_seconds, failure_reason
        FROM results
    """
    for database in sorted(stage_root.glob("shard_*.sqlite")):
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        columns = [item[0] for item in connection.execute(query).description]
        for values in connection.execute(query):
            record = dict(zip(columns, values))
            record.update(unpack_quantiles(record, parameter_order))
            records.append(record)
        connection.close()
    catalog = pd.DataFrame(records).sort_values("row_index").reset_index(drop=True)
    output_path = Path(args.output) if args.output else stage_root / f"ionrad_v2_{args.stage}_internal_catalog.csv.gz"
    catalog.to_csv(
        output_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    summary = {
        "stage": args.stage,
        "rows": len(catalog),
        "catalog": str(output_path),
        "catalog_sha256": sha256_file(output_path),
        "stage_validation_sha256": sha256_file(stage_root / "stage_validation.json"),
        "internal_scientific_product": True,
        "public_catalog_release_allowed": False,
        "release_blocker": "MJD is absent from the preserved source; source_row is only an internal identity key.",
    }
    summary_path = output_path.with_name(output_path.name.replace(".csv.gz", "_summary.json"))
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
