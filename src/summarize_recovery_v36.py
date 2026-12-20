"""Provenance-preserving same-family summary for completed v3.5 cases.

The frozen v3 summarizer produces NumPy boolean scalars that Python 3.14's
standard JSON encoder rejects.  This reporting-only layer recomputes the same
declared statistics, casts every scalar to a native JSON type, and leaves the
completed posterior database and v3.5 case records untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import yaml

from production_grid_v2 import sha256_file
from provenance_v3 import atomic_replace, file_sha256
import synthetic_recovery_v34 as controller
import synthetic_recovery_v35 as runtime_v35


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def verify_summary_freeze(settings: dict) -> tuple[Path, dict]:
    manifest_path = Path(settings["summary_manifest"])
    ok, detail = controller.verify_runtime_manifest(
        manifest_path, list(settings["frozen_files"])
    )
    if not ok:
        raise RuntimeError(f"v3.6 summary provenance failed: {detail}")
    v34 = yaml.safe_load(
        Path(settings["runtime_v34_amendment"]).read_text(encoding="utf-8")
    )
    v34_manifest = Path(v34["runtime_manifest"])
    v34_ok, v34_detail = controller.verify_runtime_manifest(
        v34_manifest, list(v34["frozen_files"])
    )
    if not v34_ok:
        raise RuntimeError(f"Underlying v3.4 controller changed: {v34_detail}")
    return manifest_path, v34


def summarize(config_path: Path, settings_path: Path) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    if Path(settings["base_config"]) != config_path:
        raise RuntimeError("Summary amendment points to another base config.")
    manifest_path, _ = verify_summary_freeze(settings)
    runtime_path = Path(settings["runtime_v35_amendment"])
    config, runtime, runtime_manifest = runtime_v35.load_context(
        config_path, runtime_path
    )
    expected_provenance = runtime_v35.provenance(
        config, config_path, runtime_path, runtime, runtime_manifest
    )
    root = Path(config["paths"]["recovery_root"])
    database = root / "recovery.sqlite"
    connection = sqlite3.connect(database, timeout=120)
    metadata = dict(connection.execute("SELECT key, value FROM metadata"))
    expected_count = int(config["recovery"]["validation_models"]) * int(
        config["recovery"]["noise_replicates_per_model"]
    )
    # Reproduce the runtime monkeypatch used by the v3.5 entry point.  The
    # inherited database column is historically named ``v34_runtime``, while
    # its stored value is the complete v3.5 provenance record.
    original_provenance = controller.provenance
    controller.provenance = runtime_v35.provenance
    try:
        expected_metadata = controller.database_metadata(
            config,
            config_path,
            runtime_path,
            runtime,
            runtime_manifest,
            expected_count,
        )
    finally:
        controller.provenance = original_provenance
    encoded_metadata = {
        key: json.dumps(value, sort_keys=True)
        for key, value in expected_metadata.items()
    }
    if metadata != encoded_metadata:
        raise RuntimeError("Recovery database metadata failed v3.5 provenance.")
    rows = pd.read_sql_query(
        "SELECT * FROM cases ORDER BY case_id", connection
    )
    connection.execute("PRAGMA wal_checkpoint(FULL)")
    connection.close()
    if len(rows) != expected_count or (rows.status != "success").any():
        raise RuntimeError(
            f"Recovery incomplete: {len(rows)}/{expected_count}; "
            f"failures={int((rows.status != 'success').sum())}."
        )

    case_paths = sorted((root / "cases_v34").glob("case_*.json"))
    if len(case_paths) != expected_count:
        raise RuntimeError(
            f"Diagnostic sidecars incomplete: {len(case_paths)}/{expected_count}."
        )
    sidecars = [json.loads(path.read_text(encoding="utf-8")) for path in case_paths]
    stale = [
        case.get("case_id")
        for case in sidecars
        if case.get("provenance") != expected_provenance
    ]
    if stale:
        raise RuntimeError(f"Stale v3.5 sidecars: {stale[:10]}")

    names = list(config["inference"]["parameter_order"])
    latent = set(config["inference"].get("latent_source_coordinates", []))
    arrays = {
        column: np.asarray(
            [json.loads(value) for value in rows[column]], dtype=float
        )
        for column in (
            "truth_json",
            "q025_json",
            "q16_json",
            "q50_json",
            "q84_json",
            "q975_json",
        )
    }
    truth, q025, q16, q50, q84, q975 = (
        arrays[name] for name in arrays
    )
    bias = np.median(q50 - truth, axis=0)
    coverage68 = np.mean((truth >= q16) & (truth <= q84), axis=0)
    coverage95 = np.mean((truth >= q025) & (truth <= q975), axis=0)
    information = [
        json.loads(value)["marginals"] for value in rows.information_json
    ]
    median_kl = np.median(
        [
            [case[index]["kl_to_prior_nats"] for index in range(len(names))]
            for case in information
        ],
        axis=0,
    )
    bounds68 = config["recovery"]["coverage68_bounds"]
    bounds95 = config["recovery"]["coverage95_bounds"]
    parameter_gates = {}
    for index, name in enumerate(names):
        required = name not in latent
        maximum = float(
            config["recovery"]["maximum_absolute_median_bias"][name]
        )
        parameter_gates[name] = {
            "median_bias": float(bias[index]),
            "maximum_absolute_median_bias": maximum,
            "coverage68": float(coverage68[index]),
            "coverage95": float(coverage95[index]),
            "median_kl_to_prior_nats": float(median_kl[index]),
            "latent_source_generator_coordinate": bool(name in latent),
            "required_for_recovery_gate": bool(required),
            "bias_passed": bool(abs(bias[index]) <= maximum),
            "coverage68_passed": bool(
                float(bounds68[0])
                <= coverage68[index]
                <= float(bounds68[1])
            ),
            "coverage95_passed": bool(
                float(bounds95[0])
                <= coverage95[index]
                <= float(bounds95[1])
            ),
        }

    derived_names = list(config["inference"].get("derived_source_outputs", []))
    derived_truth = np.asarray(
        [json.loads(value) for value in rows.derived_truth_json], dtype=float
    )
    derived_results = [json.loads(value) for value in rows.derived_source_json]
    derived_arrays = {
        label: np.asarray([value[label] for value in derived_results], dtype=float)
        for label in ("q025", "q16", "q50", "q84", "q975")
    }
    derived_information = [value["information"] for value in derived_results]
    derived_gates = {}
    for index, name in enumerate(derived_names):
        median_bias = float(
            np.median(derived_arrays["q50"][:, index] - derived_truth[:, index])
        )
        coverage68_value = float(
            np.mean(
                (derived_truth[:, index] >= derived_arrays["q16"][:, index])
                & (derived_truth[:, index] <= derived_arrays["q84"][:, index])
            )
        )
        coverage95_value = float(
            np.mean(
                (derived_truth[:, index] >= derived_arrays["q025"][:, index])
                & (derived_truth[:, index] <= derived_arrays["q975"][:, index])
            )
        )
        median_derived_kl = float(
            np.median(
                [
                    value[index]["kl_to_prior_nats"]
                    for value in derived_information
                ]
            )
        )
        median_shrinkage = float(
            np.median(
                [
                    value[index]["variance_shrinkage"]
                    for value in derived_information
                ]
            )
        )
        identifiable = bool(
            median_derived_kl
            >= float(config["recovery"]["minimum_hardness_kl_nats_to_report"])
            and median_shrinkage
            >= float(
                config["recovery"][
                    "minimum_hardness_variance_shrinkage_to_report"
                ]
            )
        )
        maximum = float(
            config["recovery"]["maximum_absolute_median_derived_hardness_bias"][
                name
            ]
        )
        derived_gates[name] = {
            "median_bias": median_bias,
            "maximum_absolute_median_bias": maximum,
            "coverage68": coverage68_value,
            "coverage95": coverage95_value,
            "median_kl_to_prior_nats": median_derived_kl,
            "median_variance_shrinkage": median_shrinkage,
            "identifiable_for_catalog_reporting": identifiable,
            "required_for_recovery_gate": identifiable,
            "bias_passed": bool(abs(median_bias) <= maximum),
            "coverage68_passed": bool(
                float(bounds68[0]) <= coverage68_value <= float(bounds68[1])
            ),
            "coverage95_passed": bool(
                float(bounds95[0]) <= coverage95_value <= float(bounds95[1])
            ),
        }

    numerical_passed = all(
        item[criterion]
        for item in parameter_gates.values()
        if item["required_for_recovery_gate"]
        for criterion in ("bias_passed", "coverage68_passed", "coverage95_passed")
    ) and all(
        item[criterion]
        for item in derived_gates.values()
        if item["required_for_recovery_gate"]
        for criterion in ("bias_passed", "coverage68_passed", "coverage95_passed")
    )
    valid_count = int(rows.valid.astype(bool).sum())
    invalid_ids = [
        int(case["case_id"]) for case in sidecars if not bool(case["valid"])
    ]
    all_sampler_passed = valid_count == expected_count
    summary = {
        "schema_version": 1,
        "same_family_recovery_gate_passed": bool(
            all_sampler_passed and numerical_passed
        ),
        "numerical_bias_and_coverage_gate_passed": bool(numerical_passed),
        "all_sampler_diagnostics_passed": bool(all_sampler_passed),
        "cases": expected_count,
        "valid_cases": valid_count,
        "valid_fraction": float(valid_count / expected_count),
        "invalid_case_ids": invalid_ids,
        "parameter_gates": parameter_gates,
        "derived_hardness_gates": derived_gates,
        "database_sha256": sha256_file(database),
        "runtime_v35_manifest_sha256": file_sha256(runtime_manifest),
        "summary_v36_amendment_sha256": sha256_file(settings_path),
        "summary_v36_manifest_sha256": file_sha256(manifest_path),
    }
    output = Path(settings["output"])
    atomic_json(summary, output)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument(
        "--summary-amendment", default="config/recovery_summary_v36.yaml"
    )
    args = parser.parse_args()
    summary = summarize(Path(args.config), Path(args.summary_amendment))
    if not summary["same_family_recovery_gate_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
