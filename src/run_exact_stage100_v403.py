"""Resumable exact two-ensemble v4.0.3 inference for the stage-100 stress panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import yaml

from inference_v3 import (
    derived_source_summary,
    load_artifacts,
    map_estimate,
    marginal_information,
    posterior_predictive_summary,
)
from inference_sampler_v37 import one_ensemble_multimodal
from inference_sampler_v40 import VectorizedFluxPosteriorV40
from inference_v40 import build_flux_observation_v40
from interval_calibration_v402 import apply_calibration, load_calibration
from provenance_v3 import atomic_replace, file_sha256
from sbc_v40 import configure_candidate, sampler_core_valid
from screen_observation_model_v40 import required_columns, validate_preregistered_values


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def stable_hash(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest().upper()


def case_path(root: Path, analysis_order: int, row_index: int) -> Path:
    return root / "cases" / f"case_{analysis_order:03d}_row_{row_index}.json"


def samples_path(root: Path, analysis_order: int, row_index: int) -> Path:
    return root / "samples" / f"case_{analysis_order:03d}_row_{row_index}.npz"


def atomic_samples(samples: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, samples=np.asarray(samples, dtype=np.float32))
    os.replace(temporary, path)


def load_context(settings_path: Path, verify_observation: bool = True):
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    base_path = Path(settings["base_config"])
    likelihood_path = Path(settings["likelihood_amendment"])
    selection_path = Path(settings["selection_policy"])
    scope_path = Path(settings["scientific_scope"])
    interval_path = Path(settings["interval_calibration"])
    map_summary_path = Path(settings["exploratory_map_summary"])
    rows_path = Path(settings["stage_rows"])
    metadata_path = Path(settings["stage_metadata"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    amendment = yaml.safe_load(likelihood_path.read_text(encoding="utf-8"))
    selection = yaml.safe_load(selection_path.read_text(encoding="utf-8"))
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    map_summary = json.loads(map_summary_path.read_text(encoding="utf-8"))
    rows = pd.read_csv(rows_path).sort_values("analysis_order").reset_index(drop=True)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checks = {
        "scope_frozen": scope.get("scientific_scope_frozen") is True,
        "exact_stage_still_required": scope.get("authorization", {}).get(
            "exact_posterior_stage_validation_still_required"
        )
        is True,
        "full_catalog_not_authorized": scope.get("authorization", {}).get(
            "full_catalog"
        )
        is False,
        "map_1000_complete": map_summary.get("status") == "complete"
        and map_summary.get("completed") == 1000,
        "candidate_selected": selection["likelihood_decision"]["primary"]
        == settings["candidate"],
        "expected_rows": len(rows) == int(settings["expected_cases"]),
        "all_stress_panel": bool((rows.panel == "certainty_stress").all()),
        "unique_rows": not rows.row_index.duplicated().any(),
        "unique_targets": not rows.object_group_id.duplicated().any(),
        "rows_hash": metadata.get("rows_sha256") == file_sha256(rows_path),
        "analysis_order": rows.analysis_order.astype(int).tolist()
        == list(range(len(rows))),
        "two_ensembles": int(settings["independent_ensembles"]) == 2,
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"Exact stage-100 prerequisites failed: {failed}")
    calibration = load_calibration(interval_path)
    if scope["provenance"]["interval_calibration_sha256"] != file_sha256(
        interval_path
    ):
        raise RuntimeError("Scientific scope points to a different interval calibration.")

    observation_path = Path(amendment["observation_table"]["output"])
    observation_metadata_path = Path(amendment["observation_table"]["metadata"])
    observation_metadata = json.loads(
        observation_metadata_path.read_text(encoding="utf-8")
    )
    audit_path = Path(amendment["observation_audit"])
    if verify_observation:
        if observation_metadata.get("output_sha256") != file_sha256(observation_path):
            raise RuntimeError("The v4 observation table differs from its metadata.")
        if observation_metadata.get("observation_audit_sha256") != file_sha256(
            audit_path
        ):
            raise RuntimeError("Observation metadata references a stale audit.")
    validate_preregistered_values(
        amendment, json.loads(audit_path.read_text(encoding="utf-8"))
    )
    config = configure_candidate(base, amendment, settings)
    config["inference"]["sampler"][
        "maximum_restart_median_difference_sigma"
    ] = float(settings["validity"]["maximum_restart_median_difference_sigma"])
    provenance = {
        "settings_sha256": file_sha256(settings_path),
        "base_config_sha256": file_sha256(base_path),
        "likelihood_amendment_sha256": file_sha256(likelihood_path),
        "selection_policy_sha256": file_sha256(selection_path),
        "scientific_scope_sha256": file_sha256(scope_path),
        "interval_calibration_sha256": file_sha256(interval_path),
        "exploratory_map_summary_sha256": file_sha256(map_summary_path),
        "stage_rows_sha256": file_sha256(rows_path),
        "stage_metadata_sha256": file_sha256(metadata_path),
        "observation_table_sha256": observation_metadata["output_sha256"],
        "observation_metadata_sha256": file_sha256(observation_metadata_path),
        "scalar_likelihood_sha256": file_sha256(Path("src/inference_v40.py")),
        "vector_likelihood_sha256": file_sha256(Path("src/inference_sampler_v40.py")),
        "sampler_sha256": file_sha256(Path("src/inference_sampler_v37.py")),
        "runner_sha256": file_sha256(Path(__file__)),
        "candidate": settings["candidate"],
        "independent_ensembles": int(settings["independent_ensembles"]),
    }
    provenance["run_fingerprint"] = stable_hash(provenance)
    return settings, base, config, amendment, calibration, rows, provenance


def infer_observed(row, artifacts, config: dict, seed: int, restarts: int) -> dict:
    observation = build_flux_observation_v40(
        row,
        artifacts,
        int(config["inference"]["minimum_usable_lines"]),
        config,
    )
    posterior = VectorizedFluxPosteriorV40(observation, artifacts, config)
    map_theta, map_log_probability = map_estimate(posterior, seed)
    ensembles, chains, diagnostics = [], [], []
    for restart in range(restarts):
        samples, chain, current = one_ensemble_multimodal(
            posterior, map_theta, config, seed + 100_003 * (restart + 1)
        )
        samples = np.asarray(samples, dtype=float)
        ensembles.append(samples)
        chains.append(chain)
        diagnostics.append(current)
    core_valid = [
        sampler_core_valid(current, samples)
        for current, samples in zip(diagnostics, ensembles)
    ]
    medians = np.asarray([np.median(samples, axis=0) for samples in ensembles])
    pooled = np.vstack(ensembles)
    width = np.maximum(
        np.quantile(pooled, 0.84, axis=0) - np.quantile(pooled, 0.16, axis=0),
        1e-8,
    )
    restart_distance = float(np.max(np.ptp(medians, axis=0) / width))
    restart_pass = restart_distance <= float(
        config["inference"]["sampler"]["maximum_restart_median_difference_sigma"]
    )
    quantiles = np.quantile(pooled, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
    predictive = posterior_predictive_summary(pooled, posterior, config, seed + 700_001)
    derived = derived_source_summary(pooled, posterior)
    boundary_fraction = []
    for index, bound in enumerate(posterior.bounds):
        tolerance = 0.01 * (bound[1] - bound[0])
        boundary_fraction.append(
            float(
                np.mean(
                    (pooled[:, index] <= bound[0] + tolerance)
                    | (pooled[:, index] >= bound[1] - tolerance)
                )
            )
        )
    requested = int(config["inference"]["sampler"]["saved_posterior_draws"])
    rng = np.random.default_rng(seed + 900_001)
    chosen = rng.choice(len(pooled), size=requested, replace=len(pooled) < requested)
    return {
        "valid": bool(all(core_valid) and restart_pass),
        "ensemble_core_valid": core_valid,
        "parameter_names": artifacts.features + ["ebv", "log_flux_scale"],
        "targets_used": ["Hb", *observation.targets],
        "diagnostic_only_targets": observation.diagnostic_targets,
        "map": map_theta.tolist(),
        "map_log_probability": float(map_log_probability),
        "q025": quantiles[0].tolist(),
        "q16": quantiles[1].tolist(),
        "q50": quantiles[2].tolist(),
        "q84": quantiles[3].tolist(),
        "q975": quantiles[4].tolist(),
        "diagnostics": diagnostics,
        "restart_max_median_difference_sigma": restart_distance,
        "restart_consistency_passed": restart_pass,
        "information": marginal_information(pooled, posterior),
        "derived_source": derived,
        "posterior_predictive": predictive,
        "boundary_fraction": boundary_fraction,
        "posterior_draws": np.asarray(pooled[chosen], dtype=np.float32),
    }


def prepare(settings_path: Path) -> dict:
    settings, base, _, _, _, rows, provenance = load_context(settings_path)
    load_artifacts(base, Path(settings["base_config"]))
    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "expected_cases": len(rows),
        "provenance": provenance,
    }
    existing_path = root / "run_manifest_v403.json"
    if existing_path.exists():
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        if existing.get("provenance") != provenance:
            raise RuntimeError("Existing exact-stage output has different provenance.")
    atomic_json(manifest, existing_path)
    print(json.dumps(manifest, indent=2))
    return manifest


def current_records(settings: dict, rows: pd.DataFrame, fingerprint: str) -> list[dict]:
    root = Path(settings["output_root"])
    records = []
    for item in rows.to_dict(orient="records"):
        path = case_path(root, int(item["analysis_order"]), int(item["row_index"]))
        if not path.exists():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if record.get("run_fingerprint") == fingerprint:
            records.append(record)
    return records


def status(settings_path: Path) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    root = Path(settings["output_root"])
    manifest = json.loads((root / "run_manifest_v403.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(Path(settings["stage_rows"]))
    records = current_records(
        settings, rows, manifest["provenance"]["run_fingerprint"]
    )
    success = [row for row in records if row.get("status") == "success"]
    elapsed = [float(row.get("elapsed_seconds", 0)) for row in success]
    remaining = len(rows) - len(records)
    median = float(np.median(elapsed)) if elapsed else None
    return {
        "expected": len(rows),
        "completed": len(records),
        "successful": len(success),
        "valid": sum(row.get("valid") is True for row in success),
        "failed": len(records) - len(success),
        "remaining": remaining,
        "median_case_seconds": median,
        "idealized_remaining_hours_at_configured_workers": (
            remaining * median / int(settings["workers"]) / 3600
            if median is not None
            else None
        ),
        "run_fingerprint": manifest["provenance"]["run_fingerprint"],
        "output_root": settings["output_root"],
    }


def run_shard(
    settings_path: Path,
    shard: int,
    shards: int,
    retry_failed: bool,
    retry_invalid: bool,
) -> None:
    if not 0 <= shard < shards:
        raise ValueError("Shard must satisfy 0 <= shard < shards.")
    settings, base, config, _, calibration, rows, provenance = load_context(settings_path)
    root = Path(settings["output_root"])
    manifest = json.loads((root / "run_manifest_v403.json").read_text(encoding="utf-8"))
    if manifest.get("provenance") != provenance:
        raise RuntimeError("Exact-stage manifest differs from worker provenance.")
    threads = str(settings["blas_threads_per_process"])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = threads
    artifacts = load_artifacts(config, Path(settings["base_config"]))
    observation_path = Path(
        yaml.safe_load(Path(settings["likelihood_amendment"]).read_text())[
            "observation_table"
        ]["output"]
    )
    observations = pd.read_csv(
        observation_path, usecols=required_columns(list(base["emulator"]["targets"]))
    )
    selected = rows.iloc[shard::shards]
    pending = []
    for item in selected.to_dict(orient="records"):
        path = case_path(root, int(item["analysis_order"]), int(item["row_index"]))
        existing = None
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = None
        keep = existing is not None and existing.get("run_fingerprint") == provenance[
            "run_fingerprint"
        ]
        if keep and retry_failed and existing.get("status") != "success":
            keep = False
        if keep and retry_invalid and existing.get("status") == "success" and existing.get("valid") is not True:
            keep = False
        if not keep:
            pending.append(item)
    heartbeat = root / f"heartbeat_{shard:03d}.json"
    stop_path = root / "STOP_REQUESTED"
    for number, item in enumerate(pending, start=1):
        if stop_path.exists():
            break
        order, row_index = int(item["analysis_order"]), int(item["row_index"])
        row = observations.iloc[row_index]
        identity = {
            "analysis_order": order,
            "row_index": row_index,
            "source_row": int(item["source_row"]),
            "plate": int(item["plate"]),
            "mjd": int(item["mjd"]),
            "fiber": int(item["fiber"]),
            "object_group_id": int(item["object_group_id"]),
            "stress_reason": str(item["stress_reason"]),
        }
        if int(row.source_row) != identity["source_row"]:
            raise RuntimeError(f"Observation/source mismatch at row {row_index}.")
        started = time.perf_counter()
        record = {
            "schema_version": 1,
            **identity,
            "status": "failed",
            "valid": False,
            "run_fingerprint": provenance["run_fingerprint"],
        }
        try:
            result = infer_observed(
                row,
                artifacts,
                config,
                int(settings["seed"]) + row_index,
                int(settings["independent_ensembles"]),
            )
            samples = result.pop("posterior_draws")
            sample_path = samples_path(root, order, row_index)
            atomic_samples(samples, sample_path)
            information = {
                item["name"]: item for item in result["derived_source"]["information"]
            }
            reportability = {
                name: bool(
                    value["kl_to_prior_nats"]
                    >= float(settings["reporting"]["minimum_hardness_kl_nats"])
                    and value["variance_shrinkage"]
                    >= float(
                        settings["reporting"][
                            "minimum_hardness_variance_shrinkage"
                        ]
                    )
                )
                for name, value in information.items()
            }
            record.update(
                status="success",
                valid=bool(result["valid"]),
                result=result,
                calibrated_reported_intervals=apply_calibration(result, calibration),
                hardness_reportability=reportability,
                sample_file=str(sample_path),
                sample_file_sha256=file_sha256(sample_path),
                sample_shape=list(samples.shape),
            )
        except Exception as error:
            record["failure_reason"] = (
                f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=5)}"
            )
        record["elapsed_seconds"] = time.perf_counter() - started
        atomic_json(record, case_path(root, order, row_index))
        atomic_json(
            {
                "shard": shard,
                "pid": os.getpid(),
                "last_analysis_order": order,
                "last_status": record["status"],
                "last_valid": record["valid"],
                "processed_this_session": number,
                "remaining_this_shard": len(pending) - number,
                "last_elapsed_seconds": record["elapsed_seconds"],
                "updated_unix": time.time(),
                "stop_requested": stop_path.exists(),
            },
            heartbeat,
        )
        print(
            f"shard={shard} order={order} row={row_index} status={record['status']} "
            f"valid={record['valid']} elapsed={record['elapsed_seconds']:.1f}s",
            flush=True,
        )
    atomic_json(
        {
            "shard": shard,
            "pid": os.getpid(),
            "session_complete": not stop_path.exists(),
            "processed_this_session": len(pending),
            "updated_unix": time.time(),
        },
        heartbeat,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run-shard", "status"))
    parser.add_argument("--config", default="config/exact_stage100_v403.yaml")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--shards", type=int, default=6)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--retry-invalid", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    path = Path(args.config)
    if args.action == "prepare":
        prepare(path)
    elif args.action == "run-shard":
        if args.shard is None:
            parser.error("--shard is required for run-shard")
        run_shard(path, args.shard, args.shards, args.retry_failed, args.retry_invalid)
    else:
        while True:
            value = status(path)
            print(json.dumps(value, indent=2), flush=True)
            if not args.watch or value["remaining"] == 0:
                break
            time.sleep(max(args.interval, 5))


if __name__ == "__main__":
    main()
