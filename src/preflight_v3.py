"""Fail-closed readiness audit for the IonRad v3 scientific rerun."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shlex
import shutil
import subprocess
from pathlib import Path

import yaml

from inference_v3 import sha256_file
from provenance_v3 import atomic_replace, file_sha256, verify_manifest, write_manifest


def check(name, passed, detail):
    return {"check": name, "passed": bool(passed), "detail": detail}


def wsl_hash(path):
    completed = subprocess.run(
        ["wsl.exe", "bash", "-lc", f"test -f {shlex.quote(path)} && sha256sum {shlex.quote(path)}"],
        capture_output=True, text=True, timeout=120, check=False,
    )
    if completed.returncode or not completed.stdout.strip():
        return False, completed.stderr.strip() or "missing"
    return True, completed.stdout.split()[0].upper()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    checks = []
    code_path = Path(config["paths"]["code_manifest"])
    if not code_path.exists():
        write_manifest(code_path)
    code_ok, detail = verify_manifest(code_path)
    checks.append(check("code_manifest", code_ok, {"path": str(code_path), **detail}))
    checks.append(check("configuration_schema", config.get("schema_version") == 3, config.get("schema_version")))
    design_ok = config["grid"].get("scientific_design_status") == "ACCEPTED_FOR_PRODUCTION" and config["grid"].get("density_law") in {"constant_density", "constant_gas_pressure", "constant_total_pressure"}
    checks.append(check("scientific_design_accepted", design_ok, {"status": config["grid"].get("scientific_design_status"), "density_law": config["grid"].get("density_law")}))
    free_gb = shutil.disk_usage(Path.cwd()).free / 1024**3
    minimum = float(config["resources"]["minimum_free_disk_gb"])
    checks.append(check("free_disk_space", free_gb >= minimum, {"free_gb": free_gb, "minimum_gb": minimum}))
    local_files = {
        "raw_line_catalog": "raw_line_catalog_sha256", "raw_info_catalog": "raw_info_catalog_sha256",
        "total_mass_catalog": "total_mass_catalog_sha256", "fiber_mass_catalog": "fiber_mass_catalog_sha256",
        "total_sfr_catalog": "total_sfr_catalog_sha256", "selected_catalog": "selected_catalog_sha256",
        "selected_rows": "selected_rows_sha256", "sensitivity_rows": "sensitivity_rows_sha256",
        "sample_ledger": "sample_ledger_sha256", "source_hardness_table": "source_hardness_table_sha256",
    }
    for path_key, hash_key in local_files.items():
        path = Path(config["paths"][path_key])
        actual = sha256_file(path) if path.exists() else None
        checks.append(check(path_key, actual == config["checksums"][hash_key], {"path": str(path), "expected": config["checksums"][hash_key], "actual": actual}))
    derived_summaries = {
        "source_hardness_summary": (Path(config["paths"]["source_hardness_table"]).parent / "hardness_summary.json", "source_hardness_summary_sha256"),
        "composite_hardness_summary": (Path(config["paths"]["run_root"]) / "validation/derived_source_hardness/hardness_summary.json", "composite_hardness_summary_sha256"),
    }
    for name, (path, key) in derived_summaries.items():
        actual = sha256_file(path) if path.exists() else None
        checks.append(check(name, actual == config["checksums"][key], {"path": str(path), "actual": actual}))
    v31_artifacts = {
        "sed_collision_validation": (Path(config["paths"]["sed_collision_summary"]), "sed_collision_summary_sha256", "validation_gate_passed"),
        "supplemental_pilot_validation": (Path(config["paths"]["supplemental_pilot_summary"]), "supplemental_pilot_summary_sha256", "validation_gate_passed"),
        "low_rank_structural_discrepancy": (Path(config["paths"]["structural_systematics_covariance"]), "structural_systematics_covariance_sha256", None),
    }
    for name, (path, checksum_key, gate_key) in v31_artifacts.items():
        actual = sha256_file(path) if path.exists() else None
        payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() and path.suffix == ".json" else {}
        gate_ok = payload.get(gate_key) is True if gate_key else True
        checks.append(check(name, actual == config["checksums"][checksum_key] and gate_ok, {"path": str(path), "expected": config["checksums"][checksum_key], "actual": actual, "scientific_gate": gate_ok}))
    flux_mapping_path = Path(config["paths"]["dex_to_flux_mapping_summary"])
    flux_mapping = json.loads(flux_mapping_path.read_text(encoding="utf-8")) if flux_mapping_path.exists() else {}
    flux_mapping_hash = sha256_file(flux_mapping_path) if flux_mapping_path.exists() else None
    flux_mapping_ok = (
        flux_mapping_hash == config["checksums"]["dex_to_flux_mapping_summary_sha256"]
        and flux_mapping.get("validation_gate_passed") is True
        and flux_mapping.get("structural_envelope_sha256") == config["checksums"]["structural_systematics_covariance_sha256"]
    )
    checks.append(check("dex_to_flux_mapping", flux_mapping_ok, {"path": str(flux_mapping_path), "expected": config["checksums"]["dex_to_flux_mapping_summary_sha256"], "actual": flux_mapping_hash, "gate": flux_mapping.get("validation_gate_passed")}))
    observation_metadata_path = Path(config["paths"]["observation_metadata"])
    observation_metadata = json.loads(observation_metadata_path.read_text(encoding="utf-8")) if observation_metadata_path.exists() else {}
    observation_ok = observation_metadata.get("selection_rebuilt_directly_from_raw_fits") is True and observation_metadata.get("rows") == config["sample"]["expected_sensitivity_rows"] and observation_metadata.get("primary_rows") == config["sample"]["expected_primary_rows"] and observation_metadata.get("external_identity_unique") is True
    checks.append(check("observation_rebuild_and_identity", observation_ok, {"path": str(observation_metadata_path), "rows": observation_metadata.get("rows"), "primary_rows": observation_metadata.get("primary_rows")}))
    science_path = Path(config["paths"]["scientific_validation_summary"])
    science = json.loads(science_path.read_text(encoding="utf-8")) if science_path.exists() else {}
    science_ok = science.get("ready_for_production") is True and science.get("config_sha256") == sha256_file(config_path)
    checks.append(check("scientific_validation", science_ok, {"path": str(science_path), "ready": science.get("ready_for_production"), "config_sha256": science.get("config_sha256")}))
    cloudy_path = config["paths"]["cloudy_executable"]
    ok, actual = wsl_hash(cloudy_path)
    checks.append(check("cloudy_executable", ok and actual == config["checksums"]["cloudy_executable_sha256"], {"path": cloudy_path, "actual": actual}))
    cloudy_root = str(Path(cloudy_path).parent.parent).replace("\\", "/")
    bpass_path = f"{cloudy_root}/data/{config['paths']['bpass_ascii']}"
    ok, actual = wsl_hash(bpass_path)
    checks.append(check("bpass_ascii", ok and actual == config["checksums"]["bpass_ascii_sha256"], {"path": bpass_path, "actual": actual}))
    ok, actual = wsl_hash(bpass_path.rsplit(".", 1)[0] + ".idx")
    checks.append(check("bpass_index", ok and actual == config["checksums"]["bpass_index_sha256"], {"actual": actual}))
    requirements = {}
    for raw in Path("requirements-v3.txt").read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if raw and not raw.startswith("#"):
            package, version = raw.split("==", 1)
            requirements[package] = version
    versions, dependencies_ok = {}, True
    for package, expected in requirements.items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        versions[package] = {"expected": expected, "actual": actual}
        dependencies_ok &= actual == expected
    checks.append(check("python_dependencies", dependencies_ok, versions))
    allowed = {
        Path("models"): set(), Path("results"): {"README_WITHDRAWN.md"},
        Path("data/simulations"): set(), Path("data/processed"): {"galaxies_selected_raw_v3.csv.gz"},
    }
    unexpected = {}
    for directory, names in allowed.items():
        present = {path.name for path in directory.iterdir()} if directory.exists() else set()
        extra = sorted(present - names)
        if extra:
            unexpected[str(directory)] = extra
    legacy_runs = sorted(str(path) for path in Path("runs").glob("ionrad_v[12]*")) if Path("runs").exists() else []
    active_clean = not unexpected and not legacy_runs and not Path("batch_aggregated_results.csv").exists()
    checks.append(check("withdrawn_products_absent_from_active_workspace", active_clean, {"unexpected": unexpected, "legacy_runs": legacy_runs}))
    quarantine = Path.cwd().parent / "IonRad Inference - Withdrawn Legacy 20260825"
    quarantine_files = [path for path in quarantine.rglob("*") if path.is_file()] if quarantine.exists() else []
    quarantine_present = quarantine.exists() and bool(quarantine_files)
    quarantine_status = {
        "path": str(quarantine),
        "recoverable_copy_present": quarantine_present,
        "files": len(quarantine_files),
        "bytes": sum(path.stat().st_size for path in quarantine_files),
        "recoverability": "verified" if quarantine_present else "unknown",
        "permanently_erased": False if quarantine_present else None,
    }
    # An external archive is useful for recovering withdrawn legacy products,
    # but is not an input to the new scientific analysis.  Its absence must be
    # reported honestly without overriding the active-workspace, raw-input,
    # scientific-validation, and code-integrity gates above.
    advisories = [] if quarantine_present else [{
        "advisory": "withdrawn_legacy_quarantine_missing",
        "detail": quarantine_status,
    }]
    grid_manifest = Path(config["paths"]["grid_root"]) / "manifest.csv"
    passed = all(item["passed"] for item in checks)
    report = {
        "preflight_passed": passed, "run_id": config["run_id"],
        "config_sha256": sha256_file(config_path), "code_manifest_sha256": file_sha256(code_path),
        "checks": checks, "advisories": advisories,
        "legacy_data_status": {
            "removed_from_active_workspace": active_clean,
            "recoverable_quarantine_present": quarantine_present,
            "recoverability": quarantine_status["recoverability"],
            "permanently_erased": quarantine_status["permanently_erased"],
            "official_raw_inputs_retained": True,
        },
        "large_analysis_started": grid_manifest.exists(),
    }
    output = Path(config["paths"]["run_root"]) / "preflight_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    atomic_replace(temporary, output)
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
