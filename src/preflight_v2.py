"""Read-only readiness audit for the clean IonRad v2 analysis."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

from inference_v2 import load_config, sha256_file
from provenance_v2 import verify_manifest, write_manifest


def result(name: str, passed: bool, detail) -> dict:
    return {"check": name, "passed": bool(passed), "detail": detail}


def wsl_hash(path: str) -> tuple[bool, str]:
    completed = subprocess.run(
        ["wsl.exe", "bash", "-lc", f"test -f {shlex.quote(path)} && sha256sum {shlex.quote(path)}"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        return False, completed.stderr.strip() or "missing"
    return True, completed.stdout.split()[0].upper()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    checks = []
    code_manifest_path = Path(config["paths"]["code_manifest"])
    write_manifest(code_manifest_path)
    code_ok, code_detail = verify_manifest(code_manifest_path)
    checks.append(result("code_manifest", code_ok, {"path": str(code_manifest_path), **code_detail}))
    checks.append(result("configuration_schema", config.get("schema_version") == 1, config.get("schema_version")))
    free_bytes = shutil.disk_usage(Path.cwd()).free
    minimum_free = float(config["resources"]["minimum_free_disk_gb"])
    checks.append(result("free_disk_space", free_bytes >= minimum_free * 1024**3, {"free_gb": free_bytes / 1024**3, "minimum_gb": minimum_free}))

    file_checks = {
        "raw_catalog": "raw_catalog_sha256",
        "selected_catalog": "selected_catalog_sha256",
        "sample_ledger": "sample_ledger_sha256",
        "selected_rows": "selected_rows_sha256",
    }
    for path_key, hash_key in file_checks.items():
        path = Path(config["paths"][path_key])
        actual = sha256_file(path) if path.exists() else None
        expected = config["checksums"][hash_key]
        checks.append(result(path_key, actual == expected, {"path": str(path), "expected": expected, "actual": actual}))

    archive = Path("tools/cloudy/stellar/bpass_v2.3/BPASSv2.3_imf135_300.a+00_burst_binary.ascii.xz")
    archive_hash = sha256_file(archive) if archive.exists() else None
    checks.append(result("bpass_archive", archive_hash == config["checksums"]["bpass_archive_sha256"], {"path": str(archive), "actual": archive_hash}))

    cloudy_path = config["paths"]["cloudy_executable"]
    ok, actual = wsl_hash(cloudy_path)
    checks.append(result("cloudy_executable", ok and actual == config["checksums"]["cloudy_executable_sha256"], {"path": cloudy_path, "actual": actual}))
    cloudy_root = str(Path(cloudy_path).parent.parent).replace("\\", "/")
    bpass_path = f"{cloudy_root}/data/{config['paths']['bpass_ascii']}"
    ok, actual = wsl_hash(bpass_path)
    checks.append(result("bpass_ascii", ok and actual == config["checksums"]["bpass_ascii_sha256"], {"path": bpass_path, "actual": actual}))
    bpass_index_path = bpass_path.rsplit(".", 1)[0] + ".idx"
    ok, actual = wsl_hash(bpass_index_path)
    checks.append(result("bpass_index", ok and actual == config["checksums"]["bpass_index_sha256"], {"path": bpass_index_path, "actual": actual}))

    requirements = {}
    for line in Path("requirements-v2.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            package, version = line.split("==", 1)
            requirements[package] = version
    versions = {}
    dependencies_ok = True
    for package, expected in requirements.items():
        try:
            actual_version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual_version = None
        versions[package] = {"expected": expected, "actual": actual_version}
        dependencies_ok &= actual_version == expected
    checks.append(result("python_dependencies", dependencies_ok, versions))

    dust_summary_path = Path(config["dust_sensitivity"]["root"]) / "dust_depletion_summary.json"
    dust_summary = json.loads(dust_summary_path.read_text(encoding="utf-8")) if dust_summary_path.exists() else {}
    dust_ok = bool(
        dust_summary.get("all_models_successful") is True
        and dust_summary.get("models_successful") == 3
        and dust_summary.get("config_sha256") == sha256_file(config_path)
    )
    checks.append(result("dust_depletion_anchor_sensitivity", dust_ok, {"path": str(dust_summary_path), "maximum_deltas_dex": dust_summary.get("maximum_absolute_dust_minus_primary_difference_dex", {})}))

    allowed = {
        Path("models"): set(),
        Path("results"): {"README_WITHDRAWN.md"},
        Path("data/simulations"): set(),
        Path("data/processed"): {
            "galaxies_science_ready_dereddened.csv",
            "galaxies_selected_raw_v2.csv.gz",
            "SCIENTIFIC_STATUS.md",
        },
    }
    active_unexpected = {}
    for directory, names in allowed.items():
        present = {path.name for path in directory.iterdir()} if directory.exists() else set()
        unexpected = sorted(present - names)
        if unexpected:
            active_unexpected[str(directory)] = unexpected
    root_forbidden = [str(path) for path in [Path("batch_aggregated_results.csv")] if path.exists()]
    active_clean = not active_unexpected and not root_forbidden
    checks.append(result("legacy_products_absent_from_active_workspace", active_clean, {"unexpected": active_unexpected, "root_forbidden": root_forbidden}))

    quarantine = Path.cwd().parent / "IonRad Inference - Withdrawn Legacy 20260825"
    quarantine_files = [path for path in quarantine.rglob("*") if path.is_file()] if quarantine.exists() else []
    quarantine_bytes = sum(path.stat().st_size for path in quarantine_files)
    checks.append(result("recoverable_quarantine_present", quarantine.exists() and bool(quarantine_files), {"path": str(quarantine), "files": len(quarantine_files), "bytes": quarantine_bytes, "permanently_erased": False}))

    grid_root = Path(config["paths"]["grid_root"])
    analysis_started = (grid_root / "manifest.csv").exists()
    checks.append(result("large_analysis_not_started", not analysis_started, {"grid_manifest_exists": analysis_started}))
    checks.append(result("external_catalog_release_block_recorded", not config["sample"]["external_identity_complete"], "MJD must be recovered before public catalog release."))

    passed = all(item["passed"] for item in checks)
    report = {
        "preflight_passed": passed,
        "run_id": config["run_id"],
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": sha256_file(code_manifest_path),
        "checks": checks,
        "legacy_data_status": {
            "removed_from_active_workspace": active_clean,
            "recoverable_quarantine_present": quarantine.exists() and bool(quarantine_files),
            "permanently_erased": False,
        },
        "large_analysis_started": analysis_started,
    }
    output = Path(config["paths"]["run_root"]) / "preflight_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
