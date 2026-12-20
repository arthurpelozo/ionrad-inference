"""Forward-selection experiment for possible manufactured O/H--U trends."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import spearmanr
import yaml

from build_observation_table_v3 import COLUMN_MAP
from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import extinction_k, infer_row, load_artifacts
from production_grid_v2 import sha256_file
from provenance_v3 import file_sha256, verify_manifest
from utils import get_extinction_curve, kauffmann_cut


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def predict(artifacts, physical: np.ndarray) -> np.ndarray:
    models = artifacts.model if isinstance(artifacts.model, (list, tuple)) else [artifacts.model]
    scaled = artifacts.x_scaler.transform(physical)
    member = np.stack([model.predict(scaled) for model in models])
    return artifacts.y_scaler.inverse_transform(member.mean(axis=0))


def raw_templates(path: Path, targets: list[str]) -> pd.DataFrame:
    inverse = {destination: source for source, destination in COLUMN_MAP.items()}
    destinations = {"Hb_flux", "Hb_err", "Ha_EQW_catalog_A"}
    for target in targets:
        flux_name, error_name, _ = TARGET_OBSERVATIONS[target]
        destinations.update((flux_name, error_name))
    with fits.open(path, memmap=True) as hdul:
        data = hdul[1].data
        values = {
            name: np.asarray(data[inverse[name]], dtype=float)
            for name in sorted(destinations)
        }
    frame = pd.DataFrame(values)
    errors = ["Hb_err"] + [TARGET_OBSERVATIONS[target][1] for target in targets]
    finite = np.isfinite(frame[["Hb_flux", "Ha_EQW_catalog_A", *errors]]).all(axis=1)
    finite &= frame.Hb_flux > 0
    finite &= (frame[errors] > 0).all(axis=1)
    return frame.loc[finite].reset_index(drop=True)


def simulate_scenario(config: dict, artifacts, templates: pd.DataFrame, rho: float, seed: int) -> tuple[pd.DataFrame, dict]:
    settings = config["v31_validation"]["robustness"]
    count = int(settings["selection_parent_draws_per_correlation"])
    rng = np.random.default_rng(seed)
    normals = rng.multivariate_normal([0.0, 0.0], [[1.0, rho], [rho, 1.0]], size=count)
    uniforms = ndtr(normals)
    features = artifacts.features
    physical = np.empty((count, len(features)), dtype=float)
    for index, name in enumerate(features):
        low, high = map(float, config["grid"]["axes"][name])
        values = uniforms[:, index] if name == "oh12" else uniforms[:, 1] if name == "logU" else rng.random(count)
        physical[:, index] = low + (high - low) * values
    predictions = predict(artifacts, physical)
    template = templates.iloc[rng.integers(0, len(templates), size=count)].reset_index(drop=True)
    hb_positive = templates.Hb_flux.to_numpy(float)
    lower, upper = np.quantile(hb_positive, [0.01, 0.99])
    amplitude = np.clip(template.Hb_flux.to_numpy(float), lower, upper)
    ebv = np.minimum(np.abs(rng.normal(0.0, float(config["inference"]["ebv_halfnormal_sigma"]), count)), float(config["inference"]["ebv_bounds"][1]))
    wavelengths = np.asarray([4861.32] + [TARGET_OBSERVATIONS[name][2] for name in artifacts.targets])
    attenuation = 10.0 ** (-0.4 * ebv[:, None] * extinction_k(wavelengths, config)[None, :])
    intrinsic = np.column_stack((np.ones(count), 10.0 ** predictions))
    true_flux = amplitude[:, None] * intrinsic * attenuation
    names = ["Hb"] + artifacts.targets
    observed = {}
    for index, name in enumerate(names):
        flux_column, error_column = ("Hb_flux", "Hb_err") if name == "Hb" else TARGET_OBSERVATIONS[name][:2]
        error = template[error_column].to_numpy(float)
        observed[flux_column] = rng.normal(true_flux[:, index], error)
        observed[error_column] = error
    frame = pd.DataFrame(observed)
    for index, name in enumerate(features):
        frame[f"truth_{name}"] = physical[:, index]
    frame["truth_ebv"] = ebv
    frame["truth_log_flux_scale"] = np.log10(amplitude)
    frame["Ha_emission_EW_A"] = -template.Ha_EQW_catalog_A.to_numpy(float)
    quality = np.ones(count, dtype=bool)
    for prefix in ("Ha", "Hb", "OIII5007", "NII6584"):
        quality &= np.isfinite(frame[f"{prefix}_flux"]) & np.isfinite(frame[f"{prefix}_err"])
        quality &= frame[f"{prefix}_err"] > 0
        quality &= frame[f"{prefix}_flux"] / frame[f"{prefix}_err"] > 5.0
    quality &= (frame.Ha_flux > 0) & (frame.Hb_flux > 0) & (frame.OIII5007_flux > 0) & (frame.NII6584_flux > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        decrement = frame.Ha_flux / frame.Hb_flux
        legacy_ebv = (2.5 / (get_extinction_curve(4861.3) - get_extinction_curve(6562.8))) * np.log10(np.maximum(decrement / 2.86, 1.0))
        x = np.log10((frame.NII6584_flux * 10.0 ** (0.4 * legacy_ebv * get_extinction_curve(6583.4))) / (frame.Ha_flux * 10.0 ** (0.4 * legacy_ebv * get_extinction_curve(6562.8))))
        y = np.log10((frame.OIII5007_flux * 10.0 ** (0.4 * legacy_ebv * get_extinction_curve(5006.8))) / (frame.Hb_flux * 10.0 ** (0.4 * legacy_ebv * get_extinction_curve(4861.3))))
    selected = quality & np.isfinite(x) & np.isfinite(y) & (x < 0.05) & (y < kauffmann_cut(x)) & (frame.Ha_emission_EW_A > 14.0)
    frame["selected"] = selected
    frame["log_NII_Ha"] = x
    frame["log_OIII_Hb"] = y
    summary = {
        "requested_latent_gaussian_correlation": rho,
        "parent_spearman_oh12_logU": float(spearmanr(frame.truth_oh12, frame.truth_logU).statistic),
        "selected_spearman_oh12_logU": float(spearmanr(frame.loc[selected, "truth_oh12"], frame.loc[selected, "truth_logU"]).statistic) if selected.sum() > 2 else None,
        "parent_rows": count,
        "selected_rows": int(selected.sum()),
        "selected_fraction": float(selected.mean()),
    }
    return frame, summary


def prepare(config: dict, config_path: Path) -> dict:
    artifacts = load_artifacts(config, config_path)
    root = Path(config["paths"]["selection_forward_summary"]).parent
    root.mkdir(parents=True, exist_ok=True)
    templates = raw_templates(Path(config["paths"]["raw_line_catalog"]), artifacts.targets)
    summaries = []
    for index, rho in enumerate(config["v31_validation"]["robustness"]["selection_true_correlations"]):
        frame, summary = simulate_scenario(config, artifacts, templates, float(rho), 260916 + index)
        scenario = f"rho_{float(rho):+.1f}".replace("+", "p").replace("-", "m").replace(".", "p")
        selected = frame[frame.selected].copy()
        need = int(config["v31_validation"]["robustness"]["selection_inference_cases_per_correlation"])
        if len(selected) < need:
            raise RuntimeError(f"Selection scenario {scenario} retained only {len(selected)} rows; need {need}.")
        chosen = selected.sample(n=need, random_state=260920 + index).reset_index(drop=True)
        chosen.insert(0, "case_id", [f"{scenario}_{value:03d}" for value in range(len(chosen))])
        atomic_csv(chosen, root / f"{scenario}_inference_cases.csv")
        summary["scenario"] = scenario
        summaries.append(summary)
    value = {"scenarios": summaries, "templates": len(templates)}
    (root / "selection_prepare_summary.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
    return value


def run(config: dict, config_path: Path, max_cases: int | None) -> None:
    artifacts = load_artifacts(config, config_path)
    root = Path(config["paths"]["selection_forward_summary"]).parent
    cases_root = root / "posterior_cases"
    cases_root.mkdir(parents=True, exist_ok=True)
    input_paths = sorted(root.glob("rho_*_inference_cases.csv"))
    pending = []
    for input_path in input_paths:
        for _, row in pd.read_csv(input_path).iterrows():
            output = cases_root / f"{row.case_id}.json"
            if not output.exists():
                pending.append((row, output))
    if max_cases is not None:
        pending = pending[:max_cases]
    for index, (row, output) in enumerate(pending):
        try:
            result = infer_row(row, artifacts, config, 260930 + index, 1)
            result.pop("samples")
            record = {"case_id": row.case_id, "status": "success", "valid": bool(result["valid"]), "truth_oh12": float(row.truth_oh12), "truth_logU": float(row.truth_logU), "result": result}
        except Exception as error:
            record = {"case_id": row.case_id, "status": "failed", "valid": False, "failure_reason": f"{type(error).__name__}: {error}"}
        output.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"selection={row.case_id} status={record['status']} valid={record['valid']}", flush=True)


def summarize(config: dict, config_path: Path) -> dict:
    root = Path(config["paths"]["selection_forward_summary"]).parent
    prepared = json.loads((root / "selection_prepare_summary.json").read_text(encoding="utf-8"))
    cases = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((root / "posterior_cases").glob("*.json"))]
    expected = len(prepared["scenarios"]) * int(config["v31_validation"]["robustness"]["selection_inference_cases_per_correlation"])
    if len(cases) != expected or any(case["status"] != "success" for case in cases):
        raise RuntimeError(f"Selection-forward inference incomplete: {len(cases)}/{expected} records.")
    outputs = []
    for scenario in prepared["scenarios"]:
        block = [case for case in cases if case["case_id"].startswith(scenario["scenario"])]
        true_oh = np.asarray([case["truth_oh12"] for case in block])
        true_u = np.asarray([case["truth_logU"] for case in block])
        inferred = []
        for case in block:
            order = case["result"]["parameter_names"]
            inferred.append((case["result"]["q50"][order.index("oh12")], case["result"]["q50"][order.index("logU")]))
        inferred = np.asarray(inferred)
        outputs.append({
            **scenario,
            "inference_subsample_true_spearman": float(spearmanr(true_oh, true_u).statistic),
            "inferred_posterior_median_spearman": float(spearmanr(inferred[:, 0], inferred[:, 1]).statistic),
            "sampler_valid_fraction": float(np.mean([case["valid"] for case in block])),
        })
    passed = all(value["sampler_valid_fraction"] >= float(config["stage_gate"]["minimum_valid_fraction"]) for value in outputs)
    summary = {
        "schema_version": 1,
        "selection_forward_gate_passed": passed,
        "exact_selection_waterfall_reproduced": ["four-line S/N>5", "Kauffmann BPT", "EW(Halpha)>14 A"],
        "ew_simulation_assumption": "Halpha equivalent widths are sampled from raw-catalog templates independently of the injected physical parameters; the test isolates line-detection/BPT selection and the declared EW cut, not an astrophysical EW-population model.",
        "scenarios": outputs,
        "interpretation_rule": "Population O/H--U claims must be compared with the rho_true -> rho_selected -> rho_inferred mapping, not with the inferred catalog correlation alone.",
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": file_sha256(Path(config["paths"]["code_manifest"])),
    }
    Path(config["paths"]["selection_forward_summary"]).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not passed:
        raise SystemExit(2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "summarize", "status"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ok, detail = verify_manifest(Path(config["paths"]["code_manifest"]))
    if not ok:
        raise RuntimeError(f"Code-freeze gate failed: {detail}")
    if args.action == "prepare":
        print(json.dumps(prepare(config, config_path), indent=2))
    elif args.action == "run":
        run(config, config_path, args.max_cases)
    elif args.action == "summarize":
        summarize(config, config_path)
    else:
        root = Path(config["paths"]["selection_forward_summary"]).parent
        print(json.dumps({"prepared": len(list(root.glob('rho_*_inference_cases.csv'))), "completed": len(list((root / 'posterior_cases').glob('*.json'))) if (root / 'posterior_cases').exists() else 0}, indent=2))


if __name__ == "__main__":
    main()
