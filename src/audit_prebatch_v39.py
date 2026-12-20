"""Audit the v3 survey population and freeze one canonical spectrum per target.

The MPA/JHU DR7 release is a spectrum catalogue and explicitly contains repeat
observations.  This audit uses the pinned official neighbour index and the
declared 100 km/s velocity cut to form connected repeat-observation groups.
Within the already frozen HII/EW-selected spectrum sample, the spectrum with
the largest minimum raw S/N among Halpha, Hbeta, [O III] 5007, and [N II] 6584
is retained.  Ties are broken by the catalogue median spectral S/N and then by
source-row index.  No selection cut or flux measurement is changed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd
import yaml

from production_grid_v2 import sha256_file
from provenance_v3 import file_sha256, verify_manifest


class DisjointSet:
    def __init__(self, values: np.ndarray):
        self.parent = {int(value): int(value) for value in values}

    def find(self, value: int) -> int:
        parent = self.parent[value]
        while parent != self.parent[parent]:
            self.parent[parent] = self.parent[self.parent[parent]]
            parent = self.parent[parent]
        while value != parent:
            next_value = self.parent[value]
            self.parent[value] = parent
            value = next_value
        return parent

    def union(self, first: int, second: int) -> None:
        left, right = self.find(first), self.find(second)
        if left == right:
            return
        low, high = sorted((left, right))
        self.parent[high] = low


def repeat_groups(
    selected_source_rows: np.ndarray,
    duplicate_index: Path,
    raw_info: Path,
    maximum_velocity_km_s: float,
) -> tuple[dict[int, int], dict]:
    selected = {int(value) for value in selected_source_rows}
    groups = DisjointSet(selected_source_rows)
    candidate_pairs: set[tuple[int, int]] = set()
    closure_pairs: set[tuple[int, int]] = set()
    outside_first_with_multiple_selected = 0
    with duplicate_index.open(encoding="ascii") as stream:
        for raw in stream:
            values = [int(value) for value in raw.split()]
            if not values:
                continue
            selected_members = sorted(set(value for value in values if value in selected))
            if len(selected_members) > 1:
                for index, first_member in enumerate(selected_members):
                    for second_member in selected_members[index + 1 :]:
                        closure_pairs.add((first_member, second_member))
                outside_first_with_multiple_selected += int(values[0] not in selected)
            if values[0] not in selected:
                continue
            first = values[0]
            for second in values[1:]:
                if second >= 0 and second in selected and second != first:
                    candidate_pairs.add(tuple(sorted((first, second))))
    if closure_pairs != candidate_pairs:
        missing = sorted(closure_pairs - candidate_pairs)
        raise RuntimeError(
            "The official duplicate index is not reciprocal for the selected sample; "
            f"the first missing selected pair is {missing[:1]}."
        )

    accepted = []
    with fits.open(raw_info, memmap=True) as handle:
        redshift = np.asarray(handle[1].data["Z"], dtype=float)
        for first, second in sorted(candidate_pairs):
            z1, z2 = redshift[first], redshift[second]
            velocity = 299792.458 * abs(z1 - z2) / (1.0 + 0.5 * (z1 + z2))
            if np.isfinite(velocity) and velocity < maximum_velocity_km_s:
                groups.union(first, second)
                accepted.append((first, second, float(velocity)))

    members: dict[int, list[int]] = {}
    for value in selected_source_rows:
        root = groups.find(int(value))
        members.setdefault(root, []).append(int(value))
    canonical_root = {
        member: min(values)
        for values in members.values()
        for member in values
    }
    diagnostics = {
        "candidate_selected_pairs": len(candidate_pairs),
        "reciprocal_closure_pairs": len(closure_pairs),
        "reciprocal_closure_matches_direct_scan": True,
        "rows_led_by_unselected_spectra_with_multiple_selected_members": outside_first_with_multiple_selected,
        "accepted_pairs_below_velocity_cut": len(accepted),
        "connected_components": len(members),
        "repeat_components": int(sum(len(values) > 1 for values in members.values())),
        "rows_in_repeat_components": int(sum(len(values) for values in members.values() if len(values) > 1)),
        "largest_repeat_component": int(max(map(len, members.values()), default=0)),
    }
    return canonical_root, diagnostics


def canonical_spectra(frame: pd.DataFrame, group_by_source: dict[int, int]) -> pd.DataFrame:
    result = frame.copy()
    result.insert(0, "row_index", result.index.to_numpy(np.int64))
    result["object_group_id"] = result.source_row.astype(int).map(group_by_source).astype(np.int64)
    primary_sn = np.column_stack(
        [
            result[f"{name}_flux"].to_numpy(float)
            / result[f"{name}_err"].to_numpy(float)
            for name in ("Ha", "Hb", "OIII5007", "NII6584")
        ]
    )
    result["minimum_primary_raw_sn"] = np.nanmin(primary_sn, axis=1)
    result["repeat_count"] = result.groupby("object_group_id").source_row.transform("size").astype(int)
    ranked = result.sort_values(
        ["object_group_id", "minimum_primary_raw_sn", "spectrum_median_sn", "source_row"],
        ascending=[True, False, False, True],
        kind="stable",
    )
    selected = ranked.drop_duplicates("object_group_id", keep="first").copy()
    selected["canonical_rank_rule"] = "max_min_primary_raw_sn_then_spectrum_sn_then_source_row"
    columns = [
        "row_index",
        "source_row",
        "plate",
        "mjd",
        "fiber",
        "object_group_id",
        "repeat_count",
        "minimum_primary_raw_sn",
        "spectrum_median_sn",
        "canonical_rank_rule",
    ]
    return selected[columns].sort_values("row_index").reset_index(drop=True)


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--output-root", default="runs/ionrad_v3_20260910/prebatch_v39")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    code_manifest = Path(config["paths"]["code_manifest"])
    ok, detail = verify_manifest(code_manifest)
    if not ok:
        raise RuntimeError(f"Base v3 code freeze failed: {detail}")

    observation_path = Path(config["paths"]["selected_catalog"])
    if sha256_file(observation_path) != config["checksums"]["selected_catalog_sha256"]:
        raise RuntimeError("The selected observation table differs from its frozen checksum.")
    columns = [
        "source_row", "plate", "mjd", "fiber", "primary_HII_EW",
        "Ha_flux", "Ha_err", "Hb_flux", "Hb_err", "OIII5007_flux",
        "OIII5007_err", "NII6584_flux", "NII6584_err", "spectrum_median_sn",
    ]
    observations = pd.read_csv(observation_path, usecols=columns)
    flag = observations.primary_HII_EW.astype(str).str.lower().isin(("true", "1", "yes"))
    primary = observations.loc[flag].copy()
    if len(primary) != int(config["sample"]["expected_primary_rows"]):
        raise RuntimeError("Frozen primary spectrum count changed.")

    amendment = yaml.safe_load(Path("config/observable_domain_v32.yaml").read_text(encoding="utf-8"))
    duplicate = amendment["official_duplicate_index"]
    duplicate_path = Path(duplicate["path"])
    if file_sha256(duplicate_path) != duplicate["sha256"]:
        raise RuntimeError("The official duplicate index differs from its frozen checksum.")
    group_by_source, duplicate_diagnostics = repeat_groups(
        primary.source_row.to_numpy(np.int64),
        duplicate_path,
        Path(config["paths"]["raw_info_catalog"]),
        float(duplicate["maximum_velocity_separation_km_s"]),
    )
    canonical = canonical_spectra(primary, group_by_source)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    canonical_path = output_root / "canonical_primary_spectra.csv.gz"
    canonical.to_csv(
        canonical_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    summary = {
        "schema_version": 1,
        "scientific_role": "pre-batch unique-target audit of the selected MPA/JHU spectrum sample",
        "input_primary_spectra": len(primary),
        "canonical_unique_targets": len(canonical),
        "removed_repeat_spectra": len(primary) - len(canonical),
        "fraction_removed_as_repeats": float(1.0 - len(canonical) / len(primary)),
        "duplicate_definition": {
            "source": str(duplicate_path),
            "source_sha256": file_sha256(duplicate_path),
            "maximum_velocity_separation_km_s": float(duplicate["maximum_velocity_separation_km_s"]),
            "graph_rule": "connected components among selected spectra",
        },
        "canonical_choice": "maximum minimum raw S/N over Ha,Hb,OIII5007,NII6584; then spectrum median S/N; then source-row index",
        "repeat_diagnostics": duplicate_diagnostics,
        "canonical_rows": str(canonical_path),
        "canonical_rows_sha256": sha256_file(canonical_path),
        "base_config_sha256": sha256_file(config_path),
        "base_code_manifest_sha256": file_sha256(code_manifest),
        "selected_catalog_sha256": sha256_file(observation_path),
        "population_interpretation": "unique targets with at least one spectrum satisfying the frozen four-line/BPT/EW selection",
    }
    atomic_json(summary, output_root / "unique_target_audit.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
