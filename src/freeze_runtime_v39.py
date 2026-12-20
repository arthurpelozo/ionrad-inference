"""Create the checksum manifest for the completed v3.9 runtime layer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from runtime_v39 import manifest_hashes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default="config/runtime_v39.yaml")
    args = parser.parse_args()
    runtime_path = Path(args.runtime)
    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    files = list(runtime["frozen_files"])
    hashes = manifest_hashes(files)
    missing = [name for name, value in hashes.items() if value is None]
    if missing:
        raise FileNotFoundError(f"Cannot freeze missing v3.9 files: {missing}")
    output = Path(runtime["runtime_manifest"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "scientific_role": runtime["scientific_role"],
                "files": hashes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
