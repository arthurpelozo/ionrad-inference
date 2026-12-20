"""Summarize the observed emission-line domain for IonRad v2.

The summary is a Gate-B design input, not an inference result.  It reports
positive-flux and S/N-qualified log-ratio quantiles from the preserved SDSS
working table so that a Cloudy grid can be tested against the actual sample.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


QUANTILES = [0.001, 0.01, 0.05, 0.50, 0.95, 0.99, 0.999]

RATIOS = {
    "OIII5007_Hb": ("OIII5007", "Hb"),
    "NII6584_Ha": ("NII6584", "Ha"),
    "OII3727_Hb": (("OII3726", "OII3729"), "Hb"),
    "OIII4363_5007": ("OIII4363", "OIII5007"),
    "SII6717_Ha": ("SII6717", "Ha"),
    "SII6731_Ha": ("SII6731", "Ha"),
    "SII6717_6731": ("SII6717", "SII6731"),
    "OI6300_Ha": ("OI6300", "Ha"),
    "HeI5876_Hb": ("HeI5876", "Hb"),
    "ArIII7135_Hb": ("ArIII7135", "Hb"),
    "NeIII3869_Hb": ("NeIII3869", "Hb"),
    "Hg_Hb": ("Hg", "Hb"),
    "Hd_Hb": ("Hd", "Hb"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def summed_line(df: pd.DataFrame, line: str | tuple[str, ...]):
    names = (line,) if isinstance(line, str) else line
    flux = sum(df[f"{name}_flux_corr"].to_numpy(float) for name in names)
    variance = sum(df[f"{name}_err_corr"].to_numpy(float) ** 2 for name in names)
    return flux, np.sqrt(variance)


def finite_quantiles(values: np.ndarray) -> dict[str, float]:
    values = values[np.isfinite(values)]
    q = np.quantile(values, QUANTILES)
    return {f"q{100 * p:g}": float(v) for p, v in zip(QUANTILES, q)}


def summarize_ratio(df: pd.DataFrame, numerator, denominator) -> dict:
    num, num_err = summed_line(df, numerator)
    den, den_err = summed_line(df, denominator)
    base = (
        np.isfinite(num)
        & np.isfinite(num_err)
        & np.isfinite(den)
        & np.isfinite(den_err)
        & (num > 0)
        & (den > 0)
        & (num_err > 0)
        & (den_err > 0)
    )
    log_ratio = np.full(len(df), np.nan)
    log_ratio[base] = np.log10(num[base] / den[base])
    num_sn = np.divide(num, num_err, out=np.full(len(df), np.nan), where=num_err > 0)
    den_sn = np.divide(den, den_err, out=np.full(len(df), np.nan), where=den_err > 0)

    result = {
        "n_positive_finite": int(base.sum()),
        "fraction_positive_finite": float(base.mean()),
        "positive_finite_log10_quantiles": finite_quantiles(log_ratio[base]),
    }
    for threshold in (3.0, 5.0):
        keep = base & (num_sn >= threshold) & (den_sn >= threshold)
        result[f"n_both_sn_ge_{int(threshold)}"] = int(keep.sum())
        result[f"fraction_both_sn_ge_{int(threshold)}"] = float(keep.mean())
        if keep.any():
            result[f"both_sn_ge_{int(threshold)}_log10_quantiles"] = finite_quantiles(
                log_ratio[keep]
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/processed/galaxies_science_ready_dereddened.csv",
    )
    parser.add_argument(
        "--output",
        default="runs/ionrad_v2_20260825/gate_b/observed_domain_summary.json",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    df = pd.read_csv(input_path)

    summaries = {
        name: summarize_ratio(df, numerator, denominator)
        for name, (numerator, denominator) in RATIOS.items()
    }
    bpt = df[["log_NII_Ha", "log_OIII_Hb"]].replace([np.inf, -np.inf], np.nan).dropna()
    result = {
        "purpose": "Gate-B observed-domain design input; not an inference result",
        "source_table": str(input_path),
        "source_table_sha256": sha256_file(input_path),
        "n_rows": int(len(df)),
        "bpt": {
            "n_finite": int(len(bpt)),
            "log_NII_Ha_quantiles": finite_quantiles(bpt["log_NII_Ha"].to_numpy()),
            "log_OIII_Hb_quantiles": finite_quantiles(bpt["log_OIII_Hb"].to_numpy()),
        },
        "ratios": summaries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote observed-domain summary for {len(df):,} rows to {output_path}")


if __name__ == "__main__":
    main()
