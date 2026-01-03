# Cloudy Module: Complete Source Code

This document contains the full source code for all Cloudy photoionization utilities used in the IonRad Inference pipeline.

---

## File Inventory

| Script | Lines | Purpose |
|--------|-------|---------|
| `scripts/cloudy/make_grid_inputs.py` | 86 | Generate Cloudy `.in` parameter files over a grid |
| `scripts/cloudy/parse_cloudy_lines.py` | 153 | Parse Cloudy `.lines` outputs into CSV with derived ratios |
| `scripts/cloudy/mock_cloudy_runner.py` | 90 | Generate synthetic `.lines` outputs for testing |

---

## 1. make_grid_inputs.py

**Generate Cloudy .in files for a grid in logZ, logU, Teff.**

```python
"""
Generate Cloudy .in files for a grid in logZ, logU, Teff.

Usage (from repo root):
  python scripts/cloudy/make_grid_inputs.py --outdir data/simulations/cloudy_inputs \
      --logZ -1.5 0.0 0.25 --logU -4.0 -2.0 0.25 --teff 40000

Then run Cloudy externally over the generated .in files, producing .lines outputs
in a sibling directory (e.g., data/simulations/cloudy_lines).
"""

import argparse
import itertools
import os
from pathlib import Path


def frange(start, stop, step):
    """Generate floating-point range [start, stop] with given step.
    
    Args:
        start: Minimum value (inclusive)
        stop: Maximum value (inclusive)
        step: Increment
    
    Returns:
        List of rounded floats
    """
    vals = []
    x = start
    while x <= stop + 1e-9:
        vals.append(round(x, 5))
        x += step
    return vals


def make_input(logZ, logU, teff, outdir):
    """Generate a single Cloudy input file for given parameters.
    
    Args:
        logZ: Metallicity (dex relative to solar)
        logU: Ionization parameter (log10 scale)
        teff: Stellar black-body effective temperature (K)
        outdir: Output directory for .in file
    
    Returns:
        Path to written .in file
    
    Physics:
        - Ionizing source: black-body at Teff
        - Hydrogen density: log(nH) = 0 cm^-3 (ISM-like)
        - Metals: abundance scaling by logZ
        - Convergence: iterate to stable line intensities
        - Stopping condition: column density Nₑ = 10^23 cm^-2
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fname = outdir / f"grid_logZ_{logZ:+.2f}_logU_{logU:+.2f}_Teff_{int(teff)}.in"
    
    # Use only basename; Cloudy will write to the same directory as the script is run from
    lines_basename = f"grid_logZ_{logZ:+.2f}_logU_{logU:+.2f}_Teff_{int(teff)}.lines"

    content = f"""title grid logZ={logZ:+.2f} logU={logU:+.2f} Teff={teff}
blackbody T={teff}
hden 0
metals {logZ:+.2f} log
ionization parameter {logU:+.2f}
stop column density 23
iterate to convergence
save lines array
H  1  6563
H  1  4861
H  1  4340
H  1  4102
O  3  5007
O  3  4959
O  3  4363
N  2  6584
N  2  6548
O  2  3726
O  2  3729
S  2  6716
S  2  6731
O  1  6300
He 1  5876
Ar 3  7135
Ne 3  3869
end of lines"""
    
    # Write the content to file
    fname.write_text(content + "\n")
    return fname


def main():
    """Parse command-line arguments and generate grid of input files."""
    ap = argparse.ArgumentParser(
        description="Generate Cloudy .in input files for a 3D parameter grid."
    )
    ap.add_argument(
        "--outdir",
        default="data/simulations/cloudy_inputs",
        help="Where to write .in files (default: data/simulations/cloudy_inputs)"
    )
    ap.add_argument(
        "--logZ",
        nargs=3,
        type=float,
        metavar=("MIN", "MAX", "STEP"),
        default=[-1.5, 0.0, 0.25],
        help="Metallicity range: MIN MAX STEP (default: -1.5 0.0 0.25)"
    )
    ap.add_argument(
        "--logU",
        nargs=3,
        type=float,
        metavar=("MIN", "MAX", "STEP"),
        default=[-4.0, -2.0, 0.25],
        help="Ionization parameter range: MIN MAX STEP (default: -4.0 -2.0 0.25)"
    )
    ap.add_argument(
        "--teff",
        nargs="+",
        type=float,
        default=[40000.0],
        help="One or more Teff values in K (default: 40000)"
    )
    args = ap.parse_args()

    # Generate parameter ranges
    z_vals = frange(*args.logZ)
    u_vals = frange(*args.logU)
    t_vals = args.teff

    # Iterate over all combinations and create input files
    files = []
    for z, u, t in itertools.product(z_vals, u_vals, t_vals):
        f = make_input(z, u, t, args.outdir)
        files.append(f)
    
    print(f"Wrote {len(files)} input files to {args.outdir}")
    print(f"Grid: {len(z_vals)} logZ values × {len(u_vals)} logU values × {len(t_vals)} Teff values")


if __name__ == "__main__":
    main()
```

---

## 2. parse_cloudy_lines.py

**Parse Cloudy .lines outputs into a single CSV with fluxes and log-ratios.**

```python
"""
Parse Cloudy .lines outputs into a single CSV with fluxes and log-ratios.

Assumes .lines files named like: grid_logZ_-1.25_logU_-3.50_Teff_40000.lines
and generated by the companion make_grid_inputs.py script.

Usage (from repo root):
  python scripts/cloudy/parse_cloudy_lines.py \
      --indir data/simulations/cloudy_lines \
      --outfile data/processed/refined_grid_final.csv

This is a best-effort parser: it looks for wavelengths and maps them to line keys.
Cloudy "save lines" usually writes a header plus rows with line ID and intensity.
We pick the last column as the intensity if multiple numeric columns are present.
"""

import argparse
import glob
import os
from pathlib import Path
import re
import numpy as np
import pandas as pd

# Map target wavelengths (Angstrom) to internal column names
LINE_MAP = {
    6563.0: "Ha_flux",        # Hydrogen alpha
    4861.0: "Hb_flux",        # Hydrogen beta
    4340.5: "Hg_flux",        # Hydrogen gamma
    4101.7: "Hd_flux",        # Hydrogen delta
    5006.8: "OIII_5007",      # [O III] 5007
    4958.9: "OIII_4959",      # [O III] 4959
    4363.2: "OIII_4363",      # [O III] 4363 (auroral)
    6583.4: "NII_6584",       # [N II] 6584
    6548.1: "NII_6548",       # [N II] 6548
    6716.4: "SII_6717",       # [S II] 6717
    6730.8: "SII_6731",       # [S II] 6731
    3726.0: "OII_3726",       # [O II] 3726
    3728.8: "OII_3729",       # [O II] 3729
    6300.3: "OI_6300",        # [O I] 6300
    5875.6: "HeI_5876",       # He I 5876
    7135.0: "ArIII_7135",     # [Ar III] 7135
    3869.1: "NeIII_3869",     # [Ne III] 3869
}

WAVE_TOL = 0.2  # Angstrom tolerance for wavelength matching


def parse_filename(fn: Path):
    """Extract model parameters from .lines filename.
    
    Expected pattern: grid_logZ_-1.25_logU_-3.50_Teff_40000.lines
    
    Args:
        fn: Path to .lines file
    
    Returns:
        Tuple of (logZ, logU, Teff) as floats
    
    Raises:
        ValueError: If filename does not match expected pattern
    """
    m = re.search(r"logZ_([+-]?[0-9.]+)_logU_([+-]?[0-9.]+)_Teff_([0-9.]+)", fn.stem)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {fn}")
    logZ, logU, Teff = map(float, m.groups())
    return logZ, logU, Teff


def parse_lines_file(fn: Path):
    """Parse a Cloudy .lines output file and extract line intensities.
    
    Strategy:
    1. Read all lines from the file
    2. For each line, extract numeric tokens
    3. Match first numeric token as wavelength (Angstrom)
    4. Look up wavelength in LINE_MAP (within tolerance)
    5. Use last numeric token as intensity
    
    Args:
        fn: Path to .lines file
    
    Returns:
        Dictionary with line keys from LINE_MAP and extracted intensities
        (NaN for missing lines)
    """
    data = {v: np.nan for v in LINE_MAP.values()}
    with open(fn, "r", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            
            # Extract all numeric values from the line
            waves = []
            for p in parts:
                try:
                    waves.append(float(p))
                except ValueError:
                    continue
            if not waves:
                continue
            
            # Pick the first wavelength-like number in the row
            wav = waves[0]
            for target_wav, key in LINE_MAP.items():
                if abs(wav - target_wav) <= WAVE_TOL:
                    # Intensity: pick the last numeric token
                    nums = []
                    for p in parts:
                        try:
                            nums.append(float(p))
                        except ValueError:
                            continue
                    if not nums:
                        continue
                    val = nums[-1]
                    data[key] = val
                    break
    return data


def assemble_dataframe(indir: Path):
    """Assemble all parsed .lines files into a single DataFrame.
    
    Args:
        indir: Directory containing .lines files
    
    Returns:
        DataFrame with model parameters and fluxes
    
    Raises:
        RuntimeError: If no .lines files found
    """
    rows = []
    for fn in sorted(indir.glob("*.lines")):
        logZ, logU, Teff = parse_filename(fn)
        fluxes = parse_lines_file(fn)
        fluxes.update({"logZ": logZ, "logU": logU, "Teff": Teff})
        rows.append(fluxes)
    if not rows:
        raise RuntimeError(f"No .lines files found in {indir}")
    df = pd.DataFrame(rows)
    return df


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived line ratios to the DataFrame.
    
    Computes:
    - OII doublet sum
    - 15 diagnostic log10 ratios commonly used in BPT diagrams
    
    Args:
        df: DataFrame with raw line fluxes
    
    Returns:
        DataFrame with added ratio columns
    
    Ratios computed:
    - Balmer decrement: Hd/Hb, Hg/Hb
    - Oxygen ratios: [O III]/Hβ, [O III]/[O II], [O III] 4363/5007
    - Nitrogen: [N II]/Hα
    - Sulfur: [S II]/Hα
    - Other: He I, [O I], [Ar III], [Ne III] ratios
    """
    df = df.copy()
    
    def safe_log10(x):
        """Compute log10 with protection against divide-by-zero."""
        return np.log10(np.clip(x, 1e-30, None))

    # Combine OII doublet (both components important for diagnostics)
    df["OII_3727_sum"] = df["OII_3726"] + df["OII_3729"]

    # Core diagnostic ratios
    df["OIII5007_Hb"] = safe_log10(df["OIII_5007"] / df["Hb_flux"])
    df["OIII4959_Hb"] = safe_log10(df["OIII_4959"] / df["Hb_flux"])
    df["OIII4363_5007"] = safe_log10(df["OIII_4363"] / df["OIII_5007"])
    df["OIII4363_Hb"] = safe_log10(df["OIII_4363"] / df["Hb_flux"])
    df["NII6584_Ha"] = safe_log10(df["NII_6584"] / df["Ha_flux"])
    df["NII6548_Ha"] = safe_log10(df["NII_6548"] / df["Ha_flux"])
    df["SII6717_Ha"] = safe_log10(df["SII_6717"] / df["Ha_flux"])
    df["SII6731_Ha"] = safe_log10(df["SII_6731"] / df["Ha_flux"])
    df["OII3727_Hb"] = safe_log10(df["OII_3727_sum"] / df["Hb_flux"])
    df["HeI5876_Hb"] = safe_log10(df["HeI_5876"] / df["Hb_flux"])
    df["OI6300_Ha"] = safe_log10(df["OI_6300"] / df["Ha_flux"])
    df["ArIII7135_Hb"] = safe_log10(df["ArIII_7135"] / df["Hb_flux"])
    df["NeIII3869_Hb"] = safe_log10(df["NeIII_3869"] / df["Hb_flux"])
    df["Hd_Hb"] = safe_log10(df["Hd_flux"] / df["Hb_flux"])
    df["Hg_Hb"] = safe_log10(df["Hg_flux"] / df["Hb_flux"])

    return df


def main():
    """Parse command-line arguments and generate output CSV."""
    ap = argparse.ArgumentParser(
        description="Parse Cloudy .lines outputs into a gridded CSV with derived ratios."
    )
    ap.add_argument(
        "--indir",
        default="data/simulations/cloudy_lines",
        help="Where .lines files are located (default: data/simulations/cloudy_lines)"
    )
    ap.add_argument(
        "--outfile",
        default="data/processed/refined_grid_final.csv",
        help="Output CSV path (default: data/processed/refined_grid_final.csv)"
    )
    args = ap.parse_args()

    indir = Path(args.indir)
    df = assemble_dataframe(indir)
    df = add_derived(df)

    outpath = Path(args.outfile)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outpath, index=False)
    print(f"Saved {len(df)} rows to {outpath}")


if __name__ == "__main__":
    main()
```

---

## 3. mock_cloudy_runner.py

**Mock Cloudy runner for testing the pipeline when Cloudy binary is not ready.**

```python
#!/usr/bin/env python3
"""
Mock Cloudy runner for testing the pipeline when Cloudy binary is not ready.
Generates synthetic .lines output files based on input parameters.

This script is useful for:
- Testing the parse_cloudy_lines.py pipeline without Cloudy installed
- Validating data flow before running expensive Cloudy simulations
- Debugging I/O and parameter extraction logic

Usage:
  python scripts/cloudy/mock_cloudy_runner.py <input_dir> <output_dir>

Example:
  python scripts/cloudy/mock_cloudy_runner.py \
      data/simulations/cloudy_inputs \
      data/simulations/cloudy_outputs
"""

import os
import sys
import re
from pathlib import Path

def extract_params_from_input(infile_path):
    """Extract grid parameters from Cloudy input filename.
    
    Args:
        infile_path: Path to .in file (or filename)
    
    Returns:
        Dictionary with keys 'logZ', 'logU', 'Teff' (values as floats)
    
    Example:
        >>> extract_params_from_input("grid_logZ_-0.25_logU_-2.00_Teff_40000.in")
        {'logZ': -0.25, 'logU': -2.0, 'Teff': 40000.0}
    """
    basename = Path(infile_path).stem  # e.g., "grid_logZ_-0.25_logU_-2.00_Teff_40000"
    params = {}
    
    # Extract logZ, logU, Teff using regex
    matches = re.findall(r'(logZ|logU|Teff)_(-?\d+\.?\d*)', basename)
    for key, val in matches:
        params[key] = float(val)
    
    return params

def generate_mock_lines_output(infile_path, outfile_path):
    """Generate synthetic .lines file from input parameters.
    
    Creates a mock Cloudy output with synthetic line intensities
    that depend on logU and wavelength.
    
    Args:
        infile_path: Path to .in file (input)
        outfile_path: Path to .lines file to write (output)
    
    Synthetic Data:
        - Line flux scales with ionization parameter (logU)
        - Flux varies by wavelength (longer wavelengths stronger)
        - Format mimics Cloudy "save lines" output
    """
    params = extract_params_from_input(infile_path)
    
    # Synthetic emission line list (subset of diagnostic lines)
    lines = {
        'H-alpha': 656.3,
        'H-beta': 486.1,
        'H-gamma': 434.0,
        '[O III] 4959': 495.9,
        '[O III] 5007': 500.7,
        '[N II] 6548': 654.8,
        '[N II] 6584': 658.4,
        '[S II] 6717': 671.7,
        '[S II] 6731': 673.1,
        'He I 5876': 587.6,
        '[O I] 6300': 630.0,
        '[Ar III] 7135': 713.5,
        '[Ne III] 3869': 386.9,
    }
    
    with open(outfile_path, 'w') as f:
        # Write mock Cloudy header
        f.write("Cloudy mock output\n")
        f.write(f"Parameters: logZ={params.get('logZ', 0)}, logU={params.get('logU', -2)}, Teff={params.get('Teff', 40000)}\n")
        f.write("\n")
        f.write("                         Line flux          Luminosity\n")
        f.write("Wavelength Ang  lambda  (photons/cm^2)     (photons/cm^2)\n")
        
        # Generate mock flux values (simple function of parameters)
        logU = params.get('logU', -2)
        
        for line_name, wavelength in lines.items():
            # Synthetic flux based on ionization parameter
            # Higher ionization → higher ionized line emission
            base_flux = 1e-12 * (abs(logU) ** 0.5)
            flux = base_flux * (wavelength / 500.0)  # Simple wavelength dependence
            luminosity = flux * 1.5  # Mock luminosity scaling
            
            f.write(f"{wavelength:8.2f}          {wavelength:8.2f}  {flux:15.4e} {luminosity:15.4e}\n")

def main():
    """Parse command-line arguments and generate mock outputs."""
    if len(sys.argv) < 3:
        print("Usage: mock_cloudy_runner.py <input_dir> <output_dir>")
        sys.exit(1)
    
    input_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    input_files = sorted(input_dir.glob('*.in'))
    total = len(input_files)
    
    print(f"Mock Cloudy runner: generating {total} synthetic outputs...")
    
    for i, infile in enumerate(input_files, 1):
        outfile = output_dir / f"{infile.stem}.lines"
        
        try:
            generate_mock_lines_output(str(infile), str(outfile))
            print(f"[{i}/{total}] ✓ {infile.name}")
        except Exception as e:
            print(f"[{i}/{total}] ✗ {infile.name}: {e}")
    
    print(f"Mock outputs generated in: {output_dir}")

if __name__ == '__main__':
    main()
```

---

## Integration Example

### Full Workflow (with Real Cloudy)

```bash
# Step 1: Generate input files
python scripts/cloudy/make_grid_inputs.py \
    --outdir data/simulations/cloudy_inputs \
    --logZ -1.5 0.0 0.25 \
    --logU -4.0 -2.0 0.25 \
    --teff 40000

# Step 2: Run Cloudy externally (user must have Cloudy installed)
cd data/simulations/cloudy_inputs
for f in *.in; do
    cloudy < "$f" > /dev/null 2>&1
done
# Cloudy produces *.lines files in the same directory

# Step 3: Move outputs and parse
mv data/simulations/cloudy_inputs/*.lines data/simulations/cloudy_outputs/

python scripts/cloudy/parse_cloudy_lines.py \
    --indir data/simulations/cloudy_outputs \
    --outfile data/processed/refined_grid_final.csv

# Result: refined_grid_final.csv ready for Phase 3 emulator training
```

### Testing Workflow (with Mock Runner)

```bash
# Step 1: Generate input files
python scripts/cloudy/make_grid_inputs.py \
    --outdir data/simulations/cloudy_inputs_test \
    --logZ -1.5 0.0 0.5 \
    --logU -4.0 -2.0 0.5 \
    --teff 40000

# Step 2: Generate synthetic outputs (no Cloudy needed)
python scripts/cloudy/mock_cloudy_runner.py \
    data/simulations/cloudy_inputs_test \
    data/simulations/cloudy_outputs_test

# Step 3: Parse and validate
python scripts/cloudy/parse_cloudy_lines.py \
    --indir data/simulations/cloudy_outputs_test \
    --outfile data/processed/grid_test.csv

# Result: grid_test.csv with synthetic line ratios for pipeline validation
```

---

## Dependencies

All scripts require only Python standard library + numpy/pandas for parsing:

```txt
numpy>=1.19.0
pandas>=1.1.0
```

Install with:
```bash
pip install numpy pandas
```

---

## Notes for Contributors

1. **Wavelength Mapping**: If Cloudy output format changes, update `LINE_MAP` and `WAVE_TOL` in `parse_cloudy_lines.py`.
2. **Grid Specification**: Modify parameter ranges in `make_grid_inputs.py` arguments to experiment with different parameter spaces.
3. **Physics Hardcoding**: Cloudy input commands (blackbody, hden, metals, ionization parameter, convergence) are currently hard-coded; consider templating for future flexibility.
4. **Mock Data Realism**: The `mock_cloudy_runner.py` generates simplistic synthetic fluxes; for realistic testing, run actual Cloudy simulations.

