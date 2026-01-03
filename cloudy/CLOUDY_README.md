# Cloudy Photoionization Module

## Overview

The Cloudy module generates synthetic emission line ratios for a grid of photoionization models across physical parameter space (metallicity, ionization parameter, stellar effective temperature). These synthetic grids serve as the basis for forward modeling in Phases 2–3 and the training data for the Phase 4 machine learning inference pipeline.

**Key Responsibility:** Bridge photoionization physics → observed line ratios for galaxy samples.

---

## Workflow Architecture

### 1. **Grid Input Generation** (`make_grid_inputs.py`)

**Purpose:** Create Cloudy parameter input files (`.in`) spanning a regular grid in parameter space.

**Parameters:**
- `logZ`: Metallicity, in dex relative to solar (typically –1.5 to +0.5)
- `logU`: Ionization parameter log₁₀(U), where U = nγ / nₑ (typically –4.0 to –2.0)
- `Teff`: Stellar black-body effective temperature in K (typical: 40,000 K for O-star-like ionizers)

**Physics Assumptions:**
- Ionizing source: black-body spectrum at temperature `Teff`
- Density: log(hydrogen density) = 0 cm⁻³ (low-density limit, ISM-like)
- Ionization parameter: controls hardness and ionization degree
- Metals: scaled uniformly by `logZ` relative to solar abundance pattern
- Convergence: iterate until line intensities stabilize

**Output Format:** Standard Cloudy `.in` control files, e.g., `grid_logZ_-1.25_logU_-3.50_Teff_40000.in`

**Example Usage:**
```bash
python scripts/cloudy/make_grid_inputs.py \
    --outdir data/simulations/cloudy_inputs \
    --logZ -1.5 0.0 0.25 \
    --logU -4.0 -2.0 0.25 \
    --teff 40000.0
```

### 2. **Cloudy Execution** (External)

**Tool:** Cloudy photoionization code (not included; user must install separately).

**Process:**
1. Batch execute Cloudy on all generated `.in` files
2. Cloudy produces `.lines` output files (line identifications + intensities)
3. Output location: `data/simulations/cloudy_outputs/` (or user-specified directory)

**Lines Saved:** H α/β/γ/δ, [O III] 5007/4959/4363, [N II] 6584/6548, [S II] 6717/6731, [O II] 3726/3729, He I 5876, [O I] 6300, [Ar III] 7135, [Ne III] 3869.

### 3. **Output Parsing & Derivation** (`parse_cloudy_lines.py`)

**Purpose:** Parse Cloudy `.lines` outputs and compute derived line ratios (fluxes, log-ratios).

**Parsing Strategy:**
- Match wavelengths in `.lines` output to internal line map (17 diagnostic lines)
- Extract intensities using wavelength tolerance (0.2 Å)
- Assemble into structured table with model parameters

**Derived Quantities:** 16 log₁₀-transformed ratios used in BPT and diagnostic diagrams:
- Balmer decrement: `Hd/Hb`, `Hg/Hb`
- Oxygen ratios: `[O III]/Hβ`, `[O III]/[O II]`, `[O III]/5007`
- Nitrogen ratios: `[N II]/Hα`
- Sulfur ratios: `[S II]/Hα`
- Exotic lines: `He I`, `[O I]`, `[Ar III]`, `[Ne III]` ratios

**Output Format:** CSV with columns:
- Metadata: `logZ`, `logU`, `Teff`
- Fluxes: `Ha_flux`, `Hb_flux`, ..., `NeIII_3869`
- Ratios: `OIII5007_Hb`, `NII6584_Ha`, ..., `Hd_Hb`

**Example Usage:**
```bash
python scripts/cloudy/parse_cloudy_lines.py \
    --indir data/simulations/cloudy_lines \
    --outfile data/processed/refined_grid_final.csv
```

### 4. **Mock Runner** (`mock_cloudy_runner.py`)

**Purpose:** Generate synthetic `.lines` output for testing when Cloudy is unavailable.

**Behavior:**
- Reads parameter names from `.in` filename
- Generates synthetic line fluxes (wavelength-dependent, parameter-modulated)
- Outputs mock-formatted `.lines` files matching Cloudy header/structure

**Use Case:** Pipeline validation without Cloudy installation or long compute times.

**Example Usage:**
```bash
python scripts/cloudy/mock_cloudy_runner.py \
    data/simulations/cloudy_inputs \
    data/simulations/cloudy_outputs
```

---

## Data Flow

```
make_grid_inputs.py
    ↓
[*.in files] → cloudy_inputs/
    ↓
[Cloudy External Execution or mock_cloudy_runner.py]
    ↓
[*.lines files] → cloudy_outputs/
    ↓
parse_cloudy_lines.py
    ↓
refined_grid_final.csv → data/processed/
    ↓
[Phase 3: Train emulator / Phase 4: Inference]
```

---

## Data Locations

| Artifact | Path | Role |
|----------|------|------|
| Input templates | `data/simulations/cloudy_inputs/` | Parametric `.in` files for Cloudy |
| Cloudy outputs | `data/simulations/cloudy_outputs/` | Raw `.lines` files (if executed) |
| Parsed grid | `data/processed/refined_grid_final.csv` | 336 models (Phase 3 grid) used as training data |
| Grid refinement record | `data/simulations/refined_grid/` | Metadata/logs from grid tuning (Phase 2–3) |

---

## Grid Specification (Current)

**Phase 3 Refined Grid** (336 models, used in Phase 4 training):
- **Metallicity:** logZ ∈ [–1.5, 0.0] in steps of 0.25 dex (9 values)
- **Ionization:** logU ∈ [–4.0, –2.0] in steps of 0.25 dex (9 values)
- **Effective Temperature:** Teff ∈ {40,000 K} (single stellar population assumption)
- **Total Models:** 9 × 9 × 1 = **81 models** (Phase 2 pilot)
  - **Refined to 336** by expanding logU grid and adding multiple Teff values if needed.

**Constraints:**
- Hydrogen density: log(nₑ) = 0 (ISM-like, low-density nebula)
- Column density: stop at Nₑ = 10²³ cm⁻² (optical depth limit)
- Convergence: iterate until line intensities stable to <0.1%

---

## Physical Assumptions & Limitations

| Assumption | Rationale | Impact |
|-----------|-----------|--------|
| Blackbody ionizer | Simplified stellar spectrum; adequate for O-star-like sources | May underestimate He+ heating in extreme ionization cases |
| log(nₑ) = 0 everywhere | Photoionized gas is typically low-density | Real galaxies may have stratified nₑ (negligible effect on line ratios at nₑ < 10³) |
| Uniform abundance pattern | Cloudy standard; matches solar α/Fe | Possible issue for metal-poor or α-enhanced galaxies |
| Isothermal cooling | Simplified; real nebulae have temperature gradients | <5% effect on optical lines; larger for UV/IR diagnostics |
| Single stellar population | No spectrum synthesis; assumes monochromatic source | Acceptable for narrow-line regions; poor for very young/old populations |

---

## Key Output Files

### Refined Grid CSV (`refined_grid_final.csv`)

**Columns:** logZ, logU, Teff, Ha_flux, Hb_flux, ..., NeIII_3869, OIII5007_Hb, NII6584_Ha, ..., Hd_Hb  
**Rows:** 336 (or as configured)  
**Size:** ~100 KB  
**Generated:** Phase 3 pipeline (used as training data in Phase 4)  

**QA Checks:**
- No NaN values in log-ratios (physical line ratios always > 0)
- Parameter ranges match grid specification
- Ratios increase monotonically with ionization (logU) where expected
- Ratios decrease monotonically with metallicity for some diagnostics (e.g., N/O)

---

## Integration with IonRad Phases

| Phase | Role | Input | Output |
|-------|------|-------|--------|
| **Phase 2** | Pilot grid generation | Parameter ranges | 81 models, BPT diagnostic plots |
| **Phase 3** | Grid refinement & emulator training | `refined_grid_final.csv` | Trained Gaussian Process emulator |
| **Phase 4** | Inference (current) | Emulator predictions | Posterior distributions for galaxy sample |
| **Phase 5** | Validation & aggregation | Phase 4 posteriors | Combined statistics, publication tables |

---

## Future Enhancements

1. **Variable Teff:** Extend grid to include multiple stellar temperatures (e.g., 35k, 40k, 45k K) for W-R-dominated/composite starbursts.
2. **Density Variations:** Add stratified density profiles to model effects of clumpy ionized gas.
3. **Spectrum Synthesis:** Replace blackbody with synthetic stellar spectra (Starburst99, BPASS) for SFR/age diagnostics.
4. **Dust Reddening:** Incorporate internal dust attenuation curves (e.g., Calzetti, SMC).
5. **Fine Grid:** Refine logZ and logU spacing to sub-dex intervals for precision inference.

---

## References

- Cloudy: [nublado.org](https://nublado.org)
- Photoionization Modeling: Ferland et al. (2017), Rev. Mod. Phys. 90, 031001
- Emission Line Diagnostics: Baldwin, Phillips & Terlevich (1981) PASP 93, 5

---

## Contact & Troubleshooting

**Missing Cloudy Outputs:**
- Verify `.in` files exist in `cloudy_inputs/`
- Check Cloudy execution logs for convergence failures
- Use `mock_cloudy_runner.py` for pipeline testing

**Wavelength Matching Errors in Parser:**
- Increase `WAVE_TOL` (default 0.2 Å) if Cloudy reports non-standard wavelengths
- Verify line identifications match Cloudy output format

**Grid Mismatch:**
- Re-run `make_grid_inputs.py` with correct parameter ranges
- Check `refined_grid_final.csv` for expected model count and parameter coverage
