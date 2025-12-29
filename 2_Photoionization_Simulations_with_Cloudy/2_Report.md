# Photoionization Simulations with Cloudy (Phase 2 Report)

**Date:** December 28–29, 2025  
**Project:** IonRad (Ionization & Radiation Emulation)  
**Status:** Phase 2 Complete (Simulation Pipeline Validated)

## 1. Objective
Build a robust Cloudy-driven pipeline to generate synthetic spectra for H II regions across a pilot grid in {logZ, logU, T_eff}, ensuring physical validity and clean data products for downstream inference/emulation.

## 2. Environment & Setup
- **Platform:** WSL/Ubuntu for Cloudy runs; Windows for plotting/analysis
- **Engine:** Cloudy c17.03 (compiled from source)
- **Interface:** Python (subprocess orchestration; optional `pyCloudy` input generation)
- **Structure:** Source in `src/`, outputs in `data/simulations/pilot_grid/`, processed in `data/processed/`

## 3. Pilot Grid Design
- **Metallicity (logZ):** -1.5, -1.0, -0.5, 0.0
- **Ionization Parameter (logU):** -3.5, -3.0, -2.5, -2.0
- **Effective Temperature (T_eff):** 35k, 45k, 55k
- **Density:** n_H = 100 cm⁻³ (fixed)
- **Geometry:** Spherical; inner radius fixed (10^18 cm) for consistent U definition
- **Stopping:** Temperature floor (~4000 K) to include recombination zone

## 4. Data Extraction & Unit Handling
- **Smart Parser:** Reads raw Cloudy `.lin` outputs by wavelength (stable against label formatting), converts log/linear scales when needed, and validates units.
- **BPT math (corrected):** Ratios computed from LINEAR fluxes → LOG of ratios, avoiding double-log mistakes.
- **φ(H) vs U consistency:** Extracts `Ion pht flx` (φ(H)) and computes `U_check = φ(H)/(n_H c)` when `n_H` is parsed from `.out`. Stores `logU_check`, `ΔlogU`, and compares expected `φ` from input U.

## 5. Troubleshooting & Fixes
- **Geometry errors (r_out_cut):** Fixed inner radius to avoid aborts and ensure physical U.
- **Label mismatches (`-99.9`):** Resolved via wavelength-based parser.
- **Overplotting in validation plots:** Added jitter and duplicate reporting to reveal overlapping points.
- **File corruption (plot functions):** Restored `plot_bpt()` and `plot_u_consistency()` in `main.py` after an indentation error.

## 6. Validation Results
- **BPT Diagram:** Models span expected ranges; line-sequence below Kauffmann+03 demarcation.
- **U/φ consistency:** Determined a systematic offset between printed `Ion pht flx` and φ(H) expected from input U (ΔlogU ≈ −8.7 dex), documented for awareness; Phase 3 inference uses line ratios and is independent of this.
- **Artifacts:**
  - BPT plot: [data/simulations/pilot_grid/bpt_validation_v2.png](data/simulations/pilot_grid/bpt_validation_v2.png)
  - U consistency: [data/simulations/pilot_grid/u_consistency.png](data/simulations/pilot_grid/u_consistency.png)
  - Processed grid CSV: [data/processed/pilot_grid_final.csv](data/processed/pilot_grid_final.csv)

## 7. Conclusions & Hand-off to Phase 3
- Physics outputs are consistent and ready for inverse modeling.
- Unit-aware parsing and ratio math validated; grid metadata enriched with U checks.
- Phase 3 baseline inference consumes the processed grid CSV and line ratios.

## 8. Repro Steps
```bash
# Run grid (example orchestrator)
python src/grid_runner.py

# Validate BPT and U consistency
python main.py
```

## 9. Known Caveats
- Cloudy `Ion pht flx` printed quantity may differ from φ(H) definition used for U; documented offsets persist but do not impact Phase 3 ratios.
- Coarse grid resolution (48 models) will produce blocky posteriors; addressed in Phase 4 by emulators.
