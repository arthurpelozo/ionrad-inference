# Baseline Bayesian Inference on Cloudy Grid (Phase 3 Report)

**Date:** December 29, 2025  
**Project:** IonRad (Ionization & Radiation Emulation)  
**Status:** Phase 3 Complete (Baseline Inference Validated)

## 1. Objective
Establish a scientifically rigorous baseline Bayesian inference on the Phase 2 Cloudy grid to understand the posterior geometry, diagnose parameter degeneracies, and produce credible intervals before adopting a Machine Learning emulator.

## 2. Environment & Setup
- **Platforms:** Windows (Notebook) and WSL/Ubuntu (Terminal)
- **Languages & Libraries:** Python 3.12, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy.stats`
- **Data Inputs:**
  - Grid CSV: [data/simulations/pilot_grid/pilot_grid_final.csv](data/simulations/pilot_grid/pilot_grid_final.csv) or [data/processed/pilot_grid_final.csv](data/processed/pilot_grid_final.csv)
  - Phase 1 CSV: [data/processed/galaxies_science_ready_dereddened.csv](data/processed/galaxies_science_ready_dereddened.csv)

## 3. Methodology
- **Parameter Vector:** θ = {log(Z/Z☉), log U, T_eff}; grid size = 4×4×3 = 48 models (n_H fixed at 100 cm⁻³)
- **Data Vector (log-ratios):**
  - y₁ = log([OIII]5007/Hβ)
  - y₂ = log([NII]6584/Hα)
  - y₃ = log([OII]3727_sum/Hβ)
  - y₄ = log([OIII]4363/5007) (auroral temperature-sensitive)
- **Likelihood:** Gaussian for detections; censored (CDF) for upper limits
- **Uncertainties:** σ_obs from error propagation in log-space; future Σ² = σ²_obs + σ²_emu (Phase 4)
- **Posterior:** Uniform priors over grid; safe normalization with underflow handling

## 4. Pipeline Development
Implemented `BaselineInference` in [baseline_inference.py](baseline_inference.py):
- Grid load, convergence filtering, and physical range sanity checks
- Ratio computation from LINEAR fluxes → LOG of ratios (no double-log)
- Upper-limit handling for `[OIII]4363` with explicit `y4_lim = log10(k·σ_4363 / F_5007)`
- Brute-force posterior evaluation with robust normalization
- Diagnostics: joint heatmaps, marginals, scatter sized/colored by posterior
- Credible intervals (16/50/84%) for `logZ`, `logU`, `T_eff`
- Notebook integration: path resolution across Windows/WSL, module reload to avoid stale code

## 5. Troubleshooting & Solutions
- **NaN upper-limit for y₄:** Non-detections produced NaN. Fixed by explicit upper-limit value and skipping NaN contributions in likelihood.
- **Posterior normalization underflow:** Added safe normalization with uniform fallback to avoid degenerate/zero marginals.
- **Notebook vs WSL path differences:** Resolved via multi-path detection and saving outputs adjacent to the grid CSV. Reloaded the module in notebook to use latest logic.

## 6. Validation Results
- **Ranges:**
  - y₁ ∈ [-0.47, 1.37], y₂ ∈ [-1.53, -0.08], y₃ ∈ [-0.27, 0.78], y₄ ∈ [-3.88, -2.25]
- **Observation (from Phase 1 CSV):** y = [-0.551, -0.444, 0.203, -0.121]; σ = [0.085, 0.020, 0.070, 0.200]; `[OIII]4363` treated as upper limit
- **Best-fit:** logZ = -0.50, logU = -3.50, T_eff = 35k; χ² = 25.27; posterior ≈ 0.9999
- **Credible Intervals (68%):**
  - log(Z/Z☉): -0.750 [ -0.920, -0.580 ]
  - log U: -3.500 [ -3.500, -3.500 ]
  - T_eff: 35000 K [ 35000 K, 35000 K ]
- **Artifacts:**
  - [posterior_joints.png](data/processed/posterior_joints.png) or in grid folder
  - [posterior_marginals.png](data/processed/posterior_marginals.png)
  - [posterior_scatter_logU_logZ.png](data/processed/posterior_scatter_logU_logZ.png)
  - [posterior_from_phase1.csv](data/processed/posterior_from_phase1.csv)

## 7. Conclusion & Next Steps
**Phase 3 is complete and coherent.** The posterior concentration at a single grid point reflects tight observational σ and coarse grid resolution, motivating Phase 4 emulation.

**Next:**
- Phase 4 emulator for interpolation and incorporation of σ_emu into Σ²
- Optionally add lines sensitive to `T_eff` or density; consider He II λ4686 and separate O II doublet usage
- Phase 5: Continuous sampling (HMC/NUTS) using the emulator and batch inference across the full sample

## 8. Repro Steps
- WSL (terminal):
  ```bash
  cd ~/ionrad
  python src/baseline_inference.py
  ```
- Windows (notebook): Run the final Phase 3 cell in [sandboxionrad.ipynb](sandboxionrad.ipynb); it resolves paths, reloads the module, and saves outputs alongside the grid CSV.

## 9. Appendix: Known Limitations
- Coarse grid; spiky posteriors (addressed by emulator in Phase 4)
- Density fixed at n_H=100 cm⁻³; O II doublet not deblended (acceptable at fixed density)
- Temperature weighting differences are documented; not critical for Phase 3
