# Phase 4 Data Model (Emulator Training and Continuous Inference)

**Purpose:** Define schemas and conventions for training the emulator on the refined Cloudy grid and for running continuous inference with emulator uncertainty (logZ_auroral production line set).

## Training Dataset
- **Source:** data/processed/refined_grid_final.csv (336 models; logZ, logU, Teff, fluxes, log-ratios, converged=1).
- **Features (X):** [logZ, logU, Teff].
- **Targets (Y):** [OIII5007_Hb, NII6584_Ha, OII3727_Hb, OIII4363_5007] in log-space (already provided as columns in the processed grid; if absent, compute from fluxes).
- **Splits:** Train/val/test (e.g., 70/15/15) with stratification over logZ and logU to preserve coverage.
- **Normalization:** z-score X and Y using train split; persist scalers (joblib) for reuse in inference.

## Emulator Artifacts
- **Model weights:** models/emulator_extended/emulator.joblib.
- **Scalers:** models/emulator_extended/x_scaler.joblib, y_scaler.joblib.
- **Val metrics:** models/emulator_extended/emulator_metrics.json (RMSE per target, sigma_emu vector, target_names array).
- **Residuals:** Optional CSV for diagnostics (not required for runtime).

## Emulator Uncertainty (σ_emu)
- **Per-target σ_emu:** set to validation RMSE (or ensemble std if using multiple models).
- **Usage:** total variance Σ² = σ_obs² + σ_emu² applied per ratio during likelihood.
- **Storage:** models/emulator_extended/emulator_metrics.json contains sigma_emu aligned to target_names (15 entries).

## Continuous Inference Inputs
- **Observation CSV:** data/processed/galaxies_science_ready_dereddened.csv (same as Phase 3), row selection via CLI.
- **Computed observation vectors:** log-ratios y and σ derived from fluxes/errors (as in baseline); upper-limit mask for 4363 supported.
- **Parameter domain:** logZ ∈ [-1.5, 0.0]; logU ∈ [-4.0, -2.0]; Teff ∈ [35k, 50k] (varies in Phase 4; fixed in Phase 3).
- **Row lists:** rows_to_process.txt (full) or rows_to_process_remaining.txt (filtered after excluding completed rows).

## Continuous Inference Outputs
- **Posterior samples:** models/emulator_extended/posterior_emulator_samples_row{N}[_logz_auroral].csv (one per galaxy). Compressed .gz allowed after post-processing.
- **Diagnostics:** metadata per row in posterior_line_inputs_row{N}*.csv; optional plots when run individually.
- **Aggregated summaries:** results/phase5/phase5_aggregated_posteriors.csv (merged means/medians/16-84%); stats in results/phase5/phase5_sample_statistics.json; plots in results/phase5/phase5_parameter_distributions.png and phase5_corner_plot.png.

## Target Orders (canonical)
- **Training targets (15 as in emulator_metrics.json):**
	[OIII5007_Hb, OIII4959_Hb, OIII4363_5007, OIII4363_Hb, NII6584_Ha, NII6548_Ha, SII6717_Ha, SII6731_Ha, OII3727_Hb, HeI5876_Hb, OI6300_Ha, ArIII7135_Hb, NeIII3869_Hb, Hd_Hb, Hg_Hb]
- **Production line set (LOGZ_AURORAL 9-line subset):**
	[NII6584_Ha, NII6548_Ha, SII6731_Ha, SII6717_Ha, OII3727_Hb, OIII5007_Hb, OIII4959_Hb, OIII4363_5007, OIII4363_Hb]

## Field Reference
- id: int (row index of grid or observation)
- logZ: float
- logU: float
- Teff: float
- Fluxes (log): Ha_flux, Hb_flux, OIII_5007, OIII_4363, NII_6584, OII_3727_sum
- Ratios (log): OIII5007_Hb, OIII4959_Hb, OIII4363_5007, OIII4363_Hb, NII6584_Ha, NII6548_Ha, SII6717_Ha, SII6731_Ha, OII3727_Hb, HeI5876_Hb, OI6300_Ha, ArIII7135_Hb, NeIII3869_Hb, Hd_Hb, Hg_Hb
- converged: bool/int (filtered to 1 in refined_grid_final.csv)

Keep target ordering consistent with emulator_metrics.json when selecting subsets for inference; production uses the 9-line LOGZ_AURORAL subset above.
