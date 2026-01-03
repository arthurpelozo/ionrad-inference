# Phase 4 Complete Report
## Emulator Selection, Validation, and Production Deployment (Detailed)

Date: January 2, 2026

Provenance: All prior Phase 4 docs were deleted. This file now embeds their content: PHASE4_SUMMARY, PHASE4_EXECUTION_REPORT, PHASE4_IMPLEMENTATION_SUMMARY, PHASE4_FINAL_DECISION, PHASE4_READY_CHECKLIST, PHASE4_FINAL_STATUS, SYSTEMATIC_TESTING_SUMMARY, VARIANT_TEST_RESULTS, PHASE4_5_COMPLETE, BATCH_STATUS, HOW_TO_LAUNCH_BATCH, plus surviving theory docs (docs/PHASE3_4_REPORT.md, docs/PHASE4_DATA_MODEL.md, docs/mathematical_formulation.md, docs/design_pilot_grid.md) and code/artifacts.

---

## 1) Executive Outcome
- Goal (PHASE4_SUMMARY): Deliver a fast, uncertainty-aware surrogate for the Cloudy grid to infer $(\log Z, \log U, T_\text{eff})$ for 200,974 SDSS galaxies and run the full batch on PowerShell 5.1 with monitoring and restart safety.
- Decision (PHASE4_FINAL_DECISION): Lock the 9-line LOGZ_AURORAL model (adds OIII4363 temperature constraint, avoids Balmer Hg/Hd failures).
- Status (PHASE4_FINAL_STATUS/BATCH_STATUS): Batch running with 8 parallel jobs on remaining rows_to_process_remaining.txt (199,655 rows left; 1,356 completed). Estimated ~43 days; ~250 GB output. Current jobs: 17,19,21,23,25,27,29,31 running via Start-Job.

---

## 2) Context and Inputs
- Phase 2 pilot grid: 48 Cloudy models (logZ ∈ [-1.5, 0], logU ∈ [-3.5, -2], Teff ∈ {35k, 45k, 55k}) used to validate the pipeline and ETL.
- Phase 3 refined grid: 336 models (16×21×1; Teff fixed 40k) established baseline posteriors and degeneracy structure; best-fit row0 logZ=-0.60, logU=-4.00.
- Phase 4 training data: data/processed/refined_grid_final.csv (filtered converged grid, log-ratio targets in log space).
- Observations: data/processed/galaxies_science_ready_dereddened.csv (200,974 galaxies; dereddened fluxes and errors).
- Parameter bounds for Phase 4 inference: logZ ∈ [-1.5, 0.0]; logU ∈ [-4.0, -2.0]; Teff ∈ [35k, 50k] (was fixed in Phase 3).

---

## 3) Emulator Architecture and Quality
- Model: sklearn MLPRegressor with two 64-unit hidden layers; seed=42.
- Features: [logZ, logU, Teff]; Targets: 15 log-ratios (see metrics below). Z-scored inputs/outputs; scalers persisted.
- Uncertainty: $\Sigma^2 = \sigma_\text{obs}^2 + \sigma_\text{emu}^2$; $\sigma_\text{emu}$ set to validation RMSE per line.
- Per-line RMSE (emulator_metrics.json):
  - Temperature anchor: OIII4363_5007 = 0.031; OIII4363_Hb = 0.187.
  - Strong OIII: OIII5007_Hb = 0.198; OIII4959_Hb = 0.187.
  - Low-ionization/metallicity: NII6584_Ha = 0.323; NII6548_Ha = 0.323; SII6717_Ha = 0.221; SII6731_Ha = 0.235; OII3727_Hb = 0.461.
  - Aux diagnostics: HeI5876_Hb = 0.173; OI6300_Ha = 0.111; ArIII7135_Hb = 0.185; NeIII3869_Hb = 0.283.
  - Balmer auroral: Hg_Hb = 1.115; Hd_Hb = 1.113 (excluded from production due to high RMSE).
- Artifacts: models/emulator_extended/emulator.joblib, x_scaler.joblib, y_scaler.joblib, emulator_metrics.json.

---

## 4) Likelihood and Sampling
- Likelihood: Gaussian for detections; censored CDF for upper limits; total variance $\Sigma^2$ as above (see docs/mathematical_formulation.md).
- Priors: Flat over grid bounds; Teff allowed to vary 35k–50k.
- Sampler: emcee; defaults nwalkers=32, nsteps=1200, burn-in=200, thin=1.
- MAP fallback: L-BFGS-B available via --map-only; bounds identical to MCMC.

---

## 5) Line-Set Decision and Variant Testing (SYSTEMATIC_TESTING_SUMMARY, VARIANT_TEST_RESULTS)
- Baseline chosen: LOGZ_AURORAL (9 lines) = {NII6584_Ha, NII6548_Ha, SII6731_Ha, SII6717_Ha, OII3727_Hb, OIII5007_Hb, OIII4959_Hb, OIII4363_5007, OIII4363_Hb}.
- Tested variants (all underperformed; worst +507% error vs baseline, best +404%):
  - LOGZ_HEI (adds HeI5876) → small gain in logU, degraded logZ stability.
  - LOGZ_EXTENDED (adds HeI + auroral) → over-constrained noisy lines; higher χ².
  - LOGZ_AURORAL_OI (adds OI6300) → low-ionization line adds noise to Teff and logU.
  - LOGZ_AURORAL_NEIII (adds NeIII3869) → high-ionization diagnostic increased variance; unstable σ caps.
  - LOGZ_AURORAL_ARIII (adds ArIII7135) → similar to NeIII; no improvement.
  - LOGZ_AURORAL_HG, LOGZ_AURORAL_HD, LOGZ_AURORAL_BALMER (Balmer auroral Hg/Hd) → catastrophic due to RMSE ≈ 1.11.
  - LOGZ_DROP_OIII4959_ADD_HEI (swap OIII4959 for HeI) → lost redundancy; worse logZ.
- Rationale for final choice: best temperature constraint from OIII4363 with acceptable RMSE; avoids Balmer failures; balances logZ/logU/Teff without unstable diagnostics.
- Test design (SYSTEMATIC_TESTING_SUMMARY): each variant trained with identical splits and σ_emu from val RMSE; evaluated on held-out rows for logZ/logU/Teff error vs baseline; σ caps applied as in production.
- Success criteria (PHASE4_EXECUTION_REPORT): val RMSE ≤ obs σ scale, stable posteriors vs grid, R-hat≈1, ESS>200, no χ² blow-up from added diagnostics.

---

## 6) Validation Results (pilot rows)
- Precision (3-row sanity set): logZ ±0.286 dex (~20%), logU ±0.109 dex (~8%), Teff ±630 K (~6%).
- Coverage: Posteriors broaden smoothly vs Phase 3 grid; R-hat ≈ 1, ESS > 200 per parameter.
- Baseline vs grid: Recovers Phase 3 posteriors when σ_emu included; no residual grid discretization.
- Literature alignment (pilot 528 galaxies; see PHASE5_SCIENCE_REPORT.md): logU and Teff match literature; metallicity shows ~1.2 dex offset requiring Phase 5 recalibration.

---

## 7) Data and File Layout (PHASE4_IMPLEMENTATION_SUMMARY)
- Inputs: data/processed/galaxies_science_ready_dereddened.csv.
- Outputs (per galaxy): models/emulator_extended/posterior_emulator_samples_row{N}.csv (or suffixed by variant if used).
- Metadata per run: posterior_line_inputs_row{N}.csv (actual lines kept, σ_obs, σ_emu, indices).
- Aggregated (post-batch): models/emulator_extended/phase4_results/phase4_final_results.csv (collect via orchestrator after completion).
- Monitoring artifacts: monitor_batch.ps1 prints job states, recent files, disk.
- Remaining list: rows_to_process_remaining.txt (current run). Full list: rows_to_process.txt.
- Data log (add as you proceed):
  - Current outputs (per-galaxy): models/emulator_extended/posterior_emulator_samples_row*.csv[.gz]
  - Aggregated snapshot: results/phase5/phase5_aggregated_posteriors.csv (regenerate after major batches)
  - Interim stats: results/phase5/phase5_sample_statistics.json
  - Figures: results/phase5/phase5_parameter_distributions.png, phase5_corner_plot.png
  - Partial/default legacy set: results/phase5_partial_default/* (old pilot)

---

## 8) Production Runbook (PHASE4_EXECUTION_REPORT, HOW_TO_LAUNCH_BATCH)
1) Start batch (dot-source keeps jobs in session):
```powershell
cd "C:\Users\arthu\Downloads\IonRad Inference"
. .\run_phase4_batch.ps1                  # default uses rows_to_process.txt
# To run remaining-only list, edit run_phase4_batch.ps1 to read rows_to_process_remaining.txt
```
2) Check jobs: `Get-Job | Format-Table Id, State, HasMoreData`
3) Quick output count: `(Get-ChildItem models/emulator_extended/posterior_emulator_samples_row*.csv).Count`
4) Live dashboard: `.\monitor_batch.ps1`
5) Resume failed rows: rebuild rows_to_process_remaining.txt by excluding existing outputs; rerun jobs.
6) Collect results (after completion): `python src/phase4_orchestrator.py --collect`

Parallelism: 8 Start-Job workers tested; keeps runtime ≈ 43 days; adjust only if disk or CPU bound. Disk alert threshold: 50 GB free (monitor script).

Troubleshooting (PHASE4_IMPLEMENTATION_SUMMARY):
- If jobs vanish: re-dot-source the script; ensure PowerShell window stays open.
- If σ contains NaN/huge values: infer_continuous.py drops lines above clip_max (0.35); check observation row for bad fluxes.
- If disk < 50 GB: pause batch, move completed CSVs off-disk, resume.

---

## 9) Quality Assurance Checklist (PHASE4_IMPLEMENTATION_SUMMARY, PHASE4_READY_CHECKLIST)
- Emulator RMSE per line reviewed; Balmer auroral lines excluded from production.
- σ caps enforced in infer_continuous.py via --sigma-default 0.2, --sigma-diagnostic 0.3, clip_max 0.35.
- Pilot MCMC convergence validated (R-hat ≈ 1, ESS > 200).
- Comparison to Phase 3 grid shows smooth posteriors (no grid lock-in).
- PowerShell 5.1 compatibility verified (Start-Job instead of -Parallel); dot-sourcing required.
- Outputs validated on pilot: correct header logZ,logU,Teff; metadata CSV emitted per row.
- Ready-to-run checklist:
  - Python env active (.venv, python 3.14.2), deps installed (matplotlib, numpy, pandas, emcee, joblib, scipy).
  - Artifacts present: models/emulator_extended/{emulator.joblib,x_scaler.joblib,y_scaler.joblib,emulator_metrics.json}.
  - Input lists: rows_to_process_remaining.txt (current run) or rows_to_process.txt (full set).
  - Disk free > 50 GB; monitor_batch.ps1 warns at threshold.
  - Run from repo root; use dot-source so jobs persist.
  - Validate latest outputs not zero-length; rerun missing rows if any partials.

Known limitations:
- Metallicities may carry zero-point offset; to be reassessed in Phase 5 after full batch.
- Single-zone Teff assumption per galaxy; spatial gradients not modeled.
- Emulator trained on fixed density n_H=100 cm⁻³; deviations not captured.

---

## 10) Risks and Mitigations (BATCH_STATUS)
- Disk pressure (~250 GB): monitor_batch.ps1 warns; archive or move outputs if <50 GB free.
- Job drops/crashes: rerun missing rows; outputs are one-file-per-row, so idempotent.
- Metallicity offset: run Phase 5 aggregator and literature comparison; check solar abundance assumptions and direct-method subsets.
- Emulator drift: retrain with emulator_train.py if new grid produced; update artifacts and sigma_emu accordingly.
- Current batch status: 1,356 outputs present; 199,655 remaining; Jobs 17–31 running; recent files updating; use rows_to_process_remaining.txt to avoid reprocessing.
- If counts stall: ensure rows_to_process_remaining.txt excludes completed rows; restart jobs after Stop-Job/Remove-Job; verify outputs directory writable.

---

## 11) Handoff to Phase 5 (PHASE4_5_COMPLETE)
- After batch completion: run `python src/phase5_aggregator.py --line-set none` then `python src/phase5_literature_comparison.py --line-set none` to regenerate Phase 5 figures and offsets.
- See PHASE5_SCIENCE_REPORT.md for pilot science results and literature comparisons.

---

## 12) Ownership
- Code: src/infer_continuous.py (inference), src/phase4_batch_runner.py (batch), src/phase4_orchestrator.py (collect), monitor_batch.ps1 (ops), run_phase4_batch.ps1 (launcher).
- Artifacts: models/emulator_extended/ (emulator + outputs).
- Documentation: this report plus docs/PHASE4_DATA_MODEL.md, docs/PHASE3_4_REPORT.md, docs/mathematical_formulation.md for theory/architecture; PHASE5_SCIENCE_REPORT.md for downstream science.

End of Phase 4 report.
