# Phase 5: Large-Scale Aggregation Report (200,974 Analyzed → 145,189 Catalog)

Analysis Completed: 2026-01-08

---

## Objective

Produce a publication-grade, survey-scale catalog of Bayesian photoionization parameters (metallicity logZ, ionization parameter logU, effective temperature Teff) for the complete SDSS DR7 MPA-JHU star-forming sample (n=200,974), with robust uncertainty quantification, stability validation, and minimal disk/memory overhead during processing.

---

## Scope & Inputs

- Input sample: 200,974 SDSS DR7 (MPA-JHU) star-forming galaxies (Kauffmann+03 selection)
- Posterior sources: 4 compressed archives (7z) of per-galaxy MCMC posteriors
- Emulator: MLPRegressor (RMSE < 0.015 dex across 9 lines)
- Output catalog: 145,189 quality-validated galaxies with per-parameter posterior statistics

---

## Key Achievements

- 4.39× expansion from baseline 33,085 → 145,189 galaxies (quality-validated)
- Stability: <0.35% mean parameter differences; all KS p-values > 0.96 (n=32,749 overlaps)
- Physically consistent Teff: 99.9% within 40–45k K (O-star ionization); not a filtering artifact
- Rare objects: 58 extremely metal-poor (log Z < -1.0), 11 extreme-ionization (|logU| > 3σ) candidates
- Catalog size: ~30 MB, with complete per-galaxy posterior summaries

---

## Methodology (Phase 5)

1) Extraction strategy
- Constraint: 7z streaming was too slow; switched to sequential extraction to short path `_tmp_extract/` (avoid Windows path-length limits)
- Process per-archive: extract → per-file aggregation → append to per-archive CSV → clean temp

2) Aggregation logic (per galaxy)
- Read posterior CSV (32,000 samples)
- Compute: mean, std, median, q16, q84 for logZ, logU, Teff
- Append one line at a time to per-archive CSV (memory safe)

3) Combination + de-duplication
- Concatenate per-archive CSVs
- Coerce `row` to integer, drop duplicates, sort
- Save final: results/aggregated_160k_full.csv

4) Stability validation
- Cross-match overlapping galaxies between baseline and expanded sets (n=32,749)
- Compute mean absolute percent differences and KS tests for each parameter/metric
- All parameters pass with p > 0.96; mean shift < 0.35%

---

## Final Deliverables

- Final catalog: results/aggregated_160k_full.csv (145,189 galaxies)
- Baseline subset: batch_aggregated_results.csv (33,085 galaxies)
- Summary JSON: results/aggregation_160k_summary.json (population stats)

Columns in final catalog:
- row
- mean_logZ, std_logZ, median_logZ, q16_logZ, q84_logZ
- mean_logU, std_logU, median_logU, q16_logU, q84_logU
- mean_Teff, std_Teff, median_Teff, q16_Teff, q84_Teff
- n_samples

---

## Results Snapshot

- Metallicity: mean log Z = -0.352 ± 0.107 dex; per-galaxy precision ±0.328 dex (median 1σ)
- Ionization: mean log U = -2.813 ± 0.273; per-galaxy precision ±0.207 dex
- Temperature: mean Teff = 42,384 ± 452 K; per-galaxy precision ±4,362 K
- Correlations (145k): r(logZ,logU) = +0.678; r(logZ,Teff) = -0.498; r(logU,Teff) = -0.520

---

## Reproducibility (High-Level)

- Requirements: Python 3.14 env; pandas, numpy, scipy, scikit-learn, 7-Zip CLI
- Inputs: the 4 archives of per-galaxy posteriors (.7z) and the emulator
- Steps: sequential extraction → per-file aggregation → combine → validate overlaps
- The detailed, line-by-line procedure and code are in Phase 5 Reasoning & Code (see below)

References
- Phase 5 Reasoning & Code: docs/phase5/PHASE5_REASONING_AND_CODE.md
- Full methodology: COMPLETE_METHODOLOGY.md
- Future science: NOVEL_ANALYSES_OPPORTUNITIES.md
