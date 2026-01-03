# Phase 4 Repro/Run Book
## Everything needed to run Phase 4 after Phase 3

Date: January 3, 2026

This is the minimal, code-focused guide to regenerate Phase 4 (emulator + batch inference) starting from Phase 3 outputs.

---

## 1) Prerequisites
- Python env: activate `.venv` (Python 3.14.2). Install deps: `pip install -r requirements.txt` (or ensure numpy, pandas, scipy, emcee, joblib, matplotlib).
- Artifacts present:
  - models/emulator_extended/{emulator.joblib, x_scaler.joblib, y_scaler.joblib, y_scaler.joblib, emulator_metrics.json}
- Inputs:
  - data/processed/galaxies_science_ready_dereddened.csv
  - rows_to_process.txt (full 200,974 rows) or rows_to_process_remaining.txt (filtered list)
- PowerShell 5.1+ (batch uses Start-Job).

---

## 2) Core Commands (end-to-end)
- Single row test (logZ auroral, thinned MCMC):
  ```powershell
  python src/infer_continuous.py `
    --artifacts models/emulator_extended `
    --obs data/processed/galaxies_science_ready_dereddened.csv `
    --row 0 `
    --use-logz-auroral-lines `
    --nwalkers 16 --nsteps 800 --burn-in 200 --thin 2
  ```
- Batch launch (PowerShell, 8 jobs, thinned chains):
  ```powershell
  cd "C:\Users\arthu\Downloads\IonRad Inference"
  . .\run_phase4_batch.ps1  # auto-uses rows_to_process_remaining.txt if present
  ```
- Monitor:
  ```powershell
  Get-Job | Format-Table Id, State, HasMoreData
  .\monitor_batch.ps1
  ```
- Compress finished outputs to save disk (optional, chunked):
  ```powershell
  .\compress_posteriors.ps1 -OlderThanMinutes 10 -MaxFiles 500
  ```
- Aggregate current results (logz_auroral):
  ```powershell
  python src/phase5_aggregator.py `
    --artifacts models/emulator_extended `
    --obs data/processed/galaxies_science_ready_dereddened.csv `
    --line-set logz_auroral `
    --output-dir results/phase5
  ```

---

## 3) File Map (what matters)
- Batch runner: run_phase4_batch.ps1 (uses Start-Job, default 8 jobs, thinned chains, prefers rows_to_process_remaining.txt).
- Inference engine: src/infer_continuous.py (emulator + likelihood + emcee/MAP, line-set flags).
- Orchestrator/collect: src/phase4_orchestrator.py (combine per-row outputs if needed).
- Aggregation (science stats): src/phase5_aggregator.py (builds merged CSV, stats, plots).
- Compression: compress_posteriors.ps1 (gzip per-galaxy CSVs, remove originals).
- Monitoring: monitor_batch.ps1 (progress, jobs, disk) or use the live monitor snippet.
- Data model/theory references: docs/PHASE4_DATA_MODEL.md, docs/mathematical_formulation.md.

---

## 4) Line Set and Settings
- Production line set: LOGZ_AURORAL (`--use-logz-auroral-lines`).
- MCMC settings (current): 16 walkers, 800 steps, burn-in 200, thin 2. Adjust in run_phase4_batch.ps1 if needed.
- Bounds (in infer_continuous.py): logZ [-1.5,0], logU [-4,-2], Teff [35k,50k].

---

## 5) Maintenance / Recovery
- Rebuild remaining list (excludes existing csv/gz):
  ```powershell
  $doneCsv = Get-ChildItem models/emulator_extended -Filter "posterior_emulator_samples_row*.csv" -ErrorAction SilentlyContinue | ForEach-Object { [int]($_.BaseName -replace 'posterior_emulator_samples_row(\d+).*','$1') }
  $doneGz  = Get-ChildItem models/emulator_extended -Filter "posterior_emulator_samples_row*.csv.gz" -ErrorAction SilentlyContinue | ForEach-Object { [int]($_.BaseName -replace 'posterior_emulator_samples_row(\d+).*','$1') }
  $done = ($doneCsv + $doneGz) | Sort-Object -Unique
  $all  = Get-Content rows_to_process.txt | ForEach-Object { [int]$_ }
  $remaining = $all | Where-Object { $done -notcontains $_ }
  Set-Content rows_to_process_remaining.txt $remaining
  ```
- Stop jobs cleanly:
  ```powershell
  Get-Job | Stop-Job; Get-Job | Remove-Job
  ```
- Resume batch after rebuild:
  ```powershell
  . .\run_phase4_batch.ps1
  ```

---

## 6) Outputs to Keep
- Per-galaxy (transient): models/emulator_extended/posterior_emulator_samples_row*.csv or .csv.gz (one per row).
- Aggregated (keep): results/phase5/phase5_aggregated_posteriors.csv, phase5_sample_statistics.json, plots.
- Logs/metadata: posterior_line_inputs_row*.csv for auditing which lines/σ were used per row.

---

## 7) Optional: MAP-only mode
If storage is critical and you can live without full posteriors, add `--map-only` in run_phase4_batch.ps1 calls to infer_continuous.py. Files become tiny; uncertainties reduced to local curvature.

End of run book.
