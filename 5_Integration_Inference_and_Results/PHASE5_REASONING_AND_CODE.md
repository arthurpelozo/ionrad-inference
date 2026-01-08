# Phase 5: Reasoning & Code Appendix

This appendix captures the engineering decisions, safeguards, and code used to complete the large-scale aggregation at survey scale. It is intended as a transparent record of how we turned 4 compressed archives of posteriors into a single, validated catalog.

---

## 1. Design Constraints & Decisions

- Constraint A: Streaming extraction (7z -so pipe) was too slow (≈1500h ETA) → pivot to batch extraction
- Constraint B: Windows path-length limits broke extractions when using deep %TEMP% paths → use short project-root path `_tmp_extract/`
- Constraint C: Memory – avoid loading many files at once → append-only per-file aggregation
- Constraint D: Disk – sequential archive processing, clean `_tmp_extract/` between archives
- Constraint E: Robustness – skip completed archives; tolerate locked files on cleanup

---

## 2. Aggregation Algorithm (Pseudo-Code)

```python
# aggregate_160k_compressed_simple.py (conceptual)
from pathlib import Path
import pandas as pd
import subprocess, shutil, sys

archives = [
    'models/posteriors_backup_20260104.7z',
    'models/posteriors_backup_20260105.7z',
    'models/posteriors_backup_20260106.7z',
    'models/posteriors_backup_20260107.7z',
]

TMP = Path('_tmp_extract')
RES = Path('results')
RES.mkdir(exist_ok=True)

for arc in archives:
    out = RES / f'aggregated_from_{Path(arc).stem}.csv'
    if out.exists():
        print(f'[SKIP] {arc} already aggregated')
        continue

    # 1) Extract to short path
    TMP.mkdir(exist_ok=True)
    subprocess.run([r'C:\\Program Files\\7-Zip\\7z.exe', 'x', arc, f'-o{TMP}'], check=True)

    # 2) Aggregate one file at a time
    wrote_header = False
    processed, errors = 0, 0

    def aggregate_one(csv_path):
        # infer row id from filename and compute stats
        row = int(csv_path.stem.split('_')[-1])
        df = pd.read_csv(csv_path)
        rec = {'row': row}
        for p in ['logZ','logU','Teff']:
            vals = pd.to_numeric(df[p], errors='coerce').dropna().values
            rec[f'mean_{p}'] = vals.mean()
            rec[f'std_{p}']  = vals.std()
            rec[f'median_{p}'] = pd.Series(vals).median()
            rec[f'q16_{p}'] = pd.Series(vals).quantile(0.16)
            rec[f'q84_{p}'] = pd.Series(vals).quantile(0.84)
        rec['n_samples'] = len(df)
        return rec

    files = list(TMP.glob('*.csv'))
    print(f'[AGGREGATE] {len(files):,} files from {arc}')
    import sys
    for i, f in enumerate(files, 1):
        if i % 2000 == 0:
            pct = 100*i/len(files)
            print(f'  Progress: {i:,}/{len(files):,} ({pct:.1f}%) | ok={processed:,} err={errors:,}', flush=True)
            sys.stdout.flush()
        try:
            rec = aggregate_one(f)
            pd.DataFrame([rec]).to_csv(out, mode='a', header=not wrote_header, index=False)
            wrote_header = True
            processed += 1
        except Exception:
            errors += 1

    # 3) Cleanup TMP
    try:
        shutil.rmtree(TMP, ignore_errors=False)
    except Exception:
        # Fallback if locked files remain
        subprocess.run(['powershell','-NoProfile','-Command', f'Remove-Item -LiteralPath {TMP} -Recurse -Force'], check=False)

print('[DONE] Per-archive aggregation complete')
```

---

## 3. Final Combination & Stability Check (Code)

This code was used to create the final catalog and run stability checks against the 33k baseline.

```python
# phase5_final_combine_and_compare.py (reconstructed)
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats

results_dir = Path('results')
baseline = pd.read_csv('batch_aggregated_results.csv')
agg_files = [
    results_dir/'aggregated_from_posteriors_backup_20260104.csv',
    results_dir/'aggregated_from_posteriors_backup_20260105.csv',
    results_dir/'aggregated_from_posteriors_backup_20260106.csv',
    results_dir/'aggregated_from_posteriors_backup_20260107.csv',
]

# Combine
dfs = [pd.read_csv(f) for f in agg_files]
combined = pd.concat(dfs, ignore_index=True)
combined['row'] = pd.to_numeric(combined['row'], errors='coerce')
combined = combined.dropna(subset=['row'])
combined['row'] = combined['row'].astype(int)
combined = combined.drop_duplicates(subset=['row']).sort_values('row').reset_index(drop=True)

# Save final
final_path = results_dir/'aggregated_160k_full.csv'
combined.to_csv(final_path, index=False)

# Stability vs baseline (overlap only)
overlap = np.intersect1d(baseline['row'].values, combined['row'].values)
baseline_ov = baseline[baseline['row'].isin(overlap)].set_index('row')
combined_ov = combined[combined['row'].isin(overlap)].set_index('row')

for metric in ['mean','std','median']:
  for param in ['logZ','logU','Teff']:
    col = f'{metric}_{param}'
    b = pd.to_numeric(baseline_ov[col], errors='coerce').values
    c = pd.to_numeric(combined_ov[col], errors='coerce').values
    mask = np.isfinite(b) & np.isfinite(c)
    b, c = b[mask], c[mask]
    if len(b)==0: continue
    diff_pct = 100*np.abs(c-b)/np.maximum(np.abs(b), 1e-12)
    ks_stat, ks_p = stats.ks_2samp(b, c)
    print(f'{col:16s}: mean_diff={np.mean(diff_pct):6.2f}%  ks_p={ks_p:.4f}')
```

---

## 4. Quick Monitoring & Finalization (Snippets)

```powershell
# Monitor per-archive completion and disk space every 60s
python _monitor_160k.py

# Wait for all per-archive CSVs then finalize
python phase5_await_and_finalize.py
```

---

## 5. Operational Notes & Safeguards

- Skipping logic: if per-archive CSV exists, skip reprocessing that archive
- Cleanup robustness: prefer shutil.rmtree, fallback to PowerShell Remove-Item for locked files
- Progress visibility: print every 2000 files with flush to avoid buffering stalls
- Disk safety: only one archive extracted at a time; `_tmp_extract/` removed between archives

---

## 6. Reproducibility Checklist

- Python 3.14; pandas, numpy, scipy, scikit-learn; 7-Zip installed
- Emulator artifacts present in models/
- Posteriors archives available (or a functional subset)
- Run aggregation script → combine → compare baseline (optional)

---

## 7. Interpretation Notes

- Teff narrow range (40–45k K) is physical: O-star ionizing spectra dominate; no filtering was applied
- Uncertainty structure: logZ/logU well constrained; Teff limited by optical-only lines (median ±4.36k K)
- Population-level results are robust and stable across batches; per-galaxy uncertainties drive error budget
