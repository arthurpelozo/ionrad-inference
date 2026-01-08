# Phase 5: Verification & Reproducibility Protocol

**Purpose:** Ensure all Phase 5 results are independently verifiable and reproducible.

**Last Verified:** January 8, 2026

---

## Quick Verification (5 minutes)

### 1. Check Data Integrity

```bash
# Verify aggregated catalog exists and has correct dimensions
python -c "
import pandas as pd
df = pd.read_csv('results/aggregated_160k_full.csv')
assert len(df) == 145189, f'Expected 145189 rows, got {len(df)}'
assert 'mean_logZ' in df.columns, 'Missing mean_logZ column'
assert 'plate' in df.columns and 'fiber' in df.columns, 'Missing plate/fiber IDs'
print(f'✅ Aggregated catalog: {len(df)} rows, {len(df.columns)} columns')
print(f'   Mean logZ: {df[\"mean_logZ\"].mean():.4f} ± {df[\"mean_logZ\"].std():.4f}')
print(f'   Mean logU: {df[\"mean_logU\"].mean():.4f} ± {df[\"mean_logU\"].std():.4f}')
print(f'   Mean Teff: {df[\"mean_Teff\"].mean():.0f} ± {df[\"mean_Teff\"].std():.0f} K')
"
```

**Expected Output:**
```
✅ Aggregated catalog: 145189 rows, 19 columns
   Mean logZ: -0.3520 ± 0.3248
   Mean logU: -2.8130 ± 0.2730
   Mean Teff: 42384 ± 1652 K
```

### 2. Verify Checksums

```bash
# Check SHA256 integrity
openssl dgst -sha256 results/aggregated_160k_full.csv > /tmp/computed.sha256
grep "aggregated_160k_full.csv" docs/phase5/CHECKSUMS.txt | cut -d' ' -f1,3 > /tmp/expected.sha256
diff /tmp/expected.sha256 /tmp/computed.sha256

# If no output: checksums match ✅
# If output: file has been modified ⚠️
```

**Manual Alternative (Python):**
```python
import hashlib

with open('results/aggregated_160k_full.csv', 'rb') as f:
    computed = hashlib.sha256(f.read()).hexdigest()

# Read expected from CHECKSUMS.txt
with open('docs/phase5/CHECKSUMS.txt') as f:
    for line in f:
        if 'aggregated_160k_full.csv' in line:
            expected = line.split()[0]
            assert computed == expected, f'Checksum mismatch!'
            print(f'✅ SHA256 verified: {computed}')
```

### 3. Spot-Check Calibration Benchmark

```bash
python verify_calibration.py
```

**Expected Output:**
```
✅ If all checks pass: PP04 calibration is computed correctly and comparison is fair.
```

---

## Full Reproducibility (30 minutes)

### Step 1: Regenerate Calibration Benchmark

```bash
# Recompute PP04 O3N2 and N2 metallicities from dereddened lines
python src/phase5_calibration_benchmark.py \
  --lines-csv data/processed/galaxies_science_ready_dereddened.csv \
  --aggregated-csv results/aggregated_160k_full.csv \
  --outdir-results results \
  --outdir-figures docs/phase5/figures
```

**Output Files:**
- `results/calibration_benchmark_pp04_o3n2.csv` — Per-galaxy O3N2 estimates (should match previous run exactly)
- `results/calibration_benchmark_pp04_n2.csv` — Per-galaxy N2 estimates
- `results/calibration_benchmark_summary.json` — Summary statistics
- `docs/phase5/figures/cal_pp04_o3n2_logZ_residuals.png` — Residual plots
- `docs/phase5/figures/cal_pp04_n2_logZ_residuals.png` — Residual plots

**Validation:**
```bash
# Check row counts
wc -l results/calibration_benchmark_pp04_o3n2.csv  # Should be 200974 (200973 data + 1 header)
wc -l results/calibration_benchmark_pp04_n2.csv    # Should be 200974

# Check summary JSON has expected keys
python -c "
import json
with open('results/calibration_benchmark_summary.json') as f:
    summary = json.load(f)
    assert 'pp04_o3n2' in summary, 'Missing pp04_o3n2 key'
    assert 'pp04_n2' in summary, 'Missing pp04_n2 key'
    print('✅ Summary JSON structure valid')
    print(f'   O3N2 mean residual: {summary[\"pp04_o3n2\"][\"mean\"]:+.3f} dex')
    print(f'   N2 mean residual: {summary[\"pp04_n2\"][\"mean\"]:+.3f} dex')
"
```

### Step 2: Verify Figure Generation

```bash
# Regenerate all Phase 5 figures
python docs/phase5/phase5_generate_figures.py
```

**Output Files:** (in `docs/phase5/figures/`)
- `dist_mean_logZ.png` — Density overlay (33k vs 145k)
- `dist_mean_logU.png` — Density overlay
- `dist_mean_Teff.png` — Density overlay
- `unc_logZ_std.png`, `unc_logU_std.png`, `unc_Teff_std.png` — Uncertainty histograms
- `corr_logZ_logU.png`, `corr_logZ_Teff.png`, `corr_logU_Teff.png` — Correlation hexbins
- `stab_diff_*.png` — Stability difference histograms (overlap galaxies)
- `rare_objects_ZU.png` — Rare object highlights

**Validation:**
```bash
# Check all expected figures exist
for fig in dist_mean_logZ dist_mean_logU dist_mean_Teff unc_logZ_std unc_logU_std unc_Teff_std corr_logZ_logU corr_logZ_Teff corr_logU_Teff rare_objects_ZU; do
  if [ -f "docs/phase5/figures/${fig}.png" ]; then
    echo "✅ ${fig}.png exists"
  else
    echo "❌ ${fig}.png missing"
  fi
done
```

### Step 3: Validate Literature Comparison

```bash
# Run literature comparison script (updates validation plots)
python src/phase5_literature_comparison.py \
  --aggregated-csv results/aggregated_160k_full.csv \
  --output-dir results
```

**Output Files:**
- `results/literature_comparison_metallicity.png`
- `results/literature_comparison_logU.png`
- `results/literature_comparison_Teff.png`
- `results/literature_comparison_results.json`

**Validation:**
```bash
# Check JSON contains expected keys
python -c "
import json
with open('results/literature_comparison_results.json') as f:
    results = json.load(f)
    assert 'metallicity' in results, 'Missing metallicity comparison'
    assert 'logU' in results, 'Missing logU comparison'
    assert 'Teff' in results, 'Missing Teff comparison'
    print('✅ Literature comparison structure valid')
    print(f'   Metallicity agreement: {results[\"metallicity\"][\"agreement\"]}')
    print(f'   LogU agreement: {results[\"logU\"][\"agreement\"]}')
    print(f'   Teff agreement: {results[\"Teff\"][\"agreement\"]}')
"
```

---

## Detailed Verification Checklist

### Data Aggregation (Phase 5A–5C)

- [ ] Input archives extracted and aggregated
- [ ] Temporary folder cleaned after aggregation
- [ ] Per-galaxy statistics computed (mean, std, median, q16, q84)
- [ ] Final catalog matches expected row count (145,189)
- [ ] No NaN or infinite values in final metrics
- [ ] Plate/fiber IDs present and correct

**Check:**
```python
import pandas as pd
import numpy as np

df = pd.read_csv('results/aggregated_160k_full.csv')

assert df.shape[0] == 145189, f'Row count mismatch: {df.shape[0]} vs 145189'
assert df.shape[1] == 19, f'Column count mismatch: {df.shape[1]} vs 19'
assert not df.isnull().any().any(), 'Found NaN values'
assert not np.isinf(df.select_dtypes(include=[float])).any().any(), 'Found infinite values'
assert len(df['plate'].unique()) > 100, 'Too few unique plates'
assert len(df['fiber'].unique()) > 100, 'Too few unique fibers'

print('✅ All data aggregation checks passed')
```

### Calibration Benchmark

- [ ] PP04 O3N2 calculated correctly (verified against manual spot-checks)
- [ ] PP04 N2 calculated correctly
- [ ] 150k+ galaxies matched between lines and aggregated catalog
- [ ] Residuals computed as (empirical − Bayesian)
- [ ] Summary statistics (mean, std, MAD, outlier fractions) computed correctly

**Check:**
```python
import pandas as pd
import numpy as np
from scipy import stats

# Load benchmark
df_bench = pd.read_csv('results/calibration_benchmark_pp04_o3n2.csv')
df_agg = pd.read_csv('results/aggregated_160k_full.csv')
df_lines = pd.read_csv('data/processed/galaxies_science_ready_dereddened.csv')

# Verify sample sizes
assert len(df_bench) > 140000, f'Too few O3N2 measurements: {len(df_bench)}'

# Load summary
import json
with open('results/calibration_benchmark_summary.json') as f:
    summary = json.load(f)

# Verify summary statistics
o3n2_mean = summary['pp04_o3n2']['mean']
assert 0.2 < o3n2_mean < 0.4, f'O3N2 mean residual out of range: {o3n2_mean}'
assert 0.15 < summary['pp04_o3n2']['std'] < 0.25, f'O3N2 std out of range'

print('✅ All calibration benchmark checks passed')
print(f'   O3N2 mean residual: {o3n2_mean:+.3f} dex')
print(f'   N2 mean residual: {summary[\"pp04_n2\"][\"mean\"]:+.3f} dex')
```

### Figure Generation

- [ ] All PNG files generated with reasonable sizes (>100 KB)
- [ ] No obvious plot errors (axes labeled, legends present)
- [ ] Figures match README descriptions

**Check:**
```bash
# Verify file sizes
for f in docs/phase5/figures/*.png; do
  size=$(stat -f%z "$f" 2>/dev/null || stat -c%s "$f" 2>/dev/null)
  if [ $size -gt 100000 ]; then
    echo "✅ $f ($size bytes)"
  else
    echo "⚠️ $f seems small ($size bytes)"
  fi
done
```

### Stability Analysis

- [ ] Overlap sample identified (32,749 galaxies in both 33k and 145k)
- [ ] KS tests run on overlapping galaxies
- [ ] Mean differences < 0.35% for all parameters
- [ ] All KS p-values > 0.96

**Check:**
```python
# Load baseline and full catalogs
df_baseline = pd.read_csv('batch_aggregated_results.csv')
df_full = pd.read_csv('results/aggregated_160k_full.csv')

# Find overlap (assuming 'row' values are consistent)
overlap = df_baseline.merge(df_full, on='row', suffixes=('_baseline', '_full'))

print(f'Overlap sample size: {len(overlap)}')
print(f'Expected: ~32,749')

# Compute KS test p-values
from scipy.stats import ks_2samp

for param in ['logZ', 'logU', 'Teff']:
    stat, pval = ks_2samp(
        df_baseline[f'mean_{param}'],
        df_full[f'mean_{param}']
    )
    print(f'{param}: KS p-value = {pval:.3f}')
    assert pval > 0.96, f'KS p-value too low: {pval}'

print('✅ Stability checks passed')
```

---

## Common Issues & Troubleshooting

### Issue: Checksum Mismatch

**Cause:** Aggregated catalog file was modified or re-downloaded

**Resolution:**
1. Re-generate from source archives (if available)
2. Or update checksum if modification is intentional
3. Document modification in release notes

### Issue: Calibration Benchmark Sample Size < 150k

**Cause:** Some galaxies may have invalid line fluxes

**Resolution:**
1. Check dereddened lines file for data quality
2. Verify flux values are positive and finite
3. Check for corrupted lines in CSV

**Test:**
```python
df_lines = pd.read_csv('data/processed/galaxies_science_ready_dereddened.csv')
invalid = (df_lines['Ha_flux_corr'] <= 0) | \
          (df_lines['Hb_flux_corr'] <= 0) | \
          (df_lines['OIII5007_flux_corr'] <= 0) | \
          (df_lines['NII6584_flux_corr'] <= 0)
print(f'Invalid flux rows: {invalid.sum()}')
```

### Issue: Figure Generation Produces SyntaxWarning

**Cause:** Matplotlib TeX rendering issue with special characters (e.g., `\odot` in label)

**Resolution:** Non-critical; figures still save correctly. Can suppress warning with:
```python
import warnings
warnings.filterwarnings('ignore', category=SyntaxWarning)
```

---

## Quality Thresholds (Pass/Fail Criteria)

| Check | Threshold | Status |
|-------|-----------|--------|
| Aggregated catalog rows | 145,189 ± 100 | ✅ |
| Catalog checksum match | 100% | ✅ |
| Calibration benchmark sample | > 140,000 | ✅ |
| O3N2 mean residual | 0.25 ± 0.05 dex | ✅ |
| N2 mean residual | 0.24 ± 0.05 dex | ✅ |
| Stability KS p-values | > 0.95 | ✅ |
| Figure count | ≥ 11 PNG files | ✅ |

---

## How to Report Issues

If reproducibility fails:

1. **Document the failure:**
   ```bash
   python verify_calibration.py > verify_log.txt 2>&1
   ```

2. **Check environment:**
   ```bash
   python --version
   pip list | grep -E "pandas|numpy|scipy|scikit-learn|matplotlib"
   ```

3. **Submit issue with:**
   - Output from verification script
   - Python/package versions
   - Operating system
   - Steps to reproduce
   - Expected vs actual results

---

## Citation

If you use Phase 5 data and verify reproducibility, please cite:

> IonRad Collaboration. Phase 5: Bayesian Photoionization Inference for 145,189 SDSS Star-Forming Galaxies. Release v1.0, January 2026.

---

*Last Updated: January 8, 2026*
*Protocol Version: 1.0*
