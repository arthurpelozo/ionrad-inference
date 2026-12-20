# Accelerated-inference decision through v4.1.7

Date: 2026-10-09

## Outcome

The 168,211-object accelerated catalog is **not authorized**.  This is a
scientific validation result, not a software failure.  The exact v4.1.0
reference posteriors remain the authoritative analysis product.

The final 200-object holdout was opened once, under the prospectively frozen
v4.1.7 scope, for `logNO` and `ebv` only.  `oh12` was not extracted or
evaluated from the holdout records.  N/O passed every frozen final gate.
E(B-V) passed every probability-panel gate but missed the stress-panel p90
criterion: 0.1287 mag versus the frozen 0.1200 mag limit.  Because the
protocol required all retained parameters to pass, no full-catalog output was
authorized.  The OOD fraction (1.11%) and runtime (0.00116 s per object) both
passed.

## Development sequence

All experiments used the same deterministic 800-development/200-final split.
The final holdout remained sealed through v4.1.6.

1. **v4.1.1 — direct forest:** failed posterior-summary accuracy, especially
   O/H tails.
2. **v4.1.2 — physical diagnostics plus ordered target encoding:** N/O and
   E(B-V) passed all development gates.  Typical O/H accuracy passed, but O/H
   probability and stress tails failed.
3. **v4.1.3 — spectrum plus physical MAP:** improved the O/H probability p90
   error from 0.253 to 0.229 dex, still above 0.150 dex.  A fast MAP engine was
   therefore not pursued.
4. **v4.1.4 — explicit low/high-O/H branches:** improved that p90 error to
   0.216 dex but recovered only 56% of the high-O/H branch and failed the
   unchanged gates.
5. **v4.1.5.1 — generator equivalence:** the prospective prior-predictive
   generator reproduced v4.1.0 means and covariances to machine relative
   precision and passed moment checks.
6. **v4.1.6 — simulator-trained quantile pilot:** 25,600 simulations did not
   close the amortization gap.  O/H bias was +0.084 dex and interval widths
   were 2.13 times the exact-posterior widths.  Scaling this method was not
   justified.
7. **v4.1.7 — narrowed one-time final validation:** N/O passed; E(B-V) failed
   the stress gate by 0.0087 mag.  No threshold was relaxed after inspection.

## Why exact fallback is not the solution

An oracle calculation showed that at least about 20% of development objects
would need exact fallback for the combined O/H tail gates to pass.  At the
observed median exact-posterior runtime of 287 s per object, this would require
roughly 33,600 exact fits for the full selected catalog and would defeat the
purpose of acceleration.

## Scientific path retained

- Use the 900-object probability panel, with its frozen design weights, for
  population inference from exact posteriors.
- Use the 100-object stress panel only for diagnostics and robustness.
- Report `oh12`, `logNO`, and `ebv` only within the frozen v4.1.0 scope.
- Do not publish an approximate 168,211-object posterior catalog from the
  current accelerator.
- Preserve `logU`, `lognH`, and the four hardness ratios as conditional or
  diagnostic quantities until their existing recovery/robustness failures are
  resolved.

## Authoritative artifacts

- Reference completion: `REFERENCE_STAGE1000_V410_COMPLETION.md`
- v4.1.2 development result:
  `runs/ionrad_v3_20260910/accelerated_v412/development_benchmark_v412.json`
- MAP-assisted ceiling:
  `runs/ionrad_v3_20260910/accelerated_v413/development_benchmark_v413.json`
- Branch-aware result:
  `runs/ionrad_v3_20260910/accelerated_v414/development_benchmark_v414.json`
- Corrected generator audit:
  `runs/ionrad_v3_20260910/sbi_v4151/generator_equivalence_audit_v4151.json`
- SBI pilot:
  `runs/ionrad_v3_20260910/sbi_v416/development_benchmark_v416.json`
- One-time narrowed final validation:
  `runs/ionrad_v3_20260910/accelerated_v417/final_validation_v417.json`
