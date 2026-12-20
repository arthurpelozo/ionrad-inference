# IonRad v4.0.3 exact stage-100 decision

Date: 2026-10-03

Update: a separate diagnostic-only 120k ceiling extension was started on the 11
sampler-invalid cases. It does not alter the frozen v4.0.3 verdict. Its design
and literature basis are documented in `MCMC_CEILING_DIAGNOSTIC_V404.md`.

## Executive decision

The frozen exact stage-100 run is complete, but it did **not** pass the
predeclared gate. All 100 targets finished without a software failure; 89 were
sampler-valid and 11 were invalid. The required validity was 90%. The threshold
has not been relaxed, no target has been reclassified, and no failed target has
been rerun selectively.

The current run therefore does **not** authorize an exact stage-1000 posterior
run or a publication catalog. The completed 1000-object MAP analysis remains
useful for explicitly exploratory conference results, with no posterior
uncertainties, no population hardness claim, and no selection-corrected causal
interpretation.

Canonical machine-readable result:
`runs/ionrad_v3_20260910/gate_f/exact_stage100_v403/exact_stage100_summary_v403.json`.

## What completed successfully

- 100/100 exact targets completed; there were no crashes and no missing cases.
- Two independent ensembles were run for every target with the frozen
  differential-evolution mixture and a ceiling of 70,000 steps.
- The median exact case time was 249.84 s and the aggregate compute time was
  21.75 CPU-hours.
- Eight stressed regimes achieved 100% sampler validity, including high-S/N
  [O III] 4363, He I 5876, [Ar III] 7135, [Ne III] 3869, [O I] 6300, high
  Balmer decrement, low [S II] ratio, and multivariate observable extremes.
- Among sampler-valid cases, the median absolute difference between the MAP and
  exact posterior median was 0.026 dex for O/H, 0.038 dex for log U, 0.031 dex
  for log(N/O), and 0.022 mag for E(B-V). This supports MAP as a useful rapid
  triage statistic, not as a replacement for a posterior.
- The median reduced posterior-predictive quadratic was 1.438, below the frozen
  ceiling of 3.0, and the high-boundary fraction was 0.090, below its ceiling
  of 0.10.

## Why the gate failed

### Numerical validity

Eleven targets failed the sampler validity definition. Every one had at least
one ensemble that did not accumulate the required 50 post-burn autocorrelation
times before the 70,000-step ceiling. Ten failures were convergence-only. One
extreme-negative-line target also disagreed between independent restarts by
3.37 posterior-width units, indicating a genuinely unresolved mode.

The invalid cases were not uniformly distributed:

- EW(H-alpha) near 14 A: 3/8 valid;
- BPT near the Kauffmann boundary: 6/8 valid;
- primary-line S/N near 5: 6/8 valid;
- high [S II] doublet ratio: 7/8 valid;
- extreme negative weak-line S/N: 7/8 valid.

This concentration is scientifically meaningful. The most difficult posterior
geometry occurs where DIG contamination, boundary classification, low
information content, or incompatible weak-line measurements are most likely.

### Posterior-predictive adequacy

The frozen posterior-predictive criterion also failed. Of the 89 sampler-valid
targets, 22 (24.7%) had a p-value below 0.01, compared with the predeclared
maximum extreme fraction of 10%. All seven sampler-valid targets deliberately
selected for extreme negative weak-line S/N reached the minimum possible p-value
(1/129). These chains converged, but the fitted spectrum was not plausible under
the model and error description. They must not be called scientifically valid.

The fitted-line residual gate also failed. The clearest median offsets were
[O II] 3727 sum (-0.831 sigma), [S II] 6717 (+0.875 sigma), and [S II] 6731
(+0.701 sigma). He I and several other lines showed strong residual trends with
observable context in this deliberately stressed panel. H-delta and [O I] were
correctly kept outside this fitted-line gate because v4.0.3 uses them only as
diagnostics.

The stress panel is intentionally not population-representative, so its 24.7%
failure fraction is not an estimate for the whole SDSS sample. It is still a
valid failure of the frozen robustness test and cannot be ignored.

## Scientific interpretation retained from the project

The most defensible inferential targets remain:

- primary: 12+log(O/H), log U, log(N/O), and E(B-V);
- model-dependent diagnostic: the single-zone equivalent log n_H;
- conditional-posterior outputs only: h_He, h_O+, h_Ne+, and h_He+;
- not reported as physical measurements: BPASS age, BPASS stellar metallicity,
  and flux normalization.

The 1000-object exploratory MAP run completed successfully and can show
pipeline behavior and preliminary selected-sample structure. Its design-weighted
MAP association between O/H and U (Spearman 0.776) is descriptive only: it is
not yet selection-forward corrected and is not a population posterior result.
In addition, 27.8% of the probability-panel O/H MAP estimates lie near a prior
boundary, so the apparent O/H distribution cannot be presented as a final
measurement.

Direct observables add useful, model-light conference material. High-confidence
fractions in the exploratory 1000 were 93.2% for the [S II] density-sensitive
ratio, 87.5% for O32, 86.8% for N2O2, 65.1% for [O I]/H-alpha, and 46.7% for
He I/H-beta. Only 9.7% had high-confidence Ne3O2 and 5.7% had high-confidence
[O III] 4363 temperature information. These are detection/diagnostic results,
not additional inferred galaxy parameters.

## Conference-safe claims for 4 October

It is scientifically safe to report that:

1. the project rebuilt the likelihood in observed flux space, propagating
   measurement, emulator, structural, and calibration uncertainty;
2. N/O is independent, density is no longer fixed, and ionizing spectral shape
   is represented by BPASS-derived hardness information rather than a literal
   single-star temperature;
3. same-family and out-of-family validation supports O/H, U, N/O, and E(B-V)
   more strongly than density or universal hardness reporting;
4. a 1000-object exploratory MAP sample completed and exposes candidate
   population structure;
5. the exact adversarial validation found remaining sampler and spectral-fit
   failures, preventing false precision and blocking premature catalog release.

Do not present the current MAP distributions as the final SDSS catalog, the
O/H-U association as causal or selection-corrected, log n_H as a robust physical
density distribution, or hardness as a universally measured population
quantity.

## Correct next development path

No publication run should start from the current state. A selective rerun cannot
rescue the frozen gate and cannot solve the posterior-predictive or line-residual
failures. The separate v4.0.4 ceiling experiment was therefore treated only as
a computational sensitivity test for designing the next prospectively frozen
runtime. It was stopped before any case completed once the frozen tau
trajectories established that 120k would not resolve most difficult cases. A
controlled emcee/Nautilus/dynesty comparison now replaces indiscriminate chain
lengthening; see `SAMPLER_BENCHMARK_V404.md`.

After the conference, the efficient rigorous path is:

1. define an observation-quality policy before seeing new validation outcomes,
   using catalog flags/repeat-observation consistency rather than goodness of fit
   to exclude corrupted extreme-negative measurements;
2. perform targeted line ablations for [O II], the [S II] doublet, and He I to
   quantify how much each residual pattern moves O/H, U, N/O, and E(B-V);
3. decide physically whether [S II] and He I require a low-rank DIG/abundance/
   absorption discrepancy component or should become posterior-predictive
   diagnostics rather than primary constraints;
4. replace the difficult continuous source-coordinate posterior geometry with a
   sampler/parameterization that explicitly handles the BPASS manifold and
   multimodality, then validate it rather than merely lengthening the same chain;
5. freeze a new version and test it on a new, independent adversarial panel plus
   a preregistered probability sample; only then authorize a larger exact or
   accelerated catalog run.

This outcome is not a null scientific result. It demonstrates exactly where a
standard apparently converged photoionization inference would have produced
overconfident catalog values, which is central to the project's validation-first
contribution.
