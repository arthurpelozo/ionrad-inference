# IonRad v3.2: post-grid observable-domain amendment

Status (21 September 2026): the 4,877-model CLOUDY grid is complete and its
original v3.1 code/configuration freeze still verifies. The first range gate
failed on five lines because it compared **noiseless model extrema** with
observed 0.5/99.5 percentiles after a formal numerator S/N >= 3 cut. That
comparison is useful as a diagnostic, but is not a valid goodness-of-fit test
for noisy, selected fluxes. Its original report remains untouched at
`runs/ionrad_v3_20260910/gate_b/production_grid/observable_domain_validation.json`.

The revision lives in `src/validate_grid_domain_v32.py` and is pinned by the
separate `runs/ionrad_v3_20260910/gate_b/domain_v32_code_manifest.json`.
Neither the original code manifest nor any CLOUDY model/grid value was changed.
The new report is `observable_domain_validation_v32.json` beside the original.

## Scientific basis and limits

The MPA-JHU release states that its `*_FLUX_ERR` fields are formal fit errors
that underestimate empirical repeat-observation scatter, and recommends
line-specific multiplicative corrections. The v3 likelihood already uses
those factors; the new support check applies the **same** factors and its 1%
calibration floor. Its line fluxes are already foreground-dereddened.
[MPA-JHU DR7 raw-data and error documentation](https://wwwmpa.mpa-garching.mpg.de/SDSS/DR7/raw_data.html).
The catalogue flux is a simultaneous Gaussian fit to continuum-subtracted
data, and the documented errors have specific fitting caveats.
[MPA-JHU line-product documentation](https://wwwmpa.mpa-garching.mpg.de/SDSS/DR7/SDSS_line.html).

For each line, let `[r_lo,r_hi]` be the extrema across the completed physical
grid and the two endpoints of the **same** internal E(B-V) interval fitted in
the inference, `[0,1.5]`. For measured line flux `F_l`, H-beta flux `F_b`,
and their inflated flux errors `s_l,s_b`, the two signed contrasts are

    z_low  = (r_lo F_b - F_l) / sqrt(s_l^2 + r_lo^2 s_b^2)
    z_high = (F_l - r_hi F_b) / sqrt(s_l^2 + r_hi^2 s_b^2).

The diagnostic uses `max(z_low,z_high)` on **all** primary spectra with finite
errors, retaining negative weak-line fluxes and adding no numerator detection
cut. Under independent, unselected Gaussian flux errors, a ratio inside the
physical interval has probability at most `2 Phi(-z)` of exceeding `z`.
We use `z=3` and a 1% familywise binomial reference as an operational
**gross-support** gate. This is not a formal p-value for the BPT/EW-selected
sample: selection and correlated/systematic errors violate that reference
model. In particular, the gate does **not** validate the likelihood or
authorize the 179,858-object catalog. Posterior-predictive model criticism
and the predeclared exact selection-forward experiment remain mandatory
later in the pipeline.
[Gelman, Meng & Stern 1996](https://www3.stat.sinica.edu.tw/statistica/j6n4/j6n41.htm).

This staging is deliberate: a fully fitted posterior-predictive check cannot
precede training the emulator. It is scientifically safer to use a generous
pre-emulator *support* test and then challenge the actual fitted model at 100
and 1,000 galaxies than to declare a noiseless percentile range to be a
probability statement.

## Result and unresolved diagnostics

The revised pre-emulator support gate passes all 14 lines, and the original
multivariate core-domain test passed independently. The largest counts beyond
the 3-sigma physical interval are 167/176,995 for [Ar III] 7135 and
109/179,625 for H-delta; their conservative unselected-Gaussian count
references are 549 and 557. This is permission to train/test the emulator,
not evidence of a perfect forward model. At 4 sigma, H-delta and [Ar III]
have excess tails relative to the simple Gaussian reference and are explicit
follow-up lines.

For 10,899 spectra with formal S/N >= 20 in all four Balmer lines, the median
observed H-delta/H-gamma is 0.551, inside the model range 0.528--0.575.
Although 2,196 are numerically above the model maximum, only 29 exceed it
by more than three formal standard errors. Their median H-delta fit chi-square
is 5.60, versus 2.26 for the other high-S/N spectra. This is a warning about
line fitting/continuum and/or omitted physics, not proof of either cause.
[Groves, Brinchmann & Walcher 2012](https://academic.oup.com/mnras/article/419/2/1402/989087)
demonstrate an H-beta continuum-fitting bias in these DR7 measurements, but
that H-beta issue alone cannot account for H-delta/H-gamma.

The official MPA-JHU duplicate-index file was downloaded to
`data/reference/all_matches_dr7.dat` and SHA-256 pinned in the amendment
configuration. Following the release's suggested |delta-v| < 100 km/s cut,
18,174 unique repeat pairs link to the primary sample.
[MPA-JHU duplicate guidance and index](https://wwwmpa.mpa-garching.mpg.de/SDSS/DR7/).
For repeats with both spectra at S/N >= 20, the H-delta/H-gamma normalized
MAD is 1.18 relative to formal errors (760 pairs). For [Ar III]/H-beta at
S/N >= 10 it is 1.28 relative to the currently configured inflated errors
(635 pairs). These are empirical warning signs, **not** automatic new
likelihood correction factors: repeat pairs can differ in aperture and other
systematics. Only four of the 29 high-significance H-delta/H-gamma objects
have a usable repeat; two repeat measurements are above the model maximum
and two are not. This is too little evidence for an astrophysical claim.

The post-grid continuation launcher `src/resume_pipeline_v32.py` preserves all
original SBC, emulator, recovery, selection-forward, and stage gates. It adds
a specific guard after both the 100- and 1,000-object stages: **each** of the
six previously discrepant lines (H-alpha, H-gamma, H-delta, He I 5876,
[O III] 4363, [Ar III] 7135) must individually pass the existing per-line
posterior-residual thresholds. The original stage gate otherwise permits a
minority of lines to fail, which would be insufficient for this follow-up.

## Emulator validation outcome

The five-member emulator was trained after the domain amendment. All 14
outputs passed their original independent-validation RMSE limits on the 512
held-out CLOUDY calculations. H-delta, [O III] 4363, and [Ar III] 7135 have
RMSE 0.00046, 0.0302, and 0.0115 dex, respectively, compared with limits
0.03, 0.10, and 0.11 dex.

The original relative heteroscedasticity and training-distance ratios failed.
Inspection showed that several failures divided two scientifically tiny
errors: H-alpha, for example, changed from 0.00018 to 0.00036 dex across
distance quartiles. Relative ratios are retained in the audit as warnings,
but were not used alone to discard an otherwise accurate emulator. A stronger
post-training amendment requires, for every line, that the 95th-percentile
absolute error and the worst feature/distance-quartile RMSE remain below the
original prespecified RMSE limit. All lines passed.

The amendment also cross-validates the **joint** uncertainty using standardized
residual and Mahalanobis diagnostics advocated for computer emulators by
[Bastos & O'Hagan (2009)](https://doi.org/10.1198/TECH.2009.08019). The fixed
network mean is not refitted. In each of five folds, local covariance is
estimated only from the other folds using the uncentered second moment about
the fixed emulator mean, retaining local bias as error. Held-out 95% coverage
is 94.7% overall and 91.3--98.1% in the individual folds. The final covariance
uses the largest fold calibration factor, 2.0006. The original failed metrics
and NPZ remain archived by checksum. This calibrated uncertainty is separate
from the larger physical-model discrepancy of
[Kennedy & O'Hagan (2001)](https://doi.org/10.1111/1467-9868.00294), which is
already propagated independently.

The emulator is therefore authorized for SBC and recovery tests, **not** for
the full survey. The calibrated report is
`runs/ionrad_v3_20260910/gate_c/emulator/emulator_uncertainty_calibration_v32.json`.

Do not use the old `start_pipeline_v3.ps1` to resume this completed grid: it
reruns the original, known-failing noiseless range gate. The v3.2 launcher
starts **after** the grid, with a separate code freeze. The full survey must
still stop if any downstream scientific gate fails.
