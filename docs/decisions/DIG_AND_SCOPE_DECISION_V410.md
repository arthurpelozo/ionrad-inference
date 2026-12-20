# IonRad v4.1.0: DIG diagnosis and reporting-scope decision

Date: 7 October 2026

## Result

The frozen v4.0.6 recovery completed 118/118 cases, with 117 successful and
sampler-valid posteriors.  The predeclared per-parameter gates passed for
12+log(O/H), log(N/O), and E(B-V), but failed for log U under a 40 per cent DIG
mixture.  Density also remained model-dependent.

The DIG failure was investigated rather than hidden or repaired by relaxing a
threshold.  A coherent H II+DIG nuisance was tested both alongside and instead
of the empirical common-[S II] amplitude.  The full exact-posterior comparison
completed 16/16 fits.  Neither candidate identified the true DIG fraction or
restored reliable log-U inference.  The better candidate still had a median
absolute log-U bias of 0.423 dex and only 2/4 95 per cent intervals covered the
truth for fDIG=0.40.

Importance reweighting to a broader half-normal prior and to a uniform prior on
[0, 0.5] did not resolve the problem.  Under the uniform prior the median
absolute log-U bias was still 0.343 dex and coverage was 3/4.  The failure is
therefore an identifiability limitation of integrated optical spectra under the
tested one-zone/DIG ambiguity, not merely a restrictive prior.

## Frozen scientific direction

The production likelihood remains v4.0.6.  Adding an unidentifiable fDIG
parameter would increase cost and prior dependence without repairing the
scientific quantity of interest.

The reportable primary quantities are now:

- gas-phase 12+log(O/H);
- log(N/O);
- E(B-V).

log U and log nH remain necessary latent coordinates of the forward model but
are not authorized as population catalog measurements.  Consequently, the
O/H-log U relation is not a primary result of this version.  BPASS generator
coordinates, the [S II] discrepancy amplitude, fDIG, and unconditional
hardness distributions are also not physical catalog outputs.

This is a narrowing of the claim after a failed diagnostic, not a relaxation of
any numerical gate.  The completed synthetic recovery already contains
prospectively declared, parameter-specific thresholds for O/H, N/O, and
E(B-V); all three passed unchanged.

## Next computation

The representative 1,000-object design may proceed with high-fidelity v4.0.6
posteriors for the narrowed chemistry/attenuation scope.  It contains 100
certainty-selected stress objects and a 900-object simple random probability
sample.  Only the latter supports population summaries.  The full 168,211
target catalog remains blocked until an accelerated posterior approximation is
validated against this reference set.

