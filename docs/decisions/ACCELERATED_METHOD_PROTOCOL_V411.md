# IonRad v4.1.1 accelerated-method protocol

The 1,000 v4.1.0 high-fidelity posteriors are the frozen reference standard.
The accelerated method is a posterior-summary surrogate, not a replacement
physical model: it maps the same measured fluxes, errors, and missingness to
the five reference posterior quantiles of `oh12`, `logNO`, and `ebv`.

## Prospective separation

- 800 cases are assigned to development.
- 200 cases are assigned to a final holdout.
- Both panels are stratified: development has 720 probability and 80 stress
  cases; the final holdout has 180 probability and 20 stress cases.
- Assignment uses SHA-256 ordering of the frozen physical-target identifier.
- Model choice uses five-fold out-of-fold predictions inside development.
- Final-holdout posterior targets cannot be read unless the selected method
  first passes all frozen development gates.
- The final holdout is evaluated once. A failure cannot be repaired by changing
  thresholds or repeatedly selecting on that holdout.

## Input representation

Every flux and error is normalized by measured H-beta. Signed transformations
retain negative weak-line fluxes instead of treating them as missing or taking
their logarithm. Relative errors, signal-to-noise values, validity masks, and a
small set of explicit diagnostic ratios are included. This is a computational
representation only; the authoritative reference posterior still uses the
raw-flux likelihood and its full covariance.

## Validation target

For each reportable parameter, the surrogate must reproduce the reference
2.5, 16, 50, 84, and 97.5 per cent posterior quantiles. Gates cover median
bias, typical and tail median error, interval-endpoint error, 68 per cent
interval overlap and width, rank preservation, stress-panel behavior,
out-of-domain detection, monotonic quantiles, finite output, and runtime.

The limits are fractions of the already-frozen physical robustness tolerances:
0.20 dex for O/H, 0.25 dex for N/O, and 0.12 mag for E(B-V). They are fixed in
`config/accelerated_validation_v411.yaml` before training.

## Scientific authorization

Passing development permits one final-holdout evaluation. Passing the final
holdout permits a full-catalog run only for `oh12`, `logNO`, and `ebv`, with
out-of-domain flags retained. It does not change the v4.1.0 decision for
`logU`, `lognH`, source coordinates, hardness, or nuisance parameters.

The design follows the general logic of amortized/simulation-based inference
and non-parametric conditional-quantile estimation, while validation remains
empirical against IonRad's exact held-out posteriors.
