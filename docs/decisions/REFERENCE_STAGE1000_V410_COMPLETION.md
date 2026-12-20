# v4.1.0 representative 1000-object reference stage: completion record

Completed on 2026-10-09 (America/Sao_Paulo).

## Outcome

- Expected cases: 1000.
- Successful and sampler-valid cases: 1000.
- Failed or invalid cases: 0.
- Probability sample: 900 galaxies.
- Certainty-stress panel: 100 galaxies.
- Memory-bounded execution: one fresh child process per galaxy, three concurrent workers.
- Safe-run elapsed time for the remaining 856 cases: 86,123 s (23.9 h).

The 1000-object reference-stage gate passed. This authorizes prospective
validation of an accelerated inference method against these posteriors. It does
not authorize the full 168,211-object catalog.

## Formal gates

- Probability-panel success fraction: 1.000 (passed).
- All successful cases sampler-valid: yes (passed).
- Probability-panel posterior-predictive values within [0.01, 0.99]: 1.000 (passed).
- Fraction exceeding the 0.20 primary boundary-mass threshold:
  - `oh12`: 0.00333;
  - `logNO`: 0.00111;
  - `ebv`: 0.00889.
- All primary boundary exceedance fractions are below the allowed 0.10 (passed).

Sampler diagnostics across all 1000 cases:

- weighted ESS: minimum 2001.5, median 5794.7, maximum 9436.3;
- likelihood evaluations: minimum 14,500, median 22,500, maximum 37,500;
- posterior-predictive p-value: minimum 0.01538, median 0.58462, maximum 0.87692.

## Covariance warning audit

The safe-run stderr contained six NumPy warnings from posterior-predictive
replicate generation stating that a covariance was not symmetric
positive-semidefinite. These warnings occurred after posterior inference, in
the random replicate generator.

A separate read-only numerical audit reconstructed 64 covariances per galaxy
(64,000 total) from saved posterior samples. Results:

- non-finite matrices: 0;
- asymmetric matrices: 0;
- negative-eigenvalue matrices: 0;
- Cholesky failures: 0.

The warning is therefore attributed to the tolerance used by NumPy's validity
check for extremely ill-conditioned but positive-definite matrices. It does not
invalidate the fitted posteriors or the reference-stage gates.

## Scientific scope retained

- Population-reportable primary parameters: `oh12`, `logNO`, `ebv`.
- Inferred but not population-reportable: `logU`, `lognH`.
- Latent/nuisance quantities not reported as galaxy physics:
  `source_logAgeYr`, `stellar_logZ_absolute`, `delta_logSII`,
  `log_flux_scale`.

## Reproducible products

- `runs/ionrad_v3_20260910/observation_model_v410/reference_stage1000/reference_stage1000_summary_v410.json`
- `runs/ionrad_v3_20260910/observation_model_v410/reference_stage1000/reference_stage1000_rows_v410.csv`
- `runs/ionrad_v3_20260910/observation_model_v410/reference_stage1000/reference_stage1000_covariance_audit_v410.json`
- `src/audit_reference_covariance_v410.py`

## Next gate

Develop and prospectively validate a computationally accelerated inference
method against these 1000 high-fidelity posterior references. The full survey
run must remain blocked until accuracy, uncertainty calibration, boundary
behavior, and failure detection pass their frozen criteria.
