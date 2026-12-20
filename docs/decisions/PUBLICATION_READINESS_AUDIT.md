# IonRad publication-readiness and rerun decision

> **V3 resolution (13 September 2026): this audit remains the forensic record
> for the withdrawn run, not the status of the active analysis.** Its required
> end-to-end reconstruction has now been implemented. The official raw table was
> rebuilt with complete plate--MJD--fiber identity; the v3 model uses two BPASS
> photon-hardness coordinates, independently generated stellar metallicity,
> fixed-realized-gas-abundance depletion, a raw-flux likelihood, local correlated
> emulator uncertainty, and pilot-derived structural discrepancy. All 160
> matched Cloudy C25.00 pilots succeeded and the scientific summary reports
> `ready_for_production: true`.
>
> This is a **GO for the user-initiated fail-closed pipeline**, not a GO to
> publish galaxy results. The 4,877-model production grid, emulator, recovery
> experiments, and 100/1,000/10,000/full galaxy stages are still unstarted and
> remain mandatory. The old 145,189-row result is still invalid. Current
> scientific decisions are in `MODEL_ASSUMPTIONS_LITERATURE_REVIEW.md`; launch
> instructions are in `RUN_NEW_ANALYSIS.md`.

**Audit date:** 25 August 2026  
**Scope:** `IonRad_Inference_Paper.tex`, `IonRad_PhD_Revision.md`, the attached
diagnostic, project documentation, the processed SDSS table, the 396-row training
grid, saved emulator artifacts, inference and aggregation code, four posterior
archives, the released aggregate catalog, and manuscript-figure scripts.

## Decision

**Do not submit the current manuscript or release the current 145,189-row catalog
as scientific results. A new end-to-end inference is required.** This is not a case
where the existing galaxy posteriors can be retained while only the paper is edited.
The forward model, likelihood, sampling diagnostics, sample construction, catalog
identifiers, and validation layer all contain problems that can change the inferred
parameters and their uncertainties.

The correct sequence is:

1. rebuild and independently validate the CLOUDY grid;
2. retrain and validate the emulator in physical units;
3. replace the independent-ratio likelihood with a covariance-aware or flux-space
   likelihood;
4. pass synthetic recovery and posterior-predictive tests;
5. run a representative sensitivity sample;
6. only then rerun the full SDSS working sample.

## Result-invalidating findings

### 1. The production training grid has no reproducible CLOUDY provenance

- `data/processed/refined_grid_final.csv` contains exactly 396 rows arranged as a
  Cartesian grid: 9 values of `logZ` in `[-1.5, 0.0]`, 11 values of `logU` in
  `[-4.0, -2.0]`, and 4 values of `Teff` in `[35000, 50000]` K. Thus the current
  manuscript's `9 x 11 x 4 = 396` arithmetic is correct.
- The repository contains only 63 nominal production CLOUDY inputs, all at
  `Teff=40000` K, and only 57 corresponding `.lines` files. The inspected outputs
  are CLOUDY 25.00 parser failures caused by `save lines array` lacking a quoted
  output filename. They are not the source of the 396-row grid.
- The 396-row CSV has no model identifier, CLOUDY version, input/output checksum,
  convergence flag, density, geometry, stopping state, or source-file path. Its
  derivation cannot be reconstructed from the checked-in files.
- Several target relations are exact by construction across all 396 rows:
  `[O III]4363/[O III]5007 = 0.01`, `[O III]5007/[O III]4959` is fixed,
  `[N II]6584/[N II]6548` is fixed, and `Hdelta/Hbeta - Hgamma/Hbeta` is fixed.
  Fixed branching ratios should not be counted as independent constraints, and a
  constant auroral ratio contains no temperature information.

**Consequence:** the saved emulator cannot be treated as a surrogate for a verified
CLOUDY grid. The grid must be regenerated before any galaxy is reinferred.

### 2. The claimed BPT coverage is false for the actual training artifact

Using the observed columns `log_NII_Ha` and `log_OIII_Hb` in the 200,974-row SDSS
working table:

- the refined-grid BPT range is
  `log([N II]/Halpha) = [-2.158, -1.865]` and
  `log([O III]/Hbeta) = [-1.069, -0.481]`;
- **0 of 200,974 galaxies** fall inside even the two-dimensional bounding rectangle;
- **0 of 200,974 galaxies** fall inside the convex hull.

The 99.2% claim is not produced by the actual grid. The manuscript-figure script
loads neither observed BPT coordinates nor the refined grid. When expected columns
are absent, it synthesizes both the gray galaxy coordinates from inferred parameters
and red grid coordinates from hand-written linear formulas. Figure 1 is therefore
not an observational coverage plot and must be discarded.

### 3. The actual emulator differs from the manuscript and its stored errors have
the wrong units

The saved model is a scikit-learn `MLPRegressor` with hidden layers `(64, 64)`, 15
outputs, 5,391 fitted parameters, ReLU activation, and early stopping. It is not the
Keras `3-64-64-32-15` network with batch normalization, dropout, and L2 regularization
described in the paper.

The outer split is 85/15 (336/60 rows); another 15% of the 336-row training fold is
used internally for early stopping, leaving approximately 285 rows for fitting. The
input and output scalers are fitted to the entire grid before the split, which leaks
test-set information.

Most importantly, `emulator_train.py` calculates RMSE in standardized target units
and stores it as `sigma_emu`; inference then treats these values as dex. Re-evaluating
the saved model on the reproducible held-out indices gives, for example:

| Ratio | stored `sigma_emu` | held-out RMSE in dex |
|---|---:|---:|
| `[O III]5007/Hbeta` | 0.198 | 0.028 |
| `[N II]6584/Halpha` | 0.323 | 0.019 |
| `[S II]6717/Halpha` | 0.221 | 0.019 |
| `[O II]3727/Hbeta` | 0.461 | 0.596 |
| `Hdelta/Hbeta` | 1.113 | 0.024 |

Held-out residuals are also strongly correlated; the largest absolute cross-output
correlation is 0.998. Adding independent scalar RMSE values in quadrature does not
represent this discrepancy structure.

**Consequence:** both the posterior weighting and the emulator-validation table must
be regenerated.

### 4. The production likelihood did not use censored data

The full-batch launcher calls `infer_continuous.py` without
`--use-censored-likelihood`. The archived production run therefore used the legacy
independent Gaussian ratio likelihood, despite the abstract and conclusions claiming
formal upper-limit treatment.

The optional censored path is not suitable for publication as written:

- non-positive fluxes are clipped to `1e-30` before conversion to log ratios;
- low-S/N measured fluxes are used as the limit rather than a documented `3 sigma`
  flux limit;
- the sigma filter is applied before censoring, so many non-detections are removed;
- ratios that share Halpha, Hbeta, [O III]5007, or [O III]4363 are treated as
  independent;
- duplicated atomic information is counted repeatedly (for example both members of
  fixed doublets and two ratios containing the same auroral numerator).

For the 200,974-row input, [O III]4363 has `S/N >= 3` in 5,659 objects (2.816%), while
97.184% have `S/N < 3`. Under the production sigma filters, an auroral ratio is kept
for about 16.9% of rows, including many positive but sub-threshold measurements, and
is treated as a Gaussian detection. This is neither the claimed detection sample nor
the claimed censored-data analysis.

### 5. The priors and MCMC accounting in the manuscript are not the production setup

The production code uses uniform bounds
`logZ in [-1.5,0.0]`, `logU in [-4.0,-2.0]`, and
`Teff in [35000,50000]` K. It does not implement the manuscript's Gaussian
`Teff ~ N(42000,5000^2)` prior.

The archived standard chain length is explained by 32 walkers, 1,200 steps, and a
200-step burn-in:

`32 x (1200 - 200) = 32,000` flattened states per galaxy.

It is not 32,000 steps with a 6,000-step burn-in, and 32,000 correlated states are not
32,000 effective samples. The catalog contains 144,358 rows with 32,000 states, 830
with 4,800 states, one malformed 11,130-state row, and no saved per-object convergence
diagnostics.

No code in the production/aggregation path computes Gelman--Rubin statistics,
integrated autocorrelation times, effective sample sizes, or the stated rejection
criteria. In any case, Gelman--Rubin cannot be computed by treating interacting
walkers in one `emcee` ensemble as independent chains.

### 6. The 145,189-row catalog is a partial archive union, not a quality-selected
sample

The four archives contain 32,596, 35,170, 40,788, and 36,947 posterior files. After
concatenation and row de-duplication, the union has 145,189 row indices. The finalizer
does not apply convergence, goodness-of-fit, physical-bound, or effective-sample-size
cuts.

The row coverage is strongly ordered and incomplete:

- most retained rows are among input rows 0--154,221;
- only 103 retained rows are above input row 175,000;
- no retained row is above 185,901 although the input has 200,974 rows;
- 40,713 row indices are missing even between 0 and the maximum retained index.

This is consistent with interrupted/partial batch processing, not a scientifically
defined 72.2% acceptance rate. It also means that population distributions inherit
the input ordering and cannot be called representative of the full working sample.

### 7. Catalog identifiers and PP04 join counts are invalid

`add_plate_fiber_to_catalog.py` assigns identifiers using the first 145,189 rows of
the observation table rather than looking up each stored `row` index. Only 31 of
145,189 plate/fiber pairs (0.021%) match the correct input row.

The PP04 benchmark then joins on non-unique `plate-fiber` identifiers without MJD.
This produces many-to-many duplication and an impossible matched sample of 150,392,
larger than the aggregate catalog. A correct row-wise calculation on the current
partial union has 145,188 finite objects. Even after the join is repaired, PP04 minus
IonRad is only a comparison between two model/calibration scales, not validation of
IonRad as truth.

### 8. Posterior-predictive fit is catastrophically poor

Using each retained row's posterior-mean parameters, the saved emulator, the exact
observation row, the production line-selection thresholds, and the production
`sigma_emu` values gives median observed-minus-predicted residuals of:

| Ratio | Median residual (dex) |
|---|---:|
| `[N II]6584/Halpha` | +1.503 |
| `[S II]6717/Halpha` | +1.287 |
| `[O II]3727/Hbeta` | +0.795 |
| `[O III]5007/Hbeta` | +0.447 |
| `[O III]4363/Hbeta` | +1.443 |

The approximate reduced-chi-square distribution has a median of 28.5; every retained
object exceeds 10. These values are sufficient by themselves to reject the current
forward model for the observed sample.

### 9. The external validation claims do not survive source checking

- Smith, Norris & Crowther (2002, MNRAS 337, 1309) is a grid of stellar-atmosphere
  ionizing fluxes and young-population models, not an observational measurement of
  `Teff = 38000 +/- 5000 K` for SDSS H II galaxies.
- The bibliography's Perez-Montero et al. (2014), A&A 566, A125 reference points to a
  paper about Rigel's stellar wind. The relevant abundance work is E. Perez-Montero
  (2014), MNRAS 441, 2663--2675, which uses 550 compiled nebulae and photoionization
  models; it is not a 38,403-object independent SDSS cross-match.
- IZI already performs joint Bayesian inference of metallicity and ionization
  parameter, accepts arbitrary strong-line sets, and incorporates upper limits. The
  defensible novelty is emulator acceleration, survey-scale execution, and a tested
  hardness extension--not Bayesian `Z-U` inference or censoring by themselves.

## What can and cannot be retained

### Retain after verification

- the scientific motivation and general emulator-accelerated Bayesian architecture;
- the original SDSS/MPA-JHU source files, provided the sample is rebuilt with stable
  spectrum identifiers including plate, MJD, and fiber;
- the 48-model pilot grid as a development artifact only, after checking its raw
  inputs/outputs and unit metadata;
- the standard PP04 formula implementation;
- the idea of publishing per-object posteriors and model-conditional limitations.

### Do not retain as scientific results

- the 145,189-object sample count or catalog;
- all reported `Z`, `U`, and `Teff` population means, dispersions, and correlations;
- the 58 extremely metal-poor candidates;
- the PP04 offset and `U`-aware correction as a truth-calibrated result;
- all current manuscript figures;
- the claimed 99.2% grid coverage, 28.4% convergence rejection, independent-batch
  validation, external `Teff/logU` validation, runtime, or effective-sample counts.

## Required reconstruction and rerun protocol

### Gate A -- data and sample ledger

1. Rebuild from the 927,552-row MPA-JHU DR7 ordering with plate--MJD--fiber retained.
2. Record each sequential cut in a machine-readable ledger: unique spectra/galaxies,
   redshift and quality flags, simultaneous strong-line S/N cut, BPT cut, usable
   wavelength coverage, and every analysis-specific subset.
3. Decide whether the parent sample uses S/N > 5 (the existing artifact) or another
   threshold; report the actual inequality and selection consequences.
4. Preserve measured low-S/N and negative line fluxes with their uncertainties unless
   a catalog flag establishes that a value is missing rather than noisy.

### Gate B -- CLOUDY grid

1. Fix version-specific CLOUDY input syntax and require a zero exit status, explicit
   convergence state, nonempty requested line output, and finite physical diagnostics.
2. Store one manifest row per model with axes, density, geometry, abundance pattern,
   N/O, dust/depletion settings, incident spectrum, stopping criteria, CLOUDY version,
   source paths, and SHA-256 checksums.
3. Use one canonical metallicity variable throughout. Do not equate total `Z` with
   O/H without an explicit abundance prescription.
4. Include N/O and density as inferred dimensions or quantify their effect with a
   preregistered sensitivity grid. Replace the blackbody with atmosphere/population
   spectra or explicitly make hardness a model index.
5. Demonstrate coverage in the full modeled observable space, not only a BPT
   rectangle.

### Gate C -- emulator

1. Split before fitting scalers and preserve exact split indices.
2. Use blocked/cell holdouts plus independently generated off-grid CLOUDY models.
3. Report residual bias, RMSE in dex, parameter-space dependence, and the full
   cross-output residual covariance.
4. Reject deployment unless predefined line-wise and multivariate tolerances pass.

### Gate D -- likelihood and inference

Preferred implementation: fit measured fluxes directly with a nuisance normalization
and extinction parameter, using all catalog flux measurements and uncertainties. If
ratio space is retained, propagate the complete observational covariance induced by
shared denominators and dereddening.

Model discrepancy must be parameter-dependent or represented by a validated residual
covariance; a deterministic scalar RMSE per output is not automatically calibrated
noise. Do not duplicate fixed atomic branching information in the likelihood.

For `emcee`, store the unflattened chain and acceptance fractions. Use integrated
autocorrelation times and effective sample sizes; if rank-normalized `R-hat` is
desired, run multiple independent ensembles. Establish minimum chain length relative
to autocorrelation time before the survey run.

### Gate E -- validation before the full survey

1. Generate off-grid CLOUDY spectra with known parameters.
2. Add realistic SDSS covariance, low-S/N fluxes, negative noise realizations,
   extinction, and missing-data flags.
3. Measure posterior bias, RMSE, 68/95% interval coverage, failure rate, boundary
   behavior, and dependence on S/N and true position.
4. Simulate populations with independent and negatively correlated true `Z-U` to
   test whether the inverse pipeline creates the reported positive correlation.
5. Repeat hardness priors with different centers and shapes; report information gain
   relative to the prior.
6. Run posterior-predictive checks for every modeled flux/ratio.
7. Compare paired objects against direct-`Te` abundances and at least one independent
   framework such as IZI, HII-CHI-mistry, or NebulaBayes.

### Gate F -- staged rerun

Run a stratified 2,000--10,000-object sensitivity sample first. It must span BPT
position, S/N, stellar mass/redshift if available, auroral detections, density proxy,
and grid-boundary proximity. Proceed to all eligible galaxies only after Gates A--E
and the pilot acceptance criteria pass.

For the full run, store compact sampler backends (for example HDF5/Zarr) and an audit
table containing exact configuration, code commit, model/grid hashes, line set,
diagnostics, posterior-predictive statistics, and failure reason for every input row.

## Minimum resubmission package

- corrected manuscript with one canonical sample-flow table and exact `N` per result;
- valid observed-data figures generated from recorded inputs;
- grid manifest and off-grid emulator validation;
- simulation-based posterior-recovery and coverage results;
- posterior-predictive residuals for every modeled observable;
- convergence/ESS diagnostics based on unflattened chains;
- paired external comparisons with honest scale interpretation;
- code, environment lock file, immutable data/model checksums, and a working repository
  URL/DOI.

## Guardrails implemented during this audit

- `src/emulator_train.py` now splits before scaling, evaluates residuals in dex,
  saves the residual covariance and exact split indices, records a grid checksum,
  and rejects missing provenance or constant targets by default.
- `src/infer_continuous.py` rejects legacy emulator artifacts and the independent
  ratio likelihood by default, disables the invalid clipped-log censoring path,
  removes undocumented fallback errors, retains unflattened chains, and computes
  IAT/ESS diagnostics for explicitly forensic legacy runs.
- `src/add_plate_fiber_to_catalog.py` now joins identifiers by the immutable `row`
  key with one-to-one validation. `src/phase5_calibration_benchmark.py` uses the
  same key and refuses the withdrawn aggregate unless explicitly overridden.
- `scripts/cloudy/make_grid_inputs.py` now generates the intended 396 parameter
  combinations, uses `hden 2` by default, and supplies the quoted output name
  required by the inspected CLOUDY parser.
- `scripts/analysis/create_manuscript_figures.py` now fails when real inputs are
  absent and produces only an observed-data/grid domain audit. It has no synthetic
  observational or grid fallback.
- Legacy batch launchers, aggregators, and literature-comparison entry points now
  stop with a withdrawal message so that the invalid run is not accidentally
  extended or republished.

## External source checks

- The `emcee` documentation explains integrated autocorrelation time and warns that
  ensemble walkers are not independent chains for Gelman--Rubin-style analysis:
  [emcee autocorrelation analysis](https://emcee.readthedocs.io/en/v3.1.3/tutorials/autocorr/).
- IZI already provides joint Bayesian metallicity/ionization inference and accepts
  flexible line sets and upper limits: [Blanc et al. (2015)](https://arxiv.org/abs/1410.8146).
- The relevant E. Pérez-Montero abundance paper is MNRAS 441, 2663, not the A&A
  Rigel paper cited by the preliminary manuscript:
  [Pérez-Montero (2014)](https://academic.oup.com/mnras/article/441/3/2663/1133246).
- Smith, Norris & Crowther (2002) presents ionizing-flux/stellar-population model
  grids rather than an SDSS galaxy validation sample:
  [Smith et al. (2002)](https://academic.oup.com/mnras/article/337/4/1309/956213).
- Cue is now a published photoionization emulator, so the novelty discussion must
  use the final citation: [Li et al. (2025)](https://pure.psu.edu/en/publications/cue-a-fast-and-flexible-photoionization-emulator-for-modeling-neb).

## Verification performed after correction

- Python compilation passed for every module under `src/` and `scripts/`.
- The default emulator grid gate rejects the legacy CSV for missing provenance;
  the forensic override still rejects it because `OIII4363_5007` is constant.
- Unit tests using synthetic tables confirmed exact source-row identifier lookup
  and row-keyed PP04 output.
- The corrected CLOUDY generator defaults produce `9 x 11 x 4 = 396` inputs and
  include `hden 2` plus a quoted line-output filename.
- The observed-data domain script completed and wrote
  `docs/figures/manuscript/fig1_grid_domain_audit.{png,json}`; both rectangle and
  convex-hull coverage are exactly zero.
- The manuscript has balanced braces/environments and all 14 citation keys resolve
  to 14 bibliography entries. A TeX engine is not installed in the audit
  environment, so PDF compilation remains to be run in Overleaf or a TeX-enabled
  environment.

## Bottom line

The full galaxy inference **must be rerun**, but only after the forward grid and
statistical model have been rebuilt and pass a smaller recovery/sensitivity program.
Running the present code over the remaining rows would only extend an invalid result;
it would not repair it.

## Clean-rerun implementation update -- 26 August 2026

The authorized clean rerun has started as `ionrad_v2_20260825`:

- Legacy derived products were removed from the active workspace into the recoverable
  quarantine documented in `LEGACY_DELETION_MANIFEST.md`. They were not permanently
  erased because the execution safety layer blocked permanent deletion.
- Gate A now has an immutable 927,552-row selection ledger. It reproduces all
  200,974 selected plate--fiber positions in the preserved working table under the
  strict four-line S/N > 5 plus Kauffmann-BPT rule.
- Cloudy C25.00 was built from the official archived source, checksum-pinned, and
  passed its distribution smoke test.
- A provenance-complete, five-dimensional, 25-model development pilot completed
  successfully. Its BPT convex hull contains 99.971% of the selected observations,
  passing the prespecified mechanics/BPT pilot threshold.
- The pilot is not a production grid. Three gas-parameter-matched WM-basic versus
  blackbody calculations change [O III]5007/Hbeta by up to 0.312 dex,
  [O I]6300/Halpha by 0.306 dex, [Ne III]3869/Hbeta by 0.270 dex, and
  [O III]4363/[O III]5007 by 0.197 dex. A blackbody-only production grid is therefore
  rejected.

Official Cloudy-converted BPASS v2.3 single and binary burst grids were subsequently
checksum-pinned, installed, and indexed. They span `Z = 0.00001--0.04`. A six-model
matched pilot passed every execution gate. Single/binary differences remain below
0.05 dex at 3.16 and 5.01 Myr but become multiple dex at 10 Myr, where binary
evolution preserves the hard ionizing spectrum after the single-star burst softens.

The run is intentionally stopped inside Gate B while population age/evolution and
dust/depletion treatment are locked and tested in the full observable space. The
emulator and galaxy sampler have not been started. This is a scientific gate, not a
compute failure; bypassing it would knowingly reproduce a spectrum-dependent
inference. Exact hashes and acceptance conditions are in
`runs/ionrad_v2_20260825/gate_b/GRID_DESIGN_DECISION.md`.

## Pipeline-readiness update -- 9 September 2026

The production definition is now frozen to BPASS v2.3 binary instantaneous bursts,
with `logAgeYr=6--7` as an explicit fifth physical axis alongside O/H, ionization
parameter, N/O, and density. The design contains 2,059 training points plus two
disjoint 128-model off-design pools for emulator validation and posterior recovery.
The full modeled-observable-domain test
is implemented as a fail-closed post-grid gate rather than inferred from BPT
coverage.

Three matched Jenkins-2009 `Fstar=0.5` plus ISM-grain anchors completed successfully.
They change several diagnostic ratios by 0.1--0.41 dex, confirming that the
dust-free gas-phase O/H primary model is conditional and that parameter-level
sensitivity must precede publication. The recovery-to-survey gate is linked to
this sensitivity artifact.

The production grid, emulator, synthetic recovery, and survey inference remain
unstarted. New launchers enforce the sequence 100, 1,000, 10,000, then 200,974
objects; each stage requires an integrity-checked validation marker from its
predecessor, and the full launch requires an explicit user token. SQLite shards
are transactional and resumable, stored posterior draws preserve ensemble/step/
walker/parameter axes, and export is blocked until the full stage validates.

The old derived products are absent from active model/data/result paths but remain
recoverable in the external quarantine; they were not permanently erased. Operator
commands and monitoring instructions are in `RUN_NEW_ANALYSIS.md`.
