# IonRad Inference: research record

Updated on 23 December 2026. This is the technical record of IonRad v3 and v4, up to **v4.2.4**. It covers what was done, why, with which settings, and what failed. For a short overview, start with the `README.md` at the root.

**Population results and the full catalogue remain on hold.** The 72 fits with direct temperatures (v4.2.3) are finished, and v4.2.4 explains why the inferred O/H falls with stellar mass. A matched comparison with HII-CHI-mistry does not choose between the two possible solutions (D15).

**Sources.** The numbers come from the saved records of each version. v3 and v4 were not under version control until December 2026, so the order of events comes from file versions and dates (the older commits of this repository belong to the withdrawn v1). "Not documented" means that no file supports the statement either way.

**Paths.** `R` is `runs/ionrad_v3_20260910`, `REF` is `R/observation_model_v410/reference_stage1000`, `AUR` is `R/auroral_validation_v423` and `GRID` is `R/gate_b/production_grid`. All other paths start at the root of the repository. Notes named in capitals are in `docs/decisions/`. Some files are too large for the repository (posterior samples, raw tables, per-galaxy records) and are listed in `docs/DATA_AND_ARTIFACTS.md`.

## A. Overview and current state

IonRad asks what optical nebular lines in an unresolved SDSS fibre actually constrain about star-forming gas. The inversion is many-to-one. Metal cooling, excitation, the stellar ionizing continuum, N/O, density and attenuation move several of the same lines. A neural emulator makes repeated CLOUDY evaluations practical. That speed cannot establish uniqueness, calibration or transfer from a simulated H II region to a mixed aperture.

The intended chain is a reproducible MPA/JHU DR7 selection and identity ledger → BPASS-driven CLOUDY grid → independent emulator validation and correlated discrepancy model → raw-flux Bayesian inference → simulation, observational and external checks → parameter-specific reporting masks → potentially a survey catalogue. The paper should quantify which added freedoms improve recovery, under what assumptions and where information runs out. Earlier drafts aimed at population trends and detailed stellar interpretation. The defensible near-term contribution is a **methods and validation study**, including failed tests and conditional information. Superiority to existing methods remains unproved.

| Research question | Evidence and current scope |
|---|---|
| Can freeing nitrogen and stellar metallicity separate oxygen abundance from excitation? | Plausible physical motivation and encouraging synthetic recovery. On real galaxies the O/H ranking is reversed against three external metallicity scales. v4.2.4 traced the reversal to the choice between two O/H solutions under a free N/O (D11, D14), and HII-CHI-mistry does not settle that choice (D15). |
| Which parameters survive plausible model error? | The v410 reference analysis retained `oh12`, `logNO` and `ebv` as candidate primary quantities. v422 suspended even the O/H marginal. v423 supports O/H only in the metal-poor range where [O III] 4363 is detected. No population release. |
| Can density, ionization and spectral hardness be measured? | Infer `logU` and `lognH` internally. Keep them out of population claims after DIG and pressure failures. Four derived hardness ratios have conditional information masks. Source age, stellar Z, flux scale and sulphur correction remain latent or nuisance variables. |
| Is a trend astrophysical? | Selection alone creates correlations. Within-object degeneracy also aligns with the apparent trend. A population-generating model with adequate support is needed. No intrinsic O/H–U or O/H–N/O claim. |
| Can inference scale? | 1,000 reference fits and 72 additional targeted fits completed. The accelerated joint product failed. A larger batch would improve rare-object sampling, while preserving structural bias. |

Success requires traceable IDs and units, out-of-sample emulator accuracy, computationally reliable posterior integration, calibrated recovery under realistic perturbations, predictive adequacy, stability to physical assumptions and external checks spanning the target domain. A narrow posterior, speed, a passed aggregate threshold or a manuscript package alone cannot authorize release. No validated 168,211-target catalogue, causal chemical relation, individual stellar temperature or DIG fraction is established. The scientific uses still worth pursuing are chemical enrichment versus mass and SFR, relative nitrogen enrichment at fixed oxygen abundance, and attenuation corrections for line luminosities, subject to the biases in F.

## B. Chronology

The chronology gives the change of direction at each step. C holds the model definition, D the numerical evidence and how to reproduce it, E the file map.

1. **Withdrawal of v1, August–September 2026.** An audit checked whether the first version (145,189 galaxies, January 2026) could be repaired. `PUBLICATION_READINESS_AUDIT.md` found a broken chain from models to data, including a constant 4363/5007 = 0.01 in the training grid, zero coverage of the 200,974 selected objects in the BPT plane, scaling errors in the emulator uncertainty and only 31 correct plate/fibre matches in 145,189. The approximate median reduced χ² was 28.5. The old uncertainties, trends and plots could not support a revision, so v1 was withdrawn. Do not combine its results with v3 or v4.
2. **v2 feasibility, documented history.** Pilot CLOUDY checks explored a five-dimensional grid, gas density, N/O, source and dust. The audit records 25 pilot models and 99.971% hull coverage in a limited projection, yet WM-basic versus blackbody shifted 5007 by about 0.312 dex and dust changed lines by roughly 0.1–0.41 dex. This motivated physical stress tests before a proposed 2,059 + 128 + 128 design. No v2 run directory was found, so these numbers are historical records only. `config/galaxy.yaml` belongs to this earlier path.
3. **v3 to v3.1, scientific redesign.** A literature review challenged a single blackbody, fixed abundance patterns, rectangular hardness priors, shared calibration errors, six-anchor covariance, optical depth, DIG and outcome selection. BPASS photon integrals, matched CLOUDY pairs and structural families showed that two hardness descriptors could collide. The production inputs became actual source-library coordinates, with derived hardness. Added abundance perturbations, selection tests, synthetic recovery and a discrepancy envelope. See `MODEL_ASSUMPTIONS_LITERATURE_REVIEW.md` and D1.
4. **September production of the forward grid, then emulator.** Rebuilt the row ledger and observation table. Generated 4,877 CLOUDY models including independent validation and recovery. Operational restart preserved 433 existing models after a locking problem. Observable-domain discrepancies led to a revised support test with explicit uncertainty and tail diagnostics. A five-network emulator passed accuracy checks but needed local uncertainty calibration. These were forward calculations, never 4,877 galaxy fits.
5. **v3.2–v3.9 computational validation.** Short MCMC failed, memory allocation and vectorization improved performance, and longer chains left isolated failures. Moved from all-or-nothing escalation to documented masks and a success-rate criterion for specified tests. Independent recovery, out-of-family experiments and simulated selection exposed different issues. Designed a deterministic challenge set and separate random sample. Real stage-100 residuals still failed despite synthetic success. `PREBATCH_TECHNICAL_AUDIT_V39.md` explains the transition.
6. **v4.0–v4.0.3 observational revision.** Investigated repeated spectra, Balmer absorption, line errors, likelihood tails and interval calibration. Corrected Hβ downstream of selection. Calibrated intervals on disjoint simulations after a failed hardness confirmation. Real exact stage 100 still failed both sampler and predictive diagnostics. The question changed from “how long should chains run?” to “which solver and which likelihood actually fit?” See D3–D4.
7. **v4.0.4–v4.0.6, until 4 October.** Stopped the blanket 120k extension, compared samplers, retained Nautilus for reference work. Found [O II]/[S II] tension and introduced a common sulphur amplitude. Produced a 1,000-object exploratory MAP analysis, kept separate from the exact reference inference. The MAP results are superseded.
8. **October, v4.0.6–v4.1.0.** Assessing other physical variables took priority over unconstrained scaling. Expanded alternative-physics recovery and explicit DIG screens exposed ionization and density bias. Narrowed scope. Long-lived workers coincided with memory exhaustion and reboots. A fresh-process runner finished the remaining 856 reference cases. `REFERENCE_STAGE1000_V410_COMPLETION.md` records the completed 1,000.
9. **v4.1.1–v4.1.7 acceleration.** A frozen development/validation split protected against optimizing on the final sample. Forests, boosting, MAP features, branches and simulation-based quantiles failed to recover all intended outputs. Opened final validation once for a reduced target. No full deployment. See `ACCELERATED_VALIDATION_DECISION_V417.md`.
10. **v4.1.8–v4.2.1 scientific audits.** Computed information and contraction, posterior-aware selected-sample summaries and conditional hardness. Re-examined apparent anticorrelation with selection experiments, corrected a weighted-rank implementation and still found inadequate effective support. Flagged associations as superseded. Prepared a manuscript package. Its existence predates the stronger external hold.
11. **12 October, v4.2.2.** Three questions led to a reassessment: are 1,000 galaxies representative, what do existing methods already achieve, and does the added physics improve predictions? `SCIENTIFIC_SCOPE_REASSESSMENT_V422.md` reframed novelty as a question requiring comparison. Matched the random panel to MPA/JHU and two strong-line scales. Rank reversal led to `EXTERNAL_VALIDATION_DECISION_V422.md`. Five usable direct-temperature cases were inadequate. The direction recorded there includes a targeted panel, matched independent methods, a nitrogen ablation and raw spectra.
12. **13–16 October, v4.2.3.** Froze a new auroral panel, separated the PyNeb dependency after a production requirements hash failure, ran a pilot and 71 more fits, then computed a vectorized two-zone comparison. No separate scalar result was saved. Negative [S II] error sentinels required a handling change in the vectorized implementation. Final files show 72 valid fits, 65 usable direct comparisons and six aggregate checks passed. The hold stayed in place. D8–D10 document the distinction between a finished run and a closed scientific question.
13. **December, v4.2.4.** Follow-up on the saved results, with no new posterior fits. Audited v4.2.3 target by target, compared the two direct-temperature implementations (D12) and re-scored the predictive check (D13). Found that the inferred O/H falls with stellar mass because most massive galaxies have two O/H solutions and the free N/O favours the low one (D11, D14). The closing notes are `AURORAL_VALIDATION_DECISION_V423.md`, `PPC_RESCORING_V424.md` and `BRANCH_DIAGNOSIS_V424.md`.
14. **22 December, matched comparison with HII-CHI-mistry.** Ran the published code, version 6.3, on the same fluxes for the 900 and the 72, with the statistics and reading rules frozen first. Its answer for the massive galaxies comes from the relation between O/H and U that it assumes (D15). Closing note `HCM_COMPARISON_V424.md`.

## C. Decisions and reasoning

### C1. Identity and target population | accepted for the reference design

The old cross-match failure makes raw positional provenance compulsory. Carry `source_row` (original FITS row), `row_index` (processed-table position), `analysis_order` (local to one design), plate, MJD and fibre together. `object_group_id` identifies repeat groups. Never join two panels by analysis order or a catalogue by plate and fibre alone. Confirm one-to-one cardinality, unmatched rows and ordering before inference. A repeat spectrum is not an independent galaxy.

Retain the original four-line formal S/N and BPT definition to keep a fixed sample through likelihood changes. With x = log₁₀([N II]6584/Hα), y = log₁₀([O III]5007/Hβ), use x < 0.05 and y < 0.61/(x − 0.05) + 1.3 with the recorded legacy Balmer/CCM correction for classification. Require rest-frame emission EW(Hα) > 14 Å after sign conversion to reduce DIG. Stronger scaled-error selection is a sensitivity population. Changing the cut after correcting Hβ changes the estimand. The EW filter alone cannot remove aperture mixtures.

Random sampling addresses averages over the selected non-stress frame. Deterministic extremes probe failures. Combining them unweighted would distort prevalence. The auroral design has yet another purpose, coverage of selected observables. Zero inclusion/weight fields there are sentinels. Neither a large targeted panel nor bootstrap resampling supplies missing support.

### C2. Physics and identifiability | accepted baseline, provisional adequacy

`config/galaxy_v3.yaml` defines CLOUDY C25.00, open constant-density gas, GASS10 (solar 12 + log O/H = 8.6902), ISM grains, Jenkins F* = 0.5, stopping thresholds 100 K and electron fraction 0.01. Gas abundances refer to the realized post-depletion values. Preserve +0.123 dex metal and −0.014 dex nitrogen compensations if reproducing the grid. Alternative pressure, geometry and truncation are sensitivity families.

| Coordinate | Support and meaning | Reason to retain or restrict |
|---|---|---|
| `oh12` | [7.3, 9.0], 12 + log₁₀(nO/nH) gas phase | Oxygen cooling changes line strength and temperature, with possible multiple abundance branches. It is a proxy for metallicity, distinct from stellar metal mass fraction. |
| `logU` | [−4, −1], log₁₀ of incident H-ionizing photon flux divided by nH c | Trades against spectrum and mixtures. DIG challenge failed. |
| `logNO` | [−2, 0], log₁₀(N/O) | Avoid hard-wiring chemical evolution into O/H. A fixed relation reduces freedom but could impose the desired trend. Retain free N/O as reference, test against fixed N/O prospectively. |
| `lognH` | [1, 3], log₁₀ hydrogen density in cm⁻³ | Distinct from [S II] electron density. Low-density saturation and pressure make a precise value unreliable. |
| `source_logAgeYr`, `stellar_logZ_absolute` | [6, 6.9] log₁₀ yr and [−3.7, −1.4] log₁₀ absolute Z | BPASS v2.3 a+00 binary burst coordinates generate spectra. Decouple stellar Z from gas O/H. A 0.397 dex line displacement was seen in source-metallicity tests. Neither coordinate measures a unique stellar population in the fibre. |

Earlier two-ratio compression was **rejected**. High explained variance in a small vector of photon ratios does not bound the error in predicted emission lines or identify which raw coordinates suffice. Near-collisions in D1 were decisive. Independent rectangular hardness priors could also create unrealizable SEDs. Use the source generator and derive `h_X = log10[Q(>E_X)/Q(>13.598 eV)]` at 24.587, 35.121, 40.96 and 54.418 eV (He, O⁺, Ne⁺, He⁺). Earlier notes sometimes use linear ratios. Convert with 10^h before blackbody matching. The generator imposes a family and a nonuniform induced hardness prior. A weighted SFH/single/binary mixture prior was discussed, never established as the current prior. Equivalent blackbody temperature matches a photon ratio only. A literal single-star temperature was rejected given aperture mixing and non-monotonic source sequences.

### C3. Error model and line treatment | adopted for reference fits only

Original Gaussian errors on independent Hβ ratios lost the covariance from a common denominator. The emulator still predicts 14 intrinsic log₁₀(line/Hβ) targets. The likelihood compares **signed catalogue fluxes**, including Hβ with intrinsic ratio one. MPA/JHU already corrects Galactic foreground. Fitted E(B−V) is internal. Do not deredden twice. The v40 table adds 0.35 Å times continuum to Hβ with continuum error in quadrature (median change about +5.34%). Preserve original selection columns.

Use `src/inference_v3.py`, `src/inference_v40.py`, `src/inference_v405.py`, `src/inference_v406.py` and the actual nested target in `src/run_sii_exact_pilot_v406.py` together. The configured base vector has eight coordinates. The selected model inserts `delta_logSII` immediately before `ebv` and `log_flux_scale`. Check `src/inference_sampler_v406.py` for the batch likelihood. Bounded uniform generator coordinates, log flux scale relative to log₁₀ observed Hβ with offsets [−2, 4], truncated half-normal E with σ = 0.3 mag on [0, 1.5], and truncated Gaussian δ with σ = 0.25 dex on [−0.75, 0.75] define the reference prior. Inspect `NestedTargetV406` before prior experiments. It rejects an unsupported normal-prior sensitivity option. A YAML edit alone cannot implement the sensitivity.

For a line i with intrinsic ratio rᵢ, CCM89 kᵢ at Rᵥ = 3.1, sulphur indicator sᵢ and A = 10^(log flux scale),

- μᵢ = A rᵢ 10^(−0.4 E kᵢ + sᵢ δ).
- With Σ in **dex²** (local emulator plus structural residual covariance), mean-one correlated lognormal moments give Cᵐᵢⱼ = μᵢ μⱼ expm1[(ln 10)² Σᵢⱼ]. Hβ has no emulator ratio error. Transform means and covariances consistently through the line projection P, using P Cᵐ Pᵀ for the model term.
- Include scaled formal errors in flux units and a diagonal floor [0.01 max(|Fᵢ|, σscaled,ᵢ)]². The wavelength tilt contributes μᵢ μⱼ expm1[0.084² ln(λᵢ/λHβ) ln(λⱼ/λHβ)] in the corresponding flux basis. Overall normalization absorbs a grey term. The floor and correlated colour error serve different purposes.
- Gaussian log likelihood = −½[(F−μ)ᵀ C⁻¹(F−μ) + log det C + n log(2π)] in fitted space. Use Cholesky and retain the parameter-dependent determinant. This matches moments of multiplicative errors. It approximates the full latent convolution. Adding a dex covariance directly to linear noise is dimensionally invalid.

Targets relative to Hβ are Hα, Hγ, Hδ, [O III]5007 and 4363, [N II]6584, [O II]3726 and 3729, [S II]6717 and 6731, [O I]6300, He I 5876, [Ar III]7135 and [Ne III]3869. Fit Hβ and available projected lines with at least seven usable measurements. Hδ and [O I] remain diagnostic. The latter is exceptionally sensitive to stopping and partial ionization. Fit [O II] as a sum with both members required and error factor 2.41. The v40 overrides use 1.882 for Hγ/Hδ and 1.30 for [Ar III]. Respect invalid errors while retaining negative measured flux when its uncertainty is usable. Avoid outcome-dependent clipping. The global t₅ was retained for sensitivity only because one discordant line can downweight the whole spectrum. Not every staged sensitivity is documented as complete. Indiscriminate line deletion was rejected after residual and mode checks.

The shared [S II] amplitude preserves the density-sensitive ratio while allowing extra mismatch in total low-ionization emission. S/O variation already enters the envelope. δ cannot be read as S/O or DIG. The 0.15 and 0.25 dex options were motivated by observed and simulated shifts. The latter is the reference choice. D5 shows sizable paired oxygen shifts, so the cause of the improvement is still open.

### C4. Discrepancy and validation | provisional envelope, separate tests required

Sparse matched anchors cannot estimate 105 independent entries of a symmetric 14 × 14 covariance reliably. Use five equally represented family groups and a rank-four basis plus diagonal residual, with six calibration anchors and two held aside. This is a conservative design envelope. Family weights are assumptions rather than measured occurrence rates. Extreme optical-depth truncation belongs in robustness challenges because it moves [O I] by 3.819 dex. Treating it as typical would inflate the variance for ordinary systems. Formal model averaging, larger calibration designs and adaptive grid augmentation were alternatives, without evidence of adoption in the frozen reference.

Keep emulator-level SBC, independent same-family CLOUDY recovery, structural out-of-family tests, real predictive checks and external abundance comparisons separate. They test computational calibration, interpolation/inversion, misspecification, observable fit and physical transfer respectively. Old interval-calibration factors are conditional on the solver, posterior and experiment used to construct them. Recalibrate after changing likelihood or prior. In particular, emulator SBC is no evidence that the SDSS spectra were generated by that emulator.

### C5. Computation, reporting and stopping | accepted restrictions

- Repeatedly lengthening emcee chains addresses short chains only. Restart disagreement and multiple modes motivated nested integration. “Exact” in filenames means direct numerical integration of the chosen emulated likelihood, subject to finite ESS and mode risk. MAP is a diagnostic. A learned accelerator needs a separate untouched comparison.
- Fail closed by parameter and purpose. A sufficiently high response rate with documented invalid cases was adopted for specific recovery tests. It never licenses hiding failures or moving a frozen threshold. The v410 reference rule uses probability response ≥98%, declared stopping, weighted ESS ≥2,000, at most 10% above 0.20 primary boundary mass and ≥90% inside the nominal PPC range [0.01, 0.99]. D10 and D13 limit the interpretation of that last rule.
- Information gain and shrinkage are necessary screens for hardness. They measure learning conditional on the model. They do not override bias from pressure, mixtures or a wrong SED. Likewise a marginal posterior can be stable while a population correlation is unidentifiable.
- A previous permission to run a particular stage, a stage design, a successful aggregate or an old status flag cannot authorize production. v422's stronger external hold remains applicable. A complete catalogue would help precision and rare tails only after validation and an operational resource plan.

## D. Experiments and results

The following are entry points and saved outcomes, **not a run queue**. Use the named version, original manifest and inputs together. Seeds are local to each design. Unless a check is named, the numbers are read from the saved records.

### D1. Stellar compression and structural perturbations

`config/scientific_validation_v3.yaml` → `src/analyze_bpass_hardness_v3.py`, `src/run_scientific_pilots_v3.py`, `src/run_supplemental_pilots_v31.py`, `src/validate_sed_collisions_v31.py` and `src/summarize_scientific_validation_v3.py` → `R/validation/SCIENTIFIC_VALIDATION_SUMMARY.json` and `R/validation/v31/sed_collision/collision_summary.json`.

- 286 burst spectra over log age 6–7, 25/26 non-monotonic sequences. Two PCs explain 99.2195% for **four** descriptors. An earlier note quoted 99.37% for three. Four near-matched spectral pairs × three gas anchors × two spectra = 24 calculations. Maximum separations about 0.264 dex [Ne III], 0.156 [O III]4363 and 0.112 [O III]5007 refute sufficiency of the two raw coordinates.
- Eight anchors × 20 models plus 120 supplemental runs. Illustrative maximum line shifts in dex by change were source/SFH 0.610, stellar Z 0.397, dust 0.326, pressure 0.262, geometry 0.073 and extreme optical depth 3.819. Stellar Z is already modeled, so avoid double counting. S/O and Ne/O ±0.15 dex were supplemented by C/O ±0.30, He/H ±0.05 and Ar/O ±0.20 with maxima about 0.060, 0.052 and 0.200 dex respectively. Both signed directions of qualifying abundances enter the group. The rank-four approximation retained about 96.18% of the recorded variation. `R/validation/structural_discrepancy_basis.npz` is a live dependency.

### D2. Sample, forward models and emulator

`src/build_observation_table_v3.py` with `src/build_sample_ledger_v2.py` → `R/gate_a/observation_table_v3.json`. Waterfall by spectrum count, in order.

| Stage | Remaining |
|---|---:|
| DR7 raw | 927,552 |
| Quality, finite usable errors and positive Balmer fluxes | 773,728 |
| Hα and Hβ formal S/N > 5 | 412,450 |
| Also 5007 | 278,141 |
| Also 6584 | 273,116 |
| Kauffmann BPT | 200,974 |
| EW(Hα) > 14 Å | 179,858 |
| Canonical unique targets | 168,211 |

Scaled-error four-line/BPT sensitivity count 135,886. `src/prepare_survey_v39.py` with `config/survey_v39.yaml` and `R/prebatch_v39/unique_target_audit.json` document 14,864 repeat pairs and velocity tolerance 100 km/s. Rank by highest minimum four-line raw S/N, then spectrum S/N and source row tie-break. Seed 260917. Stress panel uses 12 categories × 8 plus distance-based fill. Simple random 900 of remaining 168,111 with design weight 186.79. `R/gate_f/survey_v39/stage_1000/sample_balance_report.json` gives maximum standardized mean difference 0.0443, KS 0.0342, detection fraction difference 0.00827. Under complete response the approximate worst binary 95% sampling margin is ±3.3 percentage points. Missing a 0.1% class has probability ≈(1−0.001)^900 = 0.406. These describe sampling, not physics accuracy.

`src/production_grid_v3.py` (prepare/run/aggregate/status) with `config/galaxy_v3.yaml` → `GRID/production_grid_summary.json`. Sobol seeds 260910/260911/260912, 4,096 + centre and 12 axial anchors = 4,109 training, 512 validation, 256 recovery. Realized O/H and N/O maximum errors about 9.61×10⁻⁵ and 1.43×10⁻⁴ dex. `GRID/OPERATIONAL_RECOVERY_20260917.json` documents restart. Original `GRID/observable_domain_validation.json` passed 9/14 line ranges. `src/validate_grid_domain_v32.py` with `config/observable_domain_v32.yaml` → `GRID/observable_domain_validation_v32.json`. Read `DOMAIN_VALIDATION_V32.md` for the revised 3σ support, floor and Hδ/[Ar III] tail follow-up. Passing this revision does not prove accurate flux predictions galaxy by galaxy.

`src/train_emulator_v3.py`, 5 members with layers 192/192/96, seed 260913, internal 15% test, independent validation RMSE roughly 0.00025–0.030 dex. Original relative distance and heteroscedasticity tests **both failed**. `src/calibrate_emulator_uncertainty_v32.py` with `config/emulator_calibration_v32.yaml` held the mean fixed, tested absolute 95th-percentile errors including distance strata and out-of-fold joint coverage. Nearest 48, global shrinkage 0.25, uncentred residual moments, five folds seed 260921, inflation about 2.001, joint 95% coverage about 94.7%. 5007 and 4363 absolute p95 errors 0.0453 and 0.0565 dex. `R/gate_c/emulator/emulator_uncertainty_calibration_v32.json` preserves both the amendment and old warnings. Those 512 cases participated in calibration.

### D3. Computational calibration, selection and real-data failure

- `config/sampler_v32.yaml`, 0/4 at 8k. v33 preallocation and 70k, `src/sbc_v33.py` → `R/recovery/sbc/sbc_summary.json`, 254/256, seed 260915. `R/recovery/sampler_vectorization_diagnostic_v34.json` reports 4.56× speedup. `config/runtime_v35.yaml` allowed 350k. `R/gate_d/recovery/same_family_recovery_summary_v36.json`, 128 CLOUDY truths × two realizations, seed 260914, 254/256 valid, strict gate failed. Oxygen bias −0.00314 dex and coverages 0.723/0.961 do not erase the failures. `config/fallback_v37.yaml` differential-evolution fallback still failed cases 79 and 216. `config/fallback_v38.yaml` proposed 800k, with no record of completion. `R/prebatch_v39/PREBATCH_VALIDATION_V39.json` adopted ≥99% with invalids masked.
- `src/systematic_recovery_v39.py` → `R/gate_d/recovery_v39/out_of_family/systematic_recovery_summary_v39.json`, 113/118. `src/selection_forward_v39.py` → `R/recovery_v39/selection_forward/selection_forward_summary_v39.json`. Three populations of 30,000 each. O/H–U rank correlations parent → selected → inferred were −0.577 → −0.540 → −0.551, −0.007 → −0.240 → −0.313 and +0.583 → +0.160 → +0.124. Only 63, 58 and 62 valid inferred cases of 64 per scenario. The null case demonstrates induced association under this generator.
- `R/gate_f/survey_v39/stage_100/stage_validation_v39.json`, 81/100 valid, 44.4% PPC pass among valid and 11/15 line failures. This justified revisiting the observation model before expanding the sample.

### D4. v40–v404 likelihood and sampler decisions

`src/prepare_observations_v40.py` and `R/observation_model_v40/repeat_observation_audit_v40.json` underpin C3. `config/likelihood_v40.yaml` and `config/likelihood_selection_v40.yaml` record corrected Gaussian versus global t₅ (screen residual scales 1.628 vs 2.319 σ and a 0.920 dex oxygen mode issue for t₅). `src/sbc_v40.py` → `R/observation_model_v40/sbc_full/sbc_summary_v40.json`, seed 20261002, 256/256. `src/recovery_v40.py` → `R/observation_model_v40/same_family_recovery/same_family_recovery_summary_v40.json`, 254/256, raw nominal 68% hardness coverage about 59.45% O⁺ and 59.8% He⁺.

`V402_INTERVAL_CALIBRATION_DECISION.md` retains the failed 127/128 valid confirmation where a calibrated 76.38% exceeded the earlier 76% ceiling. `src/calibrate_reported_intervals_v402.py` with `config/uncertainty_calibration_v402.yaml` → `R/observation_model_v40/reported_interval_calibration_v402.json`. Two disjoint 127-model folds cross-applied scale factors. Nine outputs passed revised minimum coverage 60%/90%, 18 one-sided Holm tests, maximum factor 1.265 and largest median widening 1.177. Preserve raw quantiles and label conformal marginal intervals separately. `R/observation_model_v40/out_of_family_v402/out_of_family_summary_v402.json`, 117/118, pressure bias 0.396 dex in density still failed.

`src/run_exact_stage100_v403.py` with `config/exact_stage100_v403.yaml` → `R/gate_f/exact_stage100_v403/exact_stage100_summary_v403.json`. Two emcee starts, 70k ceiling and 50τ criterion. 89/100 valid vs 90% required. 22/89 below PPC 0.01 including seven extreme-negative cases, standardized residuals [O II] −0.831 and [S II] +0.875/+0.701. `EXACT_STAGE100_V403_DECISION.md` and `MCMC_CEILING_DIAGNOSTIC_V404.md` record why the extension was stopped. Projection suggested only 5/11 rescued, order 92 restart discrepancy 3.37 widths. No completed blanket 120k rescue.

`src/benchmark_samplers_v404.py`, `config/sampler_benchmark_v404.yaml` and `config/nautilus_validation_v404.yaml`, seed 20261003. Challenge orders 72 and 92, 120k **evaluations**, ESS 500 screen. See `R/gate_f/sampler_benchmark_v404/phase0_summary_v404.json` and `SAMPLER_BENCHMARK_V404.md`. Dynesty failed this comparison. Nautilus passed repeated validation on orders 1, 12, 72, 92 in `R/gate_f/sampler_benchmark_v404/selected_validation/selected_validation_summary_v404.json`. Limited challenge evidence, no universal sampler ranking.

### D5. Sulphur, mixtures and the high-fidelity reference

`R/observation_model_v405/sii_oii_tension_diagnosis_v405.json` records about −0.092 dex [O II] and +0.120 dex [S II]. `config/likelihood_v405.yaml` and `config/likelihood_v406.yaml` describe omission and amplitude screens. Under `R/observation_model_v406` see `R/observation_model_v406/exact_pilot/exact_pilot_summary_v406.json` (4 × 3), `R/observation_model_v406/synthetic_pilot/synthetic_pilot_summary_v406.json` (28) and `R/observation_model_v406/exact_holdout/exact_holdout_summary_v406.json` (16 paired). Positive Δln evidence for 12/16, median +0.337, yet median oxygen shift −0.217 dex and 90th percentile absolute shift 1.062 dex. Diagnose branch changes before crediting δ with better abundances.

`src/expanded_recovery_v406.py` with `config/expanded_recovery_v406.yaml`, seed 20261006, Hβ S/N 30, E = 0.2, 5% numerator error, floor 2% of Hβ, correlated tilt, no extra random structural realization. `R/observation_model_v406/expanded_recovery/expanded_recovery_summary_v406.json` and `EXPANDED_RECOVERY_V406_DIAGNOSIS.md`. Nominal 117/118. Maximum variant biases O/H 0.106, U 0.325, N/O 0.157, density 0.621 dex, E 0.058 mag versus limits 0.20/0.30/0.25/0.35/0.12. Hβ-weighted DIG fractions 0.1/0.2/0.4 and two-H II mixtures challenge the single zone. v407/v408 explored explicit DIG with/without sulphur correction. `DIG_AND_SCOPE_DECISION_V410.md` records the 16-fit v409 pilot and U bias about 0.423 dex with 2/4 inside 95%, uniform-prior sensitivity 0.343 with 3/4. Do not promote fDIG or U.

`src/exploratory_map_v406.py` → `R/gate_f/exploratory_map_v406/exploratory_map_summary_v406.json`, 1,000 exploratory estimates, O/H–U ρ ≈ +0.813, oxygen boundary fraction 18.33% in the random panel vs v403 +0.776 and 27.8%. These exploratory statistics cannot replace posterior inference.

`config/reference_stage1000_v410.yaml` and `src/run_reference_stage1000_v410.py`, seed 20261010, candidate `sii_amp_sigma0p25`, Nautilus 1.0.6, live/batch 500/500, n_eff 2,000, f_live 0.01, ceiling 500,000 evaluations, 7,200 s, 2,000 equal-weight saved draws, 64 PPC draws. `REF/reference_stage1000_summary_v410.json` and `REF/reference_stage1000_covariance_audit_v410.json` report 1,000 valid, median weighted ESS ≈5,795, about 64k likelihood evaluations, covariance audit pass with six warnings. ESS refers to weighted integration before saving. `MEMORY_CRASH_DIAGNOSIS_V410.md` reports Windows Event 2004 and 29–31 GB committed per affected long-lived worker. `src/run_reference_stage1000_v410_safe.py` with three concurrent fresh processes and one BLAS thread per process completed the last 856 in 86,123 s. Six in old YAML is unsafe precedent. Checkpoint reuse checks in `existing_valid` are weaker than a full sample hash audit.

### D6. Acceleration, information, associations and selection

- `ACCELERATED_METHOD_PROTOCOL_V411.md` froze five-fold development on 720 random + 80 stress, final 180 + 20. `src/accelerated_posterior_v411.py` forest failed. `src/accelerated_posterior_v412.py`, `src/benchmark_map_assisted_v413.py` and `src/benchmark_branch_oh_v414.py` brought oxygen random-panel p90 errors from 0.253 to 0.229 to 0.216 dex vs 0.150. Only 56% high-branch recovery. `R/sbi_v4151/generator_equivalence_audit_v4151.json` corrected the numerical equivalence check. `src/sbi_quantile_pilot_v416.py` → `R/sbi_v416/development_benchmark_v416.json`, 25,600 simulations, +0.084 dex bias and 2.13× oxygen widths. Oracle fallback ≳20% defeats much of the speed benefit.
- `src/validate_accelerated_narrow_v417.py` with `config/accelerated_narrow_validation_v417.yaml`, seed 20261009 → `R/accelerated_v417/final_validation_v417.json`. Final N/O passed. E stress p90 0.12872 mag exceeded 0.120, despite OOD 1.11% and 1.16 ms/object. **Oxygen was never evaluated on this final holdout.** The combined product failed. The opened holdout is spent for confirmatory tuning.
- `src/analyze_secondary_parameters_v418.py` → `R/secondary_parameters_v418/secondary_parameter_audit_v418.json`. KL(posterior ‖ prior) ≥0.10 nat **and** 1 − Var(post)/Var(prior) ≥0.10. U 100% and nH 84.11% informative still fail structural robustness. `src/build_conditional_hardness_catalog_v421.py` with `config/conditional_hardness_catalog_v421.yaml` → `R/conditional_hardness_v421/conditional_hardness_catalog_v421.json`. Counts out of 900 in C2 order 397/430/397/224, any 456, all four 203. The median of O⁺ equivalent-temperature medians around 61.96 kK is a colour proxy. See `CONDITIONAL_HARDNESS_RESULTS_V421.md`.
- `src/analyze_exact_population_v419.py` with `config/exact_population_analysis_v419.yaml` → `R/exact_population_v419/exact_population_analysis_v419.json`. 1,000 joint bootstrap replicates, seed 20261009, using the 900 probability objects. Historical conditional means and 95% intervals O/H 8.004 [7.972, 8.035], log N/O −0.747 [−0.773, −0.722], E 0.308 [0.297, 0.319] mag. These intervals omit unknown physical bias. **Withhold population claims** pending v422 resolution.
- `R/exact_population_v419/SUPERSEDED_ASSOCIATIONS.md` and `POPULATION_ASSOCIATION_DIAGNOSIS_V4191.md` take precedence over initial associations. `src/diagnose_population_association_v4191.py` → `R/exact_population_v4191/population_association_diagnostic_v4191.json`. O/H–N/O ρ ≈ −0.946 for object medians, −0.906 with joint draws, within-object Pearson ≈ −0.812. Earlier independent-N/O simulations yielded selected correlations around −0.67 and inferred −0.745 to −0.802. A strong observed slope can be generated without an intrinsic relation.
- `src/audit_selection_positivity_v4201.py` with `config/selection_positivity_audit_v4201.yaml` → `R/selection_positivity_v4201/selection_positivity_audit_v4201.json`. Corrected weighted CDF ranks supersede ordinary ranks then weighting in v420. Seed 2026101301, 300k generated, 98,864 EW-eligible, 8,043 passing, split for 12 × 12 selection surface and validation. Parent → selected → corrected rank correlation and effective n were −0.573 → −0.846 → −0.584 (1,752), +0.007 → −0.684 → −0.046 (876), +0.587 → −0.359 → +0.494 (372 **below 500**). Real diagnostic varies from −0.642 to −0.753 under weight truncation. `SELECTION_POSITIVITY_DECISION_V4201.md` rejects simple inverse weighting and defers another costly posterior run.

### D7. Real external comparison v422

`src/benchmark_external_oh_v422.py` with `config/benchmark_external_v422.yaml` combines v419 probability summaries, stage IDs, original table and `data/raw/gal_fiboh_dr7_v5_2.fits.gz`. Use positional `source_row` for MEDIAN/P16/P84. SHA-256 `44B2E025B56FA628943A9DEF4604E0086697ACCB94F2D92C2A227FF4A36B6748` matches the file used. The v422 record found no inflated join or ID swap. Define N2 = log₁₀(6584/Hα), O3N2 = log₁₀(5007/Hβ) − N2. PP04 uses 8.90 + 0.57 N2 over [−2.5, −0.3] and 8.73 − 0.32 O3N2 over [−1, 1.9]. Results in `R/benchmark_v422/external_oh_benchmark_v422.json`.

| **Comparator minus IonRad** | n | Median dex | RMSE dex | Absolute Δ >0.2 dex | Spearman |
|---|---:|---:|---:|---:|---:|
| MPA/JHU CL01–Tremonti | 880 | +1.068 | 1.078 | 88.0% | −0.870 |
| PP04 O3N2 | 889 | +0.813 | 0.846 | 90.4% | −0.853 |
| PP04 N2 | 895 | +0.756 | 0.773 | 90.6% | −0.759 |

Residual ρ with IonRad log N/O is 0.964–0.977. A nitrogen prior, line sharing and oxygen branch swapping are plausible mechanisms. The scales are mutually dependent comparators. D11 and D14 follow up on this result.

`src/direct_te_validation_v422.py` and `config/direct_te_validation_v422.yaml` → `R/direct_te_v422/direct_te_validation_v422.json`, PyNeb 1.1.32, seed 261012, 256 draws. Scaled 4363 selection reduced 28 formal detections to 12, only five usable. **IonRad minus direct** oxygen +0.113 dex, RMSE 0.249, ρ +0.70 (p = 0.188), 40% containment. Earlier raw-table comparison reused fitted reddening. This small and partly circular check prompted a fresh panel.

### D8. v423 targeted coverage and exact fits

`src/prepare_auroral_validation_v423.py` with `config/auroral_validation_design_v423.yaml` uses the canonical frame and v3 observations excluding prior reference targets. Require scaled S/N ≥3 in 4363 and ≥5 for 5007, Hβ and [O II] sum (2.41 times quadrature error), usable individual errors, positive sum and log₁₀(5007/sum) in [−2, 2]. Of 1,712 candidates, split into 3 × 3 tertile cells by log₁₀(5007/Hβ) and log₁₀(6584/Hα). Cell pools 9–438. Eight per cell by deterministic central representative then maximin, including log O32, log scaled auroral S/N, redshift and mass (59/72 valid mass, impute for design). This maximizes observable spread. Redshift SMD ≈0.333. `AUR/design/auroral_stage72_metadata_v423.json` and `AUR/design/auroral_stage72_balance_v423.json` document selection blind to the new posteriors.

`src/run_auroral_validation_v423.py` uses the v410 `run_one` path with `config/auroral_exact_v423.yaml`, seed 20261013 and D5 solver settings. CLI actions include preflight, status, case with `--analysis-order 0`, run with `--workers 3` and summarize. Production requirements hash initially changed when adding PyNeb. Restored `requirements-v3.txt` hash `57B007F2BC111C39C610B8B04D6CE5E3ADD74F6BF7878E3F2F0E52A3651B7480`, now matched. Isolated validation dependencies in `requirements-validation-v423.txt`. Pilot ≈185 s, remaining 71/71 in 4,809.36 s with three fresh workers. `AUR/exact/auroral_exact_summary_v423.json` records 72/72 valid, minimum weighted ESS 5,039.57. There is no reason to repeat these fits.

### D9. v423 direct-temperature implementation and outcome

`src/direct_te_validation_v423_vectorized.py` with `config/direct_te_validation_v423.yaml` imports panel loading, comparison and plotting routines from `src/direct_te_validation_v423.py`. Paired arrays avoid an outer product for H emissivities (`product=False`). A negative scale error led to explicit missingness for nonfinite or nonpositive errors. The scalar code expects all nine lines usable and lacks the same safeguards. The JSON label `paired_array_vectorized_equivalent` is **not an equivalence test**. Both writers target the same products. CSV and figure precede the atomic JSON, without per-object checkpoints. No separate scalar result was saved. D12 later tested whether the two implementations agree. Do not run either writer over this baseline.

1. Use the corrected v40 table and base per-line scales, independent Gaussian flux draws, 512 per object, seed 261013 plus row position. Individual [O II] uses 2.199 vs 2.41 for summed selection/fit. The comparison omits parts of the fitted floor, colour tilt and covariance. Require positive Hα, Hβ, 4363, 5007, 6584 and both [O II] members in a draw. These conditions couple all three reported direct diagnostics.
2. E = max(0, 2.5 log₁₀[(Hα/Hβ)/B]/(kHβ−kHα)), CCM89, B initially 2.86. One update using PyNeb H I 3→2 and 4→2 at estimated T and density when B lies in [2.6, 3.2]. Infer 4959 = 5007/2.98 and 6548 = 6584/2.95. These are branching assumptions.
3. [S II] inversion starting at 10,000 K, update at T₃, density 1–10,000 cm⁻³ with 100 fallback. Obtain T₃ from (4959+5007)/4363 via PyNeb `getTemDen`, 5,000–30,000 K. Adopt T₂ = 0.7 T₃ + 3,000 K within 4,000–30,000 K. O/H ≈ (O⁺ + O²⁺)/H⁺ and N/O ≈ N⁺/O⁺. T₂ ±1,000 K sensitivity covers oxygen only. Use PyNeb 1.1.32 default atomic data. Density fallback counts per draw were not archived.
4. Keep objects with ≥256 valid draws. Compare posterior medians, ordinary object bootstrap 10,000 resamples. Six aggregate checks require ≥50 usable, absolute median differences ≤0.20 dex for both abundances and ≤0.10 mag for E, and direct median inside IonRad q16–84 for ≥50% of objects for each abundance. **Containment** below means this direction only. It does not measure interval intersection or frequentist coverage against known truth.

`AUR/direct_te/direct_te_validation_v423.json` reports `prospective_direct_te_validation_complete` and all six checks true. **IonRad minus direct**, 65/72 usable.

| Quantity | Median [bootstrap 95%] | Mean | RMSE | Spearman | Containment |
|---|---:|---:|---:|---:|---:|
| 12 + log O/H, dex | +0.02421 [0.00168, 0.03138] | +0.06646 | 0.15327 | 0.93492 | 49/65 |
| log N/O, dex | +0.05439 [0.04179, 0.06268] | +0.04081 | 0.06979 | 0.97225 | 34/65 |
| E(B−V), mag | +0.01271 [0.00765, 0.02126] | +0.01279 | 0.02830 | 0.93029 | 50/65 |

Nested scaled 4363 S/N ≥5 (28) and ≥7 (19) give O/H median offsets +0.01871/+0.02421 dex, RMSE 0.05093/0.04609, ρ ≈0.943/0.977, containment 24/28 and 16/19. N/O offsets +0.06392/+0.06664 dex with containment **9/28 and 5/19**. For T₂ −1,000/+1,000 K the oxygen offsets become −0.03584/+0.06192 dex, RMSE 0.14789/0.17602 and containment 35/65 and 36/65. These are overlapping subsets and model sensitivities. Bootstrap intervals summarize this panel, without repairing selection or accounting for all systematic errors.

### D10. Read-only checks of v423 | exploratory

- Matched 72 identities across design, exact and direct rows on `analysis_order,row_index,source_row,plate,mjd,fiber` and checked observations. No overlap with the 1,000 by source row or object group. Checked 72 valid case records against exact provenance and 72 corresponding NPZ SHA-256 values. All eight recorded direct-result input hashes matched current bytes. Snapshot fingerprints for `AUR/direct_te/direct_te_validation_v423.csv` and `AUR/direct_te/direct_te_validation_v423.json` respectively are `512BD4133AA551A1A225A63A43BEFFBCD42E9AC19A6B215537883A6149B1B6C5` and `F157F133E16AF69E14D746E99C1EA72D76DD4BD62ABB3A89FD0F25D77F22A591`.
- Checked summary arithmetic from the CSV. All seven failed direct comparisons lie in lowest excitation tertile e0. Analysis orders 12, 13, 14, 16, 18, 19, 21 had 0, 236, 80, 54, 0, 9, 0 valid draws respectively. Usable e0_n0, e0_n1, e0_n2 counts 8/8, 5/8, 4/8 with oxygen RMSE about 0.214, 0.279, 0.272 dex. Other cells complete. Order 21 has observed 4363/5007 ≈0.34047. Measurement, model and temperature bounds are all possible causes.
- **Separate issue** at orders 17 (source 69502) and 44 (739184). Both [S II] errors negative for each, hence default density, both direct-valid. They do not explain the seven unusable targets. D12 tested both the ratio-only sign check and the density kept after a failed update.
- Direct-valid medians span only O/H ≈7.363–8.366 and E ≈0–0.267 mag. All ten absolute oxygen offsets >0.20 dex are positive with scaled 4363 S/N <5 (orders 2, 4, 10, 11, 17, 20, 27, 41, 46, 70). Post hoc diagnostics cannot become confirmatory exclusions.
- **PPC resolution defect.** In `src/run_sii_exact_pilot_v406.py` the replicated statistic uses (1 + count[Qrep ≥ Qobs])/(B + 1). For B = 64 the floor 1/65 exceeds 0.01 and only 1 exceeds 0.99. The lower-tail gate is unreachable. Two of 900 probability cases and ten of 72 auroral cases hit the floor, including orders 12, 18, 19 and 21. A floor hit need not be a true p < 0.01. D13 has the re-scored values. This concerns the predictive diagnostic, not by itself sampler convergence.

### D11. Two O/H solutions per galaxy (v4.2.4) | exploratory

`src/diagnose_branch_v424.py` with `config/branch_diagnosis_v424.yaml` → `R/branch_diagnosis_v424/branch_diagnosis_summary_v424.json`. Best solution of each of the 900 probability cases inside a low interval (7.3–8.2) and a high interval (8.4–9.0), with the v410 likelihood and priors, seed 20261213. 900/900 completed. Optimizer minus Nautilus maximum log likelihood has median +0.076 and minimum −1.10.

- Rank correlation with log M★ (n = 799): recorded posterior median O/H −0.696, best high solution +0.323, posterior fraction with O/H ≥ 8.4 −0.550.
- For log M★ > 10 (n = 373), the median difference high minus low is +0.607 in log posterior density and −0.355 in log likelihood. The high solution has the higher density in 69.7% and lies at the grid limit (9.0) in 56.6%. The median posterior fraction with O/H ≥ 8.4 is 0.029.
- Median low solution O/H 7.680, U −3.588, N/O −0.430. Median high solution O/H 8.989, U −2.513, N/O −0.832. Against the Nicholls et al. (2017) relation the N/O values are +1.10 and −0.16 dex.
- Median line preference (low minus high, conditional log density): [Ar III] +0.29, [Ne III] +0.15, He I −0.15, all others within ±0.07, 4363 +0.01.

Prior volume and the grid limit are the leading explanation. The evidence of each branch was not computed, so this is not proven. Read `BRANCH_DIAGNOSIS_V424.md`.

### D12. Agreement of the two direct-temperature implementations (v4.2.4)

`src/direct_te_parity_v424.py` with `config/direct_te_parity_v424.yaml` → `R/direct_parity_v424/direct_parity_summary_v424.json`. Both implementations received the same recorded flux draws, 2,592 of 36,864 (all 512 for orders 17, 21, 25 and 34, the first 8 for the others).

- On draws valid in both, all outputs are identical. The recorded rows of the four complete orders were reproduced.
- Validity differs only through [S II]: 0 mismatches in 1,787 draws with both fluxes positive, 475 in 520 with an invalid [S II] error and 285 in 285 with one nonpositive flux. The vectorized version assumes 100 cm⁻³ there and the scalar version rejects the draw.
- Under the scalar rule orders 17, 25 and 44 lose their direct value (65 → 62). The six aggregate checks pass either way.
- Both versions keep the first density when the temperature-corrected update fails (17 draws in 14 objects).
- The scalar `analyze_object` stops with an error on order 17, whose [S II] errors are negative.

### D13. Predictive check at adequate resolution (v4.2.4)

`src/ppc_rescore_v424.py` with `config/ppc_rescore_v424.yaml` (frozen before the run) → `R/ppc_rescore_v424/ppc_rescore_summary_v424.json`. For Gaussian replicates with the likelihood covariance, the p-value of each posterior draw is the χ² survival probability with one degree of freedom per fitted flux, here averaged over 400 draws. 4,000 simulated replicates agree within 0.026.

- Frozen criterion (at least 90% of the 900 probability cases inside [0.01, 0.99]): recorded 100%, re-scored 99.8%. It passes both ways.
- Auroral panel (no pass limit): 11/72 below 0.01, 7/72 below 0.001. He I 5876 is the worst line in 8 of the 11 and 4363 in the other 3.
- He I 5876 residual beyond 2σ in 24/71 auroral cases (median +1.20σ) against 38/899 probability cases (median −0.30σ).
- Probability order 681 fails because its catalogue [Ar III] flux is −12.5 ± 0.7.
- 372 of the 373 galaxies with log M★ > 10 pass, so this check does not detect the wrong O/H branch.

### D14. Effect of the N/O prior on saved samples (v4.2.4) | exploratory

`src/nitrogen_prior_reweighting_v424.py` with `config/nitrogen_prior_v424.yaml` → `R/nitrogen_prior_v424/nitrogen_prior_summary_v424.json`. Importance weights replace the flat `logNO` prior by a normal distribution around the Nicholls et al. (2017) N/O–O/H relation, normalized at each O/H. Widths and primary choice (0.2 dex, total abundances) were fixed before the run.

| N/O prior | ρ(log M★, O/H), n = 799 | MPA/JHU minus IonRad, dex | ρ with MPA/JHU | ESS ≥ 100 |
|---|---:|---:|---:|---:|
| Flat | −0.696 | +1.068 | −0.870 | 799 |
| 0.1 dex | +0.646 | +0.177 | +0.741 | 342 |
| **0.2 dex** | **+0.569** | **+0.160** | **+0.679** | **485** |
| 0.3 dex | +0.345 | +0.216 | +0.440 | 616 |

- For log M★ > 10, 64% of the cases have fewer than 100 effective samples. A check at the two optima of D11 (added after the first run) gives the same answer without that limit: +15.0 in log posterior for the high solution, preferred in 98.7%.
- The median O/H above log M★ = 10 becomes 8.90, against the grid limit of 9.0. This is no corrected abundance.
- The auroral panel hardly changes (O/H RMSE 0.153 → 0.156 dex), so it cannot choose between the priors.
- A prior built on the N/O–O/H relation cannot be used to study that relation.

### D15. Matched comparison with HII-CHI-mistry (v4.2.4) | exploratory

`src/hcm_comparison_v424.py` and `src/hcm_wrapper_v424.py` with `config/hcm_comparison_v424.yaml` (frozen before the run) → `R/hcm_comparison_v424/compare/` (outside git). HII-CHI-mistry v6.3 (HCm) ran unchanged on the fluxes and errors that IonRad fitted, corrected for attenuation. R1 uses BPASS models and the standard template of HCm, which limits U at each O/H. R2 is R1 without the template. R3 is R1 with POPSTAR models. 2,916 fits, with one galaxy left without an estimate.

| | R1 | R2 | R3 |
|---|---:|---:|---:|
| ρ(log M★, O/H), n = 798 (IonRad −0.695) | +0.600 | −0.097 | +0.585 |
| Median O/H for log M★ > 10 (n = 373) | 8.75 | 8.23 | 8.77 |
| Nearer the high IonRad solution than the low one | 96.2% | 25.5% | 96.2% |
| log U nearer that of the high solution | 3.5% | 0.3% | 3.2% |
| RMSE against direct O/H, n = 65 (IonRad 0.153) | 0.072 | 0.072 | 0.070 |

- The frozen two-way rule reads "high solution supported". The other checks fixed before the run show that this comes from the template. The massive galaxies take the low log U that it allows, and without it O/H stays near 8.2 at every mass. Do not cite R1 as support for the high solution.
- R2 is formally inconclusive. It missed "low solution supported" by two galaxies (74.5% against 75%).
- The N/O of HCm also changes with the template (post hoc check), so it is no independent evidence.

## E. File map

```text
.
├─ README.md                        overview and status
├─ docs/RESEARCH_RECORD.md          this file
├─ docs/decisions/                  one note per decision, listed in docs/README.md
├─ docs/DATA_AND_ARTIFACTS.md       input data, hashes and files kept outside git
├─ config/                          versioned scientific and runtime settings
├─ src/  tests/  scripts/           pipeline, tests and launch scripts
├─ runs/ionrad_v3_20260910/         R, compact evidence of every version
│  ├─ validation/ gate_a/ gate_b/ gate_c/ gate_d/ gate_f/
│  ├─ recovery/ recovery_v39/ prebatch_v39/
│  ├─ observation_model_v410/reference_stage1000/    REF
│  ├─ exact_population_v419/ conditional_hardness_v421/
│  ├─ benchmark_v422/ direct_te_v422/
│  ├─ auroral_validation_v423/                       AUR
│  └─ auroral_audit_v424/ branch_diagnosis_v424/ direct_parity_v424/
│     ppc_rescore_v424/ nitrogen_prior_v424/
└─ IonRad_Inference_Paper.tex       draft on hold, older than v4.2.2
```

| Path(s) | Role |
|---|---|
| `R/PIPELINE_STATE.json`, `config/auroral_exact_v423.yaml` | Status fields that were never updated (v4.2.2 state and `prepared_not_started`). Trust the result files. |
| `R/code_manifest.json`, `src/provenance_v3.py` | Fingerprints of the frozen code and configuration. Each stage also records its own hashes. |
| `data/processed/galaxies_selected_raw_v3.csv.gz`, `data/processed/galaxies_selected_observation_v40.csv.gz` | Two 200,974-row tables, the selection and the corrected flux input (kept outside git, see `docs/DATA_AND_ARTIFACTS.md`). |
| `R/gate_c/emulator/` | Frozen emulator with its scalers and local residual model. Use them together. |
| `R/gate_f/survey_v39/stage_1000/rows.csv` | Frozen design of the 1,000 reference galaxies, with panel roles and weights. |
| `REF/`, `AUR/` | Summaries and tables of the reference fits and of the auroral panel. Their posterior samples are outside git. |
| `R/exact_population_v419/`, `R/exact_population_v4191/` | Withheld distributions and the selection diagnostic. |

No matched BOND comparison and no full-catalogue posterior product exist yet. The results of the HII-CHI-mistry comparison (D15) are outside git.

## F. Open problems

| Priority | Open issue and evidence | Impact, attempts and most useful discriminator |
|---|---|---|
| P0 | Oxygen rank reversal of v422 against the positive direct agreement of v423 (D7–D10) | Traced to the choice between two O/H solutions and to the free N/O (D11, D14). HII-CHI-mistry does not settle that choice (D15). The grid ends at 9.0, so no corrected value exists. Next: BOND on the same objects, an extended grid and the prospective ablation. Do not average incompatible scales. |
| P0 | Direct validity is strongly excitation-dependent. 7/24 unusable in e0, 0/48 elsewhere. High-S/N nitrogen containment falls below the aggregate criterion. | Audited in `AURORAL_VALIDATION_DECISION_V423.md`. The 4363-selected subset misses much cold, metal-rich gas. Validation outside that subset is still required. |
| P0 | Two-zone T₂ and N⁺/O⁺ assumptions of the direct method | The solver comparison is resolved (D12). Alternative temperature and ionization prescriptions are still untested for N/O. |
| P0 | Shared spectra, selection and likelihood inputs. 4363 already informs IonRad. Selection uses raw v3 Hβ, Te uses corrected v40. Independent optical line errors in the direct calculation. | A comparator can agree because noise is shared. Test held-out auroral prediction and joint error sensitivity. Do not call direct estimates independent truths. Selection was frozen before fitting. Evidence does not establish full preregistration of every solver choice before fits. |
| P0 | Predictive check and input quality (D13) | Re-scored with adequate resolution. 11/72 auroral spectra are poorly reproduced, mostly through He I 5876. 32 of 179,858 selected spectra have a line below −5 formal errors and need a flag before any new fit. |
| P1 | δ improves some residuals but shifts oxygen markedly, uncertain family weights and correlated nuisance directions (D1, D5). | Current benefits of physical expansion have not been isolated. Test branch mass, amplitude, N/O, prior and envelope changes separately against untouched truths. Existing line screens are preliminary. |
| P1 | DIG, two-zone pressure and density saturation. 552/900 have both [S II] lines at scaled S/N ≥3 with physical ratios, only 48/900 have 1σ upper ratio below 1.35 per v422. | U and nH cannot be promoted from information gain alone. Compare electron density only in sensitive regimes. Test independent density and ionization tracers. |
| P1 | Hardness family dependence. For h_Oplus, information passes in 88.6% vs 35.3% with vs without [Ne III] detection in v421. | Detection and excitation covary. This is an association, not isolated predictive value. Require matched line ablations, source prior sensitivity and out-of-family SEDs before stronger claims. |
| P1 | Selection support and acceleration failed independently (D6). | Reweighting cannot populate empty regions. Faster inference cannot repair biased physics. Define a parent selection model or restrict the estimand. A new accelerator needs fresh test data. |
| P2 | Manuscript and figures predate current hold. No established superiority or approved publication package. | IZI, HII-CHI-mistry, BOND and NebulaBayes already address overlapping questions. Demonstrate incremental recovery or report the limitation. Rebuild claims from the applicable run only. |

**Addressed or contained.** The old catalogue was withdrawn, a new identity ledger built, pressure and DIG failures documented and restricted, local emulator uncertainty calibrated under revised criteria, weighted ranks corrected, memory growth mitigated for completed runs, PyNeb dependencies separated, the two direct solvers compared and the predictive check re-scored. The original 120k experiment and a generic rerun of the grid are not current blockers. A safe completed run does not establish that all causes of past restarts have been removed.

## G. Next steps

### P0, done in v4.2.4

1. Record and residual audit of v423, with every target accounted for (`AURORAL_VALIDATION_DECISION_V423.md`).
2. Comparison of the two direct solvers (D12).
3. Predictive check at adequate resolution (D13, `PPC_RESCORING_V424.md`).
4. Cause of the reversed O/H trend (D11 and D14, `BRANCH_DIAGNOSIS_V424.md`, exploratory).
5. Matched comparison with HII-CHI-mistry (D15, `HCM_COMPARISON_V424.md`, exploratory).

### P1, high priority

1. **Matched benchmark.** HII-CHI-mistry is done (D15). Pin versions, grids and priors of BOND and, where feasible, IZI. Run them on the D7 and D8 objects, kept separate. Freeze common lines, missing and upper-limit treatment, error scales, attenuation, flux normalization and N/O assumptions. Deliver matched tables, valid fractions and residual and rank plots by excitation, metallicity support and S/N. Define direction and uncertainty checks in advance for low and high excitation. A favourable subset alone cannot reopen O/H.
2. **Grid above 12 + log(O/H) = 9.0.** More than half of the high solutions of massive galaxies sit at the current limit (D11). No metal-rich value can be quoted before this.
3. **Prospective ablation.** Start with free N/O against a documented N/O–O/H prescription. Freeze an independent simulation bank, seeds, sample sizes, truth distributions, mismatch families, acceptance limits and multiplicity policy **before opening outcomes**. Include truths both near and away from the fixed relation. Then compare full BPASS with compressed hardness, correlated with diagonal discrepancy, flux with Gaussian ratios, with and without the shared [S II] δ, and the full line set with strong lines only. Record bias, RMSE, coverage, interval width, predictive residuals, failure rates and branch recovery per regime. The existing pilots and the v417 holdout cannot serve as this fresh bank.
4. **Raw-spectrum pilot.** Obtain 200–500 SDSS spectra with verified plate/MJD/fibre, random controls and strata in S/N, excitation and abundance proxies. Fit continuum and lines jointly. Prioritize [N II] 5755 and [S III] 6312 for cooler gas, then [O II] 7320+7330, He II 4686, [Ar IV] 4711/4740 and [Cl III] 5517/5537. [S III] 9532 is outside DR7 coverage and 9069 reaches only about 2.46% of canonical targets per v422. Measure reliable detection before expanding the grid, and include nondetections.
5. **Independent predictive challenge.** Choose a modest subset in both excitation regimes in advance. Omit 4363 from the fit and predict it, accounting for detection selection. Quantify the probability of each O/H branch and its dependence on the priors and structural weights. Claims shaped by v423 results need a separate validation sample.

### P2, later

1. **Choose the paper and the scale.** A methods paper can report where identification succeeds and fails, even if the external disagreement persists. A population paper needs a defined question such as N/O at fixed mass, validated quantities and a supported selection model. At 287 s per exact case, 168,211 cases cost roughly 559 serial worker-days before overhead.
2. **Reconcile the manuscript.** Audit equations against the code, label model-conditioned and withheld quantities, and replace superseded figures. Complete when every table and caption traces to a frozen input and reporting rule.
3. **Long runs.** Start with one case and inspect memory, committed bytes, free disk and checkpoint integrity. Use one fresh process per case, at most three at a time, with one BLAS thread each. Re-estimate wall time from measured throughput.

## H. Standing rules

- Distinguish 200,974 spectra, 179,858 after EW, 168,211 unique targets, 100 stress, 900 probability and 72 additional auroral targets. The last 72 contribute **zero population weight**. Keep all seven direct failures visible.
- Preserve fixed membership, row provenance, signed fluxes, post-depletion abundances, free nitrogen in the reference, BPASS generator support, shared sulphur ratio and covariance units. Never report literal stellar temperatures from hardness or total density from a saturated doublet.
- Do not reuse the v1 catalogue, transfer v402 interval factors blindly, re-open the v417 test for tuning, report v420 ordinary-rank corrections or treat the exploratory MAP correlation as a discovery.
- The v423 residual sign (IonRad minus direct) is the reverse of the strong-line benchmark (comparator minus IonRad). Direct containment is a one-way point-in-interval diagnostic with shared data. Computational validity, physical recoverability and population validity are separate.
- Treat provenance mismatches as findings. Preserve hashes, failures, frozen thresholds and negative results. When a criterion changes, document the reason and both outcomes.
