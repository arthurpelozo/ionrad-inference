# IonRad v3.9: scientific validation of the modeling assumptions

> **Status update — 27 September 2026.** The 4,877-model grid, independent
> emulator validation, covariance calibration, SBC, and 256-case same-family
> recovery are complete. The high-EW selection contains 179,858 spectra but
> only 168,211 canonical unique targets after the official MPA/JHU repeat graph
> is collapsed at 100 km/s. The remaining pre-batch blockers are the 118
> out-of-family and 192 selection-forward recoveries. Exact stages 100 and
> 1,000 follow only if they pass; exact full-catalog MCMC is computationally
> blocked pending validation of an accelerated method. See
> [PREBATCH_TECHNICAL_AUDIT_V39.md](PREBATCH_TECHNICAL_AUDIT_V39.md).

**Review date:** 16 September 2026  
**Current decision:** the physical model and exact reference sampler are
accepted for the remaining synthetic gates and, conditionally, stages 100 and
1,000. No full population run is authorized.

## Executive judgment

The central diagnosis was correct: the old analysis could not be repaired by
editing its prose or reusing its posteriors. The source spectrum, gas structure,
dust convention, likelihood, emulator validation, sample identity, and
selection scope all affect the inferred parameters. IonRad v3 therefore
rebuilds the analysis from the official raw catalogs.

I agree with keeping hardness as a physical dimension, but not with assigning a
literal stellar effective temperature or burst age to an integrated SDSS fiber.
The source-library audit and a dedicated Cloudy collision test show that
variance explained in a few photon ratios is not a sufficiency test for a full
ionizing SED. Spectra nearly coincident in
\((h_{\rm He},h_{\rm O^+})\) change [Ne III]/H-beta by as much as 0.264 dex.
The final model consequently uses latent BPASS generator coordinates to select
the complete spectrum. Photon ratios are derived outputs only.

I also agree that fixed density, nitrogen scaling, and a single idealized source
must not be silently assumed. The scientifically defensible implementation is
not to add every effect as a weakly identifiable per-galaxy axis. It is to:

1. infer the compact set that the optical lines can plausibly constrain;
2. test coherent alternative physics in matched Cloudy experiments;
3. propagate a conservative correlated discrepancy for selected global
   assumptions;
4. require independent same-family and out-of-family recovery; and
5. condition every population statement on the actual selection.

The machine-readable status is now fail-closed and accepted for production:
the user launch may begin only while the complete preflight remains green.

## Is the proposed abstract representative?

It is representative in motivation and overall method, but the original wording
needs three qualifications.

- “Abundance patterns” is too broad if read as per-object inference. N/O is a
  continuous galaxy parameter; S/O and Ne/O are matched global perturbations
  used in the discrepancy and recovery tests.
- “Hardness” means derived BPASS photon ratios, not a blackbody temperature or
  a literal stellar-population age. The emulator receives latent generator
  coordinates so that the complete SED is preserved.
- The posterior includes observational, local correlated emulator, and
  pilot-derived structural uncertainty. Population results do not yet exist;
  they remain conditional on the user-initiated production and validation
  gates.

The corrected abstract has been inserted into
**IonRad_Inference_Paper.tex**. It reports the completed sample and pilot
validation, and explicitly says that the 4,877-model production grid and survey
posteriors remain pending.

## Final object-level model

The posterior has eight coordinates:

| Coordinate | Interpretation | Treatment |
|---|---|---|
| \(12+\log({\rm O/H})_{\rm gas}\) | realized post-depletion gas-phase oxygen abundance | inferred |
| \(\log U\) | illuminated-face ionization parameter | inferred |
| \(\log({\rm N/O})\) | gas-phase nitrogen-to-oxygen ratio | inferred independently of O/H |
| \(\log n_{\rm H}\) | input hydrogen density in cm\(^{-3}\) | inferred; not relabeled as a uniform electron density |
| \(\log t_{\rm gen}\) | latent BPASS binary-burst generator coordinate | inferred internally; never cataloged as galaxy age |
| \(\log Z_{\star,{\rm gen}}\) | latent BPASS source-metallicity coordinate | inferred internally; never cataloged as galaxy metallicity |
| \(E(B-V)\) | attenuation internal to the target galaxy | inferred |
| \(\log A\) | positive intrinsic H-beta flux normalization | nuisance |

The latent coordinates generate the complete BPASS SED and are independent of
gas O/H. Four hardness diagnostics at the He, O+, Ne+, and He+ thresholds are
derived from posterior draws. Each is masked when recovery/SBC fails or an
object's information gain and variance shrinkage are insufficient.

## Resolution of the 23 scientific proposals

| # | Proposal | Final decision |
|---:|---|---|
| 1 | Replace blackbodies with population spectra | **Accepted.** BPASS v2.3 replaces blackbodies. |
| 2 | Parameterize spectral hardness | **Accepted through full-SED generator coordinates.** A 24-model Cloudy collision test rejects the two-raw-hardness representation. |
| 3 | Decouple stellar and gas metallicity | **Accepted.** Stellar metallicity is an independent generator coordinate. |
| 4 | Test binary versus single evolution | **Accepted as structural physics.** Binary burst is the baseline; single burst is matched and held out. |
| 5 | Vary IMF and upper-mass cutoff | **Deferred global sensitivity.** The present optical data do not justify a per-galaxy IMF parameter. |
| 6 | Test burst versus continuous/recent SFH | **Accepted as structural physics.** Constant-SFH binary and single spectra at several durations are matched alternatives. |
| 7 | Infer density | **Accepted.** The reported quantity is input \(n_{\rm H}\), with the ionization-zone caveat. |
| 8 | Compare density and pressure laws | **Accepted.** Constant density is the interpretable baseline; gas- and total-pressure variants enter discrepancy and recovery. |
| 9 | Leave N/O free | **Accepted.** No deterministic N/O--O/H sequence is imposed. |
| 10 | Add S/O and Ne/O parameters | **Accepted as global perturbations, not per-object axes.** Each is tested at \(\pm0.15\) dex. |
| 11 | Vary the broader abundance pattern and alpha/Fe | **Expanded global sensitivity.** C/O, He/H, and Ar/O are tested in addition to S/O and Ne/O; material cases enter the discrepancy envelope, not the per-object vector. |
| 12 | Model depletion and grains | **Accepted.** The baseline is Jenkins \(F_*=0.5\) plus ISM grains, calibrated at fixed realized gas O/H and N/O; \(F_*=0,1\) are matched alternatives. |
| 13 | Compare attenuation laws | **Accepted as likelihood sensitivity.** CCM89 \(R_V=3.1\) is primary and Calzetti00 is prespecified; \(R_V\) is not free per object. |
| 14 | Predict intrinsic Balmer ratios | **Accepted.** Cloudy predicts H-alpha, H-gamma, and H-delta; 2.86 is retained only where the historical selection must be reproduced. |
| 15 | Fit measured fluxes with a normalization | **Accepted.** H-beta is measured, negative weak numerators are retained, and no noisy denominator is made Gaussian by division. |
| 16 | Propagate correlated, local emulator uncertainty | **Accepted.** The independent 512-model validation supplies local covariance shrunk toward a global covariance. |
| 17 | Address integrated/multi-zone spectra | **Accepted as explicit robustness.** Two-H II-region mixtures over eight domain anchors must pass out-of-family recovery. |
| 18 | Infer a DIG fraction | **Not accepted as a per-object axis; accepted as explicit robustness.** H-beta-weighted DIG fractions 0.1, 0.2, and 0.4 must pass or quantify bias. |
| 19 | Account for shocks/weak AGN | **Partly accepted through scope and posterior predictive checks.** A free mixture awaits identifiable templates. |
| 20 | Add density-bounded models/escape | **Accepted as an extreme held-out stress test.** No escape fraction is inferred from O32 alone. |
| 21 | Vary geometry | **Accepted as global physics.** Open is primary and closed spherical is matched. Inner radius is not added as a scale-degenerate axis. |
| 22 | Use a hierarchical population model | **Deferred until the object-level engine and selection likelihood are validated.** Hierarchy without selection would give precise inference for the wrong population. |
| 23 | Remove hard line selection/model selection | **Not silently changed.** The historical selection is reproduced and explicitly conditions the target population; parent-population claims are forbidden. |

These choices agree with the literature where evidence exists. BPASS plus
photoionization calculations show that binary evolution can sustain hard
spectra at later ages ([Xiao et al. 2018](https://academic.oup.com/mnras/article/477/1/904/4944905)),
and BPASS abundance work motivates separating stellar composition from a
single nebular O/H label ([Byrne et al. 2022](https://arxiv.org/abs/2203.13275);
[Nicholls et al. 2017](https://arxiv.org/abs/1612.03546)). Cue independently
demonstrates that neural Cloudy emulation can expose flexible ionizing-source
information while leaving several abundance and gas coordinates free
([Li et al. 2025](https://arxiv.org/abs/2405.04598)).
Photoionization-based ionization-correction work treats C, Ne, S, and Ar as
distinct abundance and ionization uncertainties, while empirical He studies
use He I 5876 explicitly as an abundance diagnostic
([Amayo et al. 2021](https://academic.oup.com/mnras/article/505/2/2361/6280963);
[Valerdi et al. 2021](https://academic.oup.com/mnras/article/505/4/5460/6302388)).

## Completed empirical validation

### Source manifold

- Audited burst-source rows: 286 over \(6\leq\log(t/{\rm yr})\leq7\).
- Variance explained by the first two components of four audited photon
  ratios: 0.992195. This is descriptive only.
- Nonmonotonic age--\(h_{\rm O^+}\) tracks: 25/26.
- Constant-SFH spectra were constructed independently and also fail the
  one-coordinate 99% criterion.

Four close-neighbor spectral pairs were run at three nebular anchors (24/24
successful Cloudy models). Although the pairs are nearly identical in
\((h_{\rm He},h_{\rm O^+})\), their maximum line shifts are 0.264 dex in
[Ne III] 3869, 0.156 dex in [O III] 4363, and 0.112 dex in [O III] 5007.
This rejects the raw two-hardness parameterization and validates preserving
the complete SED through generator coordinates.

### Dust-abundance convention

The dust calibration converged in two Cloudy iterations at each tested
depletion strength:

| \(F_*\) | metal compensation (dex) | nitrogen compensation (dex) | final gas-abundance error |
|---:|---:|---:|---:|
| 0.0 | +0.0105 | +0.0985 | numerical zero |
| 0.5 | +0.1230 | -0.0140 | numerical zero |
| 1.0 | +0.2355 | -0.1265 | numerical zero |

This convention is essential: otherwise “dust sensitivity” would partly be a
hidden change in the parameter called gas-phase O/H. Modern Cloudy work finds
that depletion has nontrivial and degenerate effects on optical lines and
thermal balance ([Gunasekera et al. 2023](https://academic.oup.com/mnras/article/520/3/4345/7017850)).

### Matched Cloudy pilots

All 160 calculations succeeded: 20 configurations at eight identical physical
anchors. The duplicate \(F_*=0.5\) baseline differs by exactly zero. The
maximum realized abundance errors are \(8.69\times10^{-5}\) dex in O/H and
\(7.98\times10^{-5}\) dex in N/O.

| Alternative group | median absolute shift range (dex) | maximum shift (dex) | Interpretation |
|---|---:|---:|---|
| source family/SFH | 0.0027--0.0113 | 0.610 | material in high-ionization lines |
| stellar-metallicity move | 0.0145--0.0284 | 0.397 | demonstrates need for independent generator; not added to discrepancy |
| \(F_*=0,1\) | 0.0382--0.0445 | 0.326 | material |
| gas/total pressure | 0.0075--0.0093 | 0.262 | material for selected low-ionization lines |
| closed sphere | 0.0136 | 0.073 | intermediate sensitivity |
| Lyman optical depth 1 | 0.1239 | 3.819 | qualitatively extreme; dominated by [O I] |
| S/O or Ne/O \(\pm0.15\) | 0.0019--0.0061 | 0.150 | concentrated in the corresponding element's lines |

Line shifts are not parameter biases. The out-of-family posterior recovery is
the gate that decides whether the baseline plus discrepancy yields acceptable
O/H, U, N/O, density, and attenuation under these alternatives.

### Supplemental v3.1 pilots

All 120 supplemental Cloudy calculations also succeeded at eight anchors. The
global abundance tests found maximum shifts of 0.060 dex in [O III] 4363 for
C/O offsets of ±0.30 dex, 0.052 dex in He I 5876 for He/H offsets of ±0.05
dex, and 0.200 dex in [Ar III] 7135 for Ar/O offsets of ±0.20 dex. A
prespecified 0.05-dex materiality rule is applied by abundance family, so both
signed directions of C/O, He/H, and Ar/O enter the abundance-pattern envelope.
They are not promoted to per-galaxy parameters.

The same design provides eight DIG components and eight secondary H II-region
components. Flux-space mixing generates 24 DIG cases at H-beta fractions 0.1,
0.2, and 0.4, plus 16 two-H II-region cases at secondary fractions 0.25 and
0.50. A further 48 expanded physical alternatives cover source family, dust,
pressure, geometry, and adversarial optical depth. Together with the original
30 held-out matched cases, the post-emulator out-of-family suite contains 118
recoveries.

### Structural discrepancy

Six anchors construct a low-rank 14-line physical displacement basis, with
declared equal total weight for source/SFH, dust/depletion, pressure structure,
geometry, and abundance pattern. Material C/O, He/H, or Ar/O supplemental
directions are added to the abundance group. Two disjoint original anchors are
reserved for recovery. Generator-coordinate moves are excluded because the
production model already represents that freedom.

This envelope is deliberately conservative and is not an empirically learned
population distribution. The extreme optical-depth pilot is excluded from
the nominal envelope and retained as an adversarial [O I]-sensitive test. The combination of simulator discrepancy
and calibration parameters can be non-identifiable, a known issue in computer
model calibration ([Kennedy & O'Hagan 2001](https://rss.onlinelibrary.wiley.com/doi/10.1111/1467-9868.00294)).
That is why the covariance alone cannot authorize scientific interpretation.

The final rank-4 correlated basis preserves 96.18% of the simulated physical
variance, above the prespecified 95% minimum; omitted marginal variance is
retained as a diagonal residual. The exact mean-one lognormal conversion from
dex discrepancy to flux moments passes its audit. The largest error that a
discarded first-order Jacobian approximation would have produced is 3.48%, so
the likelihood correctly retains the exact transformation.

## Sample reconstruction and selection diagnosis

The table is rebuilt from the official 927,552-row MPA/JHU DR7 source. The
official release documents that the flux uncertainties are formal
underestimates and supplies repeat-observation scale factors
([MPA/JHU raw-data documentation](https://wwwmpa.mpa-garching.mpg.de/SDSS/DR7/raw_data.html)).
IonRad applies these factors in the likelihood.

The frozen historical waterfall is:

| Selection step | Rows |
|---|---:|
| input quality | 773,728 |
| H-alpha and H-beta raw S/N \(>5\) | 412,450 |
| plus [O III] 5007 raw S/N \(>5\) | 278,141 |
| plus [N II] 6584 raw S/N \(>5\) | 273,116 |
| plus Kauffmann BPT | 200,974 |

If the recommended repeat-spectrum factors were applied before selection, an
effective S/N \(>5\) would leave 170,217 four-line rows and 135,886 after BPT.
The current target is therefore the explicitly raw-error-selected sample, not
the parent star-forming population.

The primary EW(H-alpha) \(>14\) Angstrom subset has 179,858 spectra and 168,211
canonical unique targets after repeat observations are collapsed. CALIFA
associates this regime with star-forming complexes, but explicitly warns that
kiloparsec-resolution regions are not pure H II regions
([Lacerda et al. 2018](https://academic.oup.com/mnras/article/474/3/3727/4655196);
[Vale Asari et al. 2019](https://academic.oup.com/mnras/article/489/4/4721/5561494)).
Thus “H II-dominated proxy” is defensible; “pure H II sample” is not.

## Likelihood and computation judgment

The new likelihood is scientifically preferable to Gaussian line ratios.
Ratios with a noisy Gaussian denominator have non-Gaussian, asymmetric
distributions ([Wesson et al. 2016](https://academic.oup.com/mnras/article/459/4/3475/2623995)).
IonRad instead models the measured flux vector, including H-beta and negative
weak numerators, with a positive intrinsic H-beta amplitude. The covariance
combines scaled measurement errors, a 1% calibration floor, local correlated
emulator residuals, and the structural envelope. Dex residuals are converted
to linear-flux covariance with exact mean-one correlated lognormal moments;
unlike covariance units are never added. Floors of 3% and 5%, Calzetti
attenuation, and [O I] omission are small-stage sensitivities.

The MCMC validity criteria use integrated autocorrelation time and effective
sample size. The emcee documentation specifically warns that walkers in one
ensemble are not independent chains
([emcee convergence guide](https://emcee.readthedocs.io/en/stable/tutorials/autocorr/)).
Two independent ensembles are therefore required for the 100- and
1,000-object stages. Formal prior-predictive SBC tests rank uniformity, while
independent same-family Cloudy recovery checks bias and interval coverage
([Talts et al. 2018](https://arxiv.org/abs/1804.06788)).

## Production design and post-launch gates

The design contains:

- 4,096 Sobol training points plus 13 center/axis anchors: 4,109;
- 512 independently seeded emulator-validation points;
- 256 independently seeded posterior-recovery points;
- 4,877 Cloudy models total, with no duplicate physical tuples.

After the user launches the large pipeline, it must stop on any failed gate:

1. complete and aggregate all provenance-valid Cloudy models;
2. validate multivariate observed-domain coverage;
3. pass the independent 512-model emulator tests in dex, including error as a
   function of distance from training points;
4. pass formal SBC and 256 same-family noise-recovery cases;
5. pass held-out physical, DIG, and multi-HII recovery;
6. forward-simulate the exact selection for negative, zero, and positive
   intrinsic O/H--U correlations;
7. prepare a deterministic 100-target stress panel and a dual-panel 1,000
   design with a 900-target probability sample from 168,211 unique targets;
8. pass convergence, integrity, boundaries, global PPC, and per-line residual
   trends before each advancement;
9. pass prior, calibration-floor, attenuation-law, and [O I]-omission checks at
   100 and 1,000 objects before advancing; and
10. validate an accelerated method against the exact stages before any larger
    catalog is authorized.

Observed residuals are tested by line against both BPT coordinates, H-alpha
equivalent width, and minimum primary-line S/N. These diagnostics integrate 128
posterior draws per object and include a replicated-discrepancy predictive
p-value. Hardness prior dominance does
not invalidate otherwise adequate gas-parameter inference, but it blocks
population hardness claims and masks the affected per-object hardness values.

## Publication judgment

The methodology completed so far is internally coherent and ready for the
remaining synthetic gates. The article is not yet a final empirical
population paper because the following do not yet exist:

- validated population distributions or correlations;
- complete out-of-family and selection-forward recovery outcomes;
- stage posterior-predictive results; and
- a release catalog.

No text should claim those results in advance. After the pipeline passes, the
manuscript must add the actual emulator metrics, recovery bias/coverage, stage
diagnostics, posterior distributions, sensitivity results, and catalog
description. If any gate fails, the correct response is to revise the model or
restrict the claim, not to lower the threshold after seeing the result.

## Primary literature used for the validation

- [MPA/JHU DR7 raw measurements and recommended error factors](https://wwwmpa.mpa-garching.mpg.de/SDSS/DR7/raw_data.html)
- [Xiao, Stanway & Eldridge 2018: BPASS binary populations with Cloudy](https://academic.oup.com/mnras/article/477/1/904/4944905)
- [Byrne et al. 2022: BPASS abundance dependence](https://arxiv.org/abs/2203.13275)
- [Nicholls et al. 2017: abundance scaling in stars and nebulae](https://arxiv.org/abs/1612.03546)
- [Li et al. 2025: Cue photoionization emulator](https://arxiv.org/abs/2405.04598)
- [Kewley et al. 2019: ISM pressure and density diagnostics](https://arxiv.org/abs/1908.05504)
- [Gunasekera et al. 2023: depletion effects in H II regions](https://academic.oup.com/mnras/article/520/3/4345/7017850)
- [Amayo et al. 2021: C, Ne, S, and Ar ionization corrections and depletion](https://academic.oup.com/mnras/article/505/2/2361/6280963)
- [Valerdi et al. 2021: He I 5876 as a helium-abundance diagnostic](https://academic.oup.com/mnras/article/505/4/5460/6302388)
- [Wesson et al. 2016: distributions of emission-line ratios](https://academic.oup.com/mnras/article/459/4/3475/2623995)
- [Lacerda et al. 2018: EW(H-alpha) DIG/SF regimes](https://academic.oup.com/mnras/article/474/3/3727/4655196)
- [Vale Asari et al. 2019: DIG effects on integrated metallicity estimates](https://academic.oup.com/mnras/article/489/4/4721/5561494)
- [Bassett et al. 2019: O32 is not a unique LyC-escape proxy](https://academic.oup.com/mnras/article/483/4/5223/5237720)
- [Kennedy & O'Hagan 2001: computer-model discrepancy](https://rss.onlinelibrary.wiley.com/doi/10.1111/1467-9868.00294)
- [Talts et al. 2018: simulation-based calibration](https://arxiv.org/abs/1804.06788)
- [emcee integrated-autocorrelation guidance](https://emcee.readthedocs.io/en/stable/tutorials/autocorr/)
