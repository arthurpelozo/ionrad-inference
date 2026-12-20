# IonRad v4.0.3: physical-extension strategy

## Decision

The project should not add several weakly identifiable galaxy-level parameters
to the production posterior.  Instead it should release three explicitly
different levels of physical information:

1. **Direct observables:** calibrated line ratios and residuals with no claim
   that a one-zone model uniquely converts them into a physical parameter.
2. **Conditional physical equivalents:** quantities such as an [S II]-zone
   electron density or model-equivalent hardness, always accompanied by the
   assumptions and sensitivity interval that define them.
3. **Identified latent quantities:** only posterior-derived parameters that
   pass recovery, calibration, information-gain, prior-sensitivity, and
   out-of-family robustness gates.

This hierarchy preserves useful information without repeating the original
paper's false-precision problem.

## What is already genuinely new

IonRad is no longer only another strong-line metallicity estimator.  Its main
new contribution is a **validation-gated inference architecture**:

- it uses full BPASS spectra on their physical generator manifold instead of a
  blackbody or two independently varied hardness numbers;
- it demonstrated with dedicated CLOUDY collision models that two integrated
  hardness ratios are not sufficient for all of the fitted optical lines;
- it decouples stellar-source metallicity, gas O/H, and N/O;
- it fits measured fluxes rather than treating noisy ratios as independent
  Gaussians;
- it propagates observational, emulator, calibration-tilt, and structured
  forward-model uncertainties in their appropriate spaces;
- it distinguishes same-family calibration from out-of-family robustness;
- it tests DIG, multi-region mixing, pressure laws, geometry, stellar-source
  families, depletion, and abundance-pattern changes;
- it preserves failed gates and masks quantities that the data do not identify.

The most valuable community product would therefore be not only a catalog of
point estimates, but a **catalog of trust**: physical estimates, direct
diagnostics, boundary flags, model-mismatch scores, and explicit reasons why a
quantity is or is not reportable for each object.

## Immediate additions that are scientifically defensible

### 1. Density without pretending that one density describes the fibre

The directly measured product should be

\[
R_{\rm SII}=F(6717)/F(6731),
\]

with its propagated measurement uncertainty and saturation flags.  The fitted
\(\log n_{\rm H}\) remains a *constant-density CLOUDY equivalent*.  A future
conversion of \(R_{\rm SII}\) to \(n_e([\mathrm{SII}])\) should use a frozen
atomic-data implementation and report a temperature bracket, not one exact
number.  [Kewley et al.](https://arxiv.org/abs/1908.05504) show why density and
pressure diagnostics trace different ionization zones; [PyNeb](https://doi.org/10.1051/0004-6361/201323152)
provides the appropriate auditable atomic framework.

### 2. Temperature anchor for the auroral-line subset

For galaxies with useful [O III] 4363 measurements, report the direct
observable

\[
R_{\rm aur}=F(4363)/F(5007)
\]

and later derive \(T_e([\mathrm{OIII}])\) with density and atomic-data
propagation.  This subset provides an independent check of the emulator's O/H
scale.  It must not be treated as representative of the full selected sample,
because detecting 4363 strongly selects excitation and metallicity.

### 3. Hardness as an identified mode, not four automatic numbers

The four BPASS photon ratios remain physically useful, but the posterior may
constrain only one combination.  The rigorous next step is to learn a fixed
linear *hardness mode* from synthetic recovery using cross-validation:

\[
H_1=\boldsymbol{w}^{T}
(h_{\rm He},h_{\rm O^+},h_{\rm Ne^+},h_{\rm He^+}).
\]

The weights must be frozen using training simulations and evaluated on held-out
CLOUDY models.  Per galaxy, \(H_1\) is reportable only when its posterior
information gain, shrinkage, calibration, and prior stability pass.  Individual
hardness ratios remain masked if they fail.  As observable cross-checks, use
Ne3O2, O32, and He I/H-beta.  Ne3O2 is an established ionization-sensitive
diagnostic but is not a pure hardness measurement
([Levesque & Richardson](https://arxiv.org/abs/1309.0513)).

### 4. Missing-physics fingerprints rather than extra free parameters

The held-out physical families already define displacement directions in line
space.  Their residual vectors can form a low-rank basis with labels such as
`DIG-like`, `pressure-like`, `abundance-pattern-like`, and `optical-depth-like`.
Observed residuals can be projected onto this basis to produce diagnostic
scores.  These scores should flag likely mismatch, not claim that a unique
physical component has been measured.

This turns the out-of-family tests into a reusable scientific product and can
identify where future grids need refinement.

### 5. Abundance-anomaly candidates

After conditioning on the primary model, coherent residuals in [Ne III],
[Ar III], or [S II] can identify candidates for unusual Ne/O, Ar/O, or S/O.
The release should contain anomaly scores and follow-up candidates rather than
unvalidated per-object abundance estimates.  N2O2 remains an important
cross-check because classical diagnostics jointly depend on abundance and
ionization; solving these together is preferable to applying a single ratio
calibration ([Kewley & Dopita](https://arxiv.org/abs/astro-ph/0206495)).

### 6. DIG and multi-zone audit

[O I]/H-alpha and [S II]/H-alpha, together with H-alpha equivalent width and
the out-of-family DIG mixtures, should define a contamination/mismatch flag.
The current EW(H-alpha)>14 A selection reduces but cannot eliminate mixing in
an SDSS fibre.  DIG is known to bias nebular metallicity diagnostics even when
equivalent width is used as a classifier
([Vale Asari et al.](https://academic.oup.com/mnras/article/489/4/4721/5561494)).

## Pre-conference path

The accompanying `derive_physical_diagnostics_v403.py` performs only cheap
post-processing after the 1,000-object MAP run finishes.  It will create:

- direct density-, temperature-, hardness-, abundance-, and DIG-sensitive
  ratios with propagated observational errors;
- observed and MAP-attenuation-corrected versions, with the latter explicitly
  marked as conditional;
- model-implied BPASS hardness values marked as *not identified*;
- a four-panel exploratory figure linking the robust MAP parameters to these
  direct diagnostics;
- a machine-readable summary of validity, low-S/N incidence, and descriptive
  associations in the selected sample.

The conference presentation may show these as exploratory physical structure.
It must not present them as final posterior measurements.  The subsequent
publication workflow still requires exact posterior stage validation,
selection-forward simulations, and the held-out validation of any learned
hardness mode.

## Result of the pre-conference hardness-mode experiment

The proposed linear-mode idea was tested immediately using 254 valid
same-family recoveries and 127 disjoint confirmation models.  The mode was
learned on one fold and evaluated only on the other, then the folds were
reversed.

The result does **not** justify adding a universal hardness mode to the
conference catalog:

- the two independently learned coefficient vectors have cosine similarity
  only 0.581; because the BPASS coordinates are correlated this alone is not a
  physical failure, and the resulting mode values on the same true spectra are
  in fact strongly correlated (Pearson 0.946, Spearman 0.931);
- held-out normalized RMSE is 0.600 in one direction and 0.687 in the other;
- held-out Pearson correlations are 0.809 and 0.736;
- the gain over the best individual photon ratio (normalized RMSE 0.630) is
  present in one fold but reverses in the other, while the learned scalar still
  has no calibrated interval.

This is a useful, nuanced negative result: a common physical direction may
exist, but the present linear construction does not improve recovery
consistently enough to publish.  It rules out a tempting post-hoc compression
before it can create a new overclaim.  For the conference, hardness should be
shown through direct observables such as Ne3O2, O32, and He I/H-beta, with the
BPASS-derived hardness values labeled only as model-implied.  A publishable
hardness mode would need frozen weights (or a preregistered nonlinear or
regime-dependent construction), calibrated intervals, and a new independent
validation set.
