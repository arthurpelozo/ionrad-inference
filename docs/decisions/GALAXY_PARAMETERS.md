# IonRad v3 galaxy parameters

The production posterior has eight coordinates. Six describe intrinsic line
ratios; two are terms required by the flux-space likelihood.

| Parameter | Meaning | Configured support |
|---|---|---:|
| oh12 | realized post-depletion gas-phase \(12+\log_{10}({\rm O/H})\) | 7.3 to 9.0 |
| logU | ionization parameter at the illuminated face | -4.0 to -1.0 |
| logNO | gas-phase \(\log_{10}({\rm N/O})\) | -2.0 to 0.0 |
| lognH | input hydrogen density in \(\log_{10}({\rm cm}^{-3})\) | 1.0 to 3.0 |
| source_logAgeYr | latent BPASS binary-burst generator coordinate | 6.0 to 6.9 |
| stellar_logZ_absolute | latent BPASS source-metallicity generator coordinate | -3.7 to -1.4 |
| ebv | attenuation internal to the target galaxy | 0.0 to 1.5 |
| log_flux_scale | positive intrinsic H-beta normalization in catalog-flux units | row-dependent nuisance support |

The two source coordinates select a complete, physically generated BPASS
spectrum. They are internal coordinates only and are removed from the exported
scientific catalog; they must not be interpreted as galaxy age or stellar
metallicity. A blackbody-equivalent temperature is neither unique nor inferred.

Four photon ratios are derived from posterior draws: `h_He`, `h_Oplus`,
`h_Neplus`, and `h_Heplus`, at thresholds 24.587, 35.121, 40.962, and
54.418 eV relative to 13.598 eV. A collision test demonstrated that the first
two raw ratios do not uniquely preserve the optical consequences of the full
SED: [Ne III]/H-beta changed by up to 0.264 dex at nearly identical
`(h_He,h_Oplus)`. Therefore no hardness ratio is an emulator input. Each
derived value is masked unless recovery, SBC, information gain, and variance
shrinkage support reporting it.

## Forward-model convention

- BPASS v2.3 solar-scaled binary instantaneous-burst spectra define the
  production source manifold. Single-star and constant-SFH spectra are held-out
  physical alternatives.
- Stellar metallicity is independently sampled when generating the grid and is
  not tied to gas O/H.
- The baseline nebula uses GASS10 abundances, Jenkins (2009) depletion at
  \(F_*=0.5\), ISM grains, open geometry, ionization boundedness, and constant
  input hydrogen density.
- Requested O/H always means post-depletion gas-phase O/H. Calibrated
  abundance offsets force Cloudy's realized O/H and N/O to match the request.
- Source family/SFH, dust level, pressure law, geometry, and abundance-pattern
  perturbations define a declared-weight low-rank discrepancy envelope and
  out-of-family recovery.
- The extreme optical-depth case is excluded from the nominal envelope and is
  retained as an adversarial test, especially for [O I].
- C/O, He/H, and Ar/O are tested globally. Their maximum shifts are 0.060,
  0.052, and 0.200 dex, respectively; both signed directions of all three
  families enter the abundance portion of the envelope rather than becoming
  per-galaxy parameters.
- DIG and two-H II-region mixtures are mandatory out-of-family recoveries.
- Source-generator pilot moves are reported as in-family diagnostics but
  excluded from the structural envelope to avoid double counting modeled SED
  freedom.
- S/O and Ne/O are not inferred independently for each galaxy.

The density coordinate is model input \(n_{\rm H}\). It must not be presented as
a spatially uniform electron density measured directly by the [S II] doublet.

## Data and likelihood

The MPA/JHU line fluxes are already corrected for Milky Way foreground
reddening with O'Donnell (1994). The fitted ebv therefore represents internal
target-galaxy attenuation. Cloudy predicts the intrinsic Balmer ratios; 2.86 is
used only where needed to reproduce the historical BPT-selection ledger.

All available measured fluxes, including H-beta and negative weak lines, enter
one multivariate flux likelihood with a positive nuisance normalization. Its
covariance combines scaled catalog errors, a 1% calibration floor, local
correlated emulator residuals, and the low-rank physical discrepancy envelope.
Dex-space model residuals are converted with exact correlated lognormal first
and second moments before their flux covariance is combined with measurement
noise. The 3% and 5% floors, a wavelength-correlated calibration tilt,
Calzetti attenuation, and omission of [O I] are small-stage sensitivity tests.
No noisy line is converted to a Gaussian ratio datum.

The 14 emulator outputs are H-alpha, H-gamma, H-delta, [O III] 5007,
[O III] 4363, [N II] 6584, both [O II] lines, both [S II] lines,
[O I] 6300, He I 5876, [Ar III] 7135, and [Ne III] 3869, each represented
internally as intrinsic \(\log_{10}({\rm line}/{\rm H}\beta)\).

## Scope and interpretation

The frozen high-EW selection contains 179,858 spectra, not 179,858 independent
galaxies. Applying the official MPA/JHU repeat-observation graph with a
100 km/s velocity-consistency cut and choosing one deterministic canonical
spectrum per connected component leaves 168,211 unique targets. The complete
200,974-spectrum four-line/BPT table is a sensitivity sample. Neither is an
unbiased census of all star-forming galaxies.

The inferred quantities are effective, model-conditional states of integrated
3-arcsec fiber spectra. Population hardness claims require SBC, same-family
recovery, and an acceptable fraction of individually informative posteriors.
O/H--U claims additionally require the selection-forward experiment. All other
population statements remain conditional on the explicit selection.
