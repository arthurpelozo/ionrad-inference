# Scientific Documentation  
## Bayesian Inference of Ionizing Radiation Fields from Emission-Line Spectra

---

## 1. Scientific Motivation

Ionizing radiation fields play a central role in shaping the physical and chemical properties of astrophysical environments, such as H II regions and active galactic nuclei. The spectral imprint of these fields is encoded in emission-line spectra, which act as compressed summaries of complex radiative, thermal, and chemical processes.

However, recovering the intrinsic properties of the ionizing source from these spectra constitutes a notoriously difficult inverse problem. The mapping between physical conditions and observables is highly non-linear, degenerate, and sensitive to observational limits. Empirical diagnostics (e.g., line ratios) are fast but lack physical self-consistency, while detailed photoionization models (e.g., Cloudy) are too computationally expensive to support the high-dimensional probabilistic sampling required for rigorous error analysis. Consequently, measurements often suffer from underestimated uncertainties and biases introduced by discarding non-detected lines.

The primary objective of this project is to tckale this issue enabling physical inferences that are both statistically rigorous and computationally tractable. By replacing expensive photoionization codes with machine learning emulators, this framework allows for the deployment of advanced Hamiltonian Monte Carlo (HMC) sampling on complex physical models. This hybrid approach decouples statistical permitts the explicit propagation of observational noise, the quantification of parameter degeneracies, and the valid inclusion of censored data (upper limits). The result is a reproducible inference pipeline capable of extracting the maximum amount of physical information from spectroscopic data with fully quantified confidence.

---

## 2. Physical Framework: Radiation–Matter Interaction

The theoretical foundation of this work is classical photoionization theory, as formulated in Osterbrock & Ferland (2006). In ionized nebulae, the balance between photoionization and recombination governs the ionization state of the gas, while heating by photoelectrons and cooling by collisional excitation determine the thermal structure.

Key governing processes include:

- Photoionization by photons with $h\\nu > 13.6\\,\\mathrm{eV}$,
- Radiative and dielectronic recombination,
- Collisional excitation followed by radiative decay,
- Energy balance between heating and cooling channels.

Under the assumption of photoionization and thermal equilibrium, the emergent emission-line spectrum is a deterministic consequence of the ionizing radiation field, gas composition, density structure, and geometry.

---

## 3. Geometrical and Physical Assumptions

### 3.1 Gas Geometry

Photoionization models are inherently sensitive to the assumed gas geometry. In this project, the forward modeling framework allows for:

- Plane-parallel or spherically symmetric geometries,
- Radiation-bounded and matter-bounded regimes.

For the baseline implementation, a radiation-bounded geometry is assumed, consistent with classical H II region and narrow-line region modeling. Alternative geometries can be incorporated or marginalized over in extended analyses.

---

### 3.2 Thermodynamic Regime

The model assumes:

- Photoionization equilibrium,
- Thermal equilibrium,
- Stationary conditions.

These assumptions are valid when recombination and cooling timescales are shorter than the characteristic dynamical timescales of the system. Environments dominated by strong shocks, rapid temporal variability, or non-equilibrium processes fall outside the validity regime of the present framework.

Importantly, under thermal equilibrium, the electron temperature $T_e$ is not treated as an independent parameter but as a derived quantity determined self-consistently by the balance between heating and cooling processes.

---

## 4. Parameterization of the Ionizing Radiation Field

A central objective of this work is to avoid conflating radiation intensity with radiation spectral shape. The ionizing radiation field is therefore parameterized by:

- An ionization parameter $U$, capturing the ratio of ionizing photon density to gas density,
- A spectral shape parameter describing the hardness of the radiation field.

Depending on the astrophysical context, the spectral energy distribution (SED) may be modeled as:

- A power-law spectrum:
  $$J_\\nu \\propto \\nu^{-\\alpha}$$
- A blackbody characterized by an effective temperature $T_{\\mathrm{eff}}$, or
- A discrete library of stellar population synthesis models.

Fixing the SED shape would lead to an underestimation of posterior uncertainties. Therefore, whenever data quality permits, SED parameters are treated as inferable quantities rather than fixed inputs.

---

## 5. The Inverse Problem and Degeneracies

Inferring physical parameters from integrated emission-line spectra constitutes an ill-posed inverse problem. Multiple combinations of metallicity, density, ionization parameter, and radiation hardness can reproduce similar emission-line ratios.

Well-known degeneracies include:

- Metallicity–ionization parameter degeneracy,
- Density–ionization coupling,
- Radiation hardness–metallicity trade-offs.

Rather than attempting to eliminate these degeneracies, the Bayesian framework explicitly maps and quantifies them through posterior probability distributions.

---

## 6. Statistical Inference Framework

### 6.1 Likelihood Model

The baseline likelihood assumes Gaussian observational uncertainties, appropriate in the high signal-to-noise regime typical of strong nebular emission lines in surveys such as SDSS.

For weak lines or non-detections, the framework is explicitly extensible to:

- Poisson likelihoods,
- Censored data models incorporating upper limits.

This ensures that both detections and non-detections contribute correctly to the inference.

---

### 6.2 Prior Information

Physically motivated priors are imposed to enforce:

- Dimensional consistency,
- Energetic plausibility,
- Compatibility with stellar evolution and gas physics.

These priors prevent exploration of non-physical regions of parameter space and stabilize the inference in highly degenerate regimes.

---

## 7. Computational Strategy

The posterior distribution is explored using Hamiltonian Monte Carlo (HMC) methods, which are well-suited to the curved and highly correlated parameter spaces characteristic of photoionization models. Compared to random-walk samplers, HMC provides superior convergence and sampling efficiency.

Machine learning methods are introduced exclusively as surrogate forward models (emulators) of computationally expensive photoionization codes. Emulator uncertainties are explicitly propagated into the statistical model to avoid overconfident posterior estimates.

---

## 8. Scope, Limitations, and Scientific Output

### 8.1 Scope and Validity

This framework is designed for:

- Classical H II regions,
- Diffuse ionized gas,
- Narrow-line regions of active galactic nuclei.

It is not intended for environments dominated by strong shocks, non-equilibrium ionization, or rapidly varying radiation fields.

---

### 8.2 Expected Outcomes

The primary scientific outputs include:

- Posterior constraints on ionizing radiation field properties,
- Quantitative characterization of physical degeneracies,
- A reproducible and extensible inference pipeline grounded in photoionization theory.

---

## References

- Osterbrock, D. E., & Ferland, G. J. (2006). *Astrophysics of Gaseous Nebulae and Active Galactic Nuclei*. University Science Books.  
- Ferland, G. J., et al. (2017). *The 2017 Release of Cloudy*. Revista Mexicana de Astronomía y Astrofísica.  
- Bolton, A. S., et al. (2012). *Spectral Classification and Redshift Measurement for the SDSS*. Astronomical Journal.  
- Kewley, L. J., et al. (2019). *Understanding Galaxy Evolution Through Emission Lines*. Annual Review of Astronomy and Astrophysics.
