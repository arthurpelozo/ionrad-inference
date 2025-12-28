## Selection of Astrophysical Benchmark Target

### Objective

The purpose of this project phase is to select an astrophysical benchmark target whose observational data are fully compatible with the mathematical and statistical framework developed in the previous stages. In particular, the target must support:

* Emission-line–based inference of ionizing radiation fields
* Robust uncertainty propagation
* Explicit treatment of degeneracies and censored data
* Bayesian forward modeling using photoionization emulators

---

### Initial Strategy and Reassessment

The initial plan considered using **individual extragalactic H II regions** compiled from the literature (e.g., Bresolin et al. 2009). While such datasets offer high-quality, physically interpretable measurements, a detailed inspection revealed a critical limitation for the present project stage:

* Published tables typically provide **pre-processed, object-specific measurements**
* Error models and non-detection handling are often **heterogeneous or incomplete**
* The sample size is insufficient for validating a Bayesian inference pipeline with emulator uncertainty and censored likelihoods

As a result, this path was deemed **suboptimal for a first-principles, statistically rigorous pipeline validation**.

---

### Final Target Selection: SDSS MPA–JHU DR7 Emission-Line Catalog

The project therefore adopts the **MPA–JHU emission-line catalog for SDSS DR7** as the benchmark observational dataset.

**Dataset:**

* `gal_line_dr7_v5_2.fit`
* Publicly released by the Max Planck Institute for Astrophysics
* Based on Sloan Digital Sky Survey DR7 spectra

**Rationale for Selection**

This dataset is uniquely aligned with the project’s goals because it provides:

1. **Homogeneous spectral measurements**
   All emission lines are measured using a consistent pipeline with stellar continuum subtraction.

2. **Explicit uncertainty estimates**
   Each flux measurement is accompanied by a statistically meaningful error estimate.

3. **Large statistical sample**
   ~930,000 galaxies enable robust validation of Bayesian posteriors and degeneracy structures.

4. **Community validation**
   The dataset underpins foundational studies in nebular astrophysics and galaxy evolution
   (e.g., Brinchmann et al. 2004; Tremonti et al. 2004; Kewley et al. 2019).

5. **Direct compatibility with BPT diagnostics**
   The catalog contains all classical strong emission lines required to isolate H II regions using standard diagnostic diagrams.

---

### Data Content Relevant to the Project

From the full catalog (239 columns), the project focuses on the following emission lines and associated uncertainties:

* Hα
* Hβ
* [O III] λ5007
* [N II] λ6584

These lines form the basis of the **BPT diagnostic**, which enables the clean selection of star-forming (H II–dominated) systems while excluding AGN and composite spectra.

---

### Conceptual Role of This Target in the Project

The SDSS MPA–JHU DR7 catalog is **not** the final scientific target of the project. Instead, it serves as a:

* **Benchmark dataset** for validating the full inference pipeline
* Controlled environment to test:

  * Bayesian posterior behavior
  * Emulator uncertainty propagation
  * Likelihood formulations with upper limits
  * Degeneracy recovery in high-dimensional parameter spaces

Once validated on this dataset, the framework can be extended to:

* Individual H II regions
* IFU data (e.g., MaNGA)
* High-redshift galaxy samples

---


## Definition of Emission-Line Subset & Data Model


## Objective

The goal of this phase was to define the exact **observational vector** required for Bayesian inference and to implement the necessary pre-processing pipeline to transform raw FITS data into a scientifically valid dataset. This ensures that the input data for the inference engine is physically consistent, statistically robust, and free from instrumental or environmental biases (e.g., dust extinction).

## Strategy & Implementation

Instead of using raw flux measurements directly, a dedicated ETL (*Extract, Transform, Load*) pipeline was developed using a modular architecture in `src/`.

### 1. Data Loading & Engineering (Technical Update)

* **Source:** Sloan Digital Sky Survey (SDSS) DR7 Galaxy Line measurements (`gal_line_dr7_v5_2.fit`).
* **NumPy 2.0 Compatibility:** Addressed a critical incompatibility regarding "Big-Endian" byte ordering in standard FITS files versus modern "Little-Endian" processors.
* **Resolution:** Implemented an explicit `.astype(dtype.newbyteorder('<'))` conversion in `GalaxyLoader`, ensuring robust data ingestion across different OS and NumPy versions.

### 2. Emission-Line Subset Selection

Based on the physical parameter space, the following emission lines were extracted and mapped:

* **Diagnostics (BPT & Ionization):** Hα, Hβ, [O III]5007, [N II]6584.
* **Density Tracers (ne):** [S II]6717, [S II]6731.
* **Temperature/Metallicity Tracers:** [O II]3726, 3729 and the auroral line [O III]4363.

### 3. Data Cleaning & Censoring Strategy

A filtering strategy was adopted to ensure high signal-to-noise ratios (S/N) for the primary diagnostics while preparing the dataset for future censorship handling:

* **Strong Lines (Sample Drivers):** A strict Signal-to-Noise ratio (**S/N > 5**) was enforced for Hα, Hβ, [O III]5007, and [N II]6584.
* **Result:** This ensures that the position of every galaxy on the BPT diagram is statistically significant.

### 4. Physical Corrections (Interstellar Extinction)

Raw fluxes were corrected for interstellar reddening using the **Balmer Decrement** method to recover intrinsic luminosities.

* **Physics:** Assumed intrinsic Case B recombination ratio **Hα/Hβ = 2.86**.
* **Extinction Law:** Cardelli, Clayton, & Mathis (1989) with **Rv = 3.1**.
* **Implementation:** Calculated color excess **E(B-V)** for every object and applied the dereddening factor to all wavelengths:
`Flux_corr = Flux_obs * 10^(0.4 * E(B-V) * k(λ))`

### 5. Target Classification (BPT Selection)

To isolate pure photoionization by young massive stars (the domain of the project's physical model), the sample was filtered using the **Kauffmann et al. (2003)** diagnostic curve on the BPT diagram (`log([OIII]/Hβ)` vs `log([NII]/Hα)`).

* **Rejected:** Objects in the "Composite", "AGN", and "LINER" regions (Right Wing).
* **Selected:** Star-Forming HII regions (Left Wing).

## Outcome & Deliverables

* **Codebase:** Modular pipeline fully implemented and debugged in `src/data_loader.py`.
* **Dataset:** Generation of `data/processed/galaxies_science_ready_dereddened.csv`.
* **Visual Validation:** BPT Diagram generated, confirming the correct "Seagull" shape and cut-off boundaries.
* **Sample Statistics (Funnel):**
* Original Catalog: **927,552** objects.
* Post-Quality Cut (S/N > 5 & Flux > 0): **273,116** objects.
* Final Sample (Pure HII Star-Forming): **200,974** objects.
