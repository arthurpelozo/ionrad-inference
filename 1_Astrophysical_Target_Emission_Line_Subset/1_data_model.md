# Data Model & Pipeline Specification (Phase 1)

**Status:** Completed
**Last Update:** December 2025
**Output File:** `data/processed/galaxies_science_ready_dereddened.csv`

## 1. Data Source & Ingestion

* **Origin:** Sloan Digital Sky Survey (SDSS) Data Release 7.
* **Raw File:** `data/raw/gal_line_dr7_v5_2.fit` (Max Planck Institute for Astrophysics / JHU).
* **Ingestion Logic:**
* **Endianness Correction:** Explicit conversion from Big-Endian (FITS standard) to Little-Endian (CPU native) using `numpy.astype` to support NumPy 2.0+.
* **Mapping:** Raw FITS columns mapped to internal nomenclature (e.g., `H_ALPHA_FLUX` → `Ha_flux`).



## 2. Pre-Processing Pipeline (ETL)

The raw data undergoes a strict transformation pipeline to ensure physical validity for Bayesian inference.

### 2.1 Quality Control (Censoring)

* **Strong Lines (Diagnostics):** Hα, Hβ, [O III]λ5007, [N II]λ6584.
* **Constraint:** **S/N > 5** enforced strictly. Objects failing this are discarded to ensure the BPT position is robust.


* **Weak Lines (Auroral/Density):** [O III]λ4363, [S II], [O II].
* **Constraint:** No S/N cut applied in Phase 1.
* **Handling:** Low S/N values are preserved. Negative fluxes are allowed to remain for statistical censorship handling in Phase 2/3 (Survival Analysis).



### 2.2 Physical Corrections (Dereddening)

All fluxes are corrected for interstellar dust extinction **before** any ratio calculation.

* **Method:** Balmer Decrement.
* **Assumption:** Intrinsic Case B recombination ratio **Hα/Hβ = 2.86** (at T<sub>e</sub> = 10<sup>4</sup> K, n<sub>e</sub> = 100 cm<sup>-3</sup>).
* **Extinction Law:** Cardelli, Clayton, & Mathis (1989) (R<sub>V</sub> = 3.1).
* **Equation:**
> F<sub>corr</sub>(λ) = F<sub>obs</sub>(λ) × 10<sup>0.4 × E(B-V) × k(λ)</sup>


Where **E(B-V)** is derived individually for each galaxy.

Methodological Note (Negative Extinction): Any object presenting an observed Balmer decrement Hα/Hβ < 2.86 (due to measurement noise or calibration errors) had its color excess E(B-V) truncated to 0. This avoids unphysical negative extinction corrections, assuming the intrinsic ratio cannot be steeper than Case B.

### 2.3 Sample Selection (BPT Diagram)

* **Criterion:** Pure Star-Forming Regions.
* **Boundary:** Kauffmann et al. (2003) curve.
> log([O III]/Hβ) < 0.61 / (log([N II]/Hα) - 0.05) + 1.3


Methodological Note (Flux Usage): The classification was performed using extinction-corrected fluxes (_corr). While differential extinction between BPT lines is small, using corrected fluxes ensures the ionization structure is evaluated based on intrinsic physical conditions rather than observed reddened ratios.


* **Excluded:** AGNs, LINERs, and Composite galaxies.

## 3. Dataset Schema (Output Vector)

The final CSV contains **200,974 objects**. Each row represents a single galaxy with the following schema:

### Identifiers

| Column | Type | Description |
| --- | --- | --- |
| `plate` | Int | SDSS Plate ID |
| `fiber` | Int | SDSS Fiber ID |
| `mjd` | Int | Modified Julian Date |

### Primary Fluxes (Dereddened)

Units: **10<sup>-17</sup> erg s<sup>-1</sup> cm<sup>-2</sup>** (Native SDSS units, extinction corrected).

| Column | Description | Critical for |
| --- | --- | --- |
| `Ha_flux_corr` | Hα Recombination Line | Normalization / SFR |
| `Hb_flux_corr` | Hβ Recombination Line | Balmer Decrement |
| `OIII5007_flux_corr` | Collisionally Excited [O III] | Ionization Param (U) |
| `NII6584_flux_corr` | Collisionally Excited [N II] | Metallicity (Z) |
| `SII6717_flux_corr` | [S II] Doublet 1 | Density (n<sub>e</sub>) |
| `SII6731_flux_corr` | [S II] Doublet 2 | Density (n<sub>e</sub>) |
| `OII3726_flux_corr` | [O II] Doublet 1 | Ionization / Z |
| `OII3729_flux_corr` | [O II] Doublet 2 | Ionization / Z |
| `OIII4363_flux_corr` | Auroral Line (Temperature) | **Direct Method T<sub>e</sub>** (often weak) |

### Derived Diagnostics

| Column | Formula | Purpose |
| --- | --- | --- |
| `E(B-V)` | Derived from Hα/Hβ | Dust Content |
| `log_NII_Ha` | log<sub>10</sub>([N II]/Hα) | BPT X-Axis |
| `log_OIII_Hb` | log<sub>10</sub>([O III]/Hβ) | BPT Y-Axis |

---

## 4. Summary Statistics

* **Total Raw Sample:** 927,552
* **Cleaned Sample (Phase 1 Complete):** 200,974 (21.6% retention)
* **Completeness:** High S/N subset representing the "Best Quality" Star-Forming Local Universe.


