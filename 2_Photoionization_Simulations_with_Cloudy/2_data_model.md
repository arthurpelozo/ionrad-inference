# (Phase 2)

**Status:** Completed
**Last Update:** December 2025
**Output File:** `data/simulations/pilot_grid/pilot_grid_final.csv`

## 1. Data Source & Generation

* **Origin:** Synthetic Data Generation (Physics-Based Simulation).
* **Engine:** Cloudy c17.03 (University of Kentucky).
* **Controller:** Python 3.12 (via `grid_runner.py` wrapper).
* **Generation Logic:**
    * **Input Space:** Cartesian product of Metallicity ($Z$), Ionization Parameter ($U$), and Effective Temperature ($T_{eff}$).
    * **Execution:** Serial execution via `subprocess` with timeout handling to bypass WSL/pyCloudy inter-process communication constraints.

## 2. Simulation Pipeline (Physics & ETL)

The data does not undergo "cleaning" in the observational sense, but rather a strict **Physics Definition** and **Extraction** pipeline to ensure consistency.

### 2.1 Physics Configuration (The Simulator)

* **Geometry:** Spherical Symmetry.
    * **Constraint:** Fixed Inner Radius $R_{in} = 10^{18} \text{ cm}$ (Required for physical convergence of $U$).
* **Stopping Criteria:**
    * **Temperature Floor:** Simulation stops when $T_e < 4000 \text{ K}$. This ensures the full recombination zone (where lines like [SII] and [NII] form) is calculated, avoiding premature cutoff.
* **Ionizing Source:** Blackbody Radiator defined by $T_{eff}$.
* **Density:** Constant Hydrogen Density $n_H = 100 \text{ cm}^{-3}$ ($\log n = 2.0$).

### 2.2 Data Extraction (ETL)

Raw text outputs (`.lin` files) are parsed to extract spectral lines using a custom "Smart Parser" (v3).

* **Method:** Wavelength-Anchored Parsing.
* **Problem Solved:** Overcomes Cloudy 17+ formatting inconsistencies (e.g., variable spacing in labels like "N  2" vs "N 2").
* **Logic:**
    1.  Scan line for numerical patterns resembling Angstroms.
    2.  Match strictly: $| \lambda_{obs} - \lambda_{target} | < 1.0 \AA$.
    3.  Verify label signatures (e.g., "Blnd", "Totl", "H__1").
* **Handling:** Returns `-99.9` only if the line is physically absent or the simulation failed (0% failure rate in final version).

### 2.3 Validation (BPT Diagram)

* **Criterion:** Consistency with Empirical Star-Forming Sequences.
* **Boundary Check:** All models must fall **below** the Kauffmann et al. (2003) demarcation curve.
    > $\log([O III]/H\beta) < 0.61 / (\log([N II]/H\alpha) - 0.05) + 1.3$
* **Result:** 100% of pilot models conform to the theoretical locus of HII regions.

## 3. Dataset Schema (Output Vector)

The final CSV contains **48 models** (Pilot Grid). Each row represents a single simulated HII region.

### Input Parameters (Labels)

These are the "Ground Truth" values the Neural Network will learn to predict or inverse-map.

| Column | Type | Range / Value | Description |
| :--- | :--- | :--- | :--- |
| `id` | Int | 0 - 47 | Unique Model Identifier |
| `logZ` | Float | [-1.5, 0.0] | Metallicity relative to Solar ($\log Z/Z_{\odot}$) |
| `logU` | Float | [-3.5, -2.0] | Log Ionization Parameter (dimensionless) |
| `Teff` | Int | 35k, 45k, 55k | Effective Temperature of the Star (K) |

### Output Fluxes (Targets)

**Units:** Logarithmic Flux ($\log F$). Values are intrinsic (dust-free).

| Column | Species | Wavelength ($\AA$) | Physics Probed |
| :--- | :--- | :--- | :--- |
| `Ha_flux` | H I | 6562.81 | Recombination / Normalization |
| `Hb_flux` | H I | 4861.33 | Recombination / Normalization |
| `OIII_5007` | [O III] | 5007.00 | High Ionization Zone / Hardness |
| `OIII_4363` | [O III] | 4363.00 | **Electron Temperature ($T_e$)** (Auroral) |
| `NII_6584` | [N II] | 6583.45 | Low Ionization Zone / Metallicity |
| `OII_3727_sum`| [O II] | 3726 + 3729 | Low Ionization Zone / Density |

---

## 4. Summary Statistics

* **Grid Dimension:** $4 \times 4 \times 3$ (48 Models).
* **Convergence Rate:** 100% (48/48 models finished with "Cloudy exited OK").
* **Data Integrity:** 100% (No missing values in final CSV).
* **Physical Validity:** Verified via BPT Diagram topology.
