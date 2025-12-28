# Grid Design Specification: Pilot Phase (Phase 2A)

Design Cloudy parameter grid
**Status:** Defined & Frozen
**Objective:** Validate the physical simulation pipeline (Cloudy + Python) using a controlled parameter space with Blackbody approximations.

## 1. Scientific Rationale
Validation of the inferential engine architecture using **Blackbodies** to isolate pipeline mechanics from stellar population uncertainties.

## 2. Input Parameter Space (The $\vec{\theta}$ Vector)

### 2.1 Primary Parameters (Inputs)
| Parameter | Symbol | Type | Values |
| :--- | :--- | :--- | :--- |
| **Gas Metallicity** | $\log(Z/Z_{\odot})$ | Chemical | `-1.5`, `-1.0`, `-0.5`, `0.0` |
| **Ionization Param** | $\log(U)$ | Intensity | `-3.5`, `-3.0`, `-2.5`, `-2.0` |
| **Eff. Temperature** | $T_{eff}$ | SED Hardness | `35000`, `45000`, `55000` (K) |

**Total Grid Size:** 48 models.

### 2.2 Fixed Parameters & Geometry (Constraints)
* **Geometry:** `plane-parallel` (1D slab).
* **Hydrogen Density:** Constant $n_H = 100 \, \text{cm}^{-3}$.
* **Stopping Criteria (Double Check):** 1. Temperature drops below **4000 K** (Primary).
    2. OR Column Density $N_H > 10^{20} \text{cm}^{-2}$ (Failsafe).
* **Calculated Lines:** [O II] flux is defined as the sum of $\lambda 3726 + \lambda 3729$.

## 3. Implementation Plan
Run using `src/grid_runner.py`, exporting results to `data/simulations/pilot_grid.csv`.
