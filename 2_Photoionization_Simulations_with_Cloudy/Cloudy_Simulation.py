"""
IonRad - Phase 2: Production Pipeline (Paper-Grade)
Author: Arthur (IonRad Project)
Date: December 2025

Description:
    Orchestrates Cloudy photoionization simulations with strict scientific controls.
    - Physics: Spherical HII regions, Case B-like, No Grains.
    - Parser: Independent text parsing (No pyCloudy API reliance).
    - Validation: BPT Diagram + Temperature Checks.

Changes in v2.0:
    - Explicit 'no grains' setting.
    - Extraction of Volume-Averaged Temperature (Te_mean).
    - Explicit Convergence Checking.
"""

import os
import sys
import time
import subprocess
import itertools
import numpy as np
import pandas as pd
import pyCloudy as pc
import matplotlib.pyplot as plt
import seaborn as sns
import re

# --- GLOBAL CONFIGURATION ---
# Check your paths!
CLOUDY_EXE = '/home/arthu/research/cloudy/c17.03/source/cloudy.exe'
CLOUDY_DATA = '/home/arthu/research/cloudy/c17.03/data'
OUTPUT_DIR = '/home/arthu/ionrad/data/simulations/pilot_grid/'

# ENVIRONMENT SETUP
os.environ['CLOUDY_DATA_PATH'] = CLOUDY_DATA
pc.config.cloudy_exe = CLOUDY_EXE

# Validation thresholds (dex)
U_DELTA_THRESHOLD = 0.05
PHI_DELTA_THRESHOLD = 0.05

class SimulationGrid:
    """
    Handles the definition and rigorous execution of Cloudy models.
    
    Ionization Parameter Definition:
    ================================
    U is defined as the dimensionless ionization parameter:
    
        U = Q(H) / (4π R_in² n_H c)
    
    where:
        Q(H)  = Ionizing photon flux (photons/s) from the source
        R_in  = Inner radius (cm) - distance from source to nebula
        n_H   = Hydrogen density (cm^-3)
        c     = Speed of light (cm/s)
    
    In this grid:
        - R_in = 10^18 cm (fixed)
        - n_H  = 10^2 cm^-3 (fixed)
        - Q(H) is computed by Cloudy from the blackbody SED and U
    
    ⚠️ NOTE: Cloudy's 'Ionization parameter' mode computes Q(H) internally.
    To extract Q(H) explicitly, parse the .out file for "Q(H)" line.
    This should be added to DataParser for full traceability.
    """
    
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.raw_dir = os.path.join(output_dir, 'raw_files')
        os.makedirs(self.raw_dir, exist_ok=True)
        
        # Grid Definition
        self.Z_vals = [-1.5, -1.0, -0.5, 0.0]   # log(Z/Zsun)
        self.U_vals = [-3.5, -3.0, -2.5, -2.0]  # log(U) - dimensionless
        self.T_vals = [35000, 45000, 55000]     # Teff (K) - blackbody
        self.params = list(itertools.product(self.Z_vals, self.U_vals, self.T_vals))
        
        # Physical Constants (for reference/documentation)
        self.R_inner = 1e18  # cm
        self.n_H = 1e2       # cm^-3
        
        print(f"[Grid] Initialized with {len(self.params)} models.")

    def run_manual_subprocess(self, model_name):
        """Executes Cloudy via subprocess to bypass WSL timeouts."""
        try:
            cmd = [CLOUDY_EXE, '-r', model_name]
            env = os.environ.copy()
            # Capture output to check for crashes instantly
            subprocess.run(
                cmd, 
                cwd=self.raw_dir, 
                env=env,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Critical Error running {model_name}: {e}")
            return False

    def execute(self, force_rerun=True):
        """Generates input files and runs the simulation loop."""
        print("\n--- STARTING SIMULATION LOOP (Paper-Grade) ---")
        start_time = time.time()
        
        for i, (logZ, logU, Teff) in enumerate(self.params):
            model_name = f"pilot_{i:03d}"
            full_path = os.path.join(self.raw_dir, model_name)
            
            # If force_rerun is False, we skip existing. 
            # But for Phase 2 validation, we usually force rerun.
            if not force_rerun and os.path.exists(full_path + '.out'):
                 print(f"⏩ Skipping {model_name} (Exists)")
                 continue

            # 1. Physics Configuration (Strict)
            cis = pc.CloudyInput(full_path)
            
            # Geometry & Intensity
            # =====================
            # Spherical geometry (default when using set_radius)
            # R_in = 10^18 cm (inner radius from ionizing source)
            # Outer radius determined by stopping criteria (T=4000K)
            cis.set_radius(18.0)  # log10(R_in/cm)
            
            # Ionizing Source: Blackbody with Teff
            # Q(H) computed internally from U, R_in, n_H
            cis.set_BB(Teff=Teff, lumi_unit='Ionization parameter', lumi_value=logU)
            
            # Constant density (isobaric would be 'set_cste_pressure')
            cis.set_cste_density(2.0) # log10(n_H) = 2.0 → n_H = 100 cm^-3
            
            # Composition (NO GRAINS explicit)
            cis.set_other(f'abundances HII region no grains')
            cis.set_other(f'metals {logZ:.2f} log')
            
            # Stopping Criteria & Optimization
            cis.set_stop('temperature off = 4000') 
            cis.set_other('iterate')
            
            # Outputs
            cis.set_other('save overview ".ovr" last')
            cis.set_other('save lines, array ".lin" last units Angstroms') # Force units
            
            # Generate .in file
            cis.print_input(to_file=True, verbose=False)
            
            # 2. Run Simulation
            print(f"🚀 Running {i+1}/{len(self.params)}: {model_name}...", end='\r')
            self.run_manual_subprocess(model_name)

        elapsed = time.time() - start_time
        print(f"\n✅ Simulation finished in {elapsed:.1f} seconds.")


class DataParser:
    """
    Robust Parser V2.1 - Paper Grade.
    Reads .lin (Fluxes), .out (Convergence), and .ovr (Temperature).
    Now includes:
    - Flux validation (linear vs log)
    - Unit checking
    - Cloudy version extraction
    """
    
    def __init__(self, grid_object):
        self.grid = grid_object
        self.cloudy_version = self._extract_cloudy_version()
        self.lin_info = None  # populated after first .lin header check
        
    def _extract_cloudy_version(self):
        """Extract Cloudy version from any .out file for metadata."""
        for i, _ in enumerate(self.grid.params):
            model_name = f"pilot_{i:03d}"
            out_file = os.path.join(self.grid.raw_dir, model_name + '.out')
            if os.path.exists(out_file):
                with open(out_file, 'r', errors='ignore') as f:
                    for line in f:
                        if 'Cloudy' in line and 'version' in line.lower():
                            return line.strip()
                break
        return "Cloudy version unknown"
    
    def _validate_flux_scale(self, flux_value, line_name="unknown"):
        """Validation tuned to avoid false positives when .lin is linear and normalized near Hβ~1.

        Returns (is_valid, scale_type, warning_msg)
        scale_type ∈ {linear, ambiguous, invalid, missing}
        """
        if flux_value == -99.9:
            return (False, "missing", f"{line_name}: Line not found in .lin file")

        if flux_value < 0:
            return (False, "invalid", f"{line_name}: Negative flux ({flux_value:.2e}) - unphysical")

        if flux_value == 0:
            return (False, "invalid", f"{line_name}: Zero flux - check convergence")

        # If we already know units are linear, accept small positives without noise
        if self.lin_info and self.lin_info.get('unit_type') == 'linear':
            if flux_value < 1e-12:
                return (False, "invalid", f"{line_name}: Flux ~0 - likely failed extraction")
            return (True, "linear", "")

        # Heuristic for unknown units: flag only if in classic log range AND negative
        if (-12.0 < flux_value < 2.0) and flux_value < 0:
            warning = (f"{line_name}: Flux={flux_value:.3f} looks logarithmic. Converted to linear? Verify .lin units.")
            return (True, "ambiguous", warning)

        # Extremely large values suggest error
        if flux_value > 1e8:
            return (False, "invalid", f"{line_name}: Flux={flux_value:.2e} too large - check extraction")

        return (True, "linear", "")
        
    def _check_convergence(self, filepath_out):
        """Scans output for success message."""
        if not os.path.exists(filepath_out): return False
        with open(filepath_out, 'r', errors='ignore') as f:
            content = f.read()
            # Cloudy standard success message
            if "Cloudy exited OK" in content:
                return True
        return False
    
    def _extract_phi_ionizing(self, filepath_out):
        """
        Extracts ionizing photon flux at inner radius (phi_H) from .out.
        Looks for line like: "Ion pht flx:9.480E+08" and returns float photons cm^-2 s^-1.
        Returns -99.9 if not found.
        """
        if not os.path.exists(filepath_out):
            return -99.9
        try:
            with open(filepath_out, 'r', errors='ignore') as f:
                for line in f:
                    if 'Ion pht flx' in line:
                        # Extract scientific notation number after colon
                        m = re.search(r":\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", line)
                        if m:
                            try:
                                return float(m.group(1))
                            except ValueError:
                                continue
        except Exception as e:
            print(f"  Warning: Could not parse phi(H) from .out: {e}")
        return -99.9

    def _extract_h_density(self, filepath_out):
        """
        Attempts to extract hydrogen density n_H (cm^-3) from .out.
        Tries multiple patterns; falls back to grid n_H if not found.
        Returns float cm^-3 or None.
        """
        if not os.path.exists(filepath_out):
            return None
        try:
            with open(filepath_out, 'r', errors='ignore') as f:
                for line in f:
                    l = line.strip()
                    # Common patterns:
                    # "H den: 1.000E+02 cm-3" or "Hden = 2.000 log cm-3"
                    m1 = re.search(r"H\s*den[^:]*:\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", l)
                    if m1 and ('cm' in l or 'cm-3' in l):
                        try:
                            val = float(m1.group(1))
                            # If it's clearly linear (with cm-3), return
                            return val
                        except:
                            pass
                    m2 = re.search(r"Hden\s*=\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s*log", l)
                    if m2:
                        try:
                            log_val = float(m2.group(1))
                            return 10.0 ** log_val
                        except:
                            pass
        except Exception as e:
            print(f"  Warning: Could not parse n_H from .out: {e}")
        return None
    
    def _validate_lin_file_units(self, filepath_lin):
        """
        Validates that .lin file is using expected units (linear scale).
        
        Returns:
            dict: {'valid': bool, 'unit_type': str, 'normalized': bool}
        """
        if not os.path.exists(filepath_lin):
            return {'valid': False, 'unit_type': 'unknown', 'normalized': False}
        
        try:
            with open(filepath_lin, 'r') as f:
                # Read first ~20 lines to find header info
                for i, line in enumerate(f):
                    if i > 20: break
                    
                    line_lower = line.strip().lower()
                    
                    # Check for unit specifications
                    if 'unit' in line_lower or 'units' in line_lower:
                        # Look for indicators
                        if 'angstrom' in line_lower:
                            # Wavelengths in Angstroms (good)
                            pass
                        if 'log' in line_lower and ('intens' in line_lower or 'flux' in line_lower):
                            # Explicit logarithmic intensity in header
                            return {'valid': True, 'unit_type': 'logarithmic', 'normalized': False}
                    
                    # Check if normalized to H-beta = 100 or 1
                    if 'normalize' in line_lower or 'normalized' in line_lower or 'h-beta' in line_lower:
                        if '100' in line_lower:
                            return {'valid': True, 'unit_type': 'linear', 'normalized': True, 'norm_value': 100.0}
                        if ' = 1' in line_lower or 'to 1' in line_lower or 'unity' in line_lower:
                            return {'valid': True, 'unit_type': 'linear', 'normalized': True, 'norm_value': 1.0}
                    # Additional header variants
                    if line_lower.startswith('#'):
                        if 'log intensity' in line_lower or 'intensity (log' in line_lower:
                            return {'valid': True, 'unit_type': 'logarithmic', 'normalized': False}
                        if 'intensity (linear' in line_lower:
                            return {'valid': True, 'unit_type': 'linear', 'normalized': False}
            
            # If no explicit log scale found, assume linear (Cloudy default)
            return {'valid': True, 'unit_type': 'linear', 'normalized': False}
            
        except Exception as e:
            print(f"  Warning: Could not validate .lin units: {e}")
            return {'valid': True, 'unit_type': 'assumed_linear', 'normalized': False}

    def _get_mean_temperature(self, filepath_ovr):
        """
        Reads .ovr file to estimate mean Electron Temperature (Te).
        
        ⚠️ IMPORTANT DISCLAIMER:
        This is a SIMPLE ARITHMETIC MEAN across the nebular structure.
        It is NOT weighted by emissivity or n_e * n_p.
        
        For paper-grade analysis, this should be labeled as:
        - "Volume-averaged temperature" (not emission-weighted)
        - Or better: extract Te from [OIII] 4363/5007 ratio
        
        This metric is acceptable for Phase 2A pilot grid screening,
        but should NOT be cited as "the" characteristic temperature
        without proper weighting in final publication.
        """
        if not os.path.exists(filepath_ovr): return -99.9
        try:
            # .ovr file is a table. Col 0=Depth, Col 1=Te (usually)
            df_ovr = pd.read_csv(filepath_ovr, sep='\t', header=0)
            # Look for column like 'Te' or 'temp'
            for col in df_ovr.columns:
                if 'Te' in col or 'temp' in col.lower():
                    return df_ovr[col].mean() # UNWEIGHTED mean
            return -99.9
        except:
            return -99.9

    def _get_line_flux(self, filepath, target_wave, possible_labels, tolerance=1.0):
        """
        Wavelength-anchored line extraction with unit validation.
        
        Args:
            filepath: Path to .lin file
            target_wave: Target wavelength in Angstroms
            possible_labels: List of acceptable line labels
            tolerance: Wavelength matching tolerance (default 1.0 Å)
            
        Returns:
            Linear flux value or -99.9 if not found
            
        Note:
            Cloudy .lin files output LINEAR fluxes by default.
            Units depend on 'save lines' command but are typically:
            - Relative to H-beta = 100 (if normalized)
            - Or absolute in erg/s/cm^2
        """
        if not os.path.exists(filepath): 
            return -99.9

        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('#'): 
                    # Could parse unit info from header here
                    continue
                parts = line.split()
                if len(parts) < 3: continue

                # Detect wavelength column
                wave_idx = -1
                for i, p in enumerate(parts):
                    if 'A' in p and p.replace('A','').replace('.','').isdigit():
                        try:
                            wave_val = float(p.replace('A',''))
                            if abs(wave_val - target_wave) < tolerance:
                                wave_idx = i
                                break
                        except: continue
                
                if wave_idx == -1: continue

                # Check Labels
                full_label = "".join(parts[:wave_idx])
                match = False
                for lbl in possible_labels:
                    if lbl.replace(' ','').replace('_','') in full_label:
                        match = True
                        break
                
                if match and (wave_idx + 1 < len(parts)):
                    try:
                        flux = float(parts[wave_idx+1])
                        # Convert if header indicates log units
                        if self.lin_info and self.lin_info.get('unit_type') == 'logarithmic':
                            flux = 10.0 ** flux
                        else:
                            # Heuristic fallback: negative values in classic log range
                            if (-12.0 < flux < 2.0) and flux < 0:
                                flux = 10.0 ** flux
                        is_valid, scale_type, warning = self._validate_flux_scale(flux, f"{possible_labels[0]}_{target_wave:.0f}")
                        if warning and scale_type == "ambiguous":
                            print(f"  ⚠️ {warning}")
                        if not is_valid:
                            print(f"  ❌ {warning}")
                            return -99.9
                        return flux
                    except Exception as e:
                        print(f"  Warning parsing flux: {e}")
                        pass
        return -99.9

    def process_grid(self):
        print("\n--- STARTING DATA EXTRACTION V2.2 (RIGOROUS + Unit-Aware) ---")
        results = []
        
        # Validate first .lin file for unit consistency
        first_model = os.path.join(self.grid.raw_dir, "pilot_000.lin")
        if os.path.exists(first_model):
            unit_info = self._validate_lin_file_units(first_model)
            self.lin_info = unit_info
            if not unit_info['valid']:
                print(f"❌ CRITICAL: .lin file appears to be in {unit_info['unit_type']} scale!")
                print("   This will invalidate all flux ratios. Check 'save lines' command.")
            else:
                print(f"✅ Units validated: {unit_info['unit_type']}" + 
                      (" (H-beta normalized)" if unit_info['normalized'] else ""))
        
        for i, (logZ, logU, Teff) in enumerate(self.grid.params):
            model_name = f"pilot_{i:03d}"
            base_path = os.path.join(self.grid.raw_dir, model_name)
            
            # 1. Check Convergence
            converged = self._check_convergence(base_path + '.out')
            
            # 2. Get Physics Metadata
            te_mean = self._get_mean_temperature(base_path + '.ovr')
            phi_h = self._extract_phi_ionizing(base_path + '.out')
            n_H_out = self._extract_h_density(base_path + '.out')
            # Compute U_check using phi_H: U = phi_H / (n_H * c)
            c_light = 2.99792458e10  # cm/s
            U_check = None
            logU_check = None
            nH_for_check = n_H_out if (n_H_out is not None and n_H_out > 0) else self.grid.n_H
            if phi_h is not None and phi_h != -99.9 and nH_for_check > 0:
                try:
                    U_check = phi_h / (nH_for_check * c_light)
                    if U_check and U_check > 0:
                        logU_check = np.log10(U_check)
                except Exception:
                    U_check = None
                    logU_check = None
            # Compute expected phi(H) from input logU: phi_expected = U * n_H * c
            phi_expected = None
            log_phi_expected = None
            delta_log_phi = None
            try:
                if logU is not None:
                    U_input_linear = 10**logU
                    phi_expected = U_input_linear * self.grid.n_H * c_light
                    log_phi_expected = np.log10(phi_expected) if phi_expected > 0 else None
                    if phi_h is not None and phi_h > 0 and log_phi_expected is not None:
                        delta_log_phi = np.log10(phi_h) - log_phi_expected
            except Exception:
                phi_expected = None
                log_phi_expected = None
                delta_log_phi = None
            
            # 3. Get Fluxes
            lin_file = base_path + '.lin'
            # H-beta (Normalization reference)
            hb = self._get_line_flux(lin_file, 4861.33, ['H1', 'Totl', 'H-CT'])
            
            row = {
                'id': i, 'logZ': logZ, 'logU': logU, 'Teff': Teff,
                'converged': converged,
                'Te_mean': te_mean,
                'phi_H': phi_h,  # Ionizing photon flux at inner radius (photons cm^-2 s^-1)
                'n_H_out': n_H_out,
                'U_check': U_check,
                'U_input': (10**logU) if logU is not None else None,
                'logU_check': logU_check,
                'delta_logU': (logU_check - logU) if (logU_check is not None and logU is not None) else None,
                'U_flag': (abs((logU_check - logU)) > U_DELTA_THRESHOLD) if (logU_check is not None and logU is not None) else None,
                'phi_expected': phi_expected,
                'log_phi_expected': log_phi_expected,
                'delta_log_phi': delta_log_phi,
                'phi_flag': (abs(delta_log_phi) > PHI_DELTA_THRESHOLD) if (delta_log_phi is not None) else None,
                'Hb_flux': hb,
                'Ha_flux': self._get_line_flux(lin_file, 6562.81, ['H1', 'Totl']),
                'OIII_5007': self._get_line_flux(lin_file, 5007.00, ['Blnd', 'O3']),
                'OIII_4363': self._get_line_flux(lin_file, 4363.00, ['Blnd', 'O3']),
                'NII_6584': self._get_line_flux(lin_file, 6583.45, ['Blnd', 'N2', 'N 2']),
                # OII [3726+3729] doublet - LIMITATION DOCUMENTED BELOW
                'OII_3727_sum': self._get_line_flux(lin_file, 3727.00, ['Blnd', 'Totl'])
            }
            # LIMITATION NOTE for OII_3727_sum:
            # This extracts the TOTAL [OII] blend without deblending the doublet.
            # The 3726/3729 ratio is density-sensitive.
            # At n_e = 100 cm^-3 (this grid), ratio ~ 1.4, so total flux is stable.
            # For grids with varying density, MUST extract 3726 and 3729 separately.
            # See Osterbrock & Ferland (2006) for density diagnostics.
            
            results.append(row)
        
        df = pd.DataFrame(results)
        
        # Validate H-beta before any normalization
        invalid_hb = (df['Hb_flux'] <= 0) | (df['Hb_flux'] == -99.9)
        if invalid_hb.any():
            print(f"⚠️ WARNING: {invalid_hb.sum()} models have invalid H-beta flux")
            print(f"   These will be excluded from ratio calculations.")
        
        # Output with Metadata Header
        output_csv = os.path.join(self.grid.output_dir, 'pilot_grid_final.csv')
        
        # Write metadata as comments at top of file
        with open(output_csv, 'w') as f:
            f.write(f"# IonRad Pilot Grid - Phase 2A\n")
            f.write(f"# Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# {self.cloudy_version}\n")
            f.write(f"# Grid: Z={self.grid.Z_vals}, U={self.grid.U_vals}, T={self.grid.T_vals}\n")
            f.write(f"# Physics: Spherical, No Grains, n_H=100 cm^-3, R_in=1e18 cm\n")
            if self.lin_info and self.lin_info.get('unit_type') == 'logarithmic':
                f.write(f"# Fluxes: LOG scale in .lin converted to LINEAR for ratios\n")
            elif self.lin_info and self.lin_info.get('normalized') and self.lin_info.get('norm_value') == 1.0:
                f.write(f"# Fluxes: LINEAR, normalized to Hbeta=1 (per .lin header)\n")
            else:
                f.write(f"# Fluxes: LINEAR scale (not log)\n")
            f.write(f"# Te_mean: Volume-averaged (UNWEIGHTED by emissivity)\n")
            f.write(f"# phi_H: Ionizing photon flux at inner radius (photons cm^-2 s^-1)\n")
            f.write(f"# U_check: Computed as phi_H / (n_H * c) to verify input U\n")
            f.write(f"# logU_check: log10(U_check) from phi_H; compare against logU input\n")
            f.write(f"# delta_logU: logU_check - logU; models flagged if |Δ| > 0.05 dex\n")
            f.write(f"# phi_expected: U_input * n_H * c (expected φ from input U)\n")
            f.write(f"# log_phi_expected: log10(phi_expected); delta_log_phi = log(φ_out) - log_phi_expected\n")
            f.write(f"# n_H_out: Parsed hydrogen density from .out when available\n")
            f.write(f"# U_flag / phi_flag: True if |Δ| exceeds threshold ({U_DELTA_THRESHOLD} dex)\n")
            f.write(f"# OII_3727_sum: Total [OII] doublet - NOT deblended (density-dependent)\n")
            f.write(f"#   At n_e=100 cm^-3: 3726/3729 ~ 1.4 (ratio stable for this grid)\n")
            f.write(f"#   For variable density: extract 3726 and 3729 separately\n")
            f.write(f"#\n")
        
        # Append data
        df.to_csv(output_csv, mode='a', index=False)
        
        print(f"✅ Data processed. Rows: {len(df)}")
        print(f"   Converged: {df['converged'].sum()}/{len(df)}")
        print(f"   Valid H-beta: {(~invalid_hb).sum()}/{len(df)}")
        if 'phi_H' in df.columns:
            valid_phi = (df['phi_H'] != -99.9)
            print(f"   phi(H) extracted: {valid_phi.sum()}/{len(df)}")
        if 'U_check' in df.columns:
            valid_u = df['U_check'].notnull()
            print(f"   U_check computed: {valid_u.sum()}/{len(df)}")
        if 'logU_check' in df.columns and 'delta_logU' in df.columns:
            valid_logu = df['logU_check'].notnull()
            if valid_logu.any():
                deltas = df.loc[valid_logu, 'delta_logU']
                mean_d = deltas.mean()
                std_d = deltas.std()
                max_abs = deltas.abs().max()
                flagged = (deltas.abs() > U_DELTA_THRESHOLD).sum()
                print(f"   U consistency: mean ΔlogU={mean_d:.3f}±{std_d:.3f}, max |Δ|={max_abs:.3f}, flagged >{U_DELTA_THRESHOLD:.2f} dex: {flagged}")
        if 'delta_log_phi' in df.columns:
            valid_dphi = df['delta_log_phi'].notnull()
            if valid_dphi.any():
                dphi = df.loc[valid_dphi, 'delta_log_phi']
                mean_p = dphi.mean()
                std_p = dphi.std()
                max_abs_p = dphi.abs().max()
                flagged_p = (dphi.abs() > PHI_DELTA_THRESHOLD).sum()
                print(f"   φ(H) vs input: mean Δlogφ={mean_p:.3f}±{std_p:.3f}, max |Δ|={max_abs_p:.3f}, flagged >{PHI_DELTA_THRESHOLD:.2f} dex: {flagged_p}")
        print(f"   Saved to: {output_csv}")
        return df

class Validator:
    """Validation plots."""
    
    @staticmethod
    def plot_bpt(df, output_dir):
        print("\n--- GENERATING BPT DIAGRAM ---")
        
        # Filter only converged models WITH valid fluxes
        df_clean = df[
            (df['converged'] == True) & 
            (df['Hb_flux'] > 0) & 
            (df['Ha_flux'] > 0) &
            (df['NII_6584'] > 0) & 
            (df['OIII_5007'] > 0)
        ].copy()
        
        if len(df_clean) == 0:
            print("❌ No valid models for BPT plot!")
            return
        
        # ✅ CRITICAL FIX: Calculate log10 of RATIOS (not subtract fluxes)
        # Cloudy .lin outputs LINEAR fluxes, so we must do log10(flux1/flux2)
        df_clean['log_N2_Ha'] = np.log10(df_clean['NII_6584'] / df_clean['Ha_flux'])
        df_clean['log_O3_Hb'] = np.log10(df_clean['OIII_5007'] / df_clean['Hb_flux'])
        
        # Validate results are in expected range
        if (df_clean['log_N2_Ha'].abs() > 5).any() or (df_clean['log_O3_Hb'].abs() > 5).any():
            print("⚠️ WARNING: BPT ratios outside expected range [-2, 2]. Check flux extraction!")
        
        plt.figure(figsize=(10, 8))
        sns.set_style("whitegrid")
        
        sns.scatterplot(
            data=df_clean, x='log_N2_Ha', y='log_O3_Hb',
            hue='logZ', size='logU',
            palette='viridis', sizes=(50, 200), edgecolor='k'
        )
        
        # Kauffmann+03
        x_line = np.linspace(-2.0, 0.0, 100)
        y_line = 0.61 / (x_line - 0.05) + 1.3
        plt.plot(x_line, y_line, 'r--', label='Kauffmann+03')
        
        plt.title('BPT Diagram (Robust Phase 2)', fontsize=16)
        plt.legend()
        plt.xlim(-2.5, 0.5); plt.ylim(-1.5, 1.5)
        
        out_path = os.path.join(output_dir, 'bpt_validation_v2.png')
        plt.savefig(out_path, dpi=150)
        print(f"✅ Plot saved: {out_path}")

    @staticmethod
    def plot_u_consistency(df, output_dir):
        print("\n--- GENERATING U CONSISTENCY PLOTS ---")
        # Ensure numeric types
        df['logU'] = pd.to_numeric(df['logU'], errors='coerce')
        df['logU_check'] = pd.to_numeric(df['logU_check'], errors='coerce')
        df['log_phi_expected'] = pd.to_numeric(df.get('log_phi_expected'), errors='coerce')
        df['phi_H'] = pd.to_numeric(df['phi_H'], errors='coerce')

        dfu = df[(df['logU'].notnull()) & (df['logU_check'].notnull())].copy()
        if len(dfu) == 0:
            print("❌ No data for U consistency plot!")
            return
        
        # Report duplicates collapsing to same coordinates
        dup_counts = dfu.groupby(['logU','logU_check']).size().reset_index(name='count')
        multi = dup_counts[dup_counts['count'] > 1]
        print(f"   U plot points: {len(dfu)} (unique positions: {len(dup_counts)})")
        if len(multi) > 0:
            top = multi.sort_values('count', ascending=False).head(4)
            print("   Top overlapped positions (logU, logU_check, count):")
            for _, r in top.iterrows():
                print(f"     ({r['logU']:.2f}, {r['logU_check']:.2f}) → {int(r['count'])}")
        
        # Slight jitter for visualization to reveal overlaps (does not affect data)
        dfu['logU_plot'] = dfu['logU'] + np.random.normal(0, 0.005, len(dfu))
        dfu['logU_check_plot'] = dfu['logU_check'] + np.random.normal(0, 0.005, len(dfu))
        dfu['logZ_cat'] = dfu['logZ'].astype(str)
        
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        sns.scatterplot(data=dfu, x='logU_plot', y='logU_check_plot', hue='logZ_cat', palette='Set2', s=80, alpha=0.7, edgecolor='k')
        mn = min(dfu['logU_plot'].min(), dfu['logU_check_plot'].min()) - 0.2
        mx = max(dfu['logU_plot'].max(), dfu['logU_check_plot'].max()) + 0.2
        plt.plot([mn, mx], [mn, mx], 'k--', label='1:1')
        plt.xlabel('logU (input)'); plt.ylabel('logU_check (from φ)')
        plt.legend()

        plt.subplot(1, 2, 2)
        dfp = df[(df['log_phi_expected'].notnull()) & (df['phi_H'] > 0)].copy()
        print(f"   φ plot points: {len(dfp)}")
        if len(dfp) > 0:
            dfp['log_phi_out'] = np.log10(dfp['phi_H'])
            dfp['log_phi_expected_plot'] = dfp['log_phi_expected'] + np.random.normal(0, 0.005, len(dfp))
            dfp['log_phi_out_plot'] = dfp['log_phi_out'] + np.random.normal(0, 0.005, len(dfp))
            dfp['logZ_cat'] = dfp['logZ'].astype(str)
            sns.scatterplot(data=dfp, x='log_phi_expected_plot', y='log_phi_out_plot', hue='logZ_cat', palette='Set1', s=80, alpha=0.7, edgecolor='k')
            mn2 = min(dfp['log_phi_expected_plot'].min(), dfp['log_phi_out_plot'].min()) - 0.2
            mx2 = max(dfp['log_phi_expected_plot'].max(), dfp['log_phi_out_plot'].max()) + 0.2
            plt.plot([mn2, mx2], [mn2, mx2], 'k--', label='1:1')
            plt.xlabel('log φ_expected'); plt.ylabel('log φ_out')
            plt.legend()
        else:
            plt.text(0.5, 0.5, 'No φ data', ha='center')

        out_path = os.path.join(output_dir, 'u_consistency.png')
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        print(f"✅ Plot saved: {out_path}")

if __name__ == "__main__":
    # 1. Initialize
    sim = SimulationGrid(OUTPUT_DIR)
    
    # 2. Run (Force Rerun to clean physics)
    sim.execute(force_rerun=False)
    
    # 3. Extract
    parser = DataParser(sim)
    df = parser.process_grid()
    
    # 4. Validate
    Validator.plot_bpt(df, OUTPUT_DIR)
    Validator.plot_u_consistency(df, OUTPUT_DIR)
