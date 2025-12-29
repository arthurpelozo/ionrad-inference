"""
IonRad - Phase 3: Baseline Bayesian Inference
Author: Arthur (IonRad Project)
Date: December 2025

Description:
    Brute-force grid-based posterior evaluation for inverse modeling.
    Implements the mathematical formulation from docs/mathematical_formulation.md
    with correct handling of linear fluxes and log-ratios.
    
Physics:
    - Parameter space: θ = {log Z, log U, Teff}
    - Data vector: y = 4D log-ratio space to break Z-U degeneracy
    - Uses temperature-sensitive [OIII] 4363/5007 ratio
    
References:
    - See docs/mathematical_formulation.md for likelihood derivation
    - See Context.md for project roadmap
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
import os

class BaselineInference:
    """
    Brute-force Bayesian inference on Phase 2 Cloudy grid.
    
    Mathematical Framework:
    ----------------------
    Likelihood: P(y_obs | θ) ∝ exp(-χ²/2)
    where χ² = Σ [(y_obs - y_model(θ))² / σ²]
    
    Posterior: P(θ | y_obs) ∝ P(y_obs | θ) × P(θ)
    with uniform priors P(θ) = const over grid
    """
    
    def __init__(self, grid_csv_path='data/simulations/pilot_grid/pilot_grid_final.csv'):
        """Load Phase 2 grid and validate columns."""
        print("\n--- PHASE 3: BASELINE INFERENCE INITIALIZATION ---")
        
        if not os.path.exists(grid_csv_path):
            raise FileNotFoundError(f"Grid CSV not found: {grid_csv_path}")
        
        self.df = pd.read_csv(grid_csv_path, comment='#')
        print(f"✅ Loaded grid: {len(self.df)} models")
        
        # Validate required columns
        required = ['logZ', 'logU', 'Teff', 'Hb_flux', 'Ha_flux', 
                    'OIII_5007', 'OIII_4363', 'NII_6584', 'OII_3727_sum', 'converged']
        missing = [c for c in required if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing columns in grid CSV: {missing}")
        
        # Filter to converged models with valid fluxes
        valid = (
            (self.df['converged'] == True) &
            (self.df['Hb_flux'] > 0) &
            (self.df['Ha_flux'] > 0) &
            (self.df['OIII_5007'] > 0) &
            (self.df['OIII_4363'] > 0) &
            (self.df['NII_6584'] > 0) &
            (self.df['OII_3727_sum'] > 0)
        )
        
        self.df = self.df[valid].copy()
        print(f"✅ Valid converged models: {len(self.df)}/{len(self.df) + (~valid).sum()}")
        
        # Precompute log-ratios (LINEAR fluxes → LOG ratios)
        self._compute_model_ratios()
        
    def _compute_model_ratios(self):
        """
        Compute 4D log-ratio vector for all grid points.
        
        Data Vector (Phase 3):
        y₁ = log([OIII]5007/Hβ)      : ionization diagnostic
        y₂ = log([NII]6584/Hα)        : metallicity diagnostic  
        y₃ = log([OII]3727/Hβ)        : low-ionization tracer
        y₄ = log([OIII]4363/5007)     : temperature-sensitive (breaks Z-U degeneracy)
        
        ⚠️ CRITICAL: Cloudy outputs LINEAR fluxes. We MUST apply log10 to RATIOS.
        """
        print("\n--- Computing Model Log-Ratios ---")
        
        # y₁: [OIII]5007/Hβ
        self.df['y1_O3_Hb'] = np.log10(self.df['OIII_5007'] / self.df['Hb_flux'])
        
        # y₂: [NII]6584/Hα
        self.df['y2_N2_Ha'] = np.log10(self.df['NII_6584'] / self.df['Ha_flux'])
        
        # y₃: [OII]3727/Hβ
        self.df['y3_O2_Hb'] = np.log10(self.df['OII_3727_sum'] / self.df['Hb_flux'])
        
        # y₄: [OIII]4363/5007 (Auroral/Temperature-sensitive)
        self.df['y4_O3_auroral'] = np.log10(self.df['OIII_4363'] / self.df['OIII_5007'])
        
        # Sanity check: ratios should be in physical range
        for i, col in enumerate(['y1_O3_Hb', 'y2_N2_Ha', 'y3_O2_Hb', 'y4_O3_auroral'], 1):
            mn, mx = self.df[col].min(), self.df[col].max()
            print(f"   y{i} range: [{mn:.2f}, {mx:.2f}] dex")
            if mn < -5 or mx > 3:
                print(f"   ⚠️ WARNING: y{i} outside typical range [-3, 2]!")
    
    def run_inference(self, obs_y, obs_sigma, use_upper_limits=False, upper_lim_mask=None):
        """
        Evaluate posterior at every grid point.
        
        Parameters:
        -----------
        obs_y : array-like, shape (4,)
            Observed log-ratios [y₁, y₂, y₃, y₄]
        obs_sigma : array-like, shape (4,)
            Observational uncertainties (dex)
        use_upper_limits : bool
            If True, treat flagged lines as upper limits (censored likelihood)
        upper_lim_mask : array-like, shape (4,), optional
            Boolean mask: True = upper limit, False = detection
        
        Returns:
        --------
        df : DataFrame
            Grid with added columns: log_likelihood, posterior, chi2
        """
        print("\n--- RUNNING BRUTE-FORCE LIKELIHOOD EVALUATION ---")
        print(f"Observed y: {obs_y}")
        print(f"Uncertainties σ: {obs_sigma}")
        
        obs_y = np.array(obs_y)
        obs_sigma = np.array(obs_sigma)
        
        if use_upper_limits and upper_lim_mask is None:
            raise ValueError("Must provide upper_lim_mask when use_upper_limits=True")
        
        if use_upper_limits:
            upper_lim_mask = np.array(upper_lim_mask, dtype=bool)
            print(f"Upper limits: {upper_lim_mask} (True = upper limit)")
        
        # Likelihood evaluation for each grid point
        log_L = []
        chi2_vals = []
        res_y1 = []
        res_y2 = []
        res_y3 = []
        res_y4 = []
        mdl_y1 = []
        mdl_y2 = []
        mdl_y3 = []
        mdl_y4 = []
        
        y_cols = ['y1_O3_Hb', 'y2_N2_Ha', 'y3_O2_Hb', 'y4_O3_auroral']
        
        for _, row in self.df.iterrows():
            model_y = np.array([row[col] for col in y_cols])
            mdl_y1.append(model_y[0]); mdl_y2.append(model_y[1]); mdl_y3.append(model_y[2]); mdl_y4.append(model_y[3])
            
            if use_upper_limits:
                # Hybrid likelihood: Gaussian for detections, CDF for upper limits
                log_like = 0.0
                chi2 = 0.0
                
                for i in range(4):
                    if upper_lim_mask[i]:
                        # Upper limit: soften constraint with inflated σ (3× to avoid over-confidence)
                        if np.isnan(obs_y[i]) or np.isnan(obs_sigma[i]):
                            continue
                        sigma_soft = obs_sigma[i] * 3.0  # Inflate to reflect astrophysical uncertainty
                        z = (obs_y[i] - model_y[i]) / sigma_soft
                        if np.isnan(z):
                            continue
                        log_like += norm.logcdf(z)
                    else:
                        # Detection: Gaussian likelihood
                        if np.isnan(obs_y[i]) or np.isnan(obs_sigma[i]):
                            # Skip invalid detection entries
                            continue
                        residual = (obs_y[i] - model_y[i]) / obs_sigma[i]
                        if np.isnan(residual):
                            continue
                        log_like += -0.5 * residual**2 - 0.5 * np.log(2 * np.pi * obs_sigma[i]**2)
                        chi2 += residual**2
            else:
                # Standard Gaussian likelihood for all lines
                residuals = (obs_y - model_y) / obs_sigma
                chi2 = np.sum(residuals**2)
                log_like = -0.5 * chi2 - 0.5 * np.sum(np.log(2 * np.pi * obs_sigma**2))
                # Store per-component residuals
                res_y1.append(residuals[0])
                res_y2.append(residuals[1])
                res_y3.append(residuals[2])
                res_y4.append(residuals[3])
            
            log_L.append(log_like)
            chi2_vals.append(chi2)
        
        # Replace invalid log-likelihoods with -inf to zero their posterior
        log_L = np.array(log_L)
        invalid = ~np.isfinite(log_L)
        log_L[invalid] = -np.inf
        self.df['log_likelihood'] = log_L
        self.df['chi2'] = chi2_vals
        # Add per-component residuals (detections-only path)
        if len(res_y1) == len(self.df):
            self.df['res_y1'] = res_y1
            self.df['res_y2'] = res_y2
            self.df['res_y3'] = res_y3
            self.df['res_y4'] = res_y4
            self.df['model_y1'] = mdl_y1
            self.df['model_y2'] = mdl_y2
            self.df['model_y3'] = mdl_y3
            self.df['model_y4'] = mdl_y4
        
        # Posterior ∝ exp(log_likelihood) × Prior (uniform)
        # Normalize posterior safely
        ll = self.df['log_likelihood'].values
        max_ll = np.max(ll[np.isfinite(ll)]) if np.any(np.isfinite(ll)) else -np.inf
        posterior = np.exp(ll - max_ll)
        posterior[~np.isfinite(posterior)] = 0.0
        total = posterior.sum()
        if total > 0:
            posterior /= total
        else:
            # Degenerate case: assign uniform across all grid points
            n = len(posterior)
            posterior[:] = 1.0 / n
        self.df['posterior'] = posterior
        
        # Detect and warn about posterior collapse
        max_post = posterior.max()
        if max_post > 0.99:
            n_dominant = (posterior > 0.01).sum()
            print(f"\n⚠️  WARNING: Posterior collapse detected!")
            print(f"   Max posterior = {max_post:.4f}; {n_dominant} model(s) > 1% mass")
            print(f"   This indicates: (1) grid too coarse, (2) tight constraints, or (3) sharp upper limits.")
            print(f"   Credible intervals may be artificially narrow.\n")
        
        # Report best-fit
        best_idx = self.df['chi2'].idxmin()
        best = self.df.loc[best_idx]
        print(f"\n✅ Best-fit model (χ² = {best['chi2']:.2f}):")
        print(f"   logZ = {best['logZ']:.2f}, logU = {best['logU']:.2f}, Teff = {best['Teff']:.0f} K")
        print(f"   Posterior prob = {best['posterior']:.4f}")
        # Print top-5 models with residual breakdown
        print("\n🔎 Top-5 posterior models:")
        top = self.df.sort_values('posterior', ascending=False).head(5)
        for i, (_idx, r) in enumerate(top.iterrows(), 1):
            print(f"  #{i}: Z={r['logZ']:.2f}, U={r['logU']:.2f}, Teff={r['Teff']:.0f}K | χ²={r['chi2']:.2f}, post={r['posterior']:.4f}")
            if 'res_y1' in self.df.columns:
                print(f"     y_model = [{r['model_y1']:.2f}, {r['model_y2']:.2f}, {r['model_y3']:.2f}, {r['model_y4']:.2f}] dex")
                print(f"     residuals (σ units) = [{r['res_y1']:.2f}, {r['res_y2']:.2f}, {r['res_y3']:.2f}, {r['res_y4']:.2f}]")
        
        return self.df
    
    def plot_posterior_diagnostics(self, output_dir='.'):
        """
        Generate diagnostic plots to identify degeneracies.
        
        Plots:
        1. Joint posterior heatmaps (logZ vs logU, Teff vs logZ, etc.)
        2. Marginalized 1D posteriors
        3. Corner plot showing full parameter correlations
        """
        print("\n--- GENERATING POSTERIOR DIAGNOSTICS ---")
        
        if 'posterior' not in self.df.columns:
            raise ValueError("Run inference first before plotting!")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Joint posterior heatmaps
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # logZ vs logU (most important for Z-U degeneracy)
        self._plot_joint_posterior(axes[0], 'logU', 'logZ', 'Z-U Degeneracy')
        
        # Teff vs logZ
        self._plot_joint_posterior(axes[1], 'Teff', 'logZ', 'Teff-Z Correlation')
        
        # Teff vs logU
        self._plot_joint_posterior(axes[2], 'Teff', 'logU', 'Teff-U Correlation')
        
        plt.tight_layout()
        out_path = os.path.join(output_dir, 'posterior_joints.png')
        plt.savefig(out_path, dpi=150)
        print(f"✅ Saved: {out_path}")
        
        # 2. Marginalized 1D posteriors
        fig, axes = plt.subplots(1, 3, figsize=(12, 3))
        
        for ax, param, label in zip(axes, 
                                     ['logZ', 'logU', 'Teff'],
                                     ['log(Z/Z☉)', 'log U', 'T_eff (K)']):
            marg = self.df.groupby(param)['posterior'].sum()
            ax.bar(marg.index, marg.values, width=np.diff(marg.index).mean() * 0.8, 
                   edgecolor='k', alpha=0.7)
            ax.set_xlabel(label, fontsize=12)
            ax.set_ylabel('Marginalized P(θ)', fontsize=12)
            ax.grid(alpha=0.3)
        
        plt.tight_layout()
        out_path = os.path.join(output_dir, 'posterior_marginals.png')
        plt.savefig(out_path, dpi=150)
        print(f"✅ Saved: {out_path}")
        
        plt.close('all')
        # Also export diagnostic pivot CSVs for validation without images
        self.export_diagnostics_data(output_dir)
        # Also compute and print credible intervals
        self.print_credible_intervals()
    
    def _plot_joint_posterior(self, ax, x_param, y_param, title):
        """Helper to plot 2D posterior heatmap."""
        pivot = self.df.pivot_table(values='posterior', index=y_param, 
                                      columns=x_param, aggfunc='sum', fill_value=0)
        
        sns.heatmap(pivot, annot=True, fmt='.3f', cmap='YlOrRd', 
                    cbar_kws={'label': 'Posterior'}, ax=ax, linewidths=0.5)
        ax.set_title(title, fontsize=12)
        ax.invert_yaxis()

    def export_diagnostics_data(self, output_dir='.'):
        """Export joint posterior pivot tables to CSV for text validation."""
        os.makedirs(output_dir, exist_ok=True)
        combos = [('logU', 'logZ', 'pivot_logU_logZ.csv'),
                  ('Teff', 'logZ', 'pivot_Teff_logZ.csv'),
                  ('Teff', 'logU', 'pivot_Teff_logU.csv')]
        for x, y, name in combos:
            pivot = self.df.pivot_table(values='posterior', index=y, columns=x, aggfunc='sum', fill_value=0)
            pivot.to_csv(os.path.join(output_dir, name))

    def plot_posterior_scatter(self, output_dir='.', figsize=(6,5)):
        """Scatter plot of grid points colored/sized by posterior."""
        if 'posterior' not in self.df.columns:
            raise ValueError("Run inference first before plotting!")
        os.makedirs(output_dir, exist_ok=True)
        plt.figure(figsize=figsize)
        # Normalize marker sizes
        p = self.df['posterior']
        size = 200 * (p / p.max()).values
        sc = plt.scatter(self.df['logU'], self.df['logZ'], c=p, s=size, cmap='YlOrRd', edgecolors='k', linewidths=0.3)
        plt.colorbar(sc, label='Posterior')
        plt.xlabel('log U')
        plt.ylabel('log(Z/Z☉)')
        plt.title('Posterior Scatter (size/color ∝ posterior)')
        plt.grid(alpha=0.3)
        out_path = os.path.join(output_dir, 'posterior_scatter_logU_logZ.png')
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"✅ Saved: {out_path}")

    def _marginal_and_quantiles(self, param):
        """Return marginalized distribution and 16/50/84% quantiles for a parameter."""
        marg = self.df.groupby(param)['posterior'].sum()
        # Ensure normalized
        total = marg.sum()
        if total <= 0:
            raise ValueError("Posterior is degenerate or zero.")
        marg = marg / total
        # Compute CDF
        xs = np.array(marg.index)
        ps = np.array(marg.values)
        order = np.argsort(xs)
        xs = xs[order]
        ps = ps[order]
        cdf = np.cumsum(ps)
        # Helper to get quantile by interpolation
        def qval(q):
            return np.interp(q, cdf, xs)
        return {
            'values': xs,
            'pdf': ps,
            'q16': qval(0.16),
            'q50': qval(0.50),
            'q84': qval(0.84)
        }

    def print_credible_intervals(self):
        """Compute and print 68% credible intervals for logZ, logU, Teff."""
        print("\n--- CREDIBLE INTERVALS (68%) ---")
        degenerate_count = 0
        for param, label, unit in [
            ('logZ', 'log(Z/Z☉)', ''),
            ('logU', 'log U', ''),
            ('Teff', 'T_eff', 'K')
        ]:
            q = self._marginal_and_quantiles(param)
            width = q['q84'] - q['q16']
            degenerate = (width == 0.0)
            if degenerate:
                degenerate_count += 1
            marker = " ⚠️" if degenerate else ""
            print(f"{label}: {q['q50']:.3f} [{q['q16']:.3f}, {q['q84']:.3f}] {unit}{marker}")
        if degenerate_count > 0:
            print(f"\n⚠️  {degenerate_count} parameter(s) have zero-width intervals (delta-function posterior).")
            print(f"   This is a resolution artifact. Refine grid or use emulator for realistic uncertainties.")

    def load_observation_from_csv(self, csv_path, row_idx=0, sn_threshold_ul=3.0):
        """
        Load an observation vector from Phase 1 processed CSV and compute log-ratios + uncertainties.

        Returns (obs_y, obs_sigma, upper_lim_mask)
        """
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Observation CSV not found: {csv_path}")
        df = pd.read_csv(csv_path)
        if row_idx < 0 or row_idx >= len(df):
            raise IndexError(f"row_idx {row_idx} out of range (0..{len(df)-1})")
        r = df.iloc[row_idx]

        # Required fluxes (dereddened)
        required_cols = [
            'OIII5007_flux_corr','Hb_flux_corr',
            'NII6584_flux_corr','Ha_flux_corr',
            'OII3726_flux_corr','OII3729_flux_corr',
            'OIII4363_flux_corr'
        ]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Processed CSV missing columns: {missing}")

        # Errors (if available); fallback to NaN
        err_cols = {
            'OIII5007_flux_corr':'OIII5007_err_corr',
            'Hb_flux_corr':'Hb_err_corr',
            'NII6584_flux_corr':'NII6584_err_corr',
            'Ha_flux_corr':'Ha_err_corr',
            'OII3726_flux_corr':'OII3726_err_corr',
            'OII3729_flux_corr':'OII3729_err_corr',
            'OIII4363_flux_corr':'OIII4363_err_corr'
        }

        # Helper for log10 ratio and uncertainty propagation
        def log_ratio_and_sigma(num_val, den_val, num_err=None, den_err=None):
            # Guard against non-positive inputs
            if (num_val is None) or (den_val is None) or (den_val <= 0) or (num_val <= 0):
                return np.nan, np.nan
            y = np.log10(num_val / den_val)
            if (num_err is None) or (den_err is None) or (num_err<=0) or (den_err<=0):
                return y, np.nan
            rel = np.sqrt((num_err/num_val)**2 + (den_err/den_val)**2)
            sigma = rel / np.log(10.0)
            return y, sigma

        # Extract values
        O3_5007 = r['OIII5007_flux_corr']; Hb = r['Hb_flux_corr']
        N2_6584 = r['NII6584_flux_corr']; Ha = r['Ha_flux_corr']
        O2_3726 = r['OII3726_flux_corr']; O2_3729 = r['OII3729_flux_corr']
        O3_4363 = r['OIII4363_flux_corr']
        O2_sum = O2_3726 + O2_3729

        # Errors (optional)
        def safe_err(col):
            ecol = err_cols[col]
            return r[ecol] if ecol in df.columns and pd.notnull(r[ecol]) else np.nan
        e_O3_5007 = safe_err('OIII5007_flux_corr'); e_Hb = safe_err('Hb_flux_corr')
        e_N2_6584 = safe_err('NII6584_flux_corr'); e_Ha = safe_err('Ha_flux_corr')
        e_O2_3726 = safe_err('OII3726_flux_corr'); e_O2_3729 = safe_err('OII3729_flux_corr')
        e_O3_4363 = safe_err('OIII4363_flux_corr')
        e_O2_sum = np.nan
        if not np.isnan(e_O2_3726) and not np.isnan(e_O2_3729):
            e_O2_sum = np.sqrt(e_O2_3726**2 + e_O2_3729**2)

        # Build y vector and sigmas
        y1, s1 = log_ratio_and_sigma(O3_5007, Hb, e_O3_5007, e_Hb)
        y2, s2 = log_ratio_and_sigma(N2_6584, Ha, e_N2_6584, e_Ha)
        y3, s3 = log_ratio_and_sigma(O2_sum, Hb, e_O2_sum, e_Hb)
        y4, s4 = log_ratio_and_sigma(O3_4363, O3_5007, e_O3_4363, e_O3_5007)

        # (obs_y, obs_sigma) finalized after potential upper-limit overrides below

        # Upper-limit mask: treat OIII4363 as upper limit if S/N < sn_threshold_ul
        upper_mask = [False, False, False, False]
        # Compute S/N for 4363 if possible
        sn4363 = None
        if (not np.isnan(O3_4363)) and (not np.isnan(e_O3_4363)) and e_O3_4363>0:
            sn4363 = O3_4363 / e_O3_4363
        if (sn4363 is None) or (sn4363 < sn_threshold_ul) or (O3_4363 <= 0):
            upper_mask[3] = True
            # If denominator valid, set an upper limit value for y4 using k*σ
            if (not np.isnan(e_O3_4363)) and e_O3_4363>0 and (not np.isnan(O3_5007)) and O3_5007>0:
                k = sn_threshold_ul
                y4_lim = np.log10((k * e_O3_4363) / O3_5007)
                y4 = y4_lim
                s4 = 0.2  # adopt a conservative sigma for the limit

        # Finalize observation vectors after any upper-limit overrides
        obs_y = [y1, y2, y3, y4]
        obs_sigma = [
            s1 if not np.isnan(s1) else 0.08,
            s2 if not np.isnan(s2) else 0.08,
            s3 if not np.isnan(s3) else 0.12,
            s4 if not np.isnan(s4) else 0.15
        ]

        print("\n📥 Loaded observation from Phase 1 CSV:")
        def fmt(val):
            return 'nan' if (val is None or np.isnan(val)) else f"{val:.3f}"
        print(f"   y = {[fmt(v) for v in obs_y]} (dex)")
        print(f"   σ = {[fmt(v) for v in obs_sigma]} (dex)")
        print(f"   4363 upper-limit: {upper_mask[3]} (S/N={sn4363 if sn4363 is not None else 'n/a'})")

        return obs_y, obs_sigma, upper_mask

    def run_inference_comparison(self, obs_y, obs_sigma, upper_lim_mask=None):
        """
        Run inference twice: with and without y4 (auroral line).
        Returns (post_df_full, post_df_no_y4) for scientific comparison.
        """
        print("\n" + "="*60)
        print("COMPARISON: With vs Without Auroral Line (y4)")
        print("="*60)
        
        # Full inference
        print("\n--- RUN 1: ALL 4 RATIOS (including y4) ---")
        post_full = self.run_inference(obs_y, obs_sigma, use_upper_limits=(upper_lim_mask is not None), upper_lim_mask=upper_lim_mask)
        
        # Without y4: mask it out by setting obs and sigma to NaN, and detection=False
        obs_y_no4 = obs_y.copy() if isinstance(obs_y, list) else list(obs_y)
        obs_sigma_no4 = obs_sigma.copy() if isinstance(obs_sigma, list) else list(obs_sigma)
        obs_y_no4[3] = np.nan
        obs_sigma_no4[3] = np.nan
        mask_no4 = [False, False, False, False]  # All detections (y4 will be skipped as NaN)
        
        print("\n--- RUN 2: ONLY 3 RATIOS (y1, y2, y3; y4 excluded) ---")
        # Reset posterior to avoid cross-contamination
        if 'posterior' in self.df.columns:
            self.df.drop(columns=['posterior', 'log_likelihood', 'chi2'], inplace=True, errors='ignore')
        post_no4 = self.run_inference(obs_y_no4, obs_sigma_no4, use_upper_limits=False, upper_lim_mask=mask_no4)
        
        print("\n" + "="*60)
        print("COMPARISON SUMMARY")
        print("="*60)
        print(f"Best χ² (with y4):    {post_full['chi2'].min():.2f}")
        print(f"Best χ² (without y4): {post_no4['chi2'].min():.2f}")
        print(f"Posterior entropy (with y4):    {-(post_full['posterior'] * np.log(post_full['posterior'] + 1e-300)).sum():.3f}")
        print(f"Posterior entropy (without y4): {-(post_no4['posterior'] * np.log(post_no4['posterior'] + 1e-300)).sum():.3f}")
        print("Higher entropy = broader posterior (less constraint).\n")
        
        return post_full, post_no4

def main():
    """Example Phase 3 inference run."""
    import argparse
    
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='IonRad Phase 3: Baseline Bayesian Inference')
    parser.add_argument('--grid', type=str, default='data/processed/pilot_grid_final.csv',
                        help='Path to grid CSV (pilot or refined)')
    parser.add_argument('--obs', type=str, default='data/processed/galaxies_science_ready_dereddened.csv',
                        help='Path to Phase 1 observation CSV')
    parser.add_argument('--row', type=int, default=0,
                        help='Row index in observation CSV (default: 0)')
    parser.add_argument('--comparison', action='store_true',
                        help='Run comparison mode (with/without y4)')
    args = parser.parse_args()
    
    print("="*60)
    print("IonRad Phase 3: Baseline Inference")
    print("="*60)
    print(f"Grid: {args.grid}")
    print(f"Observation: {args.obs} (row {args.row})")
    print("="*60)
    
    # Initialize with specified grid
    if not os.path.exists(args.grid):
        print(f"❌ ERROR: Grid not found: {args.grid}")
        return
    
    inference = BaselineInference(args.grid)
    
    # Load observation
    use_upper_limits = False
    upper_mask = None
    if os.path.exists(args.obs):
        try:
            obs_y, obs_sigma, upper_mask = inference.load_observation_from_csv(args.obs, row_idx=args.row)
            use_upper_limits = True
        except Exception as e:
            print(f"⚠️ Failed to load observation CSV: {e}\nUsing mock observation.")
            obs_y = [0.5, -0.3, 0.2, -2.1]
            obs_sigma = [0.05, 0.05, 0.05, 0.1]
    else:
        print("⚠️ Observation CSV not found; using mock observation.")
        obs_y = [0.5, -0.3, 0.2, -2.1]
        obs_sigma = [0.05, 0.05, 0.05, 0.1]

    # Run inference (with or without comparison)
    if args.comparison and use_upper_limits:
        post_full, post_no4 = inference.run_inference_comparison(obs_y, obs_sigma, upper_mask)
        post_df = post_full  # Use full posterior for diagnostics
    else:
        post_df = inference.run_inference(obs_y, obs_sigma, use_upper_limits=use_upper_limits, upper_lim_mask=upper_mask)
    
    # Determine output directory based on grid type
    if 'refined' in args.grid.lower():
        output_dir = 'data/simulations/refined_grid/'
        out_csv = 'data/simulations/refined_grid/posterior_refined.csv'
    else:
        output_dir = 'data/simulations/pilot_grid/'
        out_csv = 'data/simulations/pilot_grid/posterior_baseline.csv'
    
    # Diagnostics
    inference.plot_posterior_diagnostics(output_dir=output_dir)
    inference.plot_posterior_scatter(output_dir=output_dir)
    
    # Save posterior
    post_df.to_csv(out_csv, index=False)
    print(f"\n✅ Posterior saved to: {out_csv}")
    
    print("\n" + "="*60)
    print("Phase 3 Complete. Joints, marginals, scatter, and intervals saved.")
    print("="*60)

if __name__ == "__main__":
    main()
