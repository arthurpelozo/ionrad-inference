"""
Phase 4 Continuous Inference using the trained emulator + emcee sampler.
- Loads emulator.joblib and scalers
- Builds likelihood with Σ² = σ_obs² + σ_emu²
- Samples θ = (logZ, logU, Teff) with flat priors in grid bounds
"""

import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

try:
    import emcee
except ImportError:
    emcee = None


DEFAULT_TARGETS = ['OIII5007_Hb', 'NII6584_Ha', 'OII3727_Hb', 'OIII4363_5007']
STRONG_TARGETS = ['OIII5007_Hb', 'NII6584_Ha', 'OII3727_Hb']
# Optimized 12-line set based on empirical validation: core 11 lines + Hd for best metallicity precision
OPTIMIZED_TARGETS = [
    'OIII5007_Hb', 'OIII4959_Hb',
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'OII3727_Hb',
    'HeI5876_Hb',
    'OI6300_Ha',
    'Hg_Hb',
    'ArIII7135_Hb',
    'Hd_Hb',
]
# 3-Model approach: separate line sets optimized for each parameter
LOGZ_OPTIMIZED = [
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'OII3727_Hb',
    'OIII5007_Hb', 'OIII4959_Hb',
]
LOGU_OPTIMIZED = [
    'OIII5007_Hb', 'OIII4959_Hb',
    'OII3727_Hb',
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'HeI5876_Hb',
]
TEFF_OPTIMIZED = [
    'OIII4363_5007',
    'OIII4363_Hb',
    'Hg_Hb',
    'Hd_Hb',
    'HeI5876_Hb',
]
# logZ variant line sets for optimization testing
LOGZ_HEI = [
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'OII3727_Hb',
    'OIII5007_Hb', 'OIII4959_Hb',
    'HeI5876_Hb',  # Add ionization constraint
]
LOGZ_AURORAL = [
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'OII3727_Hb',
    'OIII5007_Hb', 'OIII4959_Hb',
    'OIII4363_5007', 'OIII4363_Hb',  # Add temperature constraint
]
LOGZ_EXTENDED = [
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'OII3727_Hb',
    'OIII5007_Hb', 'OIII4959_Hb',
    'HeI5876_Hb',  # Ionization
    'OIII4363_5007', 'OIII4363_Hb',  # Temperature
]
# Comprehensive test variants - adding different diagnostics to 9-line base
LOGZ_AURORAL_OI = [
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'OII3727_Hb',
    'OIII5007_Hb', 'OIII4959_Hb',
    'OIII4363_5007', 'OIII4363_Hb',
    'OI6300_Ha',  # Low-ionization O diagnostic
]
LOGZ_AURORAL_NEIII = [
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'OII3727_Hb',
    'OIII5007_Hb', 'OIII4959_Hb',
    'OIII4363_5007', 'OIII4363_Hb',
    'NeIII3869_Hb',  # Very high-ionization diagnostic
]
LOGZ_AURORAL_ARIII = [
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'OII3727_Hb',
    'OIII5007_Hb', 'OIII4959_Hb',
    'OIII4363_5007', 'OIII4363_Hb',
    'ArIII7135_Hb',  # High-ionization diagnostic
]
LOGZ_AURORAL_HG = [
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'OII3727_Hb',
    'OIII5007_Hb', 'OIII4959_Hb',
    'OIII4363_5007', 'OIII4363_Hb',
    'Hg_Hb',  # Balmer decrement for temperature
]
LOGZ_AURORAL_HD = [
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'OII3727_Hb',
    'OIII5007_Hb', 'OIII4959_Hb',
    'OIII4363_5007', 'OIII4363_Hb',
    'Hd_Hb',  # Balmer decrement for temperature
]
LOGZ_AURORAL_BALMER = [
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'OII3727_Hb',
    'OIII5007_Hb', 'OIII4959_Hb',
    'OIII4363_5007', 'OIII4363_Hb',
    'Hg_Hb', 'Hd_Hb',  # Full Balmer series constraints
]
LOGZ_DROP_OIII4959_ADD_HEI = [
    'NII6584_Ha', 'NII6548_Ha',
    'SII6731_Ha', 'SII6717_Ha',
    'OII3727_Hb',
    'OIII5007_Hb',  # Keep only one OIII line
    'OIII4363_5007', 'OIII4363_Hb',
    'HeI5876_Hb',  # Swap OIII4959 for HeI ionization
]


def load_artifacts(outdir):
    model = joblib.load(os.path.join(outdir, 'emulator.joblib'))
    x_scaler = joblib.load(os.path.join(outdir, 'x_scaler.joblib'))
    y_scaler = joblib.load(os.path.join(outdir, 'y_scaler.joblib'))
    metrics = {}
    target_names = DEFAULT_TARGETS
    mpath = os.path.join(outdir, 'emulator_metrics.json')
    if os.path.exists(mpath):
        with open(mpath) as f:
            metrics = json.load(f)
            target_names = metrics.get('target_names', target_names)
    return model, x_scaler, y_scaler, metrics, target_names


def select_targets(target_names, use_all_lines=False, use_optimized=False, use_logz=False, use_logu=False, use_teff=False, use_logz_hei=False, use_logz_auroral=False, use_logz_extended=False, use_logz_auroral_oi=False, use_logz_auroral_neiii=False, use_logz_auroral_ariii=False, use_logz_auroral_hg=False, use_logz_auroral_hd=False, use_logz_auroral_balmer=False, use_logz_drop_oiii4959_add_hei=False):
    if use_logz_drop_oiii4959_add_hei:
        # logZ with HeI instead of redundant OIII4959: test ionization alternative
        selected = [n for n in LOGZ_DROP_OIII4959_ADD_HEI if n in target_names]
    elif use_logz_auroral_balmer:
        # logZ + OIII4363 + Hg + Hd: comprehensive Balmer temperature constraints
        selected = [n for n in LOGZ_AURORAL_BALMER if n in target_names]
    elif use_logz_auroral_hd:
        # logZ + OIII4363 + Hd: Balmer temperature constraint
        selected = [n for n in LOGZ_AURORAL_HD if n in target_names]
    elif use_logz_auroral_hg:
        # logZ + OIII4363 + Hg: Balmer temperature constraint
        selected = [n for n in LOGZ_AURORAL_HG if n in target_names]
    elif use_logz_auroral_ariii:
        # logZ + OIII4363 + ArIII: test high-ionization constraint
        selected = [n for n in LOGZ_AURORAL_ARIII if n in target_names]
    elif use_logz_auroral_neiii:
        # logZ + OIII4363 + NeIII: test extreme-ionization Z-U degeneracy breaker
        selected = [n for n in LOGZ_AURORAL_NEIII if n in target_names]
    elif use_logz_auroral_oi:
        # logZ + OIII4363 + OI: test low-ionization O diagnostic
        selected = [n for n in LOGZ_AURORAL_OI if n in target_names]
    elif use_logz_extended:
        # logZ + HeI + OIII4363: 11 lines for comprehensive constraints
        selected = [n for n in LOGZ_EXTENDED if n in target_names]
    elif use_logz_auroral:
        # logZ + OIII4363: 9 lines adding temperature
        selected = [n for n in LOGZ_AURORAL if n in target_names]
    elif use_logz_hei:
        # logZ + HeI: 8 lines adding ionization
        selected = [n for n in LOGZ_HEI if n in target_names]
    elif use_logz:
        # logZ-optimized: 7 lines for metallicity
        selected = [n for n in LOGZ_OPTIMIZED if n in target_names]
    elif use_logu:
        # logU-optimized: 8 lines for ionization
        selected = [n for n in LOGU_OPTIMIZED if n in target_names]
    elif use_teff:
        # Teff-optimized: 5 lines for temperature
        selected = [n for n in TEFF_OPTIMIZED if n in target_names]
    elif use_optimized:
        # Use empirically validated 12-line set
        selected = [n for n in OPTIMIZED_TARGETS if n in target_names]
    elif use_all_lines:
        selected = target_names
    else:
        # Keep a conservative subset if the model supports them
        selected = [n for n in STRONG_TARGETS if n in target_names]
    if not selected:
        raise ValueError("No matching targets available for selected mode. Check emulator training targets.")
    indices = [target_names.index(n) for n in selected]
    return selected, indices


# Lines that are typically faint but carry temperature/ionization information.
DIAGNOSTIC_LINES = {
    'ArIII7135_Hb',
    'NeIII3869_Hb',
    'OIII4363_5007',
    'OIII4363_Hb',
}


def build_sigma_caps(targets, default_cap, diagnostic_cap):
    """Return a per-target sigma cap so faint diagnostics can be kept with looser bounds."""
    caps = {}
    for t in targets:
        caps[t] = diagnostic_cap if t in DIAGNOSTIC_LINES else default_cap
    return caps


def predict(model, x_scaler, y_scaler, theta, target_indices=None):
    X = np.array(theta).reshape(1, -1)
    Xn = x_scaler.transform(X)
    y_pred_n = model.predict(Xn)
    y_pred = y_scaler.inverse_transform(y_pred_n)
    if target_indices is not None:
        y_pred = y_pred[:, target_indices]
    return y_pred.flatten()


def log_prior(theta, bounds):
    logZ, logU, Teff = theta
    (zmin, zmax), (umin, umax), (tmin, tmax) = bounds
    if (zmin <= logZ <= zmax) and (umin <= logU <= umax) and (tmin <= Teff <= tmax):
        return 0.0
    return -np.inf


def log_likelihood(theta, y_obs, sigma_obs, sigma_emu, model, x_scaler, y_scaler, bounds, target_indices=None):
    lp = log_prior(theta, bounds)
    if not np.isfinite(lp):
        return -np.inf
    y_pred = predict(model, x_scaler, y_scaler, theta, target_indices=target_indices)
    var = np.array(sigma_obs)**2 + np.array(sigma_emu)**2
    chi2 = np.sum((y_obs - y_pred)**2 / var)
    log_det = np.sum(np.log(2 * np.pi * var))
    return -0.5 * (chi2 + log_det)


def map_estimate(
    y_obs,
    sigma_obs,
    sigma_emu,
    model,
    x_scaler,
    y_scaler,
    bounds,
    target_indices=None,
    x0=None,
    maxiter=500,
):
    """Compute MAP (negative log-likelihood minimum) using L-BFGS-B within prior bounds."""
    if x0 is None:
        (zmin, zmax), (umin, umax), (tmin, tmax) = bounds
        x0 = np.array([(zmin + zmax) / 2, (umin + umax) / 2, (tmin + tmax) / 2])

    def objective(theta):
        lp = log_prior(theta, bounds)
        if not np.isfinite(lp):
            return 1e12  # penalize out-of-bounds
        ll = log_likelihood(theta, y_obs, sigma_obs, sigma_emu, model, x_scaler, y_scaler, bounds, target_indices)
        return -ll  # minimize negative log-likelihood

    opt_bounds = [b for b in bounds]
    res = minimize(
        objective,
        x0=x0,
        method='L-BFGS-B',
        bounds=opt_bounds,
        options={'maxiter': maxiter},
    )
    return res


def run_sampler(
    y_obs,
    sigma_obs,
    sigma_emu,
    model,
    x_scaler,
    y_scaler,
    bounds,
    target_indices=None,
    nwalkers=32,
    nsteps=1200,
    burn_in=200,
    thin=1,
):
    if emcee is None:
        raise ImportError("emcee is not installed. Install it to run the sampler.")
    ndim = 3
    p0_2d = np.random.uniform([-1.5, -4.0], [0.0, -2.0], (nwalkers, 2))
    p0_teff = 40000.0 + np.random.normal(0, 1, nwalkers)
    p0 = np.column_stack([p0_2d, p0_teff])

    def log_prob(theta):
        return log_likelihood(theta, y_obs, sigma_obs, sigma_emu, model, x_scaler, y_scaler, bounds, target_indices=target_indices)

    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
    sampler.run_mcmc(p0, nsteps, progress=False)
    burn = min(burn_in, nsteps // 2)
    chain = sampler.get_chain(discard=burn, thin=max(1, thin), flat=True)
    return sampler, chain


def load_observation(csv_path, row=0, target_names=STRONG_TARGETS):
    """
    Load observation from CSV and compute log-ratios with PROPER uncertainties.
    Uses dereddened flux errors from CSV to compute σ_log(A/B) = sqrt((σA/A)² + (σB/B)²).
    Applies conservative floor (1e-30) only to avoid log(0)=-inf.

    The returned vectors follow the order in `target_names`, enabling strong-only (3 lines)
    or full (4 lines) configurations without code changes elsewhere.
    """
    try:
        df = pd.read_csv(csv_path)
        FLUX_FLOOR = 1e-30
        
        r = df.iloc[row]
        
        # Use dereddened (corrected) fluxes and errors
        # For log(ratio): σ_log(A/B) = sqrt((σA/A)² + (σB/B)²)

        o3 = np.clip(r['OIII5007_flux_corr'], FLUX_FLOOR, None)
        hb = np.clip(r['Hb_flux_corr'], FLUX_FLOOR, None)
        n2 = np.clip(r['NII6584_flux_corr'], FLUX_FLOOR, None)
        ha = np.clip(r['Ha_flux_corr'], FLUX_FLOOR, None)
        o2_3726 = np.clip(r['OII3726_flux_corr'], FLUX_FLOOR, None)
        o2_3729 = np.clip(r['OII3729_flux_corr'], FLUX_FLOOR, None)
        o2_sum = o2_3726 + o2_3729
        o3_4363 = np.clip(r.get('OIII4363_flux_corr', r.get('OIII4363_flux', FLUX_FLOOR)), FLUX_FLOOR, None)

        o3_err = r['OIII5007_err_corr']
        hb_err = r['Hb_err_corr']
        n2_err = r['NII6584_err_corr']
        ha_err = r['Ha_err_corr']
        o2_3726_err = r['OII3726_err_corr']
        o2_3729_err = r['OII3729_err_corr']
        o3_4363_err = r.get('OIII4363_err_corr', r.get('OIII4363_err', np.nan))

        o2_sum_err = np.sqrt(o2_3726_err**2 + o2_3729_err**2)

        def safe_log_ratio(num, den):
            try:
                return np.log10(num / den)
            except Exception:
                return np.nan

        values = {
            'OIII5007_Hb': safe_log_ratio(o3, hb),
            'OIII4959_Hb': safe_log_ratio(np.clip(r.get('OIII4959_flux_corr', r.get('OIII4959_flux', np.nan)), FLUX_FLOOR, None), hb),
            'OIII4363_5007': safe_log_ratio(o3_4363, o3),
            'OIII4363_Hb': safe_log_ratio(o3_4363, hb),
            'NII6584_Ha': safe_log_ratio(n2, ha),
            'NII6548_Ha': safe_log_ratio(np.clip(r.get('NII6548_flux_corr', r.get('NII6548_flux', np.nan)), FLUX_FLOOR, None), ha),
            'SII6717_Ha': safe_log_ratio(np.clip(r.get('SII6717_flux_corr', r.get('SII6717_flux', np.nan)), FLUX_FLOOR, None), ha),
            'SII6731_Ha': safe_log_ratio(np.clip(r.get('SII6731_flux_corr', r.get('SII6731_flux', np.nan)), FLUX_FLOOR, None), ha),
            'OII3727_Hb': safe_log_ratio(o2_sum, hb),
            'HeI5876_Hb': safe_log_ratio(np.clip(r.get('HeI5876_flux_corr', r.get('HeI5876_flux', np.nan)), FLUX_FLOOR, None), hb),
            'OI6300_Ha': safe_log_ratio(np.clip(r.get('OI6300_flux_corr', r.get('OI6300_flux', np.nan)), FLUX_FLOOR, None), ha),
            'ArIII7135_Hb': safe_log_ratio(np.clip(r.get('ArIII7135_flux_corr', r.get('ArIII7135_flux', np.nan)), FLUX_FLOOR, None), hb),
            'NeIII3869_Hb': safe_log_ratio(np.clip(r.get('NeIII3869_flux_corr', r.get('NeIII3869_flux', np.nan)), FLUX_FLOOR, None), hb),
            'Hd_Hb': safe_log_ratio(np.clip(r.get('Hd_flux_corr', r.get('Hd_flux', np.nan)), FLUX_FLOOR, None), hb),
            'Hg_Hb': safe_log_ratio(np.clip(r.get('Hg_flux_corr', r.get('Hg_flux', np.nan)), FLUX_FLOOR, None), hb),
        }

        sigmas = {
            'OIII5007_Hb': np.sqrt((o3_err / o3)**2 + (hb_err / hb)**2) / np.log(10),
            'OIII4959_Hb': np.sqrt((r.get('OIII4959_err_corr', r.get('OIII4959_err', np.nan)) / np.clip(r.get('OIII4959_flux_corr', r.get('OIII4959_flux', np.nan)), FLUX_FLOOR, None))**2 + (hb_err / hb)**2) / np.log(10),
            'OIII4363_5007': np.sqrt((o3_4363_err / o3_4363)**2 + (o3_err / o3)**2) / np.log(10),
            'OIII4363_Hb': np.sqrt((o3_4363_err / o3_4363)**2 + (hb_err / hb)**2) / np.log(10),
            'NII6584_Ha': np.sqrt((n2_err / n2)**2 + (ha_err / ha)**2) / np.log(10),
            'NII6548_Ha': np.sqrt((r.get('NII6548_err_corr', r.get('NII6548_err', np.nan)) / np.clip(r.get('NII6548_flux_corr', r.get('NII6548_flux', np.nan)), FLUX_FLOOR, None))**2 + (ha_err / ha)**2) / np.log(10),
            'SII6717_Ha': np.sqrt((r.get('SII6717_err_corr', r.get('SII6717_err', np.nan)) / np.clip(r.get('SII6717_flux_corr', r.get('SII6717_flux', np.nan)), FLUX_FLOOR, None))**2 + (ha_err / ha)**2) / np.log(10),
            'SII6731_Ha': np.sqrt((r.get('SII6731_err_corr', r.get('SII6731_err', np.nan)) / np.clip(r.get('SII6731_flux_corr', r.get('SII6731_flux', np.nan)), FLUX_FLOOR, None))**2 + (ha_err / ha)**2) / np.log(10),
            'OII3727_Hb': np.sqrt((o2_sum_err / o2_sum)**2 + (hb_err / hb)**2) / np.log(10),
            'HeI5876_Hb': np.sqrt((r.get('HeI5876_err_corr', r.get('HeI5876_err', np.nan)) / np.clip(r.get('HeI5876_flux_corr', r.get('HeI5876_flux', np.nan)), FLUX_FLOOR, None))**2 + (hb_err / hb)**2) / np.log(10),
            'OI6300_Ha': np.sqrt((r.get('OI6300_err_corr', r.get('OI6300_err', np.nan)) / np.clip(r.get('OI6300_flux_corr', r.get('OI6300_flux', np.nan)), FLUX_FLOOR, None))**2 + (ha_err / ha)**2) / np.log(10),
            'ArIII7135_Hb': np.sqrt((r.get('ArIII7135_err_corr', r.get('ArIII7135_err', np.nan)) / np.clip(r.get('ArIII7135_flux_corr', r.get('ArIII7135_flux', np.nan)), FLUX_FLOOR, None))**2 + (hb_err / hb)**2) / np.log(10),
            'NeIII3869_Hb': np.sqrt((r.get('NeIII3869_err_corr', r.get('NeIII3869_err', np.nan)) / np.clip(r.get('NeIII3869_flux_corr', r.get('NeIII3869_flux', np.nan)), FLUX_FLOOR, None))**2 + (hb_err / hb)**2) / np.log(10),
            'Hd_Hb': np.sqrt((r.get('Hd_err_corr', r.get('Hd_err', np.nan)) / np.clip(r.get('Hd_flux_corr', r.get('Hd_flux', np.nan)), FLUX_FLOOR, None))**2 + (hb_err / hb)**2) / np.log(10),
            'Hg_Hb': np.sqrt((r.get('Hg_err_corr', r.get('Hg_err', np.nan)) / np.clip(r.get('Hg_flux_corr', r.get('Hg_flux', np.nan)), FLUX_FLOOR, None))**2 + (hb_err / hb)**2) / np.log(10),
        }

        y_list = []
        sigma_list = []
        kept_targets = []
        for name in target_names:
            v = values.get(name, np.nan)
            s = sigmas.get(name, np.nan)
            if np.isfinite(v) and np.isfinite(s):
                y_list.append(v)
                sigma_list.append(s)
                kept_targets.append(name)
        if not kept_targets:
            raise ValueError("No valid targets available in observation for the requested target set.")
        y = np.array(y_list)
        sigma = np.array(sigma_list)
        target_names = kept_targets

        nan_mask = np.isnan(y) | np.isnan(sigma)
        if nan_mask.any():
            print(f"⚠️  WARNING: NaN detected in observation at indices {np.where(nan_mask)[0]}")
            print(f"   y = {y}")
            print(f"   σ = {sigma}")
            print(f"   Consider using a different row or checking flux calibration.")

        print(f"[INFO] Loaded row {row}: targets = {target_names}")
        print(f"   y = {[f'{v:.3f}' for v in y]}")
        print(f"   sigma = {[f'{v:.4f}' for v in sigma]} (from dereddened flux errors)")

        return y, sigma
    
    except Exception as e:
        print(f"[ERROR] in load_observation: {e}")
        print(f"   Using FALLBACK sigma_obs = [0.085, 0.020, 0.070, 0.200] (subset will be used if needed)")
        # Emergency fallback - compute at least y for available targets
        df = pd.read_csv(csv_path)
        r = df.iloc[row]
        FLUX_FLOOR = 1e-30
        fallback = {
            'OIII5007_Hb': np.log10(np.clip(r.get('OIII5007_flux_corr', r.get('OIII5007_flux', 1e-30)), FLUX_FLOOR, None) /
                                   np.clip(r.get('Hb_flux_corr', r.get('Hb_flux', 1e-30)), FLUX_FLOOR, None)),
            'NII6584_Ha': np.log10(np.clip(r.get('NII6584_flux_corr', r.get('NII6584_flux', 1e-30)), FLUX_FLOOR, None) /
                                   np.clip(r.get('Ha_flux_corr', r.get('Ha_flux', 1e-30)), FLUX_FLOOR, None)),
            'OII3727_Hb': np.log10((np.clip(r.get('OII3726_flux_corr', r.get('OII3726_flux', 1e-30)), FLUX_FLOOR, None) +
                                    np.clip(r.get('OII3729_flux_corr', r.get('OII3729_flux', 1e-30)), FLUX_FLOOR, None)) /
                                   np.clip(r.get('Hb_flux_corr', r.get('Hb_flux', 1e-30)), FLUX_FLOOR, None)),
            'OIII4363_5007': np.log10(np.clip(r.get('OIII4363_flux_corr', r.get('OIII4363_flux', 1e-30)), FLUX_FLOOR, None) /
                                      np.clip(r.get('OIII5007_flux_corr', r.get('OIII5007_flux', 1e-30)), FLUX_FLOOR, None)),
        }
        default_sigma = {
            'OIII5007_Hb': 0.085,
            'NII6584_Ha': 0.020,
            'OII3727_Hb': 0.070,
            'OIII4363_5007': 0.200,
        }
        y = np.array([fallback[name] for name in target_names])
        sigma = np.array([default_sigma[name] for name in target_names])
        return y, sigma


def filter_by_sigma(y_obs, sigma_obs, target_names, sigma_thresholds, clip_max=np.inf):
    """
    Apply per-line sigma caps and optionally drop lines with absurdly large σ (e.g., placeholder 1e15).

    sigma_thresholds: float or dict mapping target_name -> threshold
    clip_max: any σ above this is treated as missing (inf) so it will be dropped.
    """

    if isinstance(sigma_thresholds, (float, int)):
        sigma_thresholds = {t: float(sigma_thresholds) for t in target_names}

    sigma_clean = np.array(sigma_obs, copy=True)
    sigma_clean = np.where(~np.isfinite(sigma_clean), np.inf, sigma_clean)
    sigma_clean = np.where(sigma_clean > clip_max, np.inf, sigma_clean)

    thresholds = np.array([sigma_thresholds.get(t, np.inf) for t in target_names])
    mask = np.isfinite(sigma_clean) & (sigma_clean <= thresholds)
    if not mask.any():
        raise ValueError(
            f"All lines filtered out by sigma thresholds (default={sigma_thresholds} clip_max={clip_max})."
        )

    y_f = y_obs[mask]
    sigma_f = sigma_clean[mask]
    targets_f = [t for t, keep in zip(target_names, mask) if keep]
    keep_idx = np.where(mask)[0].tolist()
    return y_f, sigma_f, targets_f, keep_idx


def main():
    parser = argparse.ArgumentParser(description="Continuous inference with emulator")
    parser.add_argument('--artifacts', default='data/simulations/refined_grid', help='Directory with emulator artifacts')
    parser.add_argument('--obs', default='data/processed/galaxies_science_ready_dereddened.csv', help='Observation CSV')
    parser.add_argument('--row', type=int, default=0, help='Row index of observation')
    parser.add_argument('--nwalkers', type=int, default=32)
    parser.add_argument('--nsteps', type=int, default=1200)
    parser.add_argument('--burn-in', type=int, default=200, help='Samples discarded from start of each chain')
    parser.add_argument('--thin', type=int, default=1, help='Keep one sample every `thin` after burn-in')
    parser.add_argument('--use-all-lines', action='store_true', help='Use all lines from emulator (default: 3 strong lines only)')
    parser.add_argument('--use-optimized-lines', action='store_true', help='Use empirically validated 12-line set for best precision')
    parser.add_argument('--use-logz-lines', action='store_true', help='Use logZ-optimized 7-line set')
    parser.add_argument('--use-logz-hei-lines', action='store_true', help='Use logZ+HeI 8-line set (test variant)')
    parser.add_argument('--use-logz-auroral-lines', action='store_true', help='Use logZ+OIII4363 9-line set (test variant)')
    parser.add_argument('--use-logz-extended-lines', action='store_true', help='Use logZ+HeI+OIII4363 11-line set (test variant)')
    parser.add_argument('--use-logz-auroral-oi-lines', action='store_true', help='Use logZ+OIII4363+OI6300 10-line set (variant)')
    parser.add_argument('--use-logz-auroral-neiii-lines', action='store_true', help='Use logZ+OIII4363+NeIII3869 10-line set (variant)')
    parser.add_argument('--use-logz-auroral-ariii-lines', action='store_true', help='Use logZ+OIII4363+ArIII7135 10-line set (variant)')
    parser.add_argument('--use-logz-auroral-hg-lines', action='store_true', help='Use logZ+OIII4363+Hg 10-line set (variant)')
    parser.add_argument('--use-logz-auroral-hd-lines', action='store_true', help='Use logZ+OIII4363+Hd 10-line set (variant)')
    parser.add_argument('--use-logz-auroral-balmer-lines', action='store_true', help='Use logZ+OIII4363+Hg+Hd 11-line set (variant)')
    parser.add_argument('--use-logz-drop-oiii4959-add-hei-lines', action='store_true', help='Use logZ with HeI instead of OIII4959 9-line set (variant)')
    parser.add_argument('--use-logu-lines', action='store_true', help='Use logU-optimized 8-line set')
    parser.add_argument('--use-teff-lines', action='store_true', help='Use Teff-optimized 5-line set')
    parser.add_argument('--sigma-default', type=float, default=0.2, help='Sigma cap for strong lines (dex)')
    parser.add_argument('--sigma-diagnostic', type=float, default=0.3, help='Sigma cap for faint diagnostics (dex)')
    parser.add_argument('--sigma-clip-max', type=float, default=0.35, help='Treat σ above this as missing to drop pathological values')
    parser.add_argument('--map-only', action='store_true', help='Skip MCMC and return MAP estimate via L-BFGS-B')
    parser.add_argument('--map-maxiter', type=int, default=500, help='Max iterations for MAP optimizer')
    args = parser.parse_args()

    model, x_scaler, y_scaler, metrics, target_names = load_artifacts(args.artifacts)
    selected_targets, target_indices = select_targets(
        target_names,
        use_all_lines=args.use_all_lines,
        use_optimized=args.use_optimized_lines,
        use_logz=args.use_logz_lines,
        use_logz_hei=args.use_logz_hei_lines,
        use_logz_auroral=args.use_logz_auroral_lines,
        use_logz_extended=args.use_logz_extended_lines,
        use_logz_auroral_oi=args.use_logz_auroral_oi_lines,
        use_logz_auroral_neiii=args.use_logz_auroral_neiii_lines,
        use_logz_auroral_ariii=args.use_logz_auroral_ariii_lines,
        use_logz_auroral_hg=args.use_logz_auroral_hg_lines,
        use_logz_auroral_hd=args.use_logz_auroral_hd_lines,
        use_logz_auroral_balmer=args.use_logz_auroral_balmer_lines,
        use_logz_drop_oiii4959_add_hei=args.use_logz_drop_oiii4959_add_hei_lines,
        use_logu=args.use_logu_lines,
        use_teff=args.use_teff_lines,
    )
    
    # Determine model suffix for output files
    model_suffix = ''
    if args.use_logz_drop_oiii4959_add_hei_lines:
        model_suffix = '_logz_drop_oiii4959_add_hei'
    elif args.use_logz_auroral_balmer_lines:
        model_suffix = '_logz_auroral_balmer'
    elif args.use_logz_auroral_hd_lines:
        model_suffix = '_logz_auroral_hd'
    elif args.use_logz_auroral_hg_lines:
        model_suffix = '_logz_auroral_hg'
    elif args.use_logz_auroral_ariii_lines:
        model_suffix = '_logz_auroral_ariii'
    elif args.use_logz_auroral_neiii_lines:
        model_suffix = '_logz_auroral_neiii'
    elif args.use_logz_auroral_oi_lines:
        model_suffix = '_logz_auroral_oi'
    elif args.use_logz_extended_lines:
        model_suffix = '_logz_extended'
    elif args.use_logz_auroral_lines:
        model_suffix = '_logz_auroral'
    elif args.use_logz_hei_lines:
        model_suffix = '_logz_hei'
    elif args.use_logz_lines:
        model_suffix = '_logz'
    elif args.use_logu_lines:
        model_suffix = '_logu'
    elif args.use_teff_lines:
        model_suffix = '_teff'

    sigma_emu_full = metrics.get('sigma_emu', [0.1] * len(target_names))
    sigma_emu = np.array([sigma_emu_full[i] for i in target_indices])

    y_obs, sigma_obs = load_observation(args.obs, row=args.row, target_names=selected_targets)

    sigma_caps = build_sigma_caps(selected_targets, args.sigma_default, args.sigma_diagnostic)
    y_obs, sigma_obs, filtered_targets, keep_idx = filter_by_sigma(
        y_obs,
        sigma_obs,
        selected_targets,
        sigma_thresholds=sigma_caps,
        clip_max=args.sigma_clip_max,
    )
    sigma_emu = sigma_emu[keep_idx]
    target_indices = [target_indices[i] for i in keep_idx]

    # Persist the filtered observation inputs so each row run can be copied alongside the chain
    meta_df = pd.DataFrame(
        {
            'target': filtered_targets,
            'y_log_ratio': y_obs,
            'sigma_log_ratio': sigma_obs,
            'emulator_target_index': target_indices,
            'sigma_emu': sigma_emu,
        }
    )
    meta_csv = os.path.join(args.artifacts, f'posterior_line_inputs_row{args.row}{model_suffix}.csv')
    meta_df.to_csv(meta_csv, index=False)
    print(f"[INFO] Saved line inputs to {meta_csv}")
    # Bounds span the synthetic grid; Teff now varies across [35k, 50k]
    bounds = ((-1.5, 0.0), (-4.0, -2.0), (35000.0, 50000.0))

    if args.map_only:
        res = map_estimate(
            y_obs,
            sigma_obs,
            sigma_emu,
            model,
            x_scaler,
            y_scaler,
            bounds,
            target_indices=target_indices,
            maxiter=args.map_maxiter,
        )
        map_csv = os.path.join(args.artifacts, f'posterior_map_row{args.row}.csv')
        pd.DataFrame(
            {
                'logZ_map': [res.x[0]],
                'logU_map': [res.x[1]],
                'Teff_map': [res.x[2]],
                'nll': [res.fun],
                'success': [res.success],
                'nit': [res.nit],
                'message': [res.message],
            }
        ).to_csv(map_csv, index=False)
        print(f"[SUCCESS] Saved MAP estimate to {map_csv}")
        return

    if emcee is None:
        print("[ERROR] emcee not installed. Install it to run sampling.")
        return

    sampler, chain = run_sampler(
        y_obs,
        sigma_obs,
        sigma_emu,
        model,
        x_scaler,
        y_scaler,
        bounds,
        target_indices=target_indices,
        nwalkers=args.nwalkers,
        nsteps=args.nsteps,
        burn_in=args.burn_in,
        thin=args.thin,
    )
    out_csv = os.path.join(args.artifacts, f'posterior_emulator_samples_row{args.row}{model_suffix}.csv')
    np.savetxt(out_csv, chain, delimiter=',', header='logZ,logU,Teff', comments='')
    print(f"[SUCCESS] Saved samples to {out_csv}")


if __name__ == '__main__':
    main()
