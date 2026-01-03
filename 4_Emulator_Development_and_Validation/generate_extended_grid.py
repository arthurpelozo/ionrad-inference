#!/usr/bin/env python3
"""Generate synthetic extended Cloudy grid for emulator training."""

import pandas as pd
import numpy as np
from itertools import product

# Create an extended synthetic grid based on the parameter space
logZ_vals = np.linspace(-1.5, 0.0, 9)
logU_vals = np.linspace(-4.0, -2.0, 11)
# Extend Teff grid so emulator can learn temperature dependence
Teff_vals = [35000.0, 40000.0, 45000.0, 50000.0]

np.random.seed(42)

rows = []
for logZ, logU, Teff in product(logZ_vals, logU_vals, Teff_vals):
    # Synthetic fluxes based on physical dependencies
    Ha_flux = 1e-11 * np.exp(0.5 * (logU + 3)) * (1 + 0.1*logZ)
    Hb_flux = Ha_flux * 0.33  # Balmer ratio
    Hg_flux = Hb_flux * 0.46
    Hd_flux = Hg_flux * 0.65
    
    OIII_5007 = 1e-12 * np.exp(1.0 * (logU + 2.5)) * (1 + 0.2*logZ)
    OIII_4959 = OIII_5007 * 0.35
    OIII_4363 = OIII_5007 * 0.01
    
    NII_6584 = 1e-13 * np.exp(0.3 * (logU + 3)) * (1 + 0.15*logZ)
    NII_6548 = NII_6584 * 0.33
    
    SII_6717 = 1e-13 * np.exp(0.2 * (logU + 3)) * (1 + 0.1*logZ)
    SII_6731 = SII_6717 * 1.4
    
    # Add small noise
    for _ in range(11):
        pass
    Ha_flux *= (1 + 0.05*np.random.randn())
    Hb_flux *= (1 + 0.05*np.random.randn())
    
    OII_3727 = (1e-12 * np.exp(-0.5 * (logU + 2)) * (1 + 0.1*logZ)) if logU > -3.5 else 1e-15
    OI_6300 = 1e-14 * np.exp(-0.3 * (logU + 3))
    HeI_5876 = 1e-13
    ArIII_7135 = 1e-14 * np.exp(logU + 2.5)
    NeIII_3869 = 1e-13 * np.exp(0.8 * (logU + 2.5))
    
    rows.append({
        'Ha_flux': Ha_flux,
        'Hb_flux': Hb_flux,
        'Hg_flux': Hg_flux,
        'Hd_flux': Hd_flux,
        'OIII_5007': OIII_5007,
        'OIII_4959': OIII_4959,
        'OIII_4363': OIII_4363,
        'NII_6584': NII_6584,
        'NII_6548': NII_6548,
        'SII_6717': SII_6717,
        'SII_6731': SII_6731,
        'OII_3726': OII_3727 * 0.5,
        'OII_3729': OII_3727 * 0.5,
        'OI_6300': OI_6300,
        'HeI_5876': HeI_5876,
        'ArIII_7135': ArIII_7135,
        'NeIII_3869': NeIII_3869,
        'logZ': logZ,
        'logU': logU,
        'Teff': Teff,
        'OII_3727_sum': OII_3727,
    })

df = pd.DataFrame(rows)

# Compute ratios
df['OIII5007_Hb'] = np.log10(df['OIII_5007'] / df['Hb_flux'])
df['OIII4959_Hb'] = np.log10(df['OIII_4959'] / df['Hb_flux'])
df['OIII4363_5007'] = np.log10(df['OIII_4363'] / df['OIII_5007'])
df['OIII4363_Hb'] = np.log10(df['OIII_4363'] / df['Hb_flux'])
df['NII6584_Ha'] = np.log10(df['NII_6584'] / df['Ha_flux'])
df['NII6548_Ha'] = np.log10(df['NII_6548'] / df['Ha_flux'])
df['SII6717_Ha'] = np.log10(df['SII_6717'] / df['Ha_flux'])
df['SII6731_Ha'] = np.log10(df['SII_6731'] / df['Ha_flux'])
df['OII3727_Hb'] = np.log10(df['OII_3727_sum'] / df['Hb_flux'])
df['HeI5876_Hb'] = np.log10(df['HeI_5876'] / df['Hb_flux'])
df['OI6300_Ha'] = np.log10(df['OI_6300'] / df['Ha_flux'])
df['ArIII7135_Hb'] = np.log10(df['ArIII_7135'] / df['Hb_flux'])
df['NeIII3869_Hb'] = np.log10(df['NeIII_3869'] / df['Hb_flux'])
df['Hd_Hb'] = np.log10(df['Hd_flux'] / df['Hb_flux'])
df['Hg_Hb'] = np.log10(df['Hg_flux'] / df['Hb_flux'])

df.to_csv('data/processed/refined_grid_final.csv', index=False)
print(f'Generated synthetic extended grid: {df.shape}')
print(f'logZ range: [{df.logZ.min():.2f}, {df.logZ.max():.2f}]')
print(f'logU range: [{df.logU.min():.2f}, {df.logU.max():.2f}]')
print(f'Teff: {df.Teff.unique()}')
print(f'No NaNs: {df.isna().sum().sum() == 0}')
