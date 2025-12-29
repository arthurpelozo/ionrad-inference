# %%
pip install pandas numpy scipy pandas astropy astroquery matplotlib seaborn pymc arviz corner

# %%
from astropy.io import fits

hdul = fits.open("gal_line_dr7_v5_2.fit")
hdul.info()

# %%
data = hdul[1].data
data.columns.names

# %%
import numpy as np

def get_extinction_curve(wave_angstrom, Rv=3.1):
    """
    Implements the extinction law of Cardelli, Clayton, & Mathis (1989).
    Returns k(lambda).
    """
    x = 10000.0 / wave_angstrom  # 1/um
    y = x - 1.82
    a = 1 + 0.17699*y - 0.50447*y**2 - 0.02427*y**3 + 0.72085*y**4 + 0.01979*y**5 - 0.77530*y**6 + 0.32999*y**7
    b = 1.41338*y + 2.28305*y**2 + 1.07233*y**3 - 5.38434*y**4 - 0.62251*y**5 + 5.30260*y**6 - 2.09002*y**7
    return a + b/Rv

def kauffmann_cut(log_NII_Ha):
    """
    Returns the limiting value of log([OIII]/Hb) for a given log([NII]/Ha)
    according to Kauffmann et al. (2003).
    """
    # The curve is asymptotic at 0.05, avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        return 0.61 / (log_NII_Ha - 0.05) + 1.3

# %%
import pandas as pd
import numpy as np
from astropy.io import fits
from src.utils import get_extinction_curve

class GalaxyLoader:
    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None
        # Mapping: FITS name -> Internal name
        self.cols_map = {
            'PLATEID': 'plate', 'FIBERID': 'fiber', 'MJD': 'mjd',
            'H_ALPHA_FLUX': 'Ha_flux', 'H_ALPHA_FLUX_ERR': 'Ha_err',
            'H_BETA_FLUX': 'Hb_flux', 'H_BETA_FLUX_ERR': 'Hb_err',
            'OIII_5007_FLUX': 'OIII5007_flux', 'OIII_5007_FLUX_ERR': 'OIII5007_err',
            'NII_6584_FLUX': 'NII6584_flux', 'NII_6584_FLUX_ERR': 'NII6584_err',
            'SII_6717_FLUX': 'SII6717_flux', 'SII_6717_FLUX_ERR': 'SII6717_err',
            'SII_6731_FLUX': 'SII6731_flux', 'SII_6731_FLUX_ERR': 'SII6731_err',
            'OII_3726_FLUX': 'OII3726_flux', 'OII_3726_FLUX_ERR': 'OII3726_err',
            'OII_3729_FLUX': 'OII3729_flux', 'OII_3729_FLUX_ERR': 'OII3729_err',
            'OIII_4363_FLUX': 'OIII4363_flux', 'OIII_4363_FLUX_ERR': 'OIII4363_err'
        }
        
    def load_raw(self):
        """Load FITS and select columns."""
        print(f"Loading FITS from {self.filepath}...")
        with fits.open(self.filepath) as hdul:
            data = hdul[1].data
            # Check available columns
            available = {k:v for k,v in self.cols_map.items() if k in data.columns.names}
            self.df = pd.DataFrame({target: data[source] for source, target in available.items()})
        return self.df

    def clean_and_deredden(self, sn_threshold=5):
        """Apply S/N cleaning and extinction correction."""
        if self.df is None:
            raise ValueError("Data not loaded. Run load_raw() first.")
            
        print("Cleaning data and correcting for extinction...")
        
        # 1. Basic cleaning
        self.df = self.df[(self.df['Ha_flux'] > 0) & (self.df['Hb_flux'] > 0)].copy()
        
        # 2. S/N filter
        for line in ['Ha', 'Hb', 'OIII5007', 'NII6584']:
            self.df[f'SN_{line}'] = self.df[f'{line}_flux'] / self.df[f'{line}_err']
            
        mask_sn = (self.df['SN_Ha'] > sn_threshold) & (self.df['SN_Hb'] > sn_threshold) & \
                  (self.df['SN_OIII5007'] > sn_threshold) & (self.df['SN_NII6584'] > sn_threshold)
        self.df = self.df[mask_sn].copy()
        
        # 3. Extinction correction
        waves = {'Ha': 6562.8, 'Hb': 4861.3, 'OIII5007': 5006.8, 'NII6584': 6583.4,
                 'SII6717': 6716.4, 'SII6731': 6730.8, 'OII3726': 3726.0, 
                 'OII3729': 3728.8, 'OIII4363': 4363.2}
        
        balmer_obs = self.df['Ha_flux'] / self.df['Hb_flux']
        k_Ha = get_extinction_curve(waves['Ha'])
        k_Hb = get_extinction_curve(waves['Hb'])
        
        ebv = (2.5 / (k_Hb - k_Ha)) * np.log10(np.maximum(balmer_obs / 2.86, 1.0))
        self.df['E(B-V)'] = ebv
        
        for line, wav in waves.items():
            if f'{line}_flux' in self.df.columns:
                k_lambda = get_extinction_curve(wav)
                factor = 10**(0.4 * ebv * k_lambda)
                self.df[f'{line}_flux_corr'] = self.df[f'{line}_flux'] * factor
                self.df[f'{line}_err_corr'] = self.df[f'{line}_err'] * factor
                
        return self.df

# %%
import numpy as np
from src.utils import kauffmann_cut

def select_star_forming(df):
    """
    Apply the Kauffmann et al. (2003) criterion to select pure HII regions.
    Requires columns with '_corr' suffix (extinction-corrected).
    """
    print("Applying BPT selection (Kauffmann+03)...")
    
    # Line ratios (using extinction-corrected data)
    log_NII_Ha = np.log10(df['NII6584_flux_corr'] / df['Ha_flux_corr'])
    log_OIII_Hb = np.log10(df['OIII5007_flux_corr'] / df['Hb_flux_corr'])
    
    # Selection mask
    # Star-forming if: log([NII]/Ha) < 0.05 AND below the Kauffmann curve
    mask_sf = (log_NII_Ha < 0.05) & (log_OIII_Hb < kauffmann_cut(log_NII_Ha))
    
    df_sf = df[mask_sf].copy()
    
    # Store log ratios for later use (diagnostics)
    df_sf['log_NII_Ha'] = log_NII_Ha[mask_sf]
    df_sf['log_OIII_Hb'] = log_OIII_Hb[mask_sf]
    
    return df_sf

# %%
pip install matplotlib pandas numpy astropy scipy

# %%
import sys
import os
import matplotlib.pyplot as plt
import numpy as np

# --- 1. ENVIRONMENT SETUP ---
# Add project root to Python path to allow importing the 'src' folder
# Try going up one level (..) or two (../..) depending on notebook location
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# Now the import should work
try:
    from src.data_loader import GalaxyLoader
    from src.bpt_selection import select_star_forming
    print("✅ 'src' modules successfully imported.")
except ImportError as e:
    print(f"❌ Error importing src: {e}")
    print(f"Python is searching in: {sys.path}")
    raise

# --- 2. PATH RESOLUTION (THE FIX FOR THE ERROR) ---
print(f"Current working directory: {os.getcwd()}")

# List of possible locations for the file
possible_paths = [
    '../data/raw/gal_line_dr7_v5_2.fit',  # Standard path if running from 'notebooks'
    'data/raw/gal_line_dr7_v5_2.fit',     # Path if running from project root
    r'C:\Users\arthu\Downloads\IonRad Inference\data\raw\gal_line_dr7_v5_2.fit' # Absolute path (safety)
]

RAW_PATH = None
for path in possible_paths:
    if os.path.exists(path):
        RAW_PATH = path
        print(f"✅ Input file found at: {RAW_PATH}")
        break

if RAW_PATH is None:
    print("❌ CRITICAL ERROR: .fit file not found.")
    print("Please check that 'gal_line_dr7_v5_2.fit' is in the 'data/raw/' folder")
    raise FileNotFoundError("Input FITS file not found.")

# Define output path based on input (to keep consistency)
if 'notebooks' in os.getcwd():
    PROCESSED_PATH = '../data/processed/galaxies_science_ready_dereddened.csv'
else:
    PROCESSED_PATH = 'data/processed/galaxies_science_ready_dereddened.csv'

# --- 3. SCIENTIFIC PIPELINE EXECUTION ---

# Step A: Load
print("\n--- STEP 1: LOADING DATA ---")
loader = GalaxyLoader(RAW_PATH)
loader.load_raw() 
print(f"Total galaxies in original catalog: {len(loader.df)}")

# Step B: Clean and Correct Extinction
# We use S/N > 5 to ensure high-quality diagnostic lines
print("\n--- STEP 2: EXTINCTION CORRECTION AND CLEANING (S/N > 5) ---")
# Warning: This may take ~10–20 seconds
df_clean = loader.clean_and_deredden(sn_threshold=5)
print(f"Galaxies remaining after quality cut: {len(df_clean)}")

# Step C: Scientific Selection (BPT)
print("\n--- STEP 3: BPT CLASSIFICATION (Kauffmann+03) ---")
df_science = select_star_forming(df_clean)
print(f"Final Sample (Pure HII Regions): {len(df_science)}")

# Step D: Save
print("\n--- STEP 4: SAVING DATASET ---")
os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
df_science.to_csv(PROCESSED_PATH, index=False)
print(f"✅ Success! File saved at: {PROCESSED_PATH}")

import numpy as np  # Ensure numpy is imported

# --- COMPUTE RATIOS FOR THE PLOT ---

# Compute for df_clean (all galaxies with good S/N)
# Using ALREADY extinction-corrected fluxes (_corr)
df_clean['log_NII_Ha'] = np.log10(df_clean['NII6584_flux_corr'] / df_clean['Ha_flux_corr'])
df_clean['log_OIII_Hb'] = np.log10(df_clean['OIII5007_flux_corr'] / df_clean['Hb_flux_corr'])

# Ensure df_science (only star-forming) also has the columns
# (In case it was created as a copy before these calculations)
if 'log_NII_Ha' not in df_science.columns:
    df_science['log_NII_Ha'] = np.log10(df_science['NII6584_flux_corr'] / df_science['Ha_flux_corr'])
    df_science['log_OIII_Hb'] = np.log10(df_science['OIII5007_flux_corr'] / df_science['Hb_flux_corr'])

# --- NOW THE PLOTTING CODE WILL WORK ---
plt.figure(figsize=(10, 8))

# Rejected galaxies (background)
plt.scatter(df_clean['log_NII_Ha'], df_clean['log_OIII_Hb'], 
            s=1, c='gray', alpha=0.9, label='Rejected (AGN/Composite/LINER)')

# Selected galaxies (HII)
plt.scatter(df_science['log_NII_Ha'], df_science['log_OIII_Hb'], 
            s=1, c='blue', alpha=0.9, label='Selected (Star-Forming)')

# Draw theoretical Kauffmann line
x_line = np.linspace(-2.0, 0.0, 100)
y_line = 0.61 / (x_line - 0.05) + 1.3
plt.plot(x_line, y_line, 'k--', linewidth=1.5, label='Kauffmann+03 Limit')

plt.xlim(-1.5, 0.5)
plt.ylim(-1.2, 1.2)
plt.xlabel(r'$\log([NII]/H\alpha)$', fontsize=12)
plt.ylabel(r'$\log([OIII]/H\beta)$', fontsize=12)
plt.legend(loc='lower left')
plt.title(f'Sample Selection: {len(df_science)} HII Galaxies', fontsize=14)
plt.grid(True, alpha=0.3)
plt.show()
