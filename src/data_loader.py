import pandas as pd
import numpy as np
from astropy.io import fits
from src.utils import get_extinction_curve

class GalaxyLoader:
    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None
        # Mapeamento: Nome no FITS -> Nome Interno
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
        """Carrega FITS, corrige Big-Endian e seleciona colunas."""
        print(f"Loading FITS from {self.filepath}...")
        with fits.open(self.filepath) as hdul:
            data = hdul[1].data
            # Verifica colunas disponíveis
            available = {k:v for k,v in self.cols_map.items() if k in data.columns.names}
            
            # --- CORREÇÃO DE BIG-ENDIAN (ATUALIZADA PARA NUMPY 2.0+) ---
            # O FITS é Big-Endian (>), mas Pandas/Numpy modernos exigem Little-Endian (<).
            cleaned_data = {}
            for source, target in available.items():
                arr = data[source]
                
                # Verifica se está em Big-Endian (>)
                if arr.dtype.byteorder == '>':
                    # A correcao antiga (.byteswap().newbyteorder()) falha no Numpy 2.0
                    # Usamos .astype para forçar a conversão segura de memória
                    arr = arr.astype(arr.dtype.newbyteorder('<'))
                
                cleaned_data[target] = arr
            
            self.df = pd.DataFrame(cleaned_data)
            
        return self.df

    def clean_and_deredden(self, sn_threshold=5):
        """Aplica limpeza de S/N e correção de extinção."""
        if self.df is None:
            raise ValueError("Data not loaded. Run load_raw() first.")
            
        print("Cleaning data and correcting for extinction...")
        
        # 1. Limpeza básica (Fluxos positivos nas linhas de Balmer)
        self.df = self.df[(self.df['Ha_flux'] > 0) & (self.df['Hb_flux'] > 0)].copy()
        
        # 2. Filtro S/N
        for line in ['Ha', 'Hb', 'OIII5007', 'NII6584']:
            # Verifica se as colunas existem antes de calcular
            if f'{line}_flux' in self.df.columns and f'{line}_err' in self.df.columns:
                self.df[f'SN_{line}'] = self.df[f'{line}_flux'] / self.df[f'{line}_err']
        
        # Aplica o filtro apenas se todas as colunas de SN necessárias existirem
        required_sn = ['SN_Ha', 'SN_Hb', 'SN_OIII5007', 'SN_NII6584']
        if all(col in self.df.columns for col in required_sn):
            mask_sn = (self.df['SN_Ha'] > sn_threshold) & (self.df['SN_Hb'] > sn_threshold) & \
                      (self.df['SN_OIII5007'] > sn_threshold) & (self.df['SN_NII6584'] > sn_threshold)
            self.df = self.df[mask_sn].copy()
        
        # 3. Correção de Extinção
        waves = {'Ha': 6562.8, 'Hb': 4861.3, 'OIII5007': 5006.8, 'NII6584': 6583.4,
                 'SII6717': 6716.4, 'SII6731': 6730.8, 'OII3726': 3726.0, 
                 'OII3729': 3728.8, 'OIII4363': 4363.2}
        
        # Cálculo do excesso de cor E(B-V)
        balmer_obs = self.df['Ha_flux'] / self.df['Hb_flux']
        k_Ha = get_extinction_curve(waves['Ha'])
        k_Hb = get_extinction_curve(waves['Hb'])
        
        # np.maximum garante que não tiremos log de números < 1 (extinção negativa artificial)
        ebv = (2.5 / (k_Hb - k_Ha)) * np.log10(np.maximum(balmer_obs / 2.86, 1.0))
        self.df['E(B-V)'] = ebv
        
        # Aplica a correção para cada linha
        for line, wav in waves.items():
            if f'{line}_flux' in self.df.columns:
                k_lambda = get_extinction_curve(wav)
                factor = 10**(0.4 * ebv * k_lambda)
                
                self.df[f'{line}_flux_corr'] = self.df[f'{line}_flux'] * factor
                
                if f'{line}_err' in self.df.columns:
                    self.df[f'{line}_err_corr'] = self.df[f'{line}_err'] * factor
                
        return self.df
