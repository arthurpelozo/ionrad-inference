import numpy as np
from src.utils import kauffmann_cut

def select_star_forming(df):
    """
    Aplica o critério de Kauffmann et al. (2003) para selecionar regiões HII puras.
    Requer colunas com sufixo '_corr' (corrigidas por extinção).
    """
    print("Applying BPT selection (Kauffmann+03)...")
    
    # Razões de linha (usando dados corrigidos)
    log_NII_Ha = np.log10(df['NII6584_flux_corr'] / df['Ha_flux_corr'])
    log_OIII_Hb = np.log10(df['OIII5007_flux_corr'] / df['Hb_flux_corr'])
    
    # Máscara de Seleção
    # Star Forming se: log([NII]/Ha) < 0.05 E abaixo da curva de Kauffmann
    mask_sf = (log_NII_Ha < 0.05) & (log_OIII_Hb < kauffmann_cut(log_NII_Ha))
    
    df_sf = df[mask_sf].copy()
    
    # Guardar as razões de log para uso posterior (diagnóstico)
    df_sf['log_NII_Ha'] = log_NII_Ha[mask_sf]
    df_sf['log_OIII_Hb'] = log_OIII_Hb[mask_sf]
    
    return df_sf
