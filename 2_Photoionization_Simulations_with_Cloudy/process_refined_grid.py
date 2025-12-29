#!/usr/bin/env python3
"""
Processa o grid refinado do Cloudy: valida convergência, normaliza fluxos, e salva versão final.
Lê arquivos .lin diretamente (sem depender da API pyCloudy para parsing).
"""
import pandas as pd
import numpy as np
import os
import re

def _get_line_flux_from_lin(filepath, target_wave, possible_labels, tolerance=1.0):
    """
    Extrai fluxo de uma linha do arquivo .lin por wavelength + label.
    Retorna -99.9 se não encontrado.
    """
    if not os.path.exists(filepath):
        return -99.9
    
    try:
        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('#'):
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                
                # Detecta wavelength (formato: 4861A ou 4861.33A)
                wave_idx = -1
                for i, p in enumerate(parts):
                    if 'A' in p:
                        try:
                            wave_val = float(p.replace('A', ''))
                            if abs(wave_val - target_wave) < tolerance:
                                wave_idx = i
                                break
                        except:
                            continue
                
                if wave_idx == -1:
                    continue
                
                # Checa labels
                full_label = "".join(parts[:wave_idx])
                match = any(lbl.replace(' ', '').replace('_', '') in full_label for lbl in possible_labels)
                
                if match and (wave_idx + 1 < len(parts)):
                    try:
                        flux = float(parts[wave_idx + 1])
                        # Se valor está em range log típico e negativo, converte
                        if (-12.0 < flux < 2.0) and flux < 0:
                            flux = 10.0 ** flux
                        return flux
                    except:
                        pass
    except Exception as e:
        print(f"  Erro lendo {filepath}: {e}")
    
    return -99.9

def process_refined_grid(params_csv, raw_dir, output_csv):
    """
    Processa o grid refinado do Cloudy:
    1. Lê parâmetros de refined_grid_params.csv
    2. Para cada modelo, extrai fluxos dos arquivos .lin
    3. Valida convergência (fluxos válidos)
    4. Calcula log-ratios
    5. Salva versão final para inferência
    """
    print("="*60)
    print("PROCESSAMENTO DO GRID REFINADO")
    print("="*60)
    
    if not os.path.exists(params_csv):
        raise FileNotFoundError(f"Arquivo de parâmetros não encontrado: {params_csv}")
    
    df_params = pd.read_csv(params_csv)
    print(f"\n✅ Parâmetros carregados: {len(df_params)} modelos")
    
    # Debug: verificar primeiro arquivo .lin
    if len(df_params) > 0:
        first_model = f"refined_{int(df_params.iloc[0]['id']):04d}"
        first_lin = os.path.join(raw_dir, first_model + '.lin')
        if os.path.exists(first_lin):
            print(f"\n🔍 Debug: Verificando formato de {first_lin}")
            with open(first_lin, 'r') as f:
                lines = f.readlines()[:30]  # Primeiras 30 linhas
                print(f"   Arquivo tem {len(lines)} linhas (mostrando primeiras 30):")
                for i, line in enumerate(lines[:10], 1):
                    print(f"   {i}: {line.rstrip()}")
        else:
            print(f"\n❌ ERRO: Arquivo .lin não existe: {first_lin}")
            print(f"   Verifique se Cloudy executou corretamente.")
            print(f"   Listando conteúdo de {raw_dir}:")
            if os.path.exists(raw_dir):
                files = os.listdir(raw_dir)[:10]
                print(f"   Primeiros arquivos: {files}")
    
    results = []
    for idx, row in df_params.iterrows():
        model_id = int(row['id'])
        logZ = row['logZ']
        logU = row['logU']
        Teff = row['Teff']
        
        model_name = f"refined_{model_id:04d}"
        lin_file = os.path.join(raw_dir, model_name + '.lin')
        
        # Debug: verificar se arquivo existe
        if idx == 0 and not os.path.exists(lin_file):
            print(f"\n❌ Primeiro .lin não existe: {lin_file}")
        
        # Extrai fluxos do .lin
        Ha_flux = _get_line_flux_from_lin(lin_file, 6562.81, ['H1', 'Totl'])
        Hb_flux = _get_line_flux_from_lin(lin_file, 4861.33, ['H1', 'Totl', 'H-CT'])
        OIII_5007 = _get_line_flux_from_lin(lin_file, 5007.00, ['Blnd', 'O3'])
        OIII_4363 = _get_line_flux_from_lin(lin_file, 4363.00, ['Blnd', 'O3'])
        NII_6584 = _get_line_flux_from_lin(lin_file, 6583.45, ['Blnd', 'N2', 'N 2'])
        
        # OII doublet: soma 3726 + 3729
        OII_3726 = _get_line_flux_from_lin(lin_file, 3726.03, ['Blnd', 'O2'])
        OII_3729 = _get_line_flux_from_lin(lin_file, 3728.81, ['Blnd', 'O2'])
        OII_3727_sum = -99.9
        if OII_3726 > 0 and OII_3729 > 0:
            OII_3727_sum = OII_3726 + OII_3729
        elif OII_3726 > 0:
            OII_3727_sum = OII_3726
        elif OII_3729 > 0:
            OII_3727_sum = OII_3729
        
        results.append({
            'id': model_id,
            'logZ': logZ,
            'logU': logU,
            'Teff': Teff,
            'Ha_flux': Ha_flux,
            'Hb_flux': Hb_flux,
            'OIII_5007': OIII_5007,
            'OIII_4363': OIII_4363,
            'NII_6584': NII_6584,
            'OII_3727_sum': OII_3727_sum
        })
    
    df = pd.DataFrame(results)
    print(f"\n✅ Fluxos extraídos: {len(df)} modelos")
    
    # 1. Valida convergência
    required_lines = ['Ha_flux', 'Hb_flux', 'OIII_5007', 'NII_6584', 'OII_3727_sum', 'OIII_4363']
    df['converged'] = True
    
    for col in required_lines:
        if col not in df.columns:
            raise ValueError(f"Coluna obrigatória ausente: {col}")
        # Marca como não-convergido se fluxo < 0 ou NaN
        df.loc[(df[col] < 0) | df[col].isna(), 'converged'] = False
    
    n_converged = df['converged'].sum()
    n_failed = len(df) - n_converged
    print(f"\n✅ Convergência: {n_converged}/{len(df)} modelos válidos")
    if n_failed > 0:
        print(f"   ⚠️ {n_failed} modelos falharam (fluxos negativos ou NaN)")
    
    # 2. Normaliza por H-beta (apenas modelos convergidos)
    df_conv = df[df['converged']].copy()
    
    # Fluxos normalizados
    for col in ['Ha_flux', 'OIII_5007', 'NII_6584', 'OII_3727_sum', 'OIII_4363']:
        df_conv[f'{col}_norm'] = df_conv[col] / df_conv['Hb_flux']
    
    df_conv['Hb_flux_norm'] = 1.0  # H-beta sempre 1.0 por definição
    
    # 3. Calcula log-ratios (para pré-computação no grid)
    df_conv['y1_model'] = np.log10(df_conv['OIII_5007'] / df_conv['Hb_flux'])
    df_conv['y2_model'] = np.log10(df_conv['NII_6584'] / df_conv['Ha_flux'])
    df_conv['y3_model'] = np.log10(df_conv['OII_3727_sum'] / df_conv['Hb_flux'])
    df_conv['y4_model'] = np.log10(df_conv['OIII_4363'] / df_conv['OIII_5007'])
    
    # 4. Estatísticas dos log-ratios
    print("\n--- LOG-RATIOS (grid refinado) ---")
    if len(df_conv) == 0:
        print("  ⚠️ Nenhum modelo convergido! Impossível calcular log-ratios.")
        print("\n📋 Salvando grid vazio (apenas parâmetros)...")
        df_final = df  # Salva apenas os parâmetros sem fluxos
        df_final.to_csv(output_csv, index=False)
        print(f"✅ Arquivo salvo (sem dados): {output_csv}")
        print("="*60)
        return df_final
    
    for yi, label in zip(['y1_model', 'y2_model', 'y3_model', 'y4_model'],
                         ['[OIII]5007/Hβ', '[NII]6584/Hα', '[OII]3727/Hβ', '[OIII]4363/5007']):
        vals = df_conv[yi].values
        print(f"  {label:20s}: [{vals.min():.2f}, {vals.max():.2f}] dex (mediana = {np.median(vals):.2f})")
    
    # 5. Adiciona metadados de espaçamento
    df_conv['grid_spacing_logZ'] = 0.1
    df_conv['grid_spacing_logU'] = 0.1
    df_conv['grid_fixed_Teff'] = 40000
    
    # 6. Salva versão final
    df_final = pd.concat([df_conv, df[~df['converged']]], ignore_index=True)
    df_final.to_csv(output_csv, index=False)
    
    print(f"\n✅ Grid processado salvo em: {output_csv}")
    print(f"   Total: {len(df_final)} modelos ({n_converged} convergidos)")
    print(f"   Pronto para inferência Bayesiana")
    print("="*60)
    
    return df_final

if __name__ == "__main__":
    # Caminhos
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    params_csv = os.path.join(base_dir, 'data', 'simulations', 'refined_grid', 'refined_grid_params.csv')
    raw_dir = os.path.join(base_dir, 'data', 'simulations', 'refined_grid', 'raw_files')
    output_csv = os.path.join(base_dir, 'data', 'processed', 'refined_grid_final.csv')
    
    # Criar diretório de saída se não existir
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    
    # Processar
    df_final = process_refined_grid(params_csv, raw_dir, output_csv)
    
    # Resumo final
    print("\n📊 Resumo do Grid Refinado:")
    print(f"   logZ: {df_final['logZ'].nunique()} valores únicos")
    print(f"   logU: {df_final['logU'].nunique()} valores únicos")
    print(f"   Teff: {df_final['Teff'].nunique()} valores únicos (fixo em {df_final['Teff'].iloc[0]:.0f} K)")
    print(f"   Grid shape: {df_final['logZ'].nunique()} × {df_final['logU'].nunique()} × {df_final['Teff'].nunique()} = {len(df_final[df_final['converged']])} modelos convergidos")
