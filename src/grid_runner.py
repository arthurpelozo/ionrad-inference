import numpy as np
import pandas as pd
import pycloudy as pc
import itertools
import os
import time

class GridRunner:
    def __init__(self, output_dir='../data/simulations/pilot_grid/'):
        # --- CONFIGURAÇÃO DO AMBIENTE ---
        # ATENÇÃO: Aponte para o executável do seu Cloudy (WSL ou Windows)
        self.cloudy_exe = '/home/arthur/research/cloudy/c17.03/source/cloudy.exe' 
        
        self.output_dir = output_dir
        self.models_dir = os.path.join(output_dir, 'raw_files')
        
        # Garante que as pastas existem
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Configurações do pyCloudy
        pc.config.cloudy_exe = self.cloudy_exe

    def define_grid(self):
        """Define os parâmetros da Grade Piloto (48 modelos)."""
        self.Z_vals = [-1.5, -1.0, -0.5, 0.0]     # log(Z/Zsun)
        self.U_vals = [-3.5, -3.0, -2.5, -2.0]    # log(U)
        self.T_vals = [35000, 45000, 55000]       # Teff (Blackbody)
        
        # Cria todas as combinações possíveis (Produto Cartesiano)
        self.grid_params = list(itertools.product(self.Z_vals, self.U_vals, self.T_vals))
        print(f"Grade definida com {len(self.grid_params)} modelos.")

    def run_grid(self):
        """Gera os inputs e executa o Cloudy para cada modelo."""
        print("--- INICIANDO SIMULAÇÃO ---")
        start_time = time.time()
        
        results = []

        for i, (logZ, logU, Teff) in enumerate(self.grid_params):
            model_name = f"pilot_{i:03d}"
            full_model_path = os.path.join(self.models_dir, model_name)
            
            # --- 1. CONFIGURAÇÃO DO INPUT ---
            cis = pc.CloudyInput(full_model_path)
            
            # Fonte de Ionização (Blackbody)
            cis.set_BB(Teff=Teff, lumi_unit='Ionization parameter', lumi_value=logU)
            
            # Química e Metalicidade
            # Cloudy usa escala logarítmica relativa ao solar. 
            # 'abundances HII region no grains' define uma mistura padrão, 
            # e 'grains' readiciona a poeira padrão de Orion.
            cis.set_cste_density(2.0) # log(100) = 2.0
            cis.set_other(f'abundances HII region no grains') 
            cis.set_other(f'metals {logZ:.2f} log') 
            cis.set_other('grains "orion.mix"')
            
            # Geometria (Plane-Parallel conforme feedback)
            cis.set_geometry('plane')
            
            # Critérios de Parada (Temperatura E Densidade de Coluna)
            cis.set_stop('temperature off = 4000')
            cis.set_stop('column density = 20') # log(10^20) failsafe
            
            # Otimização: Salvar apenas o necessário
            cis.set_other('iterate') # Faz iterações para convergir
            cis.set_other('save overview ".ovr" last')
            cis.set_other('save linelist ".lin" "LineList_HII.dat" last') # Precisamos criar esse arquivo depois
            
            # --- 2. EXECUÇÃO ---
            # print(f"Rodando modelo {i+1}/{len(self.grid_params)}: Z={logZ}, U={logU}, T={Teff}")
            try:
                cis.run_cloudy()
                
                # --- 3. LEITURA DOS RESULTADOS ---
                # Lemos o output imediatamente para extrair os dados
                out = pc.CloudyOutput(full_model_path)
                
                # Extração de Linhas (Soma do dubleto OII explícita)
                # Nota: Cloudy labels podem variar, checar documentation se falhar
                # 'H__1__4861A' = H-beta, 'H__1__6563A' = H-alpha
                
                data = {
                    'id': i,
                    'logZ': logZ,
                    'logU': logU,
                    'Teff': Teff,
                    'Ha_flux': out.get_line(label='H__1', ultra=6562.81),
                    'Hb_flux': out.get_line(label='H__1', ultra=4861.33),
                    'OIII_5007': out.get_line(label='O__3', ultra=5006.84),
                    'NII_6584': out.get_line(label='N__2', ultra=6583.45),
                    # Soma do Dubleto OII (3726 + 3729)
                    'OII_3727_sum': out.get_line(label='O__2', ultra=3726.03) + out.get_line(label='O__2', ultra=3728.81),
                    # Linha Auroral
                    'OIII_4363': out.get_line(label='O__3', ultra=4363.21)
                }
                results.append(data)
                
            except Exception as e:
                print(f"❌ Erro no modelo {model_name}: {e}")

        # --- 4. EXPORTAÇÃO ---
        df = pd.DataFrame(results)
        output_csv = os.path.join(self.output_dir, 'pilot_grid.csv')
        df.to_csv(output_csv, index=False)
        
        elapsed = time.time() - start_time
        print(f"\n✅ Grid Piloto Finalizada em {elapsed:.1f} segundos.")
        print(f"Salvo em: {output_csv}")
        print(df.head())

if __name__ == "__main__":
    runner = GridRunner()
    runner.define_grid()
    runner.run_grid()
