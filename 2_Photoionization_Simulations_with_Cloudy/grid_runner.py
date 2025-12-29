import sys
import os
# FORÇAR O PYTHON A OLHAR DENTRO DO VENV
sys.path.append("/home/arthu/ionrad/venv/lib/python3.12/site-packages")
import numpy as np
import pandas as pd
import pyCloudy as pc
import itertools
import time
import subprocess

class GridRunner:
    def __init__(self, output_dir=None):
        # --- CONFIGURAÇÃO DO AMBIENTE ---
        # ATENÇÃO: Aponte para o executável do seu Cloudy (WSL ou Windows)
        self.cloudy_exe = '/home/arthu/research/cloudy/c17.03/source/cloudy.exe' 
        
        # Caminho absoluto para evitar problemas com working directory
        if output_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            output_dir = os.path.join(base_dir, 'data', 'simulations', 'refined_grid')
        
        self.output_dir = output_dir
        self.models_dir = os.path.join(output_dir, 'raw_files')
        
        # Garante que as pastas existem
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Configurações do pyCloudy
        pc.config.cloudy_exe = self.cloudy_exe

    def run_manual_subprocess(self, model_name):
        """Executa Cloudy via subprocess (método robusto do main.py)."""
        try:
            cmd = [self.cloudy_exe, '-r', model_name]
            env = os.environ.copy()
            subprocess.run(
                cmd, 
                cwd=self.models_dir, 
                env=env,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            return True
        except subprocess.CalledProcessError as e:
            print(f"\n❌ Erro crítico em {model_name}: {e}")
            return False

    def define_grid(self):
        """Define os parâmetros da Grade Refinada (336 modelos)."""
        # Refined grid: 0.1 dex spacing, Teff fixed at 40k
        self.Z_vals = np.arange(-1.5, 0.01, 0.1)   # log(Z/Zsun): -1.5 to 0.0, step 0.1 (16 valores)
        self.U_vals = np.arange(-4.0, -1.99, 0.1)  # log(U): -4.0 to -2.0, step 0.1 (21 valores)
        self.T_vals = [40000]                      # Teff (Blackbody) fixed at 40k
        
        # Cria todas as combinações possíveis (Produto Cartesiano)
        self.grid_params = list(itertools.product(self.Z_vals, self.U_vals, self.T_vals))
        print(f"Grade refinada definida com {len(self.grid_params)} modelos.")
        print(f"  logZ: {len(self.Z_vals)} valores ({self.Z_vals.min():.1f} a {self.Z_vals.max():.1f}, step 0.1)")
        print(f"  logU: {len(self.U_vals)} valores ({self.U_vals.min():.1f} a {self.U_vals.max():.1f}, step 0.1)")
        print(f"  Teff: fixo em {self.T_vals[0]} K")

    def run_grid(self):
        """Gera os inputs e executa o Cloudy para cada modelo."""
        print("--- INICIANDO SIMULAÇÃO ---")
        start_time = time.time()
        
        # Salva apenas os parâmetros; parsing será feito por process_refined_grid.py
        results = []

        for i, (logZ, logU, Teff) in enumerate(self.grid_params):
            model_name = f"refined_{i:04d}"
            full_model_path = os.path.join(self.models_dir, model_name)
            
            # --- 1. CONFIGURAÇÃO DO INPUT ---
            cis = pc.CloudyInput(full_model_path)
            
            # Fonte de Ionização (Blackbody)
            cis.set_BB(Teff=Teff, lumi_unit='Ionization parameter', lumi_value=logU)
            
            # Química e Metalicidade
            cis.set_cste_density(2.0) # log(100) = 2.0
            cis.set_other(f'abundances HII region no grains') 
            cis.set_other(f'metals {logZ:.2f} log') 
            
            # Critérios de Parada
            cis.set_stop('temperature off = 4000')
            cis.set_stop('column density = 20')
            
            # Otimização: Salvar apenas o necessário
            cis.set_other('iterate')
            cis.set_other('save overview ".ovr" last')
            cis.set_other('save lines, array ".lin" last units Angstroms')
            
            # Gerar .in file
            cis.print_input(to_file=True, verbose=False)
            
            # --- 2. EXECUÇÃO ---
            print(f"🚀 Rodando {i+1}/{len(self.grid_params)}: {model_name}...", end='\r')
            try:
                # Usar subprocess direto (igual main.py) ao invés de cis.run_cloudy()
                success = self.run_manual_subprocess(model_name)
                if success:
                    # Sucesso: salva parâmetros (parsing será feito depois)
                    results.append({
                        'id': i,
                        'logZ': logZ,
                        'logU': logU,
                        'Teff': Teff
                    })
            except Exception as e:
                print(f"\n❌ Erro no modelo {model_name}: {e}")

        # --- 4. EXPORTAÇÃO ---
        df = pd.DataFrame(results)
        output_csv = os.path.join(self.output_dir, 'refined_grid_params.csv')
        df.to_csv(output_csv, index=False)
        
        elapsed = time.time() - start_time
        print(f"\n✅ Grade Refinada Finalizada em {elapsed/60:.1f} minutos ({len(results)} modelos executados).")
        print(f"Parâmetros salvos em: {output_csv}")
        print(f"\n⚠️  Fluxos serão extraídos por process_refined_grid.py (parsing dos arquivos .lin)")
        print(f"Execute: python src/process_refined_grid.py")

if __name__ == "__main__":
    runner = GridRunner()
    runner.define_grid()
    runner.run_grid()
