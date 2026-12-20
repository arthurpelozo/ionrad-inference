# IonRad v4.0.2 — decisão sobre calibração dos intervalos

**Data:** 1 de outubro de 2026  
**Veredito:** a calibração cruzada dos intervalos reportáveis passou. Isso
resolve o problema de cobertura *same-family* encontrado na confirmação
v4.0.1, sem alterar medianas posteriores ou repetir CLOUDY/MCMC. Ainda não
autoriza o grande catálogo: recuperação *out-of-family* e o novo estágio
observado de 100 objetos sob a likelihood v4 continuam obrigatórios.

## O que falhou na v4.0.1

A confirmação independente v4.0.1 terminou com 128/128 casos e 127 cadeias
válidas. Seu gate formal permaneceu falso. Havia dois fenômenos distintos:

1. alguns intervalos posteriores brutos apresentavam subcobertura persistente
   quando os 254 modelos CLOUDY independentes eram combinados;
2. intervalos de hardness já calibrados alcançaram 76,38% de cobertura no
   nível nominal de 68%, excedendo por um único caso o limite superior
   pré-fixado de 76%.

O segundo item é conservador, não falsa precisão. Em predição conformal, o
objetivo de validade é cobertura marginal **mínima**; intervalos excessivamente
largos devem ser penalizados por eficiência, separadamente. A falha v4.0.1 não
foi apagada nem reclassificada.

## Correção adotada

Foram usadas duas metades sem sobreposição, cada uma com 127 modelos válidos:

- fold A: uma realização pré-selecionada de cada modelo da recuperação v4;
- fold B: os modelos reservados para a confirmação v4.0.1;
- sobreposição de `model_id`: zero.

Para cada parâmetro e nível de cobertura, o fator estimado no fold A foi
avaliado apenas no fold B, e vice-versa. O fator de catálogo é o máximo dos
dois fatores de fold. Assim, nenhum objeto valida um fator calculado com sua
própria verdade. Os intervalos são truncados ao suporte físico declarado.

O gate exige:

- cobertura cruzada mínima de 60% para o intervalo nominal de 68%;
- cobertura cruzada mínima de 90% para o intervalo nominal de 95%;
- ausência de subcobertura significativa em 18 testes unilaterais, com
  correção de Holm e erro familiar de 5%;
- fator e razão mediana de largura menores que 2;
- viés mediano dentro dos limites físicos previamente definidos.

Não existe gate superior de cobertura. A eficiência é medida diretamente pela
ampliação da largura.

## Resultado

| Quantidade | Viés mediano | Cobertura 68% | Ampliação mediana 68% | Cobertura 95% | Ampliação mediana 95% |
|---|---:|---:|---:|---:|---:|
| O/H | -0,0035 | 68,50% | 1,087 | 94,49% | 1,044 |
| log U | +0,0049 | 71,26% | 1,177 | 95,28% | 1,128 |
| log N/O | +0,0098 | 70,08% | 1,101 | 94,88% | 1,117 |
| log nH | +0,0204 | 69,69% | 1,155 | 95,28% | 1,039 |
| E(B-V) | -0,0062 | 71,65% | 1,027 | 93,31% | 1,097 |
| h_He | -0,0104 | 67,32% | 1,059 | 95,67% | 1,121 |
| h_O+ | -0,0082 | 65,75% | 1,113 | 95,67% | 1,106 |
| h_Ne+ | -0,0173 | 67,72% | 1,102 | 95,67% | 1,119 |
| h_He+ | +0,0643 | 67,32% | 1,073 | 96,46% | 1,000 |

Todos os nove outputs passaram. Nenhum dos 18 testes de subcobertura foi
rejeitado após Holm. O maior fator de implantação é 1,265; a maior ampliação
mediana observada é 1,177. Logo, a correção é material, mas não destrói a
informação dos posteriors.

## Interpretação permitida

- As medianas e amostras posteriores permanecem inalteradas.
- Os quantis brutos devem ser preservados no catálogo.
- Os novos limites devem ser chamados de **intervalos de cobertura marginal
  calibrados por conformalização**, não de intervalos de credibilidade
  bayesianos.
- A validade é marginal e *same-family*, condicionada à permutabilidade entre
  as simulações de calibração e o alvo. Não é garantia por galáxia nem cobre
  automaticamente física fora da biblioteca.
- Hardness continua reportável somente quando os gates individuais de ganho de
  informação e redução da variância também passam.

## Artefatos congelados

- Configuração: `config/uncertainty_calibration_v402.yaml`
- Implementação: `src/calibrate_reported_intervals_v402.py`
- Aplicação ao catálogo: `src/interval_calibration_v402.py`
- Resultado: `runs/ionrad_v3_20260910/observation_model_v40/reported_interval_calibration_v402.json`
- SHA-256 do resultado: `75C48CD90D19C40B72D5865EAF7374083FA372B30DDAC4635CC311ACB2990361`

## Próximos gates

1. repetir a recuperação *out-of-family* usando a likelihood observacional v4;
2. repetir integralmente o painel observado de 100 alvos sob v4;
3. executar sensibilidades e PPC do painel de 100;
4. somente se passar, avançar ao painel probabilístico de 1.000;
5. validar o método acelerado contra os posteriors exatos antes do catálogo.

## Base metodológica

- [Patel et al. 2024 — CANVI e cobertura marginal em simulation-based inference](https://proceedings.mlr.press/v235/patel24a.html)
- [Izbicki, Shimizu & Stern 2022 — regiões conformais e validade marginal](https://www.jmlr.org/papers/v23/20-797.html)
- [Oliveira et al. 2024 — split conformal e a hipótese de permutabilidade](https://www.jmlr.org/papers/v25/23-1553.html)
- [Talts et al. 2018 — simulation-based calibration](https://arxiv.org/abs/1804.06788)
