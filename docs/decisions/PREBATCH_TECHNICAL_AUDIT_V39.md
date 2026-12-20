# IonRad v3.9 — auditoria técnica e científica pré-batch

**Data:** 27 de setembro de 2026  
**Veredito:** o modelo está coerente para concluir as validações sintéticas e,
se elas passarem, executar os estágios exatos de 100 e 1.000 alvos. O catálogo
completo ainda não está autorizado. O bloqueio não é uma inconsistência física
conhecida, mas duas validações pendentes e a inviabilidade computacional do
MCMC exato em 168.211 alvos.

## 1. O que foi verificado

| Componente | Evidência | Estado |
|---|---|---|
| Identidade dos dados | reconstrução dos 927.552 registros oficiais, IDs plate–MJD–fiber completos | passou |
| Seleção congelada | 200.974 espectros após quatro linhas+BPT; 179.858 após EW(H-alpha)>14 A | passou, condiciona o alvo |
| Repetições | grafo oficial, corte de 100 km/s, componentes conexos e fecho par-a-par | passou: 168.211 alvos únicos |
| SED ionizante | teste Cloudy de colisão com 24 modelos | duas razões de hardness rejeitadas como coordenadas |
| Física piloto | 160 matched + 120 suplementares | 280/280 concluídos |
| Grid | 4.109 treino + 512 validação + 256 recuperação | 4.877/4.877 concluídos |
| Emulador | conjunto independente, folds, distância e cobertura multivariada | passou após calibração conservadora |
| SBC | 256 casos | passou; 254 válidos |
| Same-family | 256 modelos Cloudy independentes | viés/cobertura passaram; 254 válidos |
| Out-of-family | 118 casos físicos, DIG e multi-H II | execução longa pendente |
| Selection-forward | 3 correlações x 64 recuperações | execução longa pendente |
| Painel 100 | estresse determinístico | preparado; sem direito a inferência populacional |
| Painel 1.000 | 100 estresse + SRS de 900 | desenho e balanço passaram; inferência pendente |
| Catálogo completo | MCMC exato | bloqueado por custo; exige método acelerado validado |

O manifesto v3.9 fixa por SHA-256 o código, configurações, emulador,
discrepância física e catálogo bruto. Quarenta e quatro testes automatizados
passaram após o congelamento final. Um piloto out-of-family e um piloto de
selection-forward, refeitos com essa proveniência, terminaram válidos em 100 e
120 segundos.

## 2. Coerência do objeto inferencial

O posterior tem seis coordenadas físicas: O/H gasoso pós-depleção, log U, N/O,
densidade de hidrogênio de entrada e duas coordenadas latentes que selecionam
um SED BPASS completo. E(B-V) e a escala de H-beta são parâmetros da
verossimilhança. Os dois rótulos do gerador BPASS não são publicados como
idade ou metalicidade estelar da galáxia.

Essa escolha resolve três problemas anteriores:

1. O/H estelar não é forçado a ser igual a O/H gasoso.
2. N/O não segue uma relação rígida com O/H.
3. Hardness não é representado por um corpo negro ou por duas razões de
   fótons tratadas como coordenadas retangulares independentes.

O terceiro ponto foi testado diretamente. Pares quase coincidentes em
`(h_He,h_Oplus)` diferem até 0,264 dex em [Ne III]/H-beta, 0,156 dex em
[O III] 4363/H-beta e 0,112 dex em [O III] 5007/H-beta. Portanto, a variância
explicada por PCA nas razões integradas não foi confundida com suficiência do
SED completo. Amostrar as coordenadas do gerador também impede a cadeia de
sair do manifold físico BPASS. As razões de hardness são derivadas e só serão
publicadas onde recuperação, ganho de informação e shrinkage demonstrarem
identificabilidade.

## 3. Abundâncias, estrutura e discrepância física

A linha de base usa Cloudy C25.00, abundâncias GASS10, depleção Jenkins
F*=0,5, grãos ISM, geometria aberta, ionization bounded e densidade constante.
O parâmetro O/H significa a abundância gasosa realizada após depleção; offsets
calibrados removem a mudança oculta de O/H/N/O que ocorreria ao variar F*.

Não foram adicionados parâmetros galáxia a galáxia sem evidência de
identificabilidade. Em vez disso:

- S/O e Ne/O variam globalmente em ±0,15 dex;
- C/O, He/H e Ar/O foram testados em oito âncoras e produziram máximos de
  0,060, 0,052 e 0,200 dex;
- pressão, geometria, família/SFH da fonte e poeira formam direções físicas
  correlacionadas;
- DIG e misturas de duas regiões H II entram na recuperação fora da família;
- o caso extremo tau_Ly=1, com excursão de 3,82 dex em [O I], permanece apenas
  adversarial e não infla a incerteza nominal.

A discrepância nominal é uma envoltória epistemológica de baixo rank, não uma
covariância populacional empiricamente medida. Cinco grupos recebem pesos
totais declarados iguais; quatro direções preservam 96,18% da variância física
simulada e a variância marginal descartada permanece na diagonal. Essa
construção regularizada é compatível com apenas seis âncoras de calibração e
evita fingir que 119 elementos livres de uma matriz 14x14 foram estimados.

[O I] 6300 continua no ajuste nominal, mas sua omissão é uma sensibilidade
obrigatória nos estágios pequenos. Choques, AGN fraco, IMF e padrões como
alpha/Fe não estão resolvidos como parâmetros individuais. Isso é uma
limitação controlada por seleção, alternativas físicas e PPC, não uma prova de
ausência desses fenômenos.

## 4. Verossimilhança e incertezas

A análise usa fluxos observados, incluindo H-beta e fluxos fracos negativos.
Não divide por um denominador ruidoso. A matriz observacional contém os erros
formais multiplicados pelos fatores de repetição publicados pela MPA/JHU e um
piso nominal de 1%. O modelo de linha inclui uma escala positiva de H-beta e
atenuação interna.

Resíduos do emulador e da física são calibrados em dex, mas não são somados
numericamente a erros em fluxo. Seus momentos lognormais correlacionados são
convertidos exatamente para média e covariância em fluxo, e só então
combinados com a covariância observacional. Pisos de 3% e 5%, inclinação de
calibração correlacionada com comprimento de onda, lei de Calzetti e retirada
de [O I] estão congelados como sensibilidades.

O emulador passou os limites de RMSE por linha; RMSE varia de 0,00025 dex em
H-alpha/H-beta a 0,030 dex em [O III] 4363/H-beta. A média da rede permaneceu
inalterada. A covariância recebeu inflação conservadora 2,001 determinada sem
usar o fold avaliado; cobertura multivariada held-out foi 94,7%, variando
91,3–98,1% entre folds. Alertas originais de heteroscedasticidade relativa e
distância continuam arquivados em vez de serem apagados.

## 5. Recuperação e regra para cadeias inválidas

O SBC e a recuperação same-family usam cálculos independentes do treino. Na
recuperação Cloudy, os critérios numéricos de viés e cobertura passaram, mas
os casos 79 e 216 não convergiram mesmo após 350 mil passos. Eles continuam
marcados como inválidos. A regra pré-especificada aceita progressão com fração
válida >=99%; o resultado foi 254/256 = 99,21875%.

Isso não significa que uma galáxia divergente futura será ignorada. No dado
observado, toda cadeia inválida é mascarada e reduz a taxa de resposta. Para o
painel probabilístico de 900, pelo menos 98% precisam ser válidos; os
respondentes válidos também devem continuar balanceados em relação à
população. Se isso falhar, inferência populacional é bloqueada. Não se apagam
os inválidos e não se renormalizam ingenuamente os pesos.

## 6. Por que 1.000 alvos podem ser representativos

Uma única amostra por conveniência seria inadequada porque cada lote anterior
enfatizava regiões diferentes. O desenho v3.9 separa duas funções:

- **100 alvos de estresse:** determinísticos, cobrindo limites de EW e BPT,
  S/N primário próximo do corte, decremento de Balmer, linhas fracas, extremos
  de [S II] e fluxos negativos. Servem para quebrar o modelo, não para estimar
  a população.
- **900 alvos probabilísticos:** amostra aleatória simples dos 168.111 alvos
  restantes. Cada um tem probabilidade 900/168111 e peso 186,79. Somente esse
  painel sustenta estatísticas populacionais.

Antes da inferência, o painel ponderado obteve máximo SMD 0,0443 (limite 0,15),
KS ponderado 0,0342 (limite 0,08), diferença máxima nas frações de detecção de
linhas fracas 0,00827 (limite 0,05) e diferença máxima de disponibilidade dos
contextos 0,000452 (limite 0,05). Massas/SFRs sentinela do catálogo são
mascaradas somente nessa auditoria de balanço; não entram na verossimilhança.

O painel de 1.000 não torna precisos fenômenos extremamente raros. Ele é uma
validação representativa do motor e das tendências dominantes. Uma conclusão
final sobre caudas raras exigirá estratos adicionais ou o catálogo acelerado,
com pesos apropriados.

## 7. Seleção e a correlação O/H–U

Três populações controladas de 30.000 objetos foram simuladas com correlação
latente negativa, nula e positiva. São testes de estresse com marginais
uniformes, não um prior populacional astrofísico. Erros formais são gerados de
modo consistente com os fatores de repetição MPA/JHU e a seleção usa o S/N
formal original, exatamente como a amostra congelada.

Antes da etapa posterior, o cenário nulo mudou de Spearman -0,0071 na
população para -0,2402 após a seleção. O cenário positivo mudou de +0,5829
para +0,1601. Isso demonstra que a seleção pode fabricar ou atenuar a relação;
não demonstra ainda o mapeamento posterior. As 192 recuperações pendentes
medirão `rho_true -> rho_selected -> rho_inferred` com intervalos bootstrap.
Nenhuma correlação O/H–U observada será publicada sem essa correção
interpretativa.

## 8. Escalabilidade e direção do projeto

O benchmark exato mediu mediana de 4,85 minutos por objeto por ensemble. Mesmo
uma extrapolação otimista de um ensemble levaria aproximadamente 94 dias com
seis processos ou 71 dias com oito, sem contar a cauda lenta. Dois ensembles
independentes são obrigatórios nos estágios de referência. Portanto, executar
MCMC exato em todos os 168.211 alvos não é uma decisão racional nem está
habilitado pelo código.

A sequência mínima rigorosa é:

1. concluir e aprovar 118 out-of-family + 192 selection-forward;
2. executar o painel exato de 100 e suas sensibilidades;
3. executar o painel exato ponderado de 1.000 e suas sensibilidades;
4. usar esses posteriors como padrão-ouro para validar uma aproximação
   acelerada;
5. somente então decidir o tamanho do catálogo, com uma regra de parada baseada
   em estabilidade científica, não na ausência impossível de todo outlier.

## 9. Conclusão

Os problemas centrais da análise antiga foram resolvidos: grid rastreável,
identidade correta, SED completo no manifold físico, metalicidades estelar e
gasosa separadas, N/O livre, likelihood em fluxo, covariâncias em unidades
coerentes, incerteza do emulador validada, estrutura física explícita, SBC,
recuperação independente e seleção testada por simulação.

Permanecem limitações científicas reais — modelo efetivo de uma zona, física
fora da biblioteca e seleção observacional — mas elas agora estão expostas e
associadas a gates quantitativos. O projeto pode prosseguir com a validação
pré-batch e os estágios exatos. Ainda não pode prosseguir diretamente para o
catálogo completo.

## Fontes metodológicas primárias

- [MPA/JHU DR7: catálogo, duplicatas e recomendação de 100 km/s](https://wwwmpa.mpa-garching.mpg.de/SDSS/DR7/)
- [MPA/JHU DR7: fluxos brutos e fatores de incerteza de repetições](https://wwwmpa.mpa-garching.mpg.de/SDSS/DR7/raw_data.html)
- [Talts et al. 2018: simulation-based calibration](https://arxiv.org/abs/1804.06788)
- [emcee: diagnóstico por tempo de autocorrelação](https://emcee.readthedocs.io/en/stable/tutorials/autocorr/)
- [Lacerda et al. 2018: regimes de EW(H-alpha) e DIG](https://academic.oup.com/mnras/article/474/3/3727/4655196)
- [Kennedy & O'Hagan 2001: discrepância de simuladores](https://rss.onlinelibrary.wiley.com/doi/10.1111/1467-9868.00294)
