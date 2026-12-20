# Decisão de validação externa v4.2.2

Data: 12 de outubro de 2026

## Decisão

A publicação da distribuição populacional de O/H e o lançamento de qualquer
lote integral ficam suspensos. A recuperação sintética do modelo final continua
válida dentro das famílias testadas, mas um novo benchmark em dados reais
encontrou forte discordância de escala e, sobretudo, inversão de ordenação em
relação a três estimadores consolidados de O/H. A validação direta disponível é
pequena demais para resolver a discrepância.

## Auditoria de identidade

- Os 900 resumos exatos foram ligados à tabela do estágio por
  `analysis_order + row_index` com relação um-a-um.
- `source_row`, plate, MJD e fiber foram conferidos nos arquivos individuais de
  casos exatos.
- O arquivo oficial `gal_fiboh_dr7_v5_2.fits.gz` tem 927.552 linhas, na mesma
  ordenação posicional dos produtos MPA/JHU, conforme a documentação oficial.
- SHA-256 do arquivo usado:
  `44B2E025B56FA628943A9DEF4604E0086697ACCB94F2D92C2A227FF4A36B6748`.

Não foi encontrada troca de IDs ou expansão de joins.

## Benchmark de escalas de linha forte

As diferenças abaixo são `comparador - IonRad`, usando a mediana posterior de
O/H do IonRad:

| Comparador | N | diferença mediana | RMSE | fração abs(Δ)>0,2 dex | Spearman com IonRad |
|---|---:|---:|---:|---:|---:|
| MPA/JHU CL01–Tremonti | 880 | +1,068 dex | 1,078 dex | 88,0% | −0,870 |
| PP04 O3N2 | 889 | +0,813 dex | 0,846 dex | 90,4% | −0,853 |
| PP04 N2 | 895 | +0,756 dex | 0,773 dex | 90,6% | −0,759 |

Os resíduos contra as três escalas têm correlação de Spearman 0,964–0,977 com
o `log(N/O)` inferido. Isso é coerente com um mecanismo em que as calibrações
clássicas transformam linhas fortes de nitrogênio em O/H por meio de uma
relação implícita N/O–O/H, enquanto o IonRad usa N/O livre. O próprio BOND
mostra que liberar N/O pode deslocar fortemente O/H em alguns objetos.

Esse mecanismo explica por que uma diferença é esperada, mas não autoriza uma
inversão tão grande sem validação adicional. A ordenação oposta significa que
as conclusões científicas sobre “mais” e “menos” metálico mudariam de sinal
dependendo do método.

Fontes:

- [MPA/JHU DR7 oxygen abundances](https://wwwmpa.mpa-garching.mpg.de/SDSS/DR7/oh.html)
- [Tremonti et al. 2004](https://arxiv.org/abs/astro-ph/0405537)
- [Pettini & Pagel 2004](https://academic.oup.com/mnras/article/348/3/L59/1280428)
- [BOND, Vale Asari et al. 2016](https://academic.oup.com/mnras/article/460/2/1739/2609168)

## Comparação preliminar por temperatura eletrônica

Foi executado PyNeb 1.1.32 com 256 sorteios por objeto, erros formais escalados,
atenuação interna propagada e um modelo de duas zonas. Do painel de 900:

- 12 objetos passam S/N escalado >=3 em [O III] 4363, além dos critérios de Hβ
  e [O III] 5007;
- somente 5 têm [O II] utilizável e pelo menos 50% de sorteios diretos válidos;
- nesses 5, `IonRad - direto` tem mediana +0,113 dex, RMSE 0,249 dex e
  Spearman +0,70 (`p=0,188`);
- a mediana direta cai dentro do intervalo de 68% do IonRad em 40% dos casos.

Isso não sustenta a hipótese de uma falha universal do IonRad, mas `N=5` é
incapaz de validar a distribuição de 168 mil objetos. O subconjunto também é
selecionado por linha auroral e não representa as galáxias de baixa excitação.

## Interpretação científica

1. Os testes sintéticos anteriores demonstram robustez condicionada às
   famílias simuladas; não demonstram validade externa completa.
2. O PPC confirma que alguma combinação de parâmetros reproduz os fluxos; não
   garante que a decomposição em O/H e N/O seja fisicamente única.
3. A grande anticorrelação posterior O/H–N/O, somada à seleção BPT, pode trocar
   O/H por N/O enquanto mantém bom ajuste espectral.
4. Calibrações N2/O3N2/CL01 também possuem hipóteses fortes e não são verdade.
   A discrepância deve ser resolvida por linhas aurorais, métodos com N/O livre
   e ablação, não escolhendo a escala preferida.

## Próximos gates obrigatórios

1. Ampliar a validação auroral por amostragem estratificada no catálogo inteiro
   de candidatos [O III] 4363, executando novos posteriors exatos apenas para
   50–100 objetos com [O II] utilizável.
2. Comparar o mesmo subconjunto com HII-CHI-mistry e BOND/IZI usando exatamente
   as mesmas linhas e registrar as hipóteses de N/O.
3. Executar a ablação `N/O livre` versus `N/O–O/H fixa` em banco prospectivo
   para medir quando a liberdade melhora ou destrói a recuperabilidade de O/H.
4. Testar [N II] 5755 e [S III] 6312 nos espectros brutos para validar o regime
   metal-rico/baixa excitação, ausente no pequeno subconjunto de 4363.
5. Reabrir O/H populacional somente se a direção e a cobertura passarem gates
   previamente definidos nos subconjuntos de baixa e alta excitação.

## Artefatos

- benchmark externo:
  `runs/ionrad_v3_20260910/benchmark_v422/external_oh_benchmark_v422.json`;
- tabela objeto a objeto:
  `runs/ionrad_v3_20260910/benchmark_v422/external_oh_benchmark_v422.csv.gz`;
- figura:
  `runs/ionrad_v3_20260910/benchmark_v422/external_oh_benchmark_v422.png`;
- validação direta:
  `runs/ionrad_v3_20260910/direct_te_v422/direct_te_validation_v422.json`.
