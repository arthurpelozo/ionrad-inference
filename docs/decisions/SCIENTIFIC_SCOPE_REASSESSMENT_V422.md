# Reavaliação científica do IonRad v4.2.2

Data: 12 de outubro de 2026

## Veredito executivo

O ciclo computacional v4.2.1 terminou, mas a pesquisa não deve ser considerada
encerrada. O material atual pode sustentar um artigo metodológico sobre
inferência com validação *fail-closed*, incluindo resultados negativos de
identificabilidade. Ele ainda não sustenta, sozinho, a versão mais ambiciosa de
um artigo de astrofísica populacional ou a afirmação de que o IonRad prevê mais
propriedades, ou as prevê melhor, do que todos os métodos existentes.

O lote completo de 168.211 alvos únicos (ou os 200.974 espectros anteriores à
seleção de EW e à deduplicação) não deve ser iniciado agora. Ele diminuiria a
incerteza amostral, daria acesso a subpopulações raras e permitiria um catálogo
objeto a objeto se o inferidor fosse válido. Ele não corrigiria
misspecificação física, degenerescência, saturação dos diagnósticos de
densidade, viés por DIG/multizona, falta de suporte causada pela seleção nem os
erros do acelerador que já falhou os gates.

**Atualização após o benchmark externo:** a publicação até mesmo da marginal
de O/H está temporariamente suspensa. Em 880–895 objetos, as escalas MPA/JHU,
PP04 O3N2 e PP04 N2 apresentam diferenças medianas de +0,76 a +1,07 dex em
relação ao IonRad e correlações de ordenação negativas de −0,76 a −0,87. As
calibrações clássicas ligam N/O a O/H e não são verdade absoluta, mas a inversão
é um bloqueador de validade externa. A comparação por temperatura eletrônica
é compatível com o IonRad em apenas cinco objetos válidos e não resolve a
questão. Ver `EXTERNAL_VALIDATION_DECISION_V422.md`.

Antes de decidir por um catálogo completo, faltam três demonstrações de alto
valor científico:

1. uma ablação prospectiva que meça quanto cada expansão do modelo melhora
   viés, cobertura e predição fora da família;
2. uma comparação externa, no mesmo conjunto de linhas e objetos, com pelo
   menos um método consolidado e com abundâncias de temperatura eletrônica no
   subconjunto com linha auroral;
3. um piloto nos espectros SDSS brutos para medir a disponibilidade real de
   linhas que podem destravar temperatura, densidade e dureza.

## O que as 900 galáxias realmente representam

Os 1.000 ajustes exatos contêm dois painéis com papéis diferentes:

- 100 alvos determinísticos de estresse, usados somente para diagnóstico;
- 900 alvos obtidos por amostragem aleatória simples dos 168.111 alvos
  não pertencentes ao painel de estresse, com probabilidade de inclusão
  `900/168111` e peso de desenho 186,79.

Todos os 900 ajustes responderam validamente. O relatório de equilíbrio passou
com folga: diferença padronizada máxima de médias 0,044, distância KS ponderada
máxima 0,034 e diferença máxima em fração de detecção 0,0083. As distribuições
de redshift, massa, SFR, posição no BPT, EW(Hα), S/N, decremento de Balmer e
detecção das linhas fracas são semelhantes às da população selecionada.

Não existe uma única “probabilidade de a amostra ser representativa”. Como
amostra aleatória simples, ela produz estimadores não enviesados, sob resposta
completa, para a população selecionada não-estresse. Para uma fração binária,
o pior erro amostral aproximado de 95% com `n=900` é ±3,3 pontos percentuais.
Para uma subpopulação com prevalência `p`, a probabilidade aproximada de não
observar nenhum caso é `(1-p)^900`:

| Prevalência real | Casos esperados | Probabilidade de zero casos |
|---:|---:|---:|
| 1,0% | 9,0 | 0,012% |
| 0,5% | 4,5 | 1,1% |
| 0,1% | 0,9 | 40,6% |

Portanto, as 900 galáxias são adequadas para médias e distribuições marginais
globais da população selecionada. Elas não são suficientes para caracterizar
caudas muito raras, subclasses de 0,1%, superfícies de alta dimensão ou
relações cuja seleção destrói a positividade. Também não representam todas as
galáxias do SDSS: representam somente fibras classificadas como H II que
passaram S/N nas quatro linhas primárias, BPT de Kauffmann e EW(Hα)>14 Å.

As incertezas já propagadas para as médias selecionadas são:

- `12+log(O/H)=8,004`, IC95% 7,972–8,035;
- `log(N/O)=-0,747`, IC95% −0,773 a −0,722;
- `E(B-V)=0,308`, IC95% 0,297–0,319.

Um lote completo estreitaria esses intervalos amostrais, mas não mudaria o
modelo que os condiciona.

## O que o grande lote resolveria — e o que não resolveria

### Resolveria ou melhoraria

- prevalências e caudas raras da população já selecionada;
- distribuições condicionais finas em massa, SFR, redshift e EW;
- busca de objetos extremos e seleção de alvos para seguimento;
- um catálogo individual, mas somente depois de um acelerador calibrado;
- precisão amostral, que já não é a maior fonte de erro nas médias atuais.

### Não resolveria

- o viés máximo de 0,325 dex em `logU` sob DIG;
- o viés máximo de 0,621 dex no `lognH` de entrada;
- a falta de uma linha que meça diretamente fótons acima de 54,4 eV;
- a saturação do [S II] no limite de baixa densidade;
- a não identificabilidade de uma fração DIG por espectro integrado;
- a relação O/H–N/O criada pela seleção BPT/S/N/EW;
- regiões do espaço parental com probabilidade de seleção quase zero;
- a ausência de validação externa ou de uma comparação por ablação;
- os erros de cauda dos métodos acelerados testados.

O custo mediano medido foi 287 s por ajuste exato. Isso equivale a cerca de
559 dias de CPU para 168.211 objetos, ou 93 dias ideais com seis processos
permanentemente eficientes. Doze processos reduziriam o ideal para 47 dias,
mas já houve reinicializações por pressão de memória. Para 200.974 espectros,
o custo seria cerca de 668 dias de CPU. Assim, o lote exato integral não é a
próxima experiência eficiente.

## O que a literatura já fez

| Trabalho | Quantidades/escopo | Relação com o IonRad |
|---|---|---|
| Tremonti et al. (2004) | O/H de 53 mil galáxias SDSS com modelos de Charlot–Longhetti | Muito maior amostra real; modelo químico mais restrito. O IonRad não é novo por escala. |
| IZI — Blanc et al. (2015) | posterior conjunto de O/H e (q), linhas arbitrárias e limites superiores | A inferência Bayesiana em grades de fotoionização já é consolidada. Estudo de recuperação recente encontrou vieses de ~1σ em configurações realistas. |
| HII-CHI-mistry — Pérez-Montero (2014) | O/H, N/O e (U), comparados a 550 objetos com linhas aurorais | Já infere três dos nossos parâmetros. Sem aurorais, precisa de relações empíricas entre O/H, U e N/O ou perde precisão. |
| BOND — Vale Asari et al. (2016) | O/H, N/O livre, U, idade/dureza e geometria; [Ne III], [Ar III] e He I; 156 objetos | Antecede a combinação “N/O livre + dureza + linhas sem Fortes”. Nossa novidade não pode ser essa combinação isolada. |
| NebulaBayes — Thomas et al. (2018) | O/H, U e pressão para grades H II; estrutura geral Bayesiana | Mostra que pressão pode ser produto mais físico que um único `n_H`. |
| BEAGLE — Chevallard & Charlot (2016) | ajuste conjunto estelar+nebular, O/H, U, poeira/depleção e SED | Mais amplo em contínuo e população estelar; não tem nosso mesmo protocolo de falha fechada. |
| Cue — Li et al. (2024) | emulador CLOUDY com SED em quatro segmentos, O/H, N/O, C/O, densidade e `Q_H` | Mais flexível e dimensional que o IonRad. O IonRad não é o modelo mais geral disponível. |
| Shinn et al. (2025) | recuperação de parâmetros do IZI | Demonstra que incluir todas as linhas não impede viés quando o erro de modelo varia no espaço de parâmetros; apoia diretamente nossa filosofia de recuperação antes da publicação. |

Fontes primárias:

- [Tremonti et al. 2004](https://arxiv.org/abs/astro-ph/0405537)
- [Blanc et al. 2015, IZI](https://arxiv.org/abs/1410.8146)
- [Pérez-Montero 2014, HII-CHI-mistry](https://academic.oup.com/mnras/article/441/3/2663/1133246)
- [Vale Asari et al. 2016, BOND](https://academic.oup.com/mnras/article/460/2/1739/2609168)
- [Thomas et al. 2018, NebulaBayes](https://doi.org/10.3847/1538-4357/aab3db)
- [Chevallard & Charlot 2016, BEAGLE](https://academic.oup.com/mnras/article/462/2/1415/2589828)
- [Li et al. 2024, Cue](https://arxiv.org/abs/2405.04598)
- [Shinn et al. 2025, recuperação do IZI](https://arxiv.org/abs/2506.13124)

Alguns trabalhos inferiram menos parâmetros por galáxia, outros inferiram os
mesmos e alguns modelaram mais. Não é cientificamente correto afirmar que toda
a literatura “fez menos”. A comparação correta é por hipótese, observáveis,
validação, população e cobertura, não pela contagem bruta de parâmetros.

## A novidade defensável do IonRad

O elemento original mais forte é a arquitetura de validação integrada, não um
parâmetro individual:

1. a SED é escolhida em um manifold físico BPASS completo; um teste de colisão
   mostrou que duas razões de dureza não preservavam todas as previsões de
   linha;
2. N/O é independente de O/H, e a metalicidade estelar geradora não é forçada
   a igualar a abundância do gás;
3. a verossimilhança atua nos fluxos, preserva medidas fracas negativas e
   separa ruído observacional de incerteza do emulador e discrepância física
   correlacionada;
4. DIG, mistura de regiões H II, geometria, pressão, abundâncias relativas e
   boundedness entram como desafios fora da família, não como precisão falsa;
5. SBC, recuperação same-family e out-of-family, sensibilidade a priori e PPC
   bloqueiam parâmetros que parecem informativos mas não são robustos;
6. amostragem probabilística permite inferência populacional sem ajustar todos
   os objetos;
7. a seleção é propagada para frente e mostrou fabricar uma anticorrelação
   O/H–N/O a partir de variáveis parentais independentes;
8. o método publica explicitamente falhas: U, densidade, a relação química e o
   catálogo acelerado são retidos em vez de serem apresentados com falsa
   precisão.

Essa combinação parece diferenciada. Entretanto, “parece” não substitui um
benchmark formal. A revisão bibliográfica não encontrou fundamento para dizer
que somos os primeiros a usar inferência Bayesiana, emulação neural, N/O livre,
linhas sem Fortes ou dureza. A reivindicação deve ser a integração auditável e
a quantificação do que deixa de ser recuperável em espectros integrados.

## O que as expansões já melhoraram — e o que ainda não foi provado

O modelo final passou os gates out-of-family congelados para:

- O/H: viés mediano absoluto máximo não adversarial de 0,106 dex;
- N/O: 0,157 dex;
- E(B−V): 0,058 mag.

Todos os 1.000 posteriors exatos são numericamente válidos, e as verificações
posterior-preditivas passaram. Isso demonstra desempenho interno para essas
três quantidades sob as famílias físicas testadas. O benchmark v4.2.2 mostra
que desempenho interno não basta para autorizar a escala real de O/H.

Não foi executado um ensaio controlado em que o mesmo banco independente fosse
ajustado por versões cumulativas do modelo. Portanto, ainda não podemos dizer
quantitativamente que “liberar N/O melhorou O/H em X dex”, que “usar a SED
BPASS melhorou dureza em Y” ou que a discrepância estrutural melhorou cobertura
em Z%. O teste de colisão prova que a antiga compressão de dureza era
insuficiente; a recuperação final prova robustez parcial; falta a ponte causal
entre as duas, que é a ablação.

Uma ablação prospectiva deve comparar, no mesmo banco novo e selado:

- N/O livre versus relação N/O–O/H fixa;
- SED BPASS completa versus parametrização comprimida de dureza;
- discrepância física correlacionada versus erro diagonal/constante;
- verossimilhança de fluxos versus razões gaussianas;
- tratamento final de [S II] versus ausência do nuisance comum;
- conjunto completo atual versus apenas linhas fortes.

Métricas mínimas: viés, RMSE, cobertura de 68% e 95%, largura de intervalo,
log predictive density e resíduos posterior-preditivos. Os gates devem ser
congelados antes de abrir o novo banco.

## Utilidade científica de O/H, N/O e E(B−V)

As três quantidades são úteis, mas não são inéditas:

- **O/H:** traça enriquecimento químico e permite estudar relações com massa,
  SFR, retenção de metais, entradas e saídas de gás. Diferentes calibrações de
  metalicidade têm grandes deslocamentos sistemáticos, então robustez e escala
  de calibração importam tanto quanto tamanho amostral.
- **N/O:** acrescenta informação sobre nucleossíntese primária/secundária,
  atraso de produção do nitrogênio, história de formação estelar e fluxos de
  gás. Não deve ser usado como “relógio” simples sem modelagem adicional.
- **E(B−V):** permite corrigir luminosidades intrínsecas e SFRs e estudar a
  ligação poeira–metal. No IonRad ele também impede que atenuação seja
  confundida com razões de linha separadas em comprimento de onda.

Juntas, elas permitem um estudo robusto das distribuições químicas e de poeira
da população selecionada. Porém, as relações com massa/SFR e entre O/H e N/O
precisam de novos testes selection-forward. Sem isso, a principal contribuição
é metodológica e de calibração, não uma nova lei de evolução de galáxias.

## Linhas e combinações que podem acrescentar informação

### Já disponíveis no catálogo MPA/JHU usado

| Objetivo | Diagnóstico | Situação no IonRad |
|---|---|---|
| O/H e temperatura alta | [O III] 4363/(4959+5007) | 4363 tem S/N≥3 em 28/900. Bom para validação direta de um subconjunto, não para toda a população. 4959 pode ser obtida pela razão de ramificação, mas não acrescenta dimensão física independente. |
| O/H | `R23=([O II]+[O III])/Hbeta` | Todas as linhas essenciais estão presentes; é bimodal e depende de U/dureza. Deve ser benchmark, não substituto automático. |
| N/O | [N II]/[O II] (N2O2) | Forte para N/O/O/H, mas sensível à atenuação por grande separação espectral. N/O livre é essencial. |
| N/O | [N II]/[S II] (N2S2) | Menos sensível a reddening, mas depende de S/O, depleção e estrutura de ionização. Útil como comparação. |
| U | (O32=[O III]/[O II]) | Já está implicitamente no ajuste; forte dependência conjunta de O/H e SED. |
| U/dureza | (Ne3O2=[Ne III]/[O II]) | Presente, mas [Ne III] tem S/N≥3 em 211/900. Ajuda um subconjunto. |
| densidade eletrônica | [S II] 6717/6731 | 552/900 têm ambas as linhas com S/N escalado ≥3 e razão física, mas apenas 48/900 têm limite superior de 1σ abaixo de 1,35. A maioria permanece perto da saturação de baixa densidade. |
| densidade eletrônica | [O II] 3729/3726 | Potencialmente informativo, mas o catálogo não fornece a covariância de deblend; o modelo atual usa a soma corretamente. Requer refit espectral conjunto. |
| dureza | He I/Hβ, [Ar III]/[Ne III], [Ne III]/[O II] | São exatamente as linhas sem Fortes exploradas pelo BOND. A combinação é útil, mas não exclusiva do IonRad. |

O limite de baixa densidade do [S II] em galáxias SDSS é conhecido: Sanders et
al. encontram razão mediana 1,41, correspondente a cerca de 26 cm⁻³, muito
próxima do máximo teórico 1,448. A literatura também mostra que diagnósticos de
densidade dependem de metalicidade e zona de ionização. Portanto, o produto
cientificamente correto seria (n_e) ou pressão condicional para objetos longe
da saturação, não a distribuição universal do `lognH` de entrada do CLOUDY.

Fontes:

- [Sanders et al. 2016, densidade no SDSS e limite de baixa densidade](https://doi.org/10.3847/0004-637X/816/1/23)
- [Kewley et al. 2019, diagnósticos de pressão e densidade](https://arxiv.org/abs/1908.05504)
- [Kewley, Nicholls & Sutherland 2019, revisão de linhas](https://doi.org/10.1146/annurev-astro-081817-051832)
- [Dopita et al. 2013, combinações O/H–U](https://doi.org/10.1088/0067-0049/208/1/10)

### Disponíveis apenas se refizermos os espectros brutos

O arquivo de linhas MPA/JHU local não contém He II 4686, [N II] 5755,
[S III] 6312, [Ar IV] 4711/4740, [Cl III] 5517/5537 ou [O II] 7320/7330. Os
espectros DR7 cobrem 3800–9200 Å com resolução aproximada 1850–2200, então um
piloto de refit é possível.

- **[N II] 5755/[N II] 6584:** temperatura da zona de baixa ionização; muito
  valiosa para O/H em objetos metal-ricos.
- **[S III] 6312:** temperatura intermediária; fraca, mas complementar a
  [O III] 4363.
- **[O II] 7320+7330:** temperatura de baixa ionização; exige controle forte de
  céu e recombinação.
- **He II 4686/Hβ:** sonda diretamente fótons acima de 54,4 eV. Não é uma medida
  pura de BPASS: binárias de raios X, estrelas WR, choques e AGN fracos também
  podem contribuir.
- **[Ar IV] 4711/4740:** densidade/dureza na zona de alta ionização, mas é fraca
  e 4711 pode ser misturada com He I.
- **[Cl III] 5517/5537:** densidade em zona intermediária, também fraca.

As linhas nebulares [S III] 9069/9532 dariam o diagnóstico (S32), um dos
melhores complementos a O32 para U. No DR7, 9532 fica fora da cobertura e 9069
só cabe para `z <= 0,0145`: isso corresponde a 4.137/168.211 alvos
(2,46%) e 25/900 na amostra probabilística. Não é uma solução geral para este
survey.

Para C/O, densidade, poeira/depleção e o extremo da SED, UV e infravermelho
trazem informação que as linhas ópticas atuais simplesmente não contêm. Os
modelos de Gutkin et al. mostram explicitamente maior sensibilidade de linhas
UV a C/O, densidade, razão poeira–metal e IMF.

Fontes:

- [SDSS DR7, cobertura e resolução espectral](https://classic.sdss.org/dr7/products/spectra/)
- [Bresolin et al. 2005, linhas aurorais em regiões metal-ricas](https://arxiv.org/abs/astro-ph/0506088)
- [Schaerer et al. 2019, He II e fontes de raios X](https://www.aanda.org/articles/aa/full_html/2019/02/aa35005-19/aa35005-19.html)
- [Gutkin, Charlot & Bruzual 2016, sensibilidade UV/óptica](https://arxiv.org/abs/1607.06086)

## Próxima sequência cientificamente eficiente

### Fase 1 — sem lote de galáxias completo

1. Congelar um protocolo de ablação e gerar um banco independente ainda não
   visto pelos modelos comparados.
2. Executar ablações em número suficiente para comparar viés e cobertura de
   O/H, N/O e E(B−V), mantendo U, densidade e dureza como diagnósticos.
3. Baixar o catálogo oficial MPA/JHU de metalicidade e executar, no mesmo painel
   de 900, comparações com a escala Tremonti/Charlot–Longhetti. Isso mede
   concordância, não verdade absoluta.
4. Executar HII-CHI-mistry e, se operacionalmente viável, BOND/IZI no mesmo
   subconjunto e mesmas linhas.
5. Calcular O/H por (T_e) nos 28 objetos de 4363 e planejar uma ampliação
   estratificada de objetos aurorais, não aleatória, com pesos separados.
6. Derivar (n_e) de [S II] somente onde a razão estiver fora da saturação,
   propagando temperatura e erros; comparar com o posterior de `lognH` sem
   tratá-los como a mesma grandeza.

### Fase 2 — piloto de espectros brutos, 200–500 objetos

Selecionar estratos de alto S/N, baixa/alta O/H, baixa/alta excitação e controle
aleatório. Ajustar contínuo e linhas conjuntamente, preservando covariâncias, e
medir a taxa de detecção confiável de He II 4686, [N II] 5755, [S III] 6312,
[Ar IV], [Cl III] e [O II] 7320/7330. Só expandir a grade física se uma linha
nova tiver cobertura e poder discriminante suficientes.

### Fase 3 — decisão de escala

- Se a ciência principal continuar sendo distribuições marginais globais, uma
  amostra probabilística expandida para 2–5 mil objetos é mais eficiente que
  168 mil ajustes.
- Se o objetivo for caudas raras e catálogo objeto a objeto, desenvolver um
  novo acelerador com validação selada é obrigatório.
- Se o objetivo for relações parentais, construir primeiro um modelo
  hierárquico com seleção e testes de positividade. Rodar mais objetos
  selecionados não recria a região que a seleção removeu.

## Critério de publicação

Há dois artigos possíveis:

1. **Artigo metodológico agora, após benchmark/ablação curta:** contribuição
   centrada em validação, falhas de identificabilidade e viés de seleção. As
   900 galáxias são suficientes para as marginais selecionadas.
2. **Artigo astrofísico populacional mais forte depois:** exige ao menos
   comparação externa, uma pergunta científica definida (por exemplo,
   metalicidade–massa–SFR ou N/O em massa fixa), validação selection-forward e
   amostra estratificada adequada. Um catálogo completo só é necessário se a
   pergunta exigir objetos raros ou produtos individuais em grande escala.

Assim, o estado correto é “pipeline v4.2.1 concluído; escopo científico v4.2.2
reaberto”. O próximo passo não é apertar *run* em 200 mil galáxias, mas provar
qual melhoria o modelo introduziu e quais novas linhas realmente acrescentam
informação identificável.
