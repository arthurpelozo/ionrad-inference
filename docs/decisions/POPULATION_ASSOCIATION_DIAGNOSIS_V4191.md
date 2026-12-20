# IonRad v4.1.9.1 — diagnóstico da associação O/H–N/O

## Decisão científica

A anticorrelação O/H–N/O observada nos 900 posteriors exatos **não deve ser
publicada como uma relação física de evolução química**. A evidência disponível
mostra que o próprio processo de seleção pode gerar uma anticorrelação quase
tão forte quanto a observada, mesmo quando O/H e N/O são independentes na
população geradora.

As distribuições marginais de O/H, N/O e E(B−V) permanecem utilizáveis como
descrições condicionais ao modelo da população H II selecionada. A tendência
conjunta O/H–N/O e a interpretação química produzidas em v4.1.9 estão
formalmente substituídas por este diagnóstico.

## Evidências

1. **Recuperação same-family ampla:** os 128 estados físicos sintéticos têm
   Spearman verdadeiro O/H–N/O de −0,064 e Spearman recuperado de −0,043. Isso
   exclui a hipótese simples de que o algoritmo sempre fabrica uma forte
   anticorrelação.
2. **Seleção forward existente:** N/O foi sorteado independentemente de O/H e
   U. Depois dos cortes exatos de S/N, BPT e EW(Hα), os três cenários apresentam
   Spearman verdadeiro O/H–N/O entre −0,666 e −0,671. Depois da inferência, os
   valores ficam entre −0,745 e −0,802.
3. **Amostra SDSS exata:** a correlação dos valores medianos dos 900 objetos é
   −0,946; ao propagar conjuntamente incerteza posterior e amostral, a mediana é
   −0,906, com intervalo de 95% [−0,922, −0,885].
4. **Geometria posterior:** a correlação O/H–N/O mediana dentro dos posteriors
   individuais é −0,812. A covariância dentro de cada objeto representa 22,8%
   da covariância total absoluta da mistura posterior. Portanto, a
   degenerescência individual reforça a estrutura produzida pela seleção.

## Interpretação física

O corte BPT usa [N II]/Hα, exatamente uma razão sensível tanto a N/O quanto a
O/H. A fronteira de seleção elimina preferencialmente combinações de O/H alto
e N/O alto. Isso cria uma região permitida inclinada no plano O/H–N/O antes de
qualquer ajuste bayesiano. Em seguida, a degenerescência negativa do modelo em
cada objeto estreita os resultados aproximadamente na mesma direção.

Logo, a anticorrelação real pode conter informação astrofísica, mas os dados
atuais não permitem separar essa informação do recorte geométrico da seleção e
da covariância da inferência.

## O que falta para uma afirmação populacional

- repetir o teste selection-forward com o modelo observacional final v4.0.6;
- declarar um modelo populacional astrofísico em vez de marginais uniformes no
  hipercubo;
- ajustar a distribuição populacional hierarquicamente, propagando os
  posteriors conjuntos e a função de seleção;
- demonstrar recuperação de relações O/H–N/O nula, positiva e negativa sob
  esse procedimento.

## Artefatos auditáveis

- Resultado numérico:
  `runs/ionrad_v3_20260910/exact_population_v4191/population_association_diagnostic_v4191.json`
- Figura:
  `runs/ionrad_v3_20260910/exact_population_v4191/oh12_logNO_association_diagnostic_v4191.png`
- Casos usados:
  `runs/ionrad_v3_20260910/exact_population_v4191/association_diagnostic_cases_v4191.csv.gz`
- Configuração congelada: `config/population_association_diagnostic_v4191.yaml`
- Código: `src/diagnose_population_association_v4191.py`

## Limitações preservadas

As inferências exatas do teste selection-forward são da versão v3.9 e antecedem
o nuisance comum de [S II] adotado em v4.0.6. Além disso, as populações
geradoras uniformes são testes controlados, não um prior populacional
astrofísico. Essas limitações reforçam a decisão conservadora de não interpretar
a associação, em vez de invalidar a conclusão de que o efeito de seleção é
material.

## Continuação: auditoria de positividade v4.2.0.1

A tentativa subsequente de corrigir a seleção por pesos inversos confirma que
o problema não é apenas um deslocamento calibrável. Com ranks ponderados
corretos, a correção recupera os cenários sintéticos negativo e nulo, mas o
cenário parental positivo fica com tamanho efetivo 372, abaixo do mínimo
congelado de 500. Nos posteriors reais, a mediana corrigida varia de −0,642 a
−0,753 conforme o truncamento de pesos. Portanto, a relação parental não é
identificável de modo não paramétrico com a seleção atual. Veja
`SELECTION_POSITIVITY_DECISION_V4201.md`.

