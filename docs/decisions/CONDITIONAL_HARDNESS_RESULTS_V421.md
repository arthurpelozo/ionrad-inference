# IonRad v4.2.1 — resultados condicionais da dureza ionizante

## Decisão científica

Os quatro descritores de dureza podem ser divulgados **somente por objeto,
condicionados à família BPASS binary-burst e após uma máscara de informação
específica para cada parâmetro**. Eles não autorizam uma distribuição de dureza
da população, uma idade estelar, uma metalicidade estelar ou uma temperatura
efetiva estelar.

O catálogo de divulgação contém as 900 galáxias da amostra probabilística, mas
os quantis de um descritor são nulos quando seu posterior não satisfaz
simultaneamente

\[
D_{\rm KL}[p(h\mid D)\Vert p(h)]\geq 0.10\ {\rm nat}
\]

e

\[
1-\frac{\operatorname{Var}_{\rm post}(h)}
        {\operatorname{Var}_{\rm prior}(h)}\geq0.10.
\]

O arquivo público exclui deliberadamente `logU`, `lognH` e pesos populacionais.
A tabela não mascarada permanece separada e serve apenas para auditoria.

## Disponibilidade dos quatro descritores

| descritor | limiar de energia | objetos informativos | fração das 900 galáxias |
|---|---:|---:|---:|
| \(h_{\rm He}\) | 24,587 eV | 397 | 44,1% |
| \(h_{\rm O^+}\) | 35,121 eV | 430 | 47,8% |
| \(h_{\rm Ne^+}\) | 40,960 eV | 397 | 44,1% |
| \(h_{\rm He^+}\) | 54,418 eV | 224 | 24,9% |

Ao menos um descritor passa a máscara em 456 objetos; os quatro passam em 203.
Isso confirma que a dureza contém informação real em uma parcela importante,
mas não majoritária, da amostra. O resultado mais restrito de
\(h_{\rm He^+}\) é esperado: não há He II observado no vetor de dados, portanto
essa cauda de alta energia é informada indiretamente pelas correlações internas
da família BPASS e pelas linhas de menor limiar. Por isso ela exige a ressalva
mais forte e não deve ser interpretada como detecção direta de fótons acima de
54,4 eV.

## Temperatura equivalente de dureza

Para facilitar a leitura física, \(h_{\rm O^+}\) também é expresso como
\(T_{\rm eff}^{\rm eq}\), definido pela solução

\[
\frac{Q_{\rm BB}(>35.121\,{\rm eV};T_{\rm eff}^{\rm eq})}
     {Q_{\rm BB}(>13.598\,{\rm eV};T_{\rm eff}^{\rm eq})}
=10^{h_{\rm O^+}}.
\]

Essa é apenas uma mudança monotônica de coordenada. Não afirma que a fibra do
SDSS contém uma estrela ou um corpo negro com essa temperatura. Entre os 430
objetos que passam a máscara de \(h_{\rm O^+}\), a mediana das medianas
individuais é 61,96 kK; os percentis 16–84 das medianas são 55,85–63,71 kK, e a
largura mediana do intervalo posterior de 68% por objeto é 11,49 kK. Esses
números descrevem o subconjunto informativo e **não** estimam a distribuição
parental de temperaturas.

## Quais linhas carregam a informação

A associação entre detecção em S/N\(\geq3\) e aprovação da máscara mostra, para
\(h_{\rm O^+}\):

| linha | fração informativa se detectada | se não detectada |
|---|---:|---:|
| [Ne III] 3869 | 88,6% | 35,3% |
| [O III] 4363 | 82,1% | 46,7% |
| [Ar III] 7135 | 76,2% | 38,2% |
| He I 5876 | 59,3% | 23,4% |

Essas diferenças são diagnósticas e não efeitos causais isolados: intensidade,
metalicidade, ionização e detectabilidade covariam. Ainda assim, elas mostram
por que conservar as linhas fracas e seus erros em espaço de fluxo foi
essencial. [O III] 5007 não discrimina esse gate porque sua detecção faz parte
da seleção e ocorre nos 900 objetos.

## Produtos e uso correto

- Catálogo mascarado: `runs/ionrad_v3_20260910/conditional_hardness_v421/conditional_hardness_catalog_v421.csv.gz`
- Auditoria não mascarada: `runs/ionrad_v3_20260910/conditional_hardness_v421/conditional_hardness_unmasked_audit_v421.csv.gz`
- Resultado e proveniência: `runs/ionrad_v3_20260910/conditional_hardness_v421/conditional_hardness_catalog_v421.json`
- Figura: `runs/ionrad_v3_20260910/conditional_hardness_v421/conditional_hardness_information_v421.png`
- Configuração: `config/conditional_hardness_catalog_v421.yaml`
- Implementação: `src/build_conditional_hardness_catalog_v421.py` e `src/equivalent_blackbody_temperature.py`

O uso permitido é comparar objetos que possuem valores não nulos, sempre com
seus intervalos e declarando o condicionamento ao modelo BPASS adotado. Não é
permitido preencher valores mascarados, calcular uma média populacional dos
casos disponíveis ou usar \(T_{\rm eff}^{\rm eq}\) como temperatura estelar.
