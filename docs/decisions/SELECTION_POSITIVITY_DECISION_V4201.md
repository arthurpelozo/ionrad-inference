# IonRad v4.2.0.1 — decisão sobre correção da seleção O/H–N/O

## Resultado

A correção simples por probabilidade inversa de seleção **não autoriza** uma
relação O/H–N/O da população parental. O teste foi executado com ranks
ponderados corretos e uma semente de simulação independente.

O primeiro resultado v4.2.0 foi substituído porque calculava Spearman aplicando
ranks ordinários antes dos pesos inversos. Isso não afeta resultados de pesos
iguais, inclusive o diagnóstico v4.1.9.1, mas invalida os números de correção
do v4.2.0. A versão vigente é v4.2.0.1.

## Teste sintético independente

Foram gerados 300.000 objetos parentais; 98.864 pertencem ao domínio
EW(Hα)>14 Å e 8.043 passam também os cortes de S/N e BPT. Metade foi usada para
estimar a superfície de seleção em O/H–N/O e metade para validação.

A validação reponderou a população independente para três cópulas gaussianas:

| correlação latente | Spearman parental | após seleção | após correção | erro | ESS corrigido | gate |
|---:|---:|---:|---:|---:|---:|:---:|
| −0,6 | −0,573 | −0,846 | −0,584 | −0,010 | 1.752 | passa |
| 0,0 | +0,007 | −0,684 | −0,046 | −0,053 | 876 | passa |
| +0,6 | +0,587 | −0,359 | +0,494 | −0,092 | 372 | **falha** |

O erro numérico do cenário positivo ainda fica dentro do limite de 0,10, mas
o tamanho efetivo cai abaixo do mínimo congelado de 500. Esse é um problema de
positividade: a seleção praticamente não observa uma parte relevante do plano
O/H–N/O. Nenhum ajuste posterior consegue reconstruir essa região sem
hipóteses populacionais fortes.

## Diagnóstico nos 900 posteriors reais

Aplicada apenas como diagnóstico, a correção reduz a anticorrelação, mas o
resultado depende da regularização dos pesos:

- sem truncamento: mediana de Spearman −0,642;
- truncamento no percentil 99,5: −0,705;
- truncamento no percentil 99: −0,753.

Esses valores **não são medições científicas**. Eles dependem de uma função de
seleção marginalizada sob distribuições uniformes dos demais parâmetros e não
passaram recuperação em nível de posterior com o modelo final v4.0.6.

## Decisão de direção

Não iniciaremos agora um novo lote exato de selection-forward. O teste de
verdade já demonstra que até uma correção com os parâmetros verdadeiros perde
suporte no cenário positivo; gastar muitas horas em posteriors não resolveria
essa limitação fundamental.

A direção rigorosa é:

1. publicar apenas as distribuições marginais condicionais de O/H, N/O e
   E(B−V) da amostra selecionada;
2. manter a associação O/H–N/O como resultado diagnóstico de seleção;
3. reservar a relação parental para um trabalho hierárquico futuro com uma
   amostra/seleção que recupere o suporte ausente ou com hipóteses
   populacionais externas claramente declaradas;
4. direcionar o desenvolvimento atual aos outputs condicionais de dureza, que
   já possuem 900 posteriors exatos e não exigem fingir que a seleção ausente é
   observável.

## Artefatos

- `runs/ionrad_v3_20260910/selection_positivity_v4201/selection_positivity_audit_v4201.json`
- `runs/ionrad_v3_20260910/selection_positivity_v4201/selection_positivity_audit_v420.png`
- `runs/ionrad_v3_20260910/selection_positivity_v4201/selection_propensity_surface_v420.npz`
- `config/selection_positivity_audit_v4201.yaml`
- `src/audit_selection_positivity_v4201.py`

