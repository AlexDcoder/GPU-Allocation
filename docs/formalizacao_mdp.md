# Formulação do MDP

O notebook 02 implementa um processo de decisão experimental para cada grupo aplicação × GPU. A decisão ocorre a cada hora. Cada observação concluída reúne GPU equivalente, demanda e latências:

$$
 o_t = (g_t, q_t, f_t, p_t), \qquad h_t = (o_{t-2}, o_{t-1}, o_t).
$$

O estado também contém o identificador do grupo. O histórico de três horas aproxima a propriedade de Markov, sem garantir observabilidade completa.

## Ações e transição

A ação é reduzir, manter ou aumentar a alocação. O destino é calculado pela estratégia de ação escolhida e deve passar pela máscara de suporte derivada do treino. O trace não informa a capacidade física livre; suporte histórico não equivale a viabilidade operacional.

Após a escolha, o ambiente revela o QPS registrado da próxima hora. A Random Forest produz uma previsão empírica ancorada na alocação anterior. Para cada latência $L \in \{\mathrm{TTFT},\mathrm{TPOT}\}$, a resposta híbrida para a alocação escolhida $g$ segue a hipótese

$$
\widehat L_{t+1}(g)
= \widehat F_L(h_t, g_t, q_{t+1})
  \left(\frac{g_t}{g}\right)^{\alpha_L},
\qquad g > 0,\quad \alpha_L \geq 0.
$$

A elasticidade $\alpha_L$ é hipotética e não foi estimada causalmente. Na configuração atual, TTFT e TPOT usam o mesmo valor de elasticidade. A próxima observação contém a alocação escolhida, o QPS revelado e as latências previstas; estas são realimentadas no histórico. O agente não recebe $q_{t+1}$ antes da decisão.

## Recompensa e avaliação

A recompensa por passo é a soma negativa dos custos normalizados. Com pesos $w=(w_g,w_f,w_p,w_\Delta)$ e $W=\sum_i w_i$, a implementação usa

$$
r_t = -\frac{1}{W}\left[
  w_g\frac{g_{t+1}}{g_{\mathrm{ref}}}
  + w_f c_f(\widehat f_{t+1})
  + w_p c_p(\widehat p_{t+1})
  + w_\Delta\frac{|g_{t+1}-g_t|}{g_{\mathrm{ref}}}
\right].
$$

No modo de penalidade por excesso, para $L \in \{f,p\}$ e limiar de treino $\tau_L$, o custo de latência é

$$
c_L(\widehat L)=\max\left(0,\frac{\widehat L}{\tau_L}-1\right).
$$

A configuração de treino atual usa $w=(0{,}5;0{,}25;0{,}25;0)$ e limiares p95 do treino. No modo contínuo, $c_L(\widehat L)=\widehat L/L_{\mathrm{ref}}$, com referência derivada do treino. Os pesos, o modo de penalidade e os limiares constam em `EnvironmentConfig` e no manifesto.

A atualização tabular do Q-Learning considera apenas ações válidas na próxima observação:

$$
Q(s_t,a_t) \leftarrow Q(s_t,a_t) + \eta\left[
  r_t + \gamma\max_{a\in\mathcal A(s_{t+1})}Q(s_{t+1},a)
  - Q(s_t,a_t)
\right].
$$

No estado terminal, o termo futuro é zero. A taxa de aprendizagem $\eta$ e o desconto $\gamma$ são parâmetros do agente. GPU-hours, TTFT p95 e TPOT p95 são objetivos de avaliação separados da recompensa escalar. A dominância de Pareto considera os três simultaneamente.

## Limitações

A demanda futura é tratada como exógena no replay, hipótese não comprovada para uma implantação real. O modelo não captura filas, atraso de provisionamento, concorrência nem resposta da demanda às decisões. Os resultados são simulações, não estimativas de economia real. Consulte o [protocolo](protocolo_experimental.md), os [resultados](resultados.md) e o [ambiente sequencial](ambiente_sequencial.md).
