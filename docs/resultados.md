# Resultados e limites

O notebook `02_reinforcement_learning.ipynb` produz curvas de treinamento, métricas, trajetórias simuladas e resultados de Pareto em `artifacts/`. O dashboard apresenta esses arquivos sem alterar os valores. Políticas Q-Learning, baselines e estratégias de ação são comparados nos mesmos cenários de validação do dia 143.

A fronteira de Pareto minimiza simultaneamente GPU-hours, TTFT p95 e TPOT p95. Para uma trajetória horária, o consumo é calculado por

$$
G = \sum_{t=1}^{T} g_t\,\Delta t_t,
$$

em que $g_t$ é a alocação em GPUs equivalentes e $\Delta t_t$ é a duração em horas. A redução relativa à referência observada é $1-G/G_{\mathrm{obs}}$; um valor negativo indica maior consumo.

Para o vetor de objetivos $z=(G,\operatorname{p95}(\mathrm{TTFT}),\operatorname{p95}(\mathrm{TPOT}))$, uma política $A$ domina $B$ quando

$$
\bigl(\forall i,\ z_i(A)\leq z_i(B)\bigr)
\quad\land\quad
\bigl(\exists j,\ z_j(A)<z_j(B)\bigr).
$$

A marcação de dominância é calculada por `llmproj.pareto`, também utilizado pela API. Métricas observadas e simuladas são identificadas separadamente nos artefatos.

Os resultados indicam o comportamento **do ambiente experimental**. A elasticidade da resposta a mudanças de GPU é uma hipótese analítica aplicada à previsão empírica da Random Forest. Não há identificação causal nem demonstração de economia real em infraestrutura. Os dias 144–146 foram explorados durante o estudo e não constituem teste independente para seleção final.

Para valores e filtros específicos, execute a aplicação e consulte o Dashboard e a página Pareto. Para reproduzir as tabelas, execute os dois notebooks na ordem indicada nas [instruções da aplicação](aplicacao_web.md).

