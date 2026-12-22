# Ambiente sequencial experimental

> Decisão posterior do autor: desenvolver transição híbrida com elasticidade analítica e Q-Learning discretizado para **treinamento exploratório**. A hipótese e o algoritmo são implementados no notebook 02, com sensibilidade de elasticidade e seeds. Os resultados não identificam efeitos causais.

O notebook `notebooks/02_reinforcement_learning.ipynb` formaliza e executa o ambiente em `src/llmproj/environment.py`. A unidade é aplicação × tipo de GPU × hora. Estado: três horas concluídas, apenas como configuração inicial. Ações: reduzir, manter ou aumentar por passo fixo ou nível adjacente de treino. Máscaras exata e intervalar usam somente níveis do treino. O QPS da hora alvo é revelado **após** a ação; a política não o recebe. Latências previstas passam a integrar o histórico, enquanto a demanda segue o cenário registrado. Uma lacuna ou fronteira temporal encerra o segmento.

## Validação na divisão do dia 143

O treino permanece nos dias 140–142. A Random Forest original e a versão com atributos derivados usam os mesmos hiperparâmetros, seed e contextos. Os diagnósticos em `environment_action_diagnostics.csv` usam as mesmas máscaras centralizadas do notebook 02, agora definidas em `src/llmproj/support.py`. A comparação é feita entre **manter a GPU anterior** e aplicar a ação candidata. São perturbações de modelo, sem desfecho alternativo observado.

| Estratégia e máscara exata | Reduções válidas | Aumentos válidos | Resposta coerente TTFT/TPOT |
|---|---:|---:|---|
| ±1 GPU, modelo original | 20 | 5 | 0%/0% nas reduções e aumentos; todas as respostas zero |
| ±1 GPU, atributos derivados | 20 | 5 | 0%/0% nas reduções e aumentos; 75% das reduções e 100% dos aumentos tiveram resposta zero |
| Nível adjacente, modelo original | 51 | 17 | 21,6%/21,6% nas reduções; 0%/0% nos aumentos |
| Nível adjacente, atributos derivados | 51 | 17 | 29,4%/27,5% nas reduções; 58,8%/58,8% nos aumentos |

O nível adjacente aumentou cobertura, porém a mediana da mudança foi **−8 GPUs** nas reduções e **+120 GPUs** nos aumentos. Portanto, não equivale a um pequeno ajuste operacional. A máscara exata permite manter em 102 dos 120 contextos de validação; a máscara intervalar permite manter em 116. A máscara que exige adicionalmente QPS realizado dentro da faixa histórica deixa somente 7 reduções e 1 aumento; ela é apenas diagnóstica pós-ação, pois usa informação indisponível à política.

No replay histórico sequencial, cada um dos cinco grupos fornece 21 passos simulados depois das três horas iniciais: 105 passos por representação. O modelo original obteve MAE de replay 1,312 ms para TTFT e 0,0619 ms para TPOT; com atributos derivados, 1,200 ms e 0,0543 ms. O erro médio de TTFT passou de 0,390 ms no primeiro passo para 1,706 ms nos passos 13+ com o modelo original, e de 0,384 para 1,624 ms com atributos derivados. A comparação usa GPUs historicamente observadas e latências previstas realimentadas; avalia estabilidade temporal, **não** o efeito de ações alternativas.

## Recompensa e limites

A recompensa é a soma negativa, ponderada e normalizada, de GPU-hours por passo, TTFT, TPOT e magnitude de realocação. A escala de GPU e as escalas contínuas de latência são medianas positivas do treino. Na versão por excesso, as latências são divididas pelos quantis p90/p95/p99 do treino por grupo e penalizadas somente acima do limiar. Os pesos $w=(0{,}5;0{,}25;0{,}25;0)$ e o limiar p95 são escolhas exploratórias. A mesma trajetória pode ser reutilizada para calcular violações nos três limiares. O p99 por grupo pode ser instável, e os percentis são de agregados horários, não de requisições ou SLAs reais.

O ambiente empírico **não está validado para contrafactuais**. Resposta nula a redução de GPU cria risco de uma política aprender a reduzir recursos sem penalidade simulada de latência. A transição híbrida implementada aplica a hipótese analítica $\widehat L(g)=\widehat L(g_{\mathrm{base}})(g_{\mathrm{base}}/g)^\alpha$, com $\alpha\geq0$, sujeita a análise de sensibilidade e suporte. Essa relação monotônica não identifica efeitos causais no trace.

## Contratos e execução

`SequentialGPUEnv.reset()` devolve grupo, histórico, hora concluída e máscara. `step(action)` aceita índices 0/1/2, calcula latências e recompensa, e devolve observação, recompensa, término e registro. `step(historical_gpu=...)` é reservado ao replay diagnóstico de alocações registradas. `continuous_scenarios` separa grupos e lacunas. `environment_manifest.json` registra configuração, versões e nomes dos modelos de transição serializados. `environment_historical_replay.parquet` e `environment_example_trajectory.parquet` contêm linhas horárias; o primeiro inclui latências observadas **apenas para comparação**, e o segundo é **simulado**. A API identifica novas trajetórias com `origin: simulated` e mantém os resultados observados separados dos simulados.

Para reproduzir, execute `uv sync --group analysis`, `uv run --group analysis python scripts/run_notebooks.py` e `uv run --group analysis python -m unittest discover -s tests -v`. O script também aceita o nome de um único notebook após a geração dos artefatos anteriores. `--save-outputs` grava as saídas nas células. A suíte de regressão cobre continuidade, máscaras, ações inválidas, propagação de latências, ausência de futuro na observação, recompensa, término, hipótese híbrida, serialização e reprodutibilidade.

O treinamento exploratório usa somente treino e validação; os dias 144–146 já examinados não são um teste final independente. Nenhuma economia simulada demonstra economia causal real.

## Treinamento híbrido autorizado

`HybridOutcomeModel` ancora a previsão na alocação anterior e multiplica TTFT/TPOT por $(g_{\mathrm{anterior}}/g_{\mathrm{candidato}})^\alpha$. A elasticidade $\alpha$ é **hipótese**, não estimativa causal. São avaliados $\alpha\in\{0{,}25;0{,}5;1\}$, cada um com seeds 7, 42 e 101. O Q-Learning discretiza GPU relativa à mediana, pressão QPS/GPU, latências relativas às medianas, grupo e tendência de QPS. Cortes dependentes dos dados são calculados no treino. O agente usa $\varepsilon$-greedy com máscara exata, 24 episódios, taxa de aprendizagem 0,2, desconto 0,9 e $\varepsilon$ de 0,3 a 0,05. Esses valores são configuração de MVP, sem seleção pelo teste exploratório.

Políticas fixa, persistência e heurística são projetadas à ação incremental válida mais próxima e avaliadas nos mesmos cenários iniciais de validação. A referência histórica observada e o replay híbrido das GPUs registradas são relatados separadamente; este último pode violar a máscara. A fronteira de Pareto comparável contém apenas políticas simuladas sob as mesmas restrições e minimiza GPU-hours, TTFT p95 e TPOT p95. A sensibilidade p90/p95/p99 reutiliza trajetórias; não gera novas fronteiras quando os objetivos permanecem iguais. O manifesto final lista métricas, curvas, trajetórias, fronteira e tabelas Q serializadas.

### Leitura dos resultados exploratórios

Com $\alpha=0{,}5$ e seed 42, a política Q-Learning soma **18.606 GPU-hours simuladas** nos cinco grupos, ante **17.955 GPU-hours observadas** nos mesmos horários, isto é, 3,6% mais recursos. A heurística soma 18.608 e a persistência, 18.622 GPU-hours simuladas. Quatro grupos mantêm a mesma alocação entre as políticas sob o passo de uma GPU e máscara exata; no grupo restante, RL usa 2 GPU-hours menos que a heurística, com mais realocações e sem melhora prevista em TTFT/TPOT p95. Não há evidência de ganho operacional. Pontos não dominados incluem empates gerados pelo suporte restrito; não significam superioridade do agente.

Os retornos aprendidos dependem diretamente da elasticidade analítica e da recompensa hipotética. A comparação entre seeds mede variabilidade algorítmica apenas. A análise de sensibilidade dos limiares altera as taxas de violação, enquanto GPU-hours e latências p95 da trajetória permanecem fixos. As métricas p95 por grupo se baseiam em cerca de 20–21 horas de validação, uma cauda pequena. Não apresentar essas estimativas como SLA ou desempenho geral.

## Três estratégias de ação no notebook 02

O notebook compara, com os mesmos cenários de treino/validação, modelo híbrido, $\alpha=0{,}5$, recompensa, seeds e episódios: (1) ±1 GPU em níveis vistos no treino; (2) níveis de treino imediatamente adjacentes; (3) pares direcionais de alocação realmente observados entre horas consecutivas do treino. Para a terceira estratégia, o espaço de três ações usa o destino observado mais próximo em cada direção; outros destinos observados permanecem listados no manifesto. Manter é permitido em nível de treino como fallback, mesmo se o par de manutenção não apareceu no recorte. O QPS seguinte não entra nas máscaras.

As baselines fixa, persistência, heurística e RL usam a mesma máscara em cada estratégia. Cobertura factual mede ações válidas antes de cada decisão no histórico de validação; algumas horas factuais podem começar fora do suporte e são explicitadas. Cobertura de trajetória mede os estados alcançados por cada política. Curvas e políticas são treinadas separadamente por estratégia e seed. p90/p95/p99 reutilizam trajetórias; Pareto compara as 12 combinações estratégia × política por grupo e seed em GPU-hours, TTFT p95 e TPOT p95. A referência histórica observada e o replay histórico híbrido ficam separados. Os artefatos `action_strategy_*` registram cobertura, curvas, métricas, sensibilidade, Pareto, trajetórias e tabelas Q consumidas pela API.

### Resultados da comparação

| Estratégia | Ações válidas somadas nos 104 contextos factuais | Contextos só com manutenção | Fração só com manutenção | Reduções / aumentos válidos |
|---|---:|---:|---:|---:|
| ±1 GPU | 109 | 68 | 65,4% | 18 / 4 |
| Nível adjacente | 143 | 42 | 40,4% | 43 / 13 |
| Transição observada | 124 | 50 | 48,1% | 32 / 5 |

Em **17 contextos factuais**, a alocação anterior não está nos níveis do treino e não há ação válida sob nenhuma das três regras. As políticas começam no mesmo histórico suportado e não entram nesses estados. Com ±1, quatro dos cinco grupos simulados mantêm a GPU durante toda a validação. Nível adjacente cria no grupo G4 candidatos de −80 e +120 GPUs; transição observada impede ação a partir de 320 GPUs nesse grupo, pois o par direcional não foi visto no treino. As curvas por seed e a magnitude das mudanças estão no notebook e nos CSVs exportados.

| Q-Learning, α=0,5 | Seed 7 | Seed 42 | Seed 101 |
|---|---:|---:|---:|
| ±1 GPU, GPU-hours simuladas | 18.640 | 18.606 | 18.636 |
| Nível adjacente, GPU-hours simuladas | 17.171 | 18.593 | 17.275 |
| Transição observada, GPU-hours simuladas | 18.635 | 18.636 | 18.638 |

A referência histórica **observada** nos mesmos horários soma 17.955 GPU-hours. Na seed 42, todas as três estratégias RL usam mais recursos que a referência factual. Nível adjacente exibe grande variabilidade: nas seeds 7 e 101 a soma simulada fica abaixo da factual, mas esse resultado depende da elasticidade hipotética e de saltos grandes. Na seed 42, o RL adjacente faz 26 realocações, com máximo de 120 GPUs. No G4, TTFT/TPOT p95 simulados são 67,96/8,08 ms para RL adjacente, ante 58,83/6,94 ms para persistência simulada sob a mesma estratégia. As taxas de violação p90/p95/p99 constam em `action_strategy_thresholds.csv`; as trajetórias são reutilizadas porque apenas os limiares mudam.

A fronteira tridimensional conjunta contém muitos empates por suporte restrito. Na seed 42, RL é não dominado em 5, 3 e 4 dos cinco grupos sob ±1, adjacente e transições, respectivamente. Isso não estabelece superioridade: a dominância é calculada sobre latências e GPU-hours **simuladas**, e vários pontos coincidem. O teste dos dias 144–146 não foi usado para seleção nem apresentado como avaliação final independente.




