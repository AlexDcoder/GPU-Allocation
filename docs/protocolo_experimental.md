# Protocolo experimental

## Pergunta e unidade de análise

Investiga-se se uma política horária de alocação incremental de GPUs pode equilibrar uso de recursos e latência de inferência de LLMs. A unidade é aplicação × tipo de GPU × hora. A fonte, o SHA-256 e o schema estão no notebook 01 e no [dicionário](dicionario_dados.md).

## Separação temporal

Os dias 140–142 alimentam treino e referências; o dia 143 é validação. Os dias 144–146 foram examinados em testes exploratórios anteriores e não são holdout independente para escolha final. Lags exigem horas consecutivas dentro do mesmo grupo. Normalização, níveis observados de GPU, limiares e modelos são calculados apenas com treino.

## Modelo e ambiente

A Random Forest prevê TTFT e TPOT factuais em ms, a partir do histórico, GPU e QPS da hora alvo. A persistência da latência anterior é a referência preditiva. Precisão factual não valida resposta a uma alocação alternativa. Para simular a mudança de GPU, o ambiente híbrido aplica uma elasticidade analítica hipotética à previsão empírica. O QPS alvo é revelado após a escolha da ação; a política não recebe informação futura.

O agente Q-Learning tabular discretiza grupo, pressão, latências, alocação e tendência. A máscara restringe ações ao suporte definido no treino. As estratégias comparadas são passo de uma GPU, nível adjacente e transição observada. Treino e avaliação usam cenários contínuos e seeds fixas, conforme o notebook 02 e o manifesto produzido.

## Avaliação

`policy_metrics` calcula GPU-hours, médias e p95 de TTFT/TPOT, violações, realocações e retorno. Limiares p90, p95 e p99 são quantis de treino, não SLAs. Alterar o quantil de avaliação não altera a recompensa usada no treinamento. `pareto_flags` minimiza GPU-hours, TTFT p95 e TPOT p95 simultaneamente por cenário. Comparações observadas e simuladas permanecem identificadas separadamente.

## Limitações

O trace não informa preço, SLA real, filas, efeitos de provisionamento nem o desfecho de ações não realizadas. A elasticidade não é estimativa causal. Reduções de GPU e melhorias de métricas no ambiente não demonstram economia ou melhoria real. O teste exploratório já consultado impede alegar avaliação final independente.
