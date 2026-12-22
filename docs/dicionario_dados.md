# Dicionário de dados — Alibaba Cluster Trace v2026 MaaS

Fonte: [documentação oficial do schema](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2026-maas/docs/schema.md). IDs são anonimizados e o tempo é relativo a uma origem comum. `\N` no CSV representa valor nulo; string vazia é diferente de nulo.

## `instance_week_5min`

Uma linha representa médias de observações de 20 segundos em uma janela de cinco minutos. Chave de agrupamento documentada: `(instance_id, time_s, cluster_id, gpu_count)`.

| Coluna | Tipo esperado | Significado e unidade |
| --- | --- | --- |
| `instance_id` | texto | Identificador da instância. |
| `time_s` | inteiro | Início da janela, em segundos relativos; intervalo `[time_s, time_s + 300)`. |
| `cluster_id` | texto | Identificador do cluster. |
| `gpu_count` | número | GPUs equivalentes alocadas. |
| `sm_util` | número | Utilização média dos multiprocessadores da GPU, em %. |
| `gpu_mem_util` | número | Utilização média da memória da GPU, em %. |
| `cpu_usage` | número | Uso médio de CPU, em núcleos. |
| `mem_usage` | número | Uso médio de memória do host, em GiB. |
| `samples` | inteiro | Quantidade de registros de 20 segundos que contribuíram para a média. |

## `app_metrics.csv`

Uma linha representa uma métrica horária de uma série de monitoramento. `metric` identifica qual medida está em `value`; as medidas não são colunas separadas.

| Coluna | Tipo esperado | Significado e unidade |
| --- | --- | --- |
| `time_s` | inteiro | Horário da observação, em segundos relativos. |
| `app_id` | texto | Identificador da aplicação. |
| `gpu_type` | texto ou nulo | Tipo de GPU; pode não estar especificado. |
| `series_id` | texto | Identificador da série de monitoramento; não é uma instância. |
| `pd_role` | texto ou nulo | `prefill`, `decode` ou sem rótulo. |
| `metric` | texto | Nome da métrica registrada. |
| `value` | número | Valor na unidade definida por `metric`. |

| Valor de `metric` | Unidade ou interpretação de `value` |
| --- | --- |
| `qps_norm` | QPS normalizado; escala absoluta não divulgada. |
| `gpu_count` | GPUs equivalentes alocadas. |
| `input_tokens`, `output_tokens` | Média de tokens de entrada e saída. |
| `ttft`, `tpot` | Tempo até o primeiro token e tempo por token de saída, em ms. |
| `kv_cache_util` | Proporção de uso da memória KV alocada, em %. |
| `prefill_latency`, `kv_transfer_latency` | Latências médias, em ms. |
| `sm_util`, `gpu_mem_util` | Utilização de GPU e de sua memória, em %. |

As tabelas semanais e de aplicações não compartilham uma chave direta de instância. A documentação orienta relacioná-las à tabela diária quando esse vínculo for necessário.
# Artefatos do ambiente experimental

O notebook 02 exporta `environment_manifest.json` (status, divisões, configuração, versões e nomes dos modelos), `environment_action_diagnostics.csv` (máscara, ação, representação, número de contextos e frações de resposta), `environment_support_coverage.csv` (contagens por estratégia/máscara), `environment_historical_replay.parquet` (latências observadas e simuladas no replay da GPU histórica), `environment_example_trajectory.parquet` (trajetória simulada), `environment_replay_error_by_horizon.csv` (erro médio por faixa de horizonte) e `environment_threshold_sensitivity.json` (métricas da mesma trajetória para p90/p95/p99). `environment_transition_*.joblib` são modelos de transição diagnósticos, **não** políticas RL. Nenhum campo de latência simulada representa resultado causal observado.

O treinamento exploratório acrescenta `hybrid_curves.csv` (retorno por episódio), `hybrid_metrics.csv` (métricas das políticas simuladas por grupo, elasticidade e seed), `hybrid_pareto.csv` (dominância em três objetivos), `hybrid_trajectories.parquet` (registros horários das políticas simuladas), `hybrid_threshold_sensitivity.csv` (violações p90/p95/p99 sobre as mesmas trajetórias), `hybrid_historical_observed.csv` (referência factual), `hybrid_historical_simulated.csv` (replay híbrido sem a máscara operacional) e `hybrid_q_policy_alpha*_seed*.json` (tabelas Q e configuração). O campo `outcome_type` distingue resultados observados, simulados sob restrições e replay simulado sem restrições. O manifesto identifica as elasticidades como hipóteses.

O JSON de cada política usa `schema_version = 1`, `algorithm = tabular_q_learning`, `config`, `references`, cortes da discretização e `q_table`. `QLearningAgent.from_dict` restaura a política para inferência; a observação deverá conter somente histórico concluído, grupo e máscara. `environment_manifest.json` inclui níveis suportados e referências do treino necessários para reconstruir o ambiente. Modelos Joblib devem ser carregados apenas de artefatos confiáveis do próprio projeto.

A comparação das ações produz `action_strategy_coverage_detail.csv` (máscara por hora factual e candidato), `action_strategy_coverage_summary.csv` (ações válidas e frações de manutenção por grupo), `action_strategy_curves.csv` (retorno por episódio e seed), `action_strategy_metrics.csv` (métricas por política, estratégia, grupo e seed), `action_strategy_thresholds.csv` (violações p90/p95/p99), `action_strategy_pareto.csv` (dominância tridimensional conjunta), `action_strategy_totals.csv` (GPU-hours totais frente ao histórico observado), `action_strategy_trajectories.parquet` (horas simuladas) e `action_strategy_{nome}_alpha{valor}_seed{valor}.json` (tabelas Q das estratégias adicionais). O manifesto mapeia arquivos, regras de ação e pares observados no treino. `valid_action_count` e `hold_only` descrevem o suporte disponível **antes** de cada ação. `reallocation_abs_p95` e `reallocation_abs_max` descrevem a magnitude das mudanças efetivamente escolhidas.


