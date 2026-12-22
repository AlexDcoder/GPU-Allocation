# Arquitetura e contratos

Dois notebooks organizam a análise: `01` valida e projeta o trace; `02` valida a previsão factual necessária, constrói o ambiente sequencial, treina Q-Learning e avalia políticas. A lógica reutilizável fica em `src/llmproj`.

## Componentes

- `data.py` verifica a fonte por SHA-256 e produz a projeção horária.
- `modeling.py` ajusta a Random Forest que ancora a previsão empírica.
- `hybrid.py` aplica a elasticidade analítica hipotética à previsão.
- `environment.py` mantém o episódio sequencial, histórico e máscaras de ação.
- `q_learning.py` treina o agente tabular e serializa a política JSON.
- `metrics.py` e `pareto.py` calculam indicadores e dominância.
- FastAPI carrega apenas artefatos conhecidos e grava simulações no PostgreSQL. React e Plotly consomem a API; Docker Compose inicia os três serviços.

## Contratos

`OutcomeModel.predict(frame)` e `HybridOutcomeModel.predict(frame)` devolvem uma matriz `(n, 2)` em ms, na ordem TTFT e TPOT. A observação do agente contém grupo, três horas concluídas, horário anterior e máscara das ações reduzir, manter e aumentar. O QPS da hora alvo é revelado ao ambiente **depois** da ação. A tabela Q contém estados discretizados e três valores de ação.

`QLearningAgent.as_dict()` e `from_dict()` usam o schema JSON versão 1. Os modelos Joblib e tabelas Q ficam em arquivos; o PostgreSQL guarda referências, configurações, trajetórias e métricas. Os limiares de avaliação vêm do treino e não são SLAs reais. A fronteira de Pareto minimiza GPU-hours, TTFT p95 e TPOT p95 por cenário.

A elasticidade não foi estimada causalmente. O ambiente simulado não modela filas, provisionamento, concorrência nem demanda induzida pela política. O dia 143 é validação; os dias 144–146 foram explorados anteriormente e não constituem avaliação final independente.
