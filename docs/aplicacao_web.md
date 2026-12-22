# Aplicação web experimental

O MVP apresenta resultados do Alibaba MaaS 2026 e executa políticas Q-Learning já treinadas. O frontend React consulta a API FastAPI. A API usa `llmproj` para decisão, ambiente sequencial, métricas e Pareto. PostgreSQL registra referências, resultados importados e novas simulações.

```mermaid
flowchart LR
  UI[React + Plotly] --> API[FastAPI]
  API --> CORE[llmproj]
  API --> DB[(PostgreSQL)]
  CORE --> FILES[Artefatos somente leitura]
```

## Execução

Execute `uv run invoke setup-env` para criar `.env` uma única vez e depois `docker compose up --build`. O terminal anuncia `Aplicação web: http://localhost:8080 (porta 8080)` quando o frontend inicia. Abra a URL exibida. A porta pública padrão é 8080; para alterá-la, defina `FRONTEND_PORT` no `.env` antes de subir os serviços. No modo destacado (`docker compose up --build -d`), veja o anúncio com `docker compose logs frontend`. A API publica OpenAPI em `/openapi.json` e documentação interativa em `/docs` no mesmo endereço do frontend.

A API aplica migrações SQL versionadas e importa os artefatos de modo idempotente antes de iniciar. Os arquivos Joblib e JSON permanecem em `artifacts/`, montados somente para leitura. `schema_migrations` controla versões. `experiments`, `policies`, `scenarios` e `artifact_results` guardam catálogo e resultados importados. `simulations`, `trajectories` e `metrics` guardam novas execuções.

## Contratos da API

Todas as rotas usam `/api/v1`:

| Método | Rota | Conteúdo |
|---|---|---|
| GET | `/health`, `/ready` | Estado de artefatos e banco |
| GET | `/catalog` | Políticas e cenários compatíveis do dia 143 |
| GET | `/results/{name}` | Métricas, curvas, sensibilidade e Pareto permitidos |
| POST | `/simulations` | Executa política; corpo `policy_id`, `scenario_id`, `quantile` |
| GET | `/simulations` | Histórico no PostgreSQL |
| GET | `/simulations/{id}` | Resultado persistido |

IDs de política e cenário vêm do catálogo. `quantile` aceita `0.90`, `0.95` ou `0.99` e altera somente o limiar de avaliação; a recompensa usa o p95 do treino. A trajetória contém ação, máscara, GPU, QPS, TTFT, TPOT e recompensa. Consulte `/docs` para os schemas OpenAPI completos.

O catálogo descreve dinamicamente cada cenário: cobertura temporal relativa, horizonte após o histórico inicial, GPU inicial, níveis presentes no treino, resumo da demanda do horizonte e contagens de ações disponíveis por estratégia nos estados factuais observados. Essas contagens são diagnósticas; uma trajetória simulada pode passar por outros estados. Cada passo da simulação inclui alocação anterior, candidatos, máscara, ação e valores Q das ações válidas quando o estado consta da tabela Q. Um estado ausente é marcado explicitamente e não recebe valores Q apresentados como aprendidos.

O catálogo reúne as nove políticas de incremento fixo e as seis políticas adicionais de nível adjacente e transição observada registradas em `action_strategy_comparison.policy_files` no manifesto. O simulador filtra estratégia por cenário, elasticidade e semente. Cada execução usa a configuração de ambiente gravada junto à política e a Random Forest original que serviu de âncora aos experimentos dos notebooks. Para a estratégia de transição observada, a API recupera os pares de transições do manifesto. Nenhum agente é retreinado na API.

## Uso e limites

A interface possui três abas: Dashboard, Simulador e Informações. O Dashboard compara resultados simulados dos artefatos por cenário, elasticidade e semente; inclui consumo, latência, políticas, Pareto, curvas de treino e sensibilidade p90/p95/p99. A API expõe a dominância em três objetivos calculada nos notebooks para o protocolo experimental correspondente. O Simulador executa uma política treinada com histórico anterior à decisão; a demanda da hora alvo é revelada após a ação. A aba Informações explica dados, método, arquitetura e limites científicos.

Os resultados são experimentais. O modelo híbrido aplica elasticidade hipotética a previsões empíricas; não identifica efeito causal, não controla GPUs reais e não demonstra economia real. O dia 143 é validação. Os dias 144–146 foram usados como teste exploratório no estudo. Consulte [protocolo experimental](protocolo_experimental.md) e [dicionário de dados](dicionario_dados.md).
