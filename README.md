# Alocação de GPUs para inferência de LLMs com Reinforcement Learning

Projeto acadêmico baseado no Alibaba MaaS Cluster Trace v2026. Um ambiente híbrido empírico-analítico permite treinar Q-Learning tabular para alocação horária de GPUs e comparar políticas por GPU-hours, TTFT, TPOT e fronteira de Pareto. As respostas a mudanças de GPU são hipóteses simuladas; não representam economia real nem efeito causal identificado.

## Pré-requisitos e obtenção

Instale Python 3.12, [uv](https://docs.astral.sh/uv/), Node.js 22 com npm e Docker com Compose. Para executar apenas notebooks, Node.js e Docker não são necessários. Obtenha a URL de clonagem do repositório com o proprietário; este checkout não possui `git remote` configurado:

```powershell
git clone <URL-do-repositorio>
cd llmproj
```

## Instalação e artefatos

Na raiz do projeto:

```powershell
uv sync
uv sync --group analysis
uv run --group analysis python scripts/run_notebooks.py
uv run invoke tests
uv run --group test pytest -q
```

`uv sync` instala a aplicação e os grupos padrão `dev` (Invoke, Rich e Ruff) e `docs` (MkDocs). `--group analysis` acrescenta IPython, Matplotlib, SciPy e Seaborn; `--group test` acrescenta pytest e httpx. O script executa, em kernel limpo e na ordem correta, `01_exploratory_data_analysis.ipynb` e `02_reinforcement_learning.ipynb`. O notebook 01 baixa o ZIP original se não houver cache, confere o SHA-256 e produz `artifacts/app_hourly.parquet`. O notebook 02 valida a previsão factual da Random Forest, executa o ambiente sequencial, treina Q-Learning e produz modelos Joblib, políticas JSON, métricas, trajetórias e manifesto. O primeiro download requer acesso à fonte Alibaba. `artifacts/` é ignorado pelo Git e deve existir antes de iniciar o Compose.

Para executar apenas um notebook após produzir seus pré-requisitos:

```powershell
uv run --group analysis python scripts/run_notebooks.py 02_reinforcement_learning.ipynb
```

`--save-outputs` grava figuras e texto nas células; por padrão o script registra a execução em `artifacts/` sem aumentar os notebooks.

## Aplicação web

Gere a configuração local uma única vez. O comando preserva um `.env` existente:

```powershell
uv run invoke setup-env
docker compose up --build
```

O terminal mostra `Aplicação web: http://localhost:8080 (porta 8080)` quando o frontend inicia. Abra esse endereço no navegador. Para usar outra porta, defina `FRONTEND_PORT` no `.env` antes de iniciar o Compose; a URL exibida acompanha o valor configurado. Se preferir executar em segundo plano, use `docker compose up --build -d` e consulte a mensagem com `docker compose logs frontend`.

O Nginx encaminha a API em `/api/v1`; saúde em `/api/v1/health`, prontidão em `/api/v1/ready`, catálogo em `/api/v1/catalog` e OpenAPI em `/docs` ou `/openapi.json`, todos no endereço exibido. O banco aplica migrações e importa os artefatos de forma idempotente na inicialização. Para encerrar (em outro terminal, se o Compose estiver em primeiro plano):

```powershell
docker compose down
```

O volume do PostgreSQL permanece após `down`. Antes de iniciar com um volume antigo, confirme que a senha do banco coincide com `.env`; se não coincidir, altere-a no banco com a credencial anterior, preservando os dados. A interface lê somente resultados experimentais e novas simulações da API. Os arquivos de ML são montados em modo somente leitura.

## Documentação

```powershell
uv run invoke docs
uv run invoke docs-build
```

`docs` inicia o MkDocs local no endereço informado pelo servidor (padrão `http://127.0.0.1:8000`). `docs-build` constrói em modo estrito. Consulte a [metodologia](docs/protocolo_experimental.md), o [ambiente sequencial](docs/ambiente_sequencial.md), a [arquitetura da aplicação](docs/aplicacao_web.md) e o [dicionário de dados](docs/dicionario_dados.md).

## Limites científicos

O treino usa os dias 140–142; o dia 143 é validação. Os dias 144–146 já foram usados em teste exploratório, sem independência para escolher uma política final. O QPS da hora alvo só é revelado após a decisão. A elasticidade do modelo híbrido é uma hipótese e não identifica uma resposta causal da infraestrutura. O dashboard não controla GPUs reais.
