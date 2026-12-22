# Projeto

Este projeto estuda a alocação dinâmica de GPUs para inferência de LLMs com o Alibaba MaaS Cluster Trace v2026. O ambiente de Reinforcement Learning é híbrido e experimental; as simulações não demonstram economia real.

## Sequência de reprodução

1. Execute `notebooks/01_exploratory_data_analysis.ipynb` para auditar a projeção horária.
2. Execute `notebooks/02_reinforcement_learning.ipynb` para validar o preditor empírico, treinar o agente e comparar políticas e Pareto.

O [protocolo experimental](protocolo_experimental.md) define métricas, baselines, Pareto e limites. Os notebooks exportam resultados para `artifacts/`, ignorado pelo Git. Consulte também [instalação, arquitetura e API](aplicacao_web.md).
