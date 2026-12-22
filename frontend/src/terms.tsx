export const terms = {
  reinforcement: ['Aprendizado por reforço', 'Método em que um agente aprende a escolher ações a partir de recompensas obtidas em interações com um ambiente.'],
  mdp: ['Processo de decisão de Markov (MDP)', 'Formalização com estados, ações, transições e recompensas. Neste projeto, o estado resume um histórico temporal para aproximar essa propriedade.'],
  state: ['Estado', 'Resumo do histórico disponível ao agente antes da decisão: grupo, GPUs, demanda e latências anteriores.'],
  action: ['Ação', 'Decisão de reduzir, manter ou aumentar a alocação de GPUs, sujeita à máscara de suporte.'],
  reward: ['Recompensa', 'Valor da função multiobjetivo calculado a cada hora simulada; penaliza consumo e excedentes de latência.'],
  transition: ['Transição', 'Passagem de um estado ao seguinte após a ação e a revelação da demanda da hora.'],
  episode: ['Episódio', 'Sequência de decisões horárias usada no treinamento ou na avaliação simulada.'],
  policy: ['Política', 'Regra que escolhe uma ação a partir do estado disponível.'],
  qlearning: ['Q-Learning', 'Algoritmo tabular que atualiza valores estimados para pares de estado e ação.'],
  qtable: ['Tabela Q', 'Valores numéricos estimados para ações em estados registrados no treinamento; não são probabilidades. Valor zero pode ser apenas a inicialização.'],
  exploration: ['Exploração', 'Durante o treino, o agente ocasionalmente testa ações válidas em vez de escolher a de maior valor Q. Na simulação da interface, usa a política aprendida.'],
  exploitation: ['Aproveitamento do conhecimento', 'Escolha da ação válida de maior valor Q conhecido, em vez de testar outra ação aleatoriamente.'],
  seed: ['Semente aleatória', 'Valor que reproduz escolhas aleatórias no treinamento.'],
  elasticity: ['Elasticidade', 'Hipótese sobre a mudança de latência quando a quantidade de GPUs é alterada; não é uma estimativa causal.'],
  baseline: ['Política de referência', 'Regra comparativa já existente: alocação fixa, persistência ou heurística de demanda.'],
  mask: ['Máscara de ações', 'Indica quais das três ações são permitidas no estado antes de consultar a demanda futura.'],
  support: ['Suporte histórico', 'Níveis ou transições de GPU observados no treino usados para restringir ações do simulador.'],
  gpuhours: ['GPU-horas', 'Soma de GPUs alocadas multiplicadas pela duração de cada passo em horas.'],
  ttft: ['TTFT', 'Tempo até o primeiro token, medido em milissegundos.'],
  tpot: ['TPOT', 'Tempo por token de saída, medido em milissegundos.'],
  qps: ['QPS normalizado', 'Medida de demanda de consultas por segundo em escala normalizada; a escala absoluta não foi divulgada.'],
  quantiles: ['Percentis p90, p95 e p99', 'Pontos abaixo dos quais ficam 90%, 95% e 99% dos valores de referência do treino. São usados como limiares de avaliação.'],
  violation: ['Violação de limiar', 'Hora em que uma latência simulada ultrapassa o quantil de referência calculado no treino.'],
  return: ['Retorno acumulado', 'Soma das recompensas ao longo de um episódio ou cenário simulado.'],
  reallocation: ['Realocação', 'Passo em que a quantidade de GPUs muda em relação à hora anterior.'],
  pareto: ['Fronteira de Pareto', 'Conjunto de alternativas não dominadas ao minimizar simultaneamente GPU-horas, TTFT p95 e TPOT p95.'],
  dominated: ['Política dominada', 'Há outra alternativa não pior nos três objetivos e estritamente melhor em pelo menos um.'],
  nondominated: ['Política não dominada', 'Nenhuma alternativa da comparação é não pior nos três objetivos e melhor em algum. Não implica superioridade absoluta.'],
  observed: ['Dado observado', 'Valor registrado no trace original, como demanda, GPU e latências históricas.'],
  simulated: ['Resultado simulado', 'Desfecho produzido pelo ambiente híbrido para uma ação; depende das hipóteses do simulador.'],
} as const;

export type TermKey = keyof typeof terms;

export function Term({ id, compact = false }: { id: TermKey; compact?: boolean }) {
  const [label, description] = terms[id];
  return <span className="term" tabIndex={0} title={description} data-tip={description} aria-label={`${label}: ${description}`}>{compact ? 'ⓘ' : <>{label} <sup>ⓘ</sup></>}</span>;
}

export function Glossary() {
  return <dl className="glossary">{Object.values(terms).map(([label, description]) => <div key={label}><dt>{label}</dt><dd>{description}</dd></div>)}</dl>;
}
