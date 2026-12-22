"""Políticas de referência: uma ação por observação causalmente disponível."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Observation:
    group: str
    gpu_previous: float
    qps_previous: float
    qps_baseline: float | None = None


class HistoricalPolicy:
    """Replay factual; só usa o valor observado no avaliador, nunca como entrada operacional."""

    name = "historical"

    def choose(
        self, observation: Observation, *, observed_gpu: float | None = None
    ) -> float:
        if observed_gpu is None:
            raise ValueError("Replay histórico exige a alocação registrada")
        return float(observed_gpu)


class FixedPolicy:
    name = "fixed"

    def __init__(self, levels: dict[str, float]):
        self.levels = dict(levels)

    def choose(self, observation: Observation, **kwargs: object) -> float:
        return float(self.levels[observation.group])


class PersistencePolicy:
    name = "persistence"

    def choose(self, observation: Observation, **kwargs: object) -> float:
        return float(observation.gpu_previous)


class DemandHeuristicPolicy:
    name = "heuristic"

    def __init__(self, steps: dict[str, float], upper_ratio: float, lower_ratio: float):
        if not 0 <= lower_ratio < upper_ratio:
            raise ValueError("Limites da heurística inválidos")
        self.steps, self.upper_ratio, self.lower_ratio = (
            dict(steps),
            upper_ratio,
            lower_ratio,
        )

    def choose(self, observation: Observation, **kwargs: object) -> float:
        if observation.qps_baseline is None or observation.qps_baseline <= 0:
            return float(observation.gpu_previous)
        ratio = observation.qps_previous / observation.qps_baseline
        step = self.steps[observation.group]
        if ratio > self.upper_ratio:
            return float(observation.gpu_previous + step)
        if ratio < self.lower_ratio:
            return float(max(step, observation.gpu_previous - step))
        return float(observation.gpu_previous)


class RLPolicy:
    """Contrato para agente futuro; nenhum treinamento é realizado aqui."""

    name = "rl"

    def choose(self, observation: Observation, **kwargs: object) -> float:
        raise NotImplementedError("Especificação do ambiente e agente pendentes")
