"""Ambiente sequencial experimental para um grupo aplicação × GPU."""

from dataclasses import dataclass
from typing import Literal, TypedDict

import numpy as np
import pandas as pd

from .hybrid import OutcomePredictor
from .metrics import training_thresholds
from .support import action_targets, support_masks, transition_mask, transition_targets

ActionIndex = Literal[0, 1, 2]
SupportMode = Literal["exact", "interval", "transitions"]
RewardMode = Literal["excess", "continuous"]


class AgentObservation(TypedDict):
    """Dados disponíveis antes da decisão; não inclui demanda futura."""

    group: str
    history: tuple[tuple[float, float, float, float], ...]
    time_s: int
    action_mask: tuple[bool, bool, bool]


@dataclass(frozen=True)
class EnvironmentConfig:
    history: int = 3
    action_step: float | Literal["proximo_nivel", "observed_transition"] = 1.0
    support: SupportMode = "exact"
    threshold_quantile: float = 0.95
    reward_mode: RewardMode = "excess"
    weights: tuple[float, float, float, float] = (0.5, 0.25, 0.25, 0.0)
    seed: int = 42

    def __post_init__(self) -> None:
        if self.history < 3:
            raise ValueError(
                "A implementação atual exige ao menos três horas de histórico"
            )
        if self.action_step not in ("proximo_nivel", "observed_transition") and (
            not isinstance(self.action_step, (int, float)) or self.action_step <= 0
        ):
            raise ValueError("Incremento inválido")
        if self.support not in (
            "exact",
            "interval",
            "transitions",
        ) or self.reward_mode not in ("excess", "continuous"):
            raise ValueError("Configuração de suporte ou recompensa inválida")
        if (self.action_step == "observed_transition") != (
            self.support == "transitions"
        ):
            raise ValueError(
                "Transições observadas exigem candidatos e máscara correspondentes"
            )
        if self.threshold_quantile not in (0.90, 0.95, 0.99):
            raise ValueError("Quantil deve ser p90, p95 ou p99")
        if (
            len(self.weights) != 4
            or any(w < 0 for w in self.weights)
            or sum(self.weights) <= 0
        ):
            raise ValueError("Pesos não negativos, com soma positiva, são necessários")


def continuous_scenarios(frame: pd.DataFrame, history: int = 3) -> list[pd.DataFrame]:
    """Divide por grupo e lacunas; nunca atravessa divisões temporais recebidas."""
    scenarios = []
    for _, part in frame.sort_values(["group", "time_s"]).groupby("group", sort=True):
        breaks = part.time_s.diff().ne(3600).cumsum()
        for _, segment in part.groupby(breaks):
            if len(segment) > history:
                scenarios.append(segment.reset_index(drop=True))
    return scenarios


def training_references(train: pd.DataFrame) -> dict[str, dict]:
    """Escalas e limiares calculados apenas no treino, por grupo."""
    refs = {}
    for group, part in train.groupby("group"):
        medians = part[["gpu_count", "ttft", "tpot"]].median()
        if (medians <= 0).any():
            raise ValueError("Medianas de treino devem ser positivas")
        refs[group] = {
            "gpu": float(medians.gpu_count),
            "ttft": float(medians.ttft),
            "tpot": float(medians.tpot),
            "thresholds": training_thresholds(part),
        }
    return refs


class SequentialGPUEnv:
    """Uma ação ocorre antes de revelar QPS da próxima hora do cenário."""

    def __init__(
        self,
        scenario: pd.DataFrame,
        outcome_model: OutcomePredictor,
        levels: dict[str, set[float]],
        references: dict[str, dict],
        config: EnvironmentConfig = EnvironmentConfig(),
        transitions: dict | None = None,
    ) -> None:
        self.scenario = scenario.reset_index(drop=True).copy()
        self.model = outcome_model
        self.levels = levels
        self.references = references
        self.config = config
        self.transitions = transitions
        if config.support == "transitions" and transitions is None:
            raise ValueError("Suporte de transições do treino é necessário")
        if len(self.scenario) <= config.history or self.scenario.group.nunique() != 1:
            raise ValueError("Cenário curto ou misto")
        if not self.scenario.time_s.diff().iloc[1:].eq(3600).all():
            raise ValueError("Cenário contém lacuna temporal")
        self.group = self.scenario.group.iloc[0]
        if self.group not in levels or self.group not in references:
            raise ValueError("Grupo ausente do treino")
        self.rng = np.random.default_rng(config.seed)
        self.reset()

    def reset(self) -> AgentObservation:
        self.history = self.scenario.iloc[: self.config.history][
            ["time_s", "gpu_count", "qps_norm", "ttft", "tpot"]
        ].to_dict("records")
        self.index = self.config.history
        self.done = False
        self.records = []
        return self.observe()

    def observe(self) -> AgentObservation:
        """Retorna somente as horas concluídas e a máscara calculável antes da ação."""
        recent = tuple(
            tuple(float(row[key]) for key in ("gpu_count", "qps_norm", "ttft", "tpot"))
            for row in self.history[-self.config.history :]
        )
        return {
            "group": self.group,
            "history": recent,
            "time_s": int(self.history[-1]["time_s"]),
            "action_mask": tuple(bool(v) for v in self.action_mask())
            if not self.done
            else (False, False, False),
        }

    def candidates(self) -> np.ndarray:
        previous = self.history[-1]["gpu_count"]
        proxy = pd.DataFrame({"group": [self.group], "gpu_count_lag1": [previous]})
        if self.config.action_step == "observed_transition":
            return transition_targets(proxy, self.transitions)[0]
        return action_targets(proxy, self.config.action_step, self.levels)[0]

    def action_mask(self) -> np.ndarray:
        if self.done:
            return np.zeros(3, dtype=bool)
        proxy = pd.DataFrame(
            {"group": [self.group], "gpu_count_lag1": [self.history[-1]["gpu_count"]]}
        )
        exact, interval, _ = support_masks(
            proxy, self.candidates()[None, :], self.levels
        )
        if self.config.support == "transitions":
            return transition_mask(
                proxy, self.candidates()[None, :], self.levels, self.transitions
            )[0]
        return (exact if self.config.support == "exact" else interval)[0]

    def _model_row(self, gpu: float, qps: float) -> pd.DataFrame:
        row = {"group": self.group, "gpu_count": gpu, "qps_norm": qps}
        for lag, observed in enumerate(
            reversed(self.history[-self.config.history :]), 1
        ):
            for metric in ("gpu_count", "qps_norm", "ttft", "tpot"):
                row[f"{metric}_lag{lag}"] = observed[metric]
        return pd.DataFrame([row])

    def _reward(
        self, gpu: float, ttft: float, tpot: float, previous: float
    ) -> tuple[float, tuple[float, float, float, float]]:
        ref = self.references[self.group]
        threshold = str(self.config.threshold_quantile)
        if self.config.reward_mode == "excess":
            scale_f = ref["thresholds"]["ttft"][threshold]["value"]
            scale_p = ref["thresholds"]["tpot"][threshold]["value"]
            latency_f = max(0.0, ttft / scale_f - 1.0)
            latency_p = max(0.0, tpot / scale_p - 1.0)
        else:
            latency_f = ttft / ref["ttft"]
            latency_p = tpot / ref["tpot"]
        components = (
            gpu / ref["gpu"],
            latency_f,
            latency_p,
            abs(gpu - previous) / ref["gpu"],
        )
        weights = np.asarray(self.config.weights, dtype=float)
        return -float(np.dot(weights / weights.sum(), components)), components

    def step(
        self, action: ActionIndex | None, *, historical_gpu: float | None = None
    ) -> tuple[AgentObservation, float, bool, dict]:
        """historical_gpu é reservado ao replay factual; ignora a máscara operacional."""
        if self.done:
            raise RuntimeError("Episódio encerrado")
        if historical_gpu is None:
            if (
                not isinstance(action, (int, np.integer))
                or not 0 <= action <= 2
                or not self.action_mask()[action]
            ):
                raise ValueError("Ação inválida ou fora do suporte escolhido")
            gpu = float(self.candidates()[action])
        else:
            gpu = float(historical_gpu)
            if not np.isfinite(gpu) or gpu <= 0:
                raise ValueError("GPU histórica inválida")
        previous = float(self.history[-1]["gpu_count"])
        decision_mask = self.action_mask()
        valid_action_count = int(decision_mask.sum())
        target = self.scenario.iloc[self.index]
        qps = float(target.qps_norm)  # revelado somente depois da ação
        prediction = self.model.predict(self._model_row(gpu, qps))[0]
        ttft, tpot = map(float, prediction)
        reward, components = self._reward(gpu, ttft, tpot, previous)
        record = {
            "group": self.group,
            "time_s": int(target.time_s),
            "gpu_count": gpu,
            "qps_norm": qps,
            "ttft": ttft,
            "tpot": tpot,
            "delta_gpu": gpu - previous,
            "supported": gpu in self.levels[self.group],
            "reward": reward,
            "duration_h": 1.0,
            "observed_gpu": float(target.gpu_count),
            "observed_ttft": float(target.ttft),
            "observed_tpot": float(target.tpot),
            "reward_components": components,
        }
        record["valid_action_count"] = valid_action_count
        record["hold_only"] = bool(valid_action_count == 1 and decision_mask[1])
        self.records.append(record)
        self.history.append(
            {
                "time_s": int(target.time_s),
                "gpu_count": gpu,
                "qps_norm": qps,
                "ttft": ttft,
                "tpot": tpot,
            }
        )
        self.index += 1
        self.done = self.index >= len(self.scenario)
        return self.observe(), reward, self.done, record


def replay_historical(env: SequentialGPUEnv) -> list[dict]:
    """Usa GPUs registradas apenas como referência diagnóstica do modelo."""
    env.reset()
    while not env.done:
        env.step(None, historical_gpu=env.scenario.iloc[env.index].gpu_count)
    return list(env.records)
