"""Q-Learning tabular com discretização explícita e máscara de ações."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .environment import AgentObservation, EnvironmentConfig, SequentialGPUEnv

DiscreteState = tuple[str, int, int, int, int, int]


@dataclass(frozen=True)
class QLearningConfig:
    episodes: int = 40
    learning_rate: float = 0.2
    discount: float = 0.9
    epsilon_start: float = 0.3
    epsilon_end: float = 0.05
    seed: int = 42

    def __post_init__(self) -> None:
        if (
            self.episodes <= 0
            or not 0 < self.learning_rate <= 1
            or not 0 <= self.discount <= 1
        ):
            raise ValueError("Hiperparâmetros de Q-Learning inválidos")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Probabilidades de exploração inválidas")


class StateDiscretizer:
    """Limiares globais vêm só do treino; grupo permanece no estado."""

    def __init__(self, train: pd.DataFrame, references: dict[str, dict]) -> None:
        self.references = references
        self.gpu_edges = tuple(
            float(v)
            for v in (
                train.gpu_count
                / train.group.map({g: r["gpu"] for g, r in references.items()})
            ).quantile([0.33, 0.67])
        )
        pressure = train.qps_norm / train.gpu_count
        self.pressure_edges = tuple(float(v) for v in pressure.quantile([0.33, 0.67]))

    def encode(self, observation: AgentObservation) -> DiscreteState:
        group = observation["group"]
        history = observation["history"]
        gpu, qps, ttft, tpot = history[-1]
        ref = self.references[group]
        pressure = qps / max(gpu, 1e-9)
        trend = qps - history[-2][1]
        return (
            group,
            int(np.digitize(gpu / ref["gpu"], self.gpu_edges)),
            int(np.digitize(pressure, self.pressure_edges)),
            int(np.digitize(ttft / ref["ttft"], [1.0, 1.2])),
            int(np.digitize(tpot / ref["tpot"], [1.0, 1.1])),
            int(np.sign(trend)),
        )


class QLearningAgent:
    """Agente tabular; a tabela serializada mantém schema_version 1."""

    def __init__(
        self, discretizer: StateDiscretizer, config: QLearningConfig = QLearningConfig()
    ) -> None:
        self.discretizer = discretizer
        self.config = config
        self.q: dict[DiscreteState, NDArray[np.float64]] = {}
        self.rng = np.random.default_rng(config.seed)

    def choose(self, observation: AgentObservation, epsilon: float = 0.0) -> int:
        """Escolhe índice 0/1/2 dentre ações válidas; empate favorece manter."""
        mask = np.asarray(observation["action_mask"], dtype=bool)
        valid = np.flatnonzero(mask)
        if not len(valid):
            raise ValueError("Estado sem ação válida")
        if self.rng.random() < epsilon:
            return int(self.rng.choice(valid))
        values = self.q.get(self.discretizer.encode(observation), np.zeros(3))
        # Desempate reproduzível: manter, reduzir, aumentar.
        return int(
            max((int(i) for i in valid), key=lambda i: (values[i], -[1, 0, 2].index(i)))
        )

    def train(
        self,
        scenarios: list[pd.DataFrame],
        model,
        levels: dict,
        references: dict,
        environment_config: EnvironmentConfig,
        transitions: dict | None = None,
    ) -> list[dict]:
        """Atualiza Q em episódios simulados e retorna a curva de treinamento."""
        if not scenarios:
            raise ValueError("Cenários de treino ausentes")
        curve = []
        for episode in range(self.config.episodes):
            scenario = scenarios[int(self.rng.integers(len(scenarios)))]
            env = SequentialGPUEnv(
                scenario,
                model,
                levels,
                references,
                environment_config,
                transitions=transitions,
            )
            observation = env.reset()
            epsilon = self.config.epsilon_start + (
                self.config.epsilon_end - self.config.epsilon_start
            ) * episode / max(1, self.config.episodes - 1)
            total = 0.0
            steps = 0
            while not env.done:
                state = self.discretizer.encode(observation)
                action = self.choose(observation, epsilon)
                next_observation, reward, done, _ = env.step(action)
                current = self.q.setdefault(state, np.zeros(3))
                if done:
                    future = 0.0
                else:
                    next_values = self.q.get(
                        self.discretizer.encode(next_observation), np.zeros(3)
                    )
                    future = float(
                        np.max(
                            next_values[
                                np.asarray(next_observation["action_mask"], dtype=bool)
                            ]
                        )
                    )
                current[action] += self.config.learning_rate * (
                    reward + self.config.discount * future - current[action]
                )
                observation = next_observation
                total += reward
                steps += 1
            curve.append(
                {
                    "episode": episode + 1,
                    "reward_sum": total,
                    "reward_per_step": total / steps,
                    "steps": steps,
                    "epsilon": epsilon,
                    "states": len(self.q),
                }
            )
        return curve

    def as_dict(self) -> dict:
        """Exporta política no formato JSON compatível com os artefatos atuais."""
        return {
            "schema_version": 1,
            "algorithm": "tabular_q_learning",
            "config": asdict(self.config),
            "references": self.discretizer.references,
            "gpu_edges": self.discretizer.gpu_edges,
            "pressure_edges": self.discretizer.pressure_edges,
            "q_table": [
                {"state": list(state), "values": values.tolist()}
                for state, values in sorted(self.q.items())
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "QLearningAgent":
        """Restaura uma política do schema versão 1."""
        if (
            payload.get("schema_version") != 1
            or payload.get("algorithm") != "tabular_q_learning"
        ):
            raise ValueError("Versão ou algoritmo de política incompatível")
        discretizer = StateDiscretizer.__new__(StateDiscretizer)
        discretizer.references = payload["references"]
        discretizer.gpu_edges = tuple(payload["gpu_edges"])
        discretizer.pressure_edges = tuple(payload["pressure_edges"])
        agent = cls(discretizer, QLearningConfig(**payload["config"]))
        agent.q = {
            tuple(item["state"]): np.asarray(item["values"], dtype=float)
            for item in payload["q_table"]
        }
        return agent
