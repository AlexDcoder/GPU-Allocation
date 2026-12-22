"""Diagnósticos reproduzíveis de suporte, resposta e replay sequencial."""

import numpy as np
import pandas as pd

from .environment import (
    EnvironmentConfig,
    SequentialGPUEnv,
    continuous_scenarios,
    replay_historical,
)
from .support import action_targets, demand_support, support_masks, training_support


def action_diagnostics(frame, models, train, strategies=(1, "proximo_nivel")):
    """Avalia modelos nos mesmos contextos e máscaras pós-ação."""
    levels, joint = training_support(train)
    records = []
    for strategy in strategies:
        targets = action_targets(frame, strategy, levels)
        exact, interval, _structural = support_masks(frame, targets, levels)
        demand = demand_support(frame, targets, exact, joint)
        for mask_name, mask in (
            ("exact", exact),
            ("interval", interval),
            ("demand", demand),
        ):
            for action, label in ((0, "reduce"), (2, "increase")):
                selected = np.flatnonzero(mask[:, action] & mask[:, 1])
                if not len(selected):
                    for representation in models:
                        records.append(
                            {
                                "strategy": str(strategy),
                                "mask": mask_name,
                                "action": label,
                                "representation": representation,
                                "n": 0,
                            }
                        )
                    continue
                base = frame.iloc[selected].copy()
                base["gpu_count"] = targets[selected, 1]
                changed = base.copy()
                changed["gpu_count"] = targets[selected, action]
                for representation, model in models.items():
                    difference = model.predict(changed) - model.predict(base)
                    expected = 1 if action == "reduce" else -1
                    records.append(
                        {
                            "strategy": str(strategy),
                            "mask": mask_name,
                            "action": label,
                            "representation": representation,
                            "n": len(selected),
                            "delta_gpu_median": float(
                                np.median(changed.gpu_count - base.gpu_count)
                            ),
                            **{
                                f"{target}_median_delta": float(
                                    np.median(difference[:, j])
                                )
                                for j, target in enumerate(("ttft", "tpot"))
                            },
                            **{
                                f"{target}_coherent_rate": float(
                                    np.mean(difference[:, j] * expected > 1e-8)
                                )
                                for j, target in enumerate(("ttft", "tpot"))
                            },
                            **{
                                f"{target}_zero_rate": float(
                                    np.mean(np.abs(difference[:, j]) <= 1e-8)
                                )
                                for j, target in enumerate(("ttft", "tpot"))
                            },
                        }
                    )
    return pd.DataFrame(records)


def historical_replay_diagnostics(validation, models, levels, refs, history=3):
    """Um replay por grupo/segmento e modelo; erros por passo do episódio."""
    rows = []
    for segment_id, scenario in enumerate(continuous_scenarios(validation, history)):
        for representation, model in models.items():
            config = EnvironmentConfig(history=history)
            env = SequentialGPUEnv(scenario, model, levels, refs, config)
            for horizon, record in enumerate(replay_historical(env), 1):
                rows.append(
                    {
                        "segment": segment_id,
                        "group": env.group,
                        "representation": representation,
                        "horizon": horizon,
                        "time_s": record["time_s"],
                        "ttft_simulated": record["ttft"],
                        "ttft_observed": record["observed_ttft"],
                        "tpot_simulated": record["tpot"],
                        "tpot_observed": record["observed_tpot"],
                        "gpu_count": record["gpu_count"],
                        "ttft_abs_error": abs(record["ttft"] - record["observed_ttft"]),
                        "tpot_abs_error": abs(record["tpot"] - record["observed_tpot"]),
                    }
                )
    return pd.DataFrame(rows)
