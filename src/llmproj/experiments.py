"""Treino e avaliação comparável de políticas no ambiente experimental."""

from dataclasses import asdict, replace
from typing import Literal

import numpy as np
import pandas as pd

from .environment import (
    EnvironmentConfig,
    SequentialGPUEnv,
    continuous_scenarios,
    replay_historical,
)
from .evaluation import fixed_levels_from_train, qps_baselines_from_train
from .hybrid import HybridOutcomeModel
from .metrics import policy_metrics
from .pareto import pareto_flags
from .policies import DemandHeuristicPolicy, FixedPolicy, Observation, PersistencePolicy
from .q_learning import QLearningAgent, QLearningConfig, StateDiscretizer
from .support import (
    action_targets,
    observed_transitions,
    support_masks,
    transition_mask,
    transition_targets,
)

BaselineName = Literal["fixed", "persistence", "heuristic"]
PolicyName = Literal["fixed", "persistence", "heuristic", "rl"]


def _latency_thresholds(references: dict, group: str) -> dict[str, float]:
    """Usa o p95 de treino nos relatórios de trajetória, como no protocolo."""
    return {
        target: references[group]["thresholds"][target]["0.95"]["value"]
        for target in ("ttft", "tpot")
    }


def _baseline_action(
    name: BaselineName,
    env: SequentialGPUEnv,
    state: dict,
    fixed: FixedPolicy,
    heuristic: DemandHeuristicPolicy,
    persistence: PersistencePolicy,
    qps_ref: dict[str, float],
) -> int:
    """Converte a quantidade de GPU desejada em índice de ação permitido."""
    previous = state["history"][-1]
    observation = Observation(env.group, previous[0], previous[1], qps_ref[env.group])
    policy = {"fixed": fixed, "persistence": persistence, "heuristic": heuristic}[name]
    desired = policy.choose(observation)
    candidates = env.candidates()
    valid = np.flatnonzero(state["action_mask"])
    if name == "heuristic":
        direction = np.sign(desired - previous[0])
        if direction:
            directional = [
                i for i in valid if np.sign(candidates[i] - previous[0]) == direction
            ]
            if directional:
                return int(
                    min(directional, key=lambda i: abs(candidates[i] - previous[0]))
                )
        return 1
    return int(
        min(valid, key=lambda i: (abs(candidates[i] - desired), [1, 0, 2].index(i)))
    )


def rollout(
    scenario: pd.DataFrame,
    model: HybridOutcomeModel,
    levels: dict,
    refs: dict,
    config: EnvironmentConfig,
    policy: PolicyName,
    *,
    agent: QLearningAgent | None = None,
    fixed: FixedPolicy | None = None,
    heuristic: DemandHeuristicPolicy | None = None,
    persistence: PersistencePolicy | None = None,
    qps_ref: dict[str, float] | None = None,
    transitions: dict | None = None,
) -> list[dict]:
    """Executa uma política no mesmo cenário e devolve registros horários."""
    env = SequentialGPUEnv(
        scenario, model, levels, refs, config, transitions=transitions
    )
    state = env.reset()
    while not env.done:
        if policy == "rl":
            action = agent.choose(state)
        else:
            action = _baseline_action(
                policy, env, state, fixed, heuristic, persistence, qps_ref
            )
        state, _, _, _ = env.step(action)
    return [
        {k: v for k, v in record.items() if k != "reward_components"}
        for record in env.records
    ]


def _supported_starts(
    scenarios: list[pd.DataFrame], levels: dict, history: int
) -> tuple[list[pd.DataFrame], list[dict]]:
    """Escolhe o primeiro início viável, sem olhar latências ou demanda futura."""
    selected, exclusions = [], []
    for scenario in scenarios:
        group = scenario.group.iloc[0]
        offset = next(
            (
                i
                for i in range(len(scenario) - history)
                if scenario.gpu_count.iloc[i + history - 1] in levels[group]
            ),
            None,
        )
        if offset is None:
            exclusions.append(
                {
                    "group": group,
                    "excluded_initial_hours": len(scenario),
                    "reason": "no_supported_start",
                }
            )
        else:
            selected.append(scenario.iloc[offset:].reset_index(drop=True))
            if offset:
                exclusions.append(
                    {
                        "group": group,
                        "excluded_initial_hours": offset,
                        "reason": "unsupported_initial_gpu",
                    }
                )
    return selected, exclusions


def run_experiment(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    empirical_model,
    levels: dict,
    refs: dict,
    environment_config: EnvironmentConfig | None = None,
    alphas: tuple[float, ...] = (0.25, 0.5, 1.0),
    seeds: tuple[int, ...] = (7, 42, 101),
    episodes: int = 40,
) -> dict:
    """Não usa o teste exploratório; retornos e Pareto são inteiramente simulados."""
    if environment_config is None:
        environment_config = EnvironmentConfig()
    train_scenarios = continuous_scenarios(train, environment_config.history)
    transitions = observed_transitions(train)
    validation_scenarios, exclusions = _supported_starts(
        continuous_scenarios(validation, environment_config.history),
        levels,
        environment_config.history,
    )
    if not train_scenarios or not validation_scenarios:
        raise ValueError("Cenários contínuos insuficientes")
    discretizer = StateDiscretizer(train, refs)
    fixed = FixedPolicy(fixed_levels_from_train(train))
    persistence = PersistencePolicy()
    qps_ref = qps_baselines_from_train(train)
    heuristic = DemandHeuristicPolicy({group: 1.0 for group in levels}, 1.2, 0.8)
    curves, trajectories, metrics, factual, historical_simulated, agents = (
        [],
        [],
        [],
        [],
        [],
        {},
    )
    for scenario_id, scenario in enumerate(validation_scenarios):
        group = scenario.group.iloc[0]
        initial = scenario.iloc[environment_config.history - 1]
        observed = scenario.iloc[environment_config.history :].copy()
        observed["delta_gpu"] = observed.gpu_count.diff()
        observed.loc[observed.index[0], "delta_gpu"] = (
            observed.gpu_count.iloc[0] - initial.gpu_count
        )
        observed["supported"] = observed.gpu_count.isin(levels[group])
        th = _latency_thresholds(refs, group)
        factual.append(
            {
                "scenario": scenario_id,
                "group": group,
                "policy": "historical_observed",
                "outcome_type": "observed",
                **policy_metrics(observed, th),
            }
        )
    factual_table = pd.DataFrame(factual)
    baseline_hours = factual_table.set_index("scenario").gpu_hours.to_dict()

    for alpha in alphas:
        model = HybridOutcomeModel(empirical_model, alpha)
        for scenario_id, scenario in enumerate(validation_scenarios):
            group = scenario.group.iloc[0]
            th = _latency_thresholds(refs, group)
            env = SequentialGPUEnv(
                scenario,
                model,
                levels,
                refs,
                environment_config,
                transitions=transitions,
            )
            records = replay_historical(env)
            historical_simulated.append(
                {
                    "alpha": alpha,
                    "scenario": scenario_id,
                    "group": group,
                    "policy": "historical_replay",
                    "outcome_type": "hybrid_simulated_unconstrained",
                    **policy_metrics(
                        records, th, baseline_gpu_hours=baseline_hours[scenario_id]
                    ),
                }
            )
        for seed in seeds:
            qconfig = QLearningConfig(episodes=episodes, seed=seed)
            agent = QLearningAgent(discretizer, qconfig)
            config = replace(environment_config, seed=seed)
            curve = agent.train(
                train_scenarios, model, levels, refs, config, transitions=transitions
            )
            curves.extend({"alpha": alpha, "seed": seed, **row} for row in curve)
            agents[(alpha, seed)] = agent
            for scenario_id, scenario in enumerate(validation_scenarios):
                group = scenario.group.iloc[0]
                th = _latency_thresholds(refs, group)
                for policy in ("fixed", "persistence", "heuristic", "rl"):
                    records = rollout(
                        scenario,
                        model,
                        levels,
                        refs,
                        config,
                        policy,
                        agent=agent,
                        fixed=fixed,
                        heuristic=heuristic,
                        persistence=persistence,
                        qps_ref=qps_ref,
                        transitions=transitions,
                    )
                    trajectories.extend(
                        {
                            "alpha": alpha,
                            "seed": seed,
                            "scenario": scenario_id,
                            "policy": policy,
                            "outcome_type": "hybrid_simulated",
                            **row,
                        }
                        for row in records
                    )
                    result = policy_metrics(
                        records, th, baseline_gpu_hours=baseline_hours[scenario_id]
                    )
                    changes = [
                        abs(r["delta_gpu"]) for r in records if r["delta_gpu"] != 0
                    ]
                    metrics.append(
                        {
                            "alpha": alpha,
                            "seed": seed,
                            "scenario": scenario_id,
                            "group": group,
                            "policy": policy,
                            "outcome_type": "hybrid_simulated",
                            "hold_only_rate": float(
                                np.mean([r["hold_only"] for r in records])
                            ),
                            "valid_actions_mean": float(
                                np.mean([r["valid_action_count"] for r in records])
                            ),
                            "reallocation_abs_p95": float(np.quantile(changes, 0.95))
                            if changes
                            else 0.0,
                            "reallocation_abs_max": float(max(changes))
                            if changes
                            else 0.0,
                            **result,
                        }
                    )
    metric_table = pd.DataFrame(metrics)
    pareto_rows = []
    for (_, _, _), part in metric_table.groupby(
        ["alpha", "seed", "scenario"], sort=True
    ):
        flags = pareto_flags(part.to_dict("records"))
        pareto_rows.extend(
            {**row, "non_dominated": flag}
            for row, flag in zip(part.to_dict("records"), flags)
        )
    return {
        "curves": pd.DataFrame(curves),
        "trajectories": pd.DataFrame(trajectories),
        "metrics": metric_table,
        "pareto": pd.DataFrame(pareto_rows),
        "historical_observed": factual_table,
        "historical_simulated": pd.DataFrame(historical_simulated),
        "agents": agents,
        "config": {
            "environment": asdict(environment_config),
            "alphas": list(alphas),
            "seeds": list(seeds),
            "episodes": episodes,
            "scenario_exclusions": exclusions,
            "observed_transitions": {
                group: sorted([list(pair) for pair in pairs])
                for group, pairs in transitions.items()
            },
            "fixed_reference": fixed.levels,
            "qps_reference": qps_ref,
            "heuristic_ratios": {"lower": 0.8, "upper": 1.2},
        },
    }


def threshold_sensitivity(trajectories: pd.DataFrame, refs: dict) -> pd.DataFrame:
    """Reutiliza trajetórias: objetivos de Pareto não dependem deste quantil."""
    rows = []
    for (alpha, seed, scenario, policy), part in trajectories.groupby(
        ["alpha", "seed", "scenario", "policy"]
    ):
        group = part.group.iloc[0]
        for quantile in (0.90, 0.95, 0.99):
            th = {
                target: refs[group]["thresholds"][target][str(quantile)]["value"]
                for target in ("ttft", "tpot")
            }
            result = policy_metrics(part, th)
            rows.append(
                {
                    "alpha": alpha,
                    "seed": seed,
                    "scenario": scenario,
                    "group": group,
                    "policy": policy,
                    "quantile": f"p{int(quantile * 100)}",
                    "reward_quantile": "p95",
                    **result,
                }
            )
    return pd.DataFrame(rows)


def strategy_coverage(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    levels: dict,
    config: EnvironmentConfig,
) -> tuple[pd.DataFrame, list[dict]]:
    """Máscaras antes da ação nos mesmos horários factuais de validação."""
    transitions = observed_transitions(train)
    scenarios, exclusions = _supported_starts(
        continuous_scenarios(validation, config.history), levels, config.history
    )
    records = []
    for scenario_id, scenario in enumerate(scenarios):
        frame = scenario.iloc[config.history :].copy()
        frame["gpu_count_lag1"] = (
            scenario.gpu_count.shift().iloc[config.history :].to_numpy()
        )
        if config.action_step == "observed_transition":
            targets = transition_targets(frame, transitions)
            mask = transition_mask(frame, targets, levels, transitions)
        else:
            targets = action_targets(frame, config.action_step, levels)
            exact, _, _ = support_masks(frame, targets, levels)
            mask = exact
        for row, candidate, valid in zip(frame.itertuples(), targets, mask):
            base = float(row.gpu_count_lag1)
            records.append(
                {
                    "scenario": scenario_id,
                    "group": row.group,
                    "time_s": int(row.time_s),
                    "valid_reduce": bool(valid[0]),
                    "valid_hold": bool(valid[1]),
                    "valid_increase": bool(valid[2]),
                    "valid_action_count": int(valid.sum()),
                    "hold_only": bool(valid[1] and valid.sum() == 1),
                    "no_valid_action": bool(valid.sum() == 0),
                    "reduce_delta": float(candidate[0] - base) if valid[0] else np.nan,
                    "increase_delta": float(candidate[2] - base)
                    if valid[2]
                    else np.nan,
                }
            )
    return pd.DataFrame(records), exclusions
