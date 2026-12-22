"""Comparação diagnóstica de políticas sob um mesmo provedor de desfechos."""

from collections.abc import Callable

from .metrics import policy_metrics
from .policies import Observation


def replay_one_step(
    frame, policy, outcome: Callable, support: dict[str, set[float]], thresholds: dict
):
    """Avalia cada hora isoladamente; lags factuais não são atualizados recursivamente.

    `outcome(row, proposed_gpu)` devolve (ttft_ms, tpot_ms) do MESMO modelo
    para todas as políticas. O avaliador não fornece QPS da hora alvo à política.
    """
    records = []
    for row in frame.itertuples():
        obs = Observation(
            row.group,
            float(row.gpu_count_lag1),
            float(row.qps_norm_lag1),
            getattr(row, "qps_baseline", None),
        )
        gpu = (
            policy.choose(obs, observed_gpu=row.gpu_count)
            if policy.name == "historical"
            else policy.choose(obs)
        )
        if gpu <= 0:
            raise ValueError("Política produziu alocação não positiva")
        ttft, tpot = outcome(row, gpu)
        records.append(
            {
                "group": row.group,
                "time_s": int(row.time_s),
                "gpu_count": float(gpu),
                "ttft": float(ttft),
                "tpot": float(tpot),
                "delta_gpu": float(gpu - row.gpu_count_lag1),
                "supported": bool(gpu in support[row.group]),
                "duration_h": 1.0,
            }
        )
    return records, policy_metrics(records, thresholds)


def fixed_levels_from_train(train):
    """Mediana da alocação observada no treino, por grupo."""
    return train.groupby("group").gpu_count.median().to_dict()


def qps_baselines_from_train(train):
    return train.groupby("group").qps_norm.median().to_dict()
