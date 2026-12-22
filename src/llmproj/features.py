"""Atributos causais para a previsão horária de latências."""

import numpy as np
import pandas as pd

ENGINEERED = [
    "qps_per_gpu",
    "qps_per_gpu_lag1",
    "pressure_change",
    "qps_change",
    "gpu_change",
    "qps_mean3",
    "gpu_mean3",
    "ttft_mean3",
    "tpot_mean3",
]


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Usa a hora alvo somente para QPS/GPU; médias usam apenas lags.

    Requer linhas com três lags horários consecutivos, verificados pelo chamador.
    Recalcular após alterar GPU candidata evita atributos contrafactuais obsoletos.
    """
    out = frame.copy()
    out["qps_per_gpu"] = out.qps_norm / out.gpu_count.clip(lower=1)
    out["qps_per_gpu_lag1"] = out.qps_norm_lag1 / out.gpu_count_lag1.clip(lower=1)
    out["pressure_change"] = out.qps_per_gpu - out.qps_per_gpu_lag1
    out["qps_change"] = out.qps_norm - out.qps_norm_lag1
    out["gpu_change"] = out.gpu_count - out.gpu_count_lag1
    for metric in ("qps_norm", "gpu_count", "ttft", "tpot"):
        out[
            f"{metric.replace('qps_norm', 'qps').replace('gpu_count', 'gpu')}_mean3"
        ] = np.mean([out[f"{metric}_lag{i}"].to_numpy() for i in (1, 2, 3)], axis=0)
    return out
