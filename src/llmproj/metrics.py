"""Métricas preditivas e de trajetórias; saídas JSON serializáveis."""

import numpy as np


def predictive_metrics(y_true, y_pred, persistence=None):
    actual, pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if (
        actual.shape != pred.shape
        or actual.size == 0
        or not np.isfinite(actual).all()
        or not np.isfinite(pred).all()
    ):
        raise ValueError(
            "Valores finitos, não vazios e de mesmo formato são necessários"
        )
    error = pred - actual
    mae = float(np.mean(np.abs(error)))
    sse = float(np.sum(error**2))
    total = float(np.sum((actual - actual.mean()) ** 2))
    denom = float(np.sum(np.abs(actual)))
    result = {
        "n": int(actual.size),
        "mae": mae,
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape": float(np.sum(np.abs(error)) / denom) if denom else None,
        "r2": float(1 - sse / total) if total else None,
        "bias": float(np.mean(error)),
    }
    if persistence is not None:
        base = predictive_metrics(actual, persistence)["mae"]
        result["gain_vs_persistence"] = float((base - mae) / base) if base else None
    return result


def gpu_sensitivity(pred_low, pred_high, gpu_low, gpu_high):
    """Variação prevista de latência em ms por GPU equivalente adicional."""
    delta = float(gpu_high) - float(gpu_low)
    if delta == 0:
        return None
    return float((float(pred_high) - float(pred_low)) / delta)


def policy_metrics(records, thresholds, baseline_gpu_hours=None):
    """Métricas de linhas horárias com gpu_count, ttft, tpot e ação/suporte opcionais."""
    import pandas as pd

    df = pd.DataFrame(records).copy()
    required = {"gpu_count", "ttft", "tpot"}
    if df.empty or not required.issubset(df) or df[list(required)].isna().any().any():
        raise ValueError("Trajetória não vazia com gpu_count, ttft e tpot é necessária")
    if (df[list(required)] < 0).any().any():
        raise ValueError("Recursos e latências não podem ser negativos")
    hours = df["duration_h"] if "duration_h" in df else pd.Series(1.0, index=df.index)
    gpu_hours = float((df.gpu_count * hours).sum())
    fbad = df.ttft > thresholds["ttft"]
    pbad = df.tpot > thresholds["tpot"]
    changes = df["delta_gpu"].dropna() if "delta_gpu" in df else pd.Series(dtype=float)
    result = {
        "n": len(df),
        "gpu_hours": gpu_hours,
        "gpu_hours_reduction": float(1 - gpu_hours / baseline_gpu_hours)
        if baseline_gpu_hours
        else None,
        "ttft_mean_ms": float(df.ttft.mean()),
        "ttft_p95_ms": float(df.ttft.quantile(0.95)),
        "tpot_mean_ms": float(df.tpot.mean()),
        "tpot_p95_ms": float(df.tpot.quantile(0.95)),
        "ttft_violation_rate": float(fbad.mean()),
        "tpot_violation_rate": float(pbad.mean()),
        "joint_violation_rate": float((fbad | pbad).mean()),
        "reallocations": int(changes.ne(0).sum()),
        "reallocation_frequency": float(changes.ne(0).mean()) if len(changes) else None,
        "reallocation_abs_mean": float(changes[changes.ne(0)].abs().mean())
        if changes.ne(0).any()
        else 0.0,
        "unsupported_action_rate": float((~df.supported.astype(bool)).mean())
        if "supported" in df
        else None,
        "cumulative_return": float(df.reward.sum()) if "reward" in df else None,
    }
    return result


def training_thresholds(train, quantiles=(0.90, 0.95, 0.99), min_tail=5):
    """Quantis por alvo e aviso se a cauda esperada tiver menos de min_tail pontos."""
    result = {}
    for target in ("ttft", "tpot"):
        values = train[target].dropna()
        result[target] = {
            str(q): {
                "value": float(values.quantile(q)) if len(values) else None,
                "n": len(values),
                "tail_expected": float(len(values) * (1 - q)),
                "tail_sufficient": bool(len(values) * (1 - q) >= min_tail),
            }
            for q in quantiles
        }
    return result
