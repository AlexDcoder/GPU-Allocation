"""Dominância multiobjetivo sem escalarização."""

import numpy as np

OBJECTIVES = ("gpu_hours", "ttft_p95_ms", "tpot_p95_ms")


def pareto_flags(records, objectives=OBJECTIVES):
    """True para pontos não dominados; todos os objetivos são minimizados."""
    matrix = np.asarray(
        [[row[key] for key in objectives] for row in records], dtype=float
    )
    if matrix.ndim != 2 or matrix.shape[0] == 0 or not np.isfinite(matrix).all():
        raise ValueError("Objetivos completos, finitos e não vazios são necessários")
    dominated = np.zeros(len(matrix), dtype=bool)
    for i, point in enumerate(matrix):
        dominated[i] = bool(
            np.any(np.all(matrix <= point, axis=1) & np.any(matrix < point, axis=1))
        )
    return (~dominated).tolist()
