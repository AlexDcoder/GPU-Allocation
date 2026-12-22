"""Ações candidatas e máscaras de suporte derivadas exclusivamente do treino."""

import numpy as np


def training_support(train):
    levels = {
        group: sorted(set(part.gpu_count)) for group, part in train.groupby("group")
    }
    demand = train.groupby(["group", "gpu_count"]).qps_norm.agg(["min", "max", "size"])
    return levels, demand


def observed_transitions(train):
    """Pares direcionais em horas consecutivas do mesmo grupo, somente treino."""
    if not {"time_s", "time_lag1", "gpu_count_lag1", "gpu_count", "group"}.issubset(
        train
    ):
        raise ValueError("Transições exigem lags e tempo do treino")
    consecutive = train[train.time_s.sub(train.time_lag1).eq(3600)]
    return {
        group: set(zip(part.gpu_count_lag1.astype(float), part.gpu_count.astype(float)))
        for group, part in consecutive.groupby("group")
    }


def action_targets(frame, step, levels):
    """Colunas: reduzir, manter, aumentar; step numérico ou 'proximo_nivel'."""
    out = []
    for row in frame.itertuples():
        base = row.gpu_count_lag1
        if step == "proximo_nivel":
            lower = [value for value in levels[row.group] if value < base]
            upper = [value for value in levels[row.group] if value > base]
            out.append(
                [max(lower) if lower else np.nan, base, min(upper) if upper else np.nan]
            )
        else:
            if not np.isfinite(step) or step <= 0:
                raise ValueError("O incremento deve ser positivo e finito")
            out.append([base - step, base, base + step])
    return np.asarray(out, dtype=float).reshape(-1, 3)


def transition_targets(frame, transitions):
    """Destino observado mais próximo por direção; outros destinos ficam documentados no suporte."""
    out = []
    for row in frame.itertuples():
        base = float(row.gpu_count_lag1)
        outgoing = [
            target
            for source, target in transitions.get(row.group, set())
            if source == base
        ]
        lower = [target for target in outgoing if target < base]
        upper = [target for target in outgoing if target > base]
        out.append(
            [max(lower) if lower else np.nan, base, min(upper) if upper else np.nan]
        )
    return np.asarray(out, dtype=float).reshape(-1, 3)


def transition_mask(frame, targets, levels, transitions):
    """Mudanças devem ter par observado; manter é fallback seguro em nível visto."""
    exact, _, _ = support_masks(frame, targets, levels)
    mask = np.zeros_like(exact)
    for i, row in enumerate(frame.itertuples()):
        source = float(row.gpu_count_lag1)
        pairs = transitions.get(row.group, set())
        mask[i, 1] = bool(exact[i, 1])
        for action in (0, 2):
            mask[i, action] = bool(
                exact[i, action] and (source, float(targets[i, action])) in pairs
            )
    return mask


def support_masks(frame, targets, levels):
    exact = np.asarray(
        [
            [value in levels[row.group] for value in candidate]
            for row, candidate in zip(frame.itertuples(), targets)
        ],
        dtype=bool,
    ).reshape(-1, 3)
    interval = np.asarray(
        [
            [
                min(levels[row.group]) <= value <= max(levels[row.group])
                for value in candidate
            ]
            for row, candidate in zip(frame.itertuples(), targets)
        ],
        dtype=bool,
    ).reshape(-1, 3)
    base_exact = np.asarray(
        [row.gpu_count_lag1 in levels[row.group] for row in frame.itertuples()]
    )
    base_interval = np.asarray(
        [
            min(levels[row.group]) <= row.gpu_count_lag1 <= max(levels[row.group])
            for row in frame.itertuples()
        ]
    )
    structural = np.isfinite(targets) & (targets > 0)
    return (
        exact & base_exact[:, None] & structural,
        interval & base_interval[:, None] & structural,
        structural,
    )


def demand_support(frame, targets, exact, joint):
    """Diagnóstico pós-ação: usa QPS realizado; não disponibilizar à política."""
    mask = np.zeros_like(exact)
    for i, (row, candidate) in enumerate(zip(frame.itertuples(), targets)):
        for action, gpu in enumerate(candidate):
            if exact[i, action] and (row.group, gpu) in joint.index:
                values = joint.loc[(row.group, gpu)]
                mask[i, action] = (
                    values["min"] <= row.qps_norm <= values["max"]
                    and values["size"] >= 3
                )
    return mask
