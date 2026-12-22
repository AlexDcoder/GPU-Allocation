"""Regressores de desfecho compartilhados pelos experimentos e pelo ambiente."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import METRICS
from .features import ENGINEERED, add_engineered_features


def feature_columns(history: int = 3, engineered: bool = False) -> list[str]:
    cols = [f"{metric}_lag{i}" for i in range(1, history + 1) for metric in METRICS]
    return (
        cols + ["gpu_count", "qps_norm", "group"] + (ENGINEERED if engineered else [])
    )


def fit_outcome_model(
    name: str,
    train: pd.DataFrame,
    history: int = 3,
    engineered: bool = False,
    seed: int = 42,
) -> "OutcomeModel":
    """Ajusta os dois alvos em log1p usando apenas as linhas recebidas."""
    cols = feature_columns(history, engineered)
    frame = add_engineered_features(train) if engineered else train
    numeric = [col for col in cols if col != "group"]
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["group"],
            ),
        ]
    )
    if name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=150, min_samples_leaf=5, random_state=seed, n_jobs=1
        )
    else:
        raise ValueError(f"Modelo desconhecido: {name}")
    model = make_pipeline(prep, estimator)
    model.fit(frame[cols], np.log1p(train[["ttft", "tpot"]]))
    return OutcomeModel(model, cols, engineered)


class OutcomeModel:
    """Adaptador do pipeline sklearn para predições em milissegundos."""

    def __init__(self, model, columns: list[str], engineered: bool = False) -> None:
        self.model, self.columns, self.engineered = model, columns, engineered

    def predict(self, frame: pd.DataFrame) -> NDArray[np.float64]:
        """Retorna matriz (n, 2) na ordem TTFT, TPOT."""
        inputs = add_engineered_features(frame) if self.engineered else frame
        return np.maximum(np.expm1(self.model.predict(inputs[self.columns])), 0)
