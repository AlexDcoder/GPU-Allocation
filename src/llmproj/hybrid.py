"""Resposta analítica hipotética sobre uma previsão empírica local."""

from typing import Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray


class OutcomePredictor(Protocol):
    """Contrato comum dos preditores empírico e híbrido (TTFT, TPOT em ms)."""

    def predict(self, frame: pd.DataFrame) -> NDArray[np.float64]: ...


class HybridOutcomeModel:
    """L(g)=F(g_base)*(g_base/g)^alpha; não é estimativa causal."""

    def __init__(
        self,
        empirical_model: OutcomePredictor,
        alpha_ttft: float,
        alpha_tpot: float | None = None,
    ) -> None:
        self.empirical_model = empirical_model
        self.alpha_ttft = float(alpha_ttft)
        self.alpha_tpot = float(alpha_ttft if alpha_tpot is None else alpha_tpot)
        if (
            not np.isfinite([self.alpha_ttft, self.alpha_tpot]).all()
            or min(self.alpha_ttft, self.alpha_tpot) < 0
        ):
            raise ValueError("Elasticidades devem ser não negativas e finitas")

    def predict(self, frame: pd.DataFrame) -> NDArray[np.float64]:
        """Prevê latências para GPUs positivas, ancoradas na alocação anterior."""
        if (frame.gpu_count <= 0).any() or (frame.gpu_count_lag1 <= 0).any():
            raise ValueError("Alocações devem ser positivas")
        base = frame.copy()
        base["gpu_count"] = base.gpu_count_lag1
        empirical = self.empirical_model.predict(base)
        ratio = base.gpu_count_lag1.to_numpy() / frame.gpu_count.to_numpy()
        return empirical * np.column_stack(
            (ratio**self.alpha_ttft, ratio**self.alpha_tpot)
        )
