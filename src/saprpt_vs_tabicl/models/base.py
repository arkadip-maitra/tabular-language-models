from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


class ModelAdapter(ABC):
    name: str
    fit_kind: str

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def ensure_loaded(self) -> None:
        """Load frozen weights / construct the estimator. Default is a no-op until fit()."""
        return None

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray | None:
        return None

    def constructor_kwargs(self) -> dict[str, Any]:
        return {}
