from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from saprpt_vs_tabicl.config import TabiclConfig
from saprpt_vs_tabicl.data import TaskType
from saprpt_vs_tabicl.models.tabicl import TabiclAdapter


def _as_frame(values, index=None) -> pd.DataFrame:
    if isinstance(values, pd.DataFrame):
        return values
    return pd.DataFrame(values, index=index)


class TabiclSkrubAdapter(TabiclAdapter):
    name = "tabicl-skrub"
    fit_kind = "context_store"

    def __init__(self, task: TaskType, cfg: TabiclConfig, n_estimators: int | None = None):
        super().__init__(task, cfg, n_estimators=n_estimators)
        self._vectorizer = None

    def constructor_kwargs(self) -> dict[str, Any]:
        out = super().constructor_kwargs()
        out["encoder"] = "skrub.TableVectorizer"
        return out

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        encoded = self._vectorizer.transform(X)
        return _as_frame(encoded)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        from skrub import TableVectorizer

        self.ensure_loaded()
        self._vectorizer = TableVectorizer()
        encoded = _as_frame(self._vectorizer.fit_transform(X))
        self._estimator.fit(encoded, y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._estimator.predict(self._transform(X)))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray | None:
        if self.task != "classification":
            return None
        return np.asarray(self._estimator.predict_proba(self._transform(X)))
