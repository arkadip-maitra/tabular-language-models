from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from saprpt_vs_tabicl.config import SapConfig
from saprpt_vs_tabicl.data import TaskType, stringify_frame
from saprpt_vs_tabicl.models.base import ModelAdapter


class SapRptAdapter(ModelAdapter):
    name = "sap-rpt"
    fit_kind = "context_store"

    def __init__(
        self,
        task: TaskType,
        cfg: SapConfig,
        context_size: int | None = None,
        degraded: bool = False,
    ):
        self.task = task
        self.cfg = cfg
        self.context_size = context_size or cfg.max_context_size
        self.degraded = degraded
        self._estimator = None

    def constructor_kwargs(self) -> dict[str, Any]:
        return {
            "max_context_size": self.context_size,
            "bagging": self.cfg.bagging,
            "test_chunk_size": self.cfg.test_chunk_size,
            "degraded": self.degraded,
        }

    def _make(self):
        from sap_rpt_oss import SAP_RPT_OSS_Classifier, SAP_RPT_OSS_Regressor

        kwargs = {
            "max_context_size": self.context_size,
            "bagging": self.cfg.bagging,
            "test_chunk_size": self.cfg.test_chunk_size,
        }
        if self.task == "classification":
            return SAP_RPT_OSS_Classifier(**kwargs)
        return SAP_RPT_OSS_Regressor(**kwargs)

    def ensure_loaded(self) -> None:
        if self._estimator is None:
            self._estimator = self._make()

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("SAP-RPT requires a pandas DataFrame so column names are preserved")
        self.ensure_loaded()
        self._estimator.fit(stringify_frame(X), y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = self._estimator.predict(stringify_frame(X))
        return np.asarray(preds)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray | None:
        if self.task != "classification":
            return None
        return np.asarray(self._estimator.predict_proba(stringify_frame(X)))
