from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from saprpt_vs_tabicl.data import TaskType, stringify_frame
from saprpt_vs_tabicl.models.base import ModelAdapter


class TabpfnAdapter(ModelAdapter):
    name = "tabpfn"
    fit_kind = "context_store"

    def __init__(self, task: TaskType, n_estimators: int | None = None):
        self.task = task
        self.n_estimators = n_estimators
        self._estimator = None

    def constructor_kwargs(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "checkpoint_note": "released Prior Labs TabPFN weights; no pretraining in this repo",
            "restricted_to": "credit-g (small mixed-type table)",
            "license_note": "tabpfn>=8 needs TABPFN_TOKEN (Prior Labs); non-interactive cluster has none",
        }

    def _device(self) -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def ensure_loaded(self) -> None:
        if self._estimator is not None:
            return
        from tabpfn import TabPFNClassifier, TabPFNRegressor

        kwargs: dict[str, Any] = {"device": self._device()}
        if self.n_estimators is not None:
            kwargs["n_estimators"] = self.n_estimators
        if self.task == "classification":
            self._estimator = TabPFNClassifier(**kwargs)
        else:
            self._estimator = TabPFNRegressor(**kwargs)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.ensure_loaded()
        self._estimator.fit(stringify_frame(X), y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._estimator.predict(stringify_frame(X))).reshape(-1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray | None:
        if self.task != "classification":
            return None
        return np.asarray(self._estimator.predict_proba(stringify_frame(X)))
