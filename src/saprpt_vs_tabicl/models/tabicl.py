from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from saprpt_vs_tabicl.config import TabiclConfig
from saprpt_vs_tabicl.data import TaskType, stringify_frame
from saprpt_vs_tabicl.models.base import ModelAdapter


class TabiclAdapter(ModelAdapter):
    name = "tabicl"
    fit_kind = "context_store"

    def __init__(self, task: TaskType, cfg: TabiclConfig, n_estimators: int | None = None):
        self.task = task
        self.cfg = cfg
        self.n_estimators = n_estimators or cfg.n_estimators
        self._estimator = None

    def constructor_kwargs(self) -> dict[str, Any]:
        flash_attn = False
        try:
            import flash_attn  # noqa: F401

            flash_attn = True
        except Exception:
            flash_attn = False
        return {
            "n_estimators": self.n_estimators,
            "kv_cache": self.cfg.kv_cache,
            "flash_attn": flash_attn,
            "checkpoint_note": "released TabICLv2 weights; no pretraining in this repo",
        }

    def _make(self):
        from tabicl import TabICLClassifier, TabICLRegressor

        kwargs = {
            "n_estimators": self.n_estimators,
            "kv_cache": self.cfg.kv_cache,
            "random_state": 42,
        }
        if self.task == "classification":
            return TabICLClassifier(**kwargs)
        return TabICLRegressor(**kwargs)

    def ensure_loaded(self) -> None:
        if self._estimator is None:
            self._estimator = self._make()

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.ensure_loaded()
        self._estimator.fit(stringify_frame(X), y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._estimator.predict(stringify_frame(X)))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray | None:
        if self.task != "classification":
            return None
        return np.asarray(self._estimator.predict_proba(stringify_frame(X)))
