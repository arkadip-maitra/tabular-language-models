from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from saprpt_vs_tabicl.config import CatboostConfig
from saprpt_vs_tabicl.data import TaskType, is_categorical_series
from saprpt_vs_tabicl.models.base import ModelAdapter


class CatBoostAdapter(ModelAdapter):
    name = "catboost-default"
    fit_kind = "supervised_train"

    def __init__(self, task: TaskType, cfg: CatboostConfig, seed: int = 42):
        self.task = task
        self.cfg = cfg
        self.seed = seed
        self._estimator = None
        self._cat_features: list[str] = []

    def constructor_kwargs(self) -> dict[str, Any]:
        return {
            "iterations": self.cfg.iterations,
            "verbose": self.cfg.verbose,
            "allow_writing_files": self.cfg.allow_writing_files,
            "thread_count": -1,
            "random_seed": self.seed,
        }

    def _make(self, **overrides):
        from catboost import CatBoostClassifier, CatBoostRegressor

        kwargs = {
            "iterations": self.cfg.iterations,
            "verbose": self.cfg.verbose,
            "allow_writing_files": self.cfg.allow_writing_files,
            "random_seed": self.seed,
            **overrides,
        }
        if self.task == "classification":
            return CatBoostClassifier(**kwargs)
        return CatBoostRegressor(**kwargs)

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        cat_cols = [col for col in frame.columns if is_categorical_series(frame[col])]
        for col in cat_cols:
            frame[col] = frame[col].astype(str).fillna("__missing__")
        self._cat_features = cat_cols
        return frame

    def _fit_kwargs(self) -> dict[str, Any]:
        if self._cat_features:
            return {"cat_features": self._cat_features}
        return {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        frame = self._prepare(X)
        self._estimator = self._make()
        self._estimator.fit(frame, y, **self._fit_kwargs())

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        frame = self._prepare(X)
        return np.asarray(self._estimator.predict(frame)).reshape(-1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray | None:
        if self.task != "classification":
            return None
        frame = self._prepare(X)
        return np.asarray(self._estimator.predict_proba(frame))


class CatBoostTunedAdapter(CatBoostAdapter):
    name = "catboost-tuned"
    fit_kind = "supervised_train"

    def __init__(self, task: TaskType, cfg: CatboostConfig, seed: int = 42):
        super().__init__(task, cfg, seed=seed)
        self.chosen: dict[str, Any] = {}

    def constructor_kwargs(self) -> dict[str, Any]:
        out = super().constructor_kwargs()
        out["tuned"] = True
        out["val_frac"] = self.cfg.val_frac
        out["grid_depths"] = list(self.cfg.grid_depths)
        out["grid_learning_rates"] = list(self.cfg.grid_learning_rates)
        out.update(self.chosen)
        return out

    def _score_val(self, estimator, X_val: pd.DataFrame, y_val: pd.Series) -> float:
        if self.task == "classification":
            proba = np.asarray(estimator.predict_proba(X_val))
            pos = proba[:, 1] if proba.ndim == 2 else proba
            return float(roc_auc_score(y_val, pos))
        preds = np.asarray(estimator.predict(X_val)).reshape(-1)
        return float(r2_score(y_val, preds))

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        frame = self._prepare(X)
        stratify = y if self.task == "classification" else None
        X_tr, X_val, y_tr, y_val = train_test_split(
            frame,
            y,
            test_size=self.cfg.val_frac,
            random_state=self.seed,
            stratify=stratify,
        )
        best_score = -np.inf
        best_params: dict[str, Any] = {"depth": 6, "learning_rate": 0.03}
        fit_kwargs = self._fit_kwargs()
        for depth in self.cfg.grid_depths:
            for learning_rate in self.cfg.grid_learning_rates:
                estimator = self._make(depth=depth, learning_rate=learning_rate)
                estimator.fit(X_tr, y_tr, **fit_kwargs)
                score = self._score_val(estimator, X_val, y_val)
                if score > best_score:
                    best_score = score
                    best_params = {"depth": int(depth), "learning_rate": float(learning_rate)}
        self.chosen = {"chosen_depth": best_params["depth"], "chosen_learning_rate": best_params["learning_rate"], "val_score": float(best_score)}
        self._estimator = self._make(**best_params)
        self._estimator.fit(frame, y, **fit_kwargs)
