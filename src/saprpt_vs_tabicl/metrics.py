from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def _to_numpy(values) -> np.ndarray:
    return np.asarray(values)


def classification_metrics(y_true, y_pred, y_proba=None) -> dict[str, Any]:
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    out: dict[str, Any] = {
        "primary_metric": "roc_auc",
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    if y_proba is None:
        out["roc_auc"] = None
        out["log_loss"] = None
        return out

    y_proba = _to_numpy(y_proba)
    labels = np.unique(y_true)
    try:
        if y_proba.ndim == 1 or y_proba.shape[1] == 2:
            pos = y_proba if y_proba.ndim == 1 else y_proba[:, 1]
            out["roc_auc"] = float(roc_auc_score(y_true, pos))
        else:
            out["roc_auc"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr", labels=labels))
    except ValueError:
        out["roc_auc"] = None
    try:
        out["log_loss"] = float(log_loss(y_true, y_proba, labels=labels))
    except ValueError:
        out["log_loss"] = None
    return out


def regression_metrics(y_true, y_pred) -> dict[str, Any]:
    y_true = _to_numpy(y_true).astype(float)
    y_pred = _to_numpy(y_pred).astype(float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "primary_metric": "r2",
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }
