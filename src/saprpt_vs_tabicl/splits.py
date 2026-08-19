from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from saprpt_vs_tabicl.data import LoadedDataset, TaskType


def split_dataset(
    dataset: LoadedDataset,
    *,
    seed: int,
    test_size: float,
    context_cap: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    stratify = dataset.y if dataset.task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    if len(X_train) > context_cap:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(X_train), size=context_cap, replace=False)
        idx.sort()
        X_train = X_train.iloc[idx].reset_index(drop=True)
        y_train = y_train.iloc[idx].reset_index(drop=True)
    return X_train, X_test, y_train, y_test


def task_of(dataset: LoadedDataset) -> TaskType:
    return dataset.task
