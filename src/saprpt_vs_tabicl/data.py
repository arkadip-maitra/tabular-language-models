from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Literal

import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_openml


TaskType = Literal["classification", "regression"]

_ID_COLS = {"id", "order", "pid", "index", "rowid"}


@dataclass
class LoadedDataset:
    name: str
    task: TaskType
    X: pd.DataFrame
    y: pd.Series
    semantic: bool
    source: str = ""


def _as_frame(X) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        frame = X.copy()
    else:
        frame = pd.DataFrame(X)
    frame.columns = [str(c) for c in frame.columns]
    drop = [col for col in frame.columns if col.lower() in _ID_COLS]
    if drop:
        frame = frame.drop(columns=drop)
    return frame


def _as_series(y, name: str) -> pd.Series:
    if isinstance(y, pd.Series):
        series = y.copy()
        series.name = series.name or name
        return series
    return pd.Series(y, name=name)


def is_categorical_series(series: pd.Series) -> bool:
    if series.dtype == object:
        return True
    name = getattr(series.dtype, "name", str(series.dtype)).lower()
    if name in {"category", "string", "str", "boolean", "bool"}:
        return True
    text = str(series.dtype).lower()
    return text.startswith("string") or text.startswith("category")


def n_categorical(frame: pd.DataFrame) -> int:
    return sum(1 for col in frame.columns if is_categorical_series(frame[col]))


def stringify_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Cast pandas StringDtype/category to object so SAP's tokenizer sees Python str."""
    out = frame.copy()
    for col in out.columns:
        if is_categorical_series(out[col]):
            out[col] = out[col].astype(object).where(out[col].notna(), other=None)
            out[col] = out[col].map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
            out[col] = out[col].astype(object)
    return out


SEMANTIC_MODES = ("original", "anonymize_columns", "hash_categoricals", "anonymize_and_hash")


def _hash_cell(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    digest = hashlib.md5(str(value).encode("utf-8"), usedforsecurity=False).hexdigest()[:10]
    return f"h_{digest}"


def anonymize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace English column names with col_000, col_001, ... Values stay put."""
    out = frame.copy()
    out.columns = [f"col_{i:03d}" for i in range(out.shape[1])]
    return out


def hash_categoricals(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace categorical/cell strings with stable hashes. Numerics unchanged."""
    out = frame.copy()
    for col in out.columns:
        if is_categorical_series(out[col]):
            out[col] = out[col].map(_hash_cell).astype(object)
    return out


def apply_semantic_transform(frame: pd.DataFrame, mode: str | None) -> pd.DataFrame:
    """Destroy names and/or cell strings after the split so row identity stays matched."""
    if mode in {None, "", "original"}:
        return frame.copy()
    if mode == "anonymize_columns":
        return anonymize_columns(frame)
    if mode == "hash_categoricals":
        return hash_categoricals(frame)
    if mode == "anonymize_and_hash":
        return anonymize_columns(hash_categoricals(frame))
    raise KeyError(f"Unknown semantic mode {mode!r}. Known: {SEMANTIC_MODES}")


def looks_like_full_ames(n_rows: int, n_cols: int) -> bool:
    """True for the ~2930-row Ames table, not Kaggle-train 1460 or OpenML 531."""
    return n_rows >= 2500 and n_cols >= 40


def _sale_price_column(columns) -> str | None:
    for col in columns:
        key = str(col).lower().replace(" ", "").replace("_", "")
        if key in {"saleprice", "salepriceusd"}:
            return str(col)
    return None


def _ames_from_frame(frame: pd.DataFrame, source: str) -> LoadedDataset | None:
    target = _sale_price_column(frame.columns)
    if target is None:
        return None
    y = pd.to_numeric(frame[target], errors="coerce")
    X = _as_frame(frame.drop(columns=[target]))
    mask = y.notna()
    n_rows = int(mask.sum())
    n_cols = int(X.shape[1])
    if not looks_like_full_ames(n_rows, n_cols):
        return None
    return LoadedDataset(
        "ames_housing",
        "regression",
        X.loc[mask].reset_index(drop=True),
        y.loc[mask].astype(float).reset_index(drop=True),
        semantic=True,
        source=source,
    )


def load_credit_g() -> LoadedDataset:
    bunch = fetch_openml(data_id=31, as_frame=True, parser="auto")
    X = _as_frame(bunch.data)
    y = _as_series(bunch.target, "class")
    return LoadedDataset("credit-g", "classification", X, y, semantic=True, source="openml:31")


def load_ames_housing() -> LoadedDataset:
    """Full Ames Housing (~2930 × 80 mixed-type). Not OpenML 531 and not Kaggle-train-only 1460."""
    errors: list[str] = []
    table_specs = (
        ("https://jse.amstat.org/v19n3/decock/AmesHousing.txt", {"sep": "\t"}),
        ("https://www.openintro.org/data/csv/ames.csv", {}),
        (
            "https://raw.githubusercontent.com/OpenIntroStat/openintro-statistics-extras/master/data/ames.csv",
            {},
        ),
    )
    for url, read_kwargs in table_specs:
        try:
            frame = pd.read_csv(url, **read_kwargs)
            loaded = _ames_from_frame(frame, url)
            if loaded is not None:
                return loaded
            errors.append(f"{url} shape={frame.shape} cols={list(frame.columns)[:6]}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url}: {type(exc).__name__}: {exc}")

    for data_id in (41211, 41270):
        try:
            bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
            frame = _as_frame(bunch.data)
            target = _as_series(bunch.target, "SalePrice")
            frame = frame.copy()
            if _sale_price_column(frame.columns) is None:
                frame["SalePrice"] = pd.to_numeric(target, errors="coerce")
            loaded = _ames_from_frame(frame, f"openml:{data_id}")
            if loaded is not None:
                return loaded
            errors.append(f"openml:{data_id} shape={frame.shape}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"openml:{data_id}: {type(exc).__name__}")

    raise RuntimeError(
        "Could not load full Ames Housing (>=2500 rows, >=40 cols). Tried: " + "; ".join(errors)
    )


def load_boston_openml_531() -> LoadedDataset:
    """SAP README data_id=531 (506×13 numeric). Kept for v1 comparison only."""
    bunch = fetch_openml(data_id=531, as_frame=True, parser="auto")
    X = _as_frame(bunch.data)
    y = _as_series(bunch.target, "MEDV").astype(float)
    return LoadedDataset("boston_openml_531", "regression", X, y, semantic=False, source="openml:531")


def load_california_housing() -> LoadedDataset:
    bunch = fetch_california_housing(as_frame=True)
    X = _as_frame(bunch.data)
    y = _as_series(bunch.target, "MedHouseVal").astype(float)
    return LoadedDataset("california_housing", "regression", X, y, semantic=False, source="sklearn:california_housing")


def load_adult() -> LoadedDataset:
    bunch = fetch_openml(data_id=1590, as_frame=True, parser="auto")
    X = _as_frame(bunch.data)
    y = _as_series(bunch.target, "class")
    return LoadedDataset("adult", "classification", X, y, semantic=True, source="openml:1590")


LOADERS = {
    "credit-g": load_credit_g,
    "ames_housing": load_ames_housing,
    "california_housing": load_california_housing,
    "adult": load_adult,
    "boston_openml_531": load_boston_openml_531,
}


def load_dataset(name: str) -> LoadedDataset:
    if name not in LOADERS:
        raise KeyError(f"Unknown dataset {name!r}. Known: {sorted(LOADERS)}")
    return LOADERS[name]()
