from __future__ import annotations

import pandas as pd

from saprpt_vs_tabicl.data import (
    apply_semantic_transform,
    looks_like_full_ames,
    n_categorical,
    stringify_frame,
)


def test_looks_like_full_ames_rejects_kaggle_train_and_boston() -> None:
    assert looks_like_full_ames(2930, 80)
    assert looks_like_full_ames(2930, 79)
    assert not looks_like_full_ames(1460, 79)
    assert not looks_like_full_ames(506, 13)


def test_stringify_frame_casts_string_and_category() -> None:
    frame = pd.DataFrame(
        {
            "num": [1.0, 2.0],
            "cat": pd.Series(["a", "b"], dtype="string"),
            "obj": ["x", None],
        }
    )
    out = stringify_frame(frame)
    assert pd.api.types.is_numeric_dtype(out["num"])
    assert out["cat"].dtype == object
    assert out["cat"].tolist() == ["a", "b"]
    assert n_categorical(frame) == 2


def test_anonymize_columns_keeps_values_drops_names() -> None:
    frame = pd.DataFrame({"SalePriceHint": [1, 2], "Neighborhood": ["NAmes", "Edwards"]})
    out = apply_semantic_transform(frame, "anonymize_columns")
    assert list(out.columns) == ["col_000", "col_001"]
    assert out["col_000"].tolist() == [1, 2]
    assert out["col_001"].tolist() == ["NAmes", "Edwards"]


def test_hash_categoricals_is_stable_and_leaves_numerics() -> None:
    frame = pd.DataFrame({"num": [3.5, 3.5], "cat": ["good", "good"]})
    out = apply_semantic_transform(frame, "hash_categoricals")
    assert out["num"].tolist() == [3.5, 3.5]
    assert out["cat"].nunique() == 1
    assert str(out["cat"].iloc[0]).startswith("h_")
    assert out["cat"].iloc[0] != "good"


def test_anonymize_and_hash_does_both() -> None:
    frame = pd.DataFrame({"Neighborhood": ["NAmes", "Edwards"], "num": [1.0, 2.0]})
    out = apply_semantic_transform(frame, "anonymize_and_hash")
    assert list(out.columns) == ["col_000", "col_001"]
    assert str(out["col_000"].iloc[0]).startswith("h_")
    assert out["col_001"].tolist() == [1.0, 2.0]


def test_looks_like_full_ames_rejects_kaggle_train_and_boston() -> None:
    assert looks_like_full_ames(2930, 80)
    assert looks_like_full_ames(2930, 79)
    assert not looks_like_full_ames(1460, 79)
    assert not looks_like_full_ames(506, 13)


def test_stringify_frame_casts_string_and_category() -> None:
    frame = pd.DataFrame(
        {
            "num": [1.0, 2.0],
            "cat": pd.Series(["a", "b"], dtype="string"),
            "obj": ["x", None],
        }
    )
    out = stringify_frame(frame)
    assert pd.api.types.is_numeric_dtype(out["num"])
    assert out["cat"].dtype == object
    assert out["cat"].tolist() == ["a", "b"]
    assert n_categorical(frame) == 2
