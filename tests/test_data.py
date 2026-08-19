from __future__ import annotations

import pandas as pd

from saprpt_vs_tabicl.data import looks_like_full_ames, n_categorical, stringify_frame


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
