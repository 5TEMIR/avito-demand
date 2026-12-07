"""Тесты фичей и сплита."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET,
    TEXT_FEATURES,
    TRAIN_END,
    VAL_END,
)
from src.data import read_raw, select_features


def test_feature_engineering_is_complete(prepared_frame: pd.DataFrame) -> None:
    assert set(FEATURES).issubset(prepared_frame.columns)
    assert not prepared_frame[CATEGORICAL_FEATURES + TEXT_FEATURES].isna().any().any()
    assert not prepared_frame[TEXT_FEATURES].eq("").all().any()

    numeric = prepared_frame[NUMERIC_FEATURES].to_numpy(dtype=float)
    finite_or_nan = np.isfinite(numeric) | np.isnan(numeric)
    assert finite_or_nan.all()
    assert prepared_frame["description_len"].ge(0).all()
    assert prepared_frame["price_missing"].isin([0, 1]).all()


def test_temporal_split_boundaries(prepared_splits: dict[str, pd.DataFrame]) -> None:
    train = prepared_splits["train"]
    val = prepared_splits["val"]
    test = prepared_splits["test"]

    assert train["activation_date"].max() <= pd.Timestamp(TRAIN_END)
    assert val["activation_date"].min() > pd.Timestamp(TRAIN_END)
    assert val["activation_date"].max() <= pd.Timestamp(VAL_END)
    assert test["activation_date"].min() > pd.Timestamp(VAL_END)

    ids = {name: set(part[ID_COLUMN]) for name, part in prepared_splits.items()}
    assert ids["train"].isdisjoint(ids["val"])
    assert ids["train"].isdisjoint(ids["test"])
    assert ids["val"].isdisjoint(ids["test"])


def test_read_raw_from_csv(tmp_path, raw_frame: pd.DataFrame) -> None:
    path = tmp_path / "train.csv"
    raw_frame.to_csv(path, index=False)
    loaded = read_raw(path, sample_frac=1.0, require_target=True)

    assert len(loaded) == len(raw_frame)
    assert set(raw_frame.columns).issubset(loaded.columns)
    assert loaded[TARGET].between(0, 1).all()


def test_sampling_is_reproducible(tmp_path, raw_frame: pd.DataFrame) -> None:
    path = tmp_path / "train.csv"
    raw_frame.to_csv(path, index=False)
    first = read_raw(path, sample_frac=0.25)
    second = read_raw(path, sample_frac=0.25)

    assert 0 < len(first) < len(raw_frame)
    assert first[ID_COLUMN].tolist() == second[ID_COLUMN].tolist()


def test_select_features_casts_categories_and_text(prepared_frame: pd.DataFrame) -> None:
    X = select_features(prepared_frame)
    assert list(X.columns) == FEATURES
    for column in CATEGORICAL_FEATURES + TEXT_FEATURES:
        assert X[column].map(type).eq(str).all()
