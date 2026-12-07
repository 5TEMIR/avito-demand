"""Тесты инференса."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    MODELS_DIR,
    RAW_COLUMNS,
    TARGET,
    TEXT_FEATURES,
)
from src.predict import load_artifacts, prepare_input, predict_frame

MODEL_PATH = MODELS_DIR / "catboost_text.cbm"
METADATA_PATH = MODELS_DIR / "model_metadata.json"


def test_load_artifacts_reports_missing_files(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="нет модели"):
        load_artifacts(tmp_path)


def test_prepare_input_adds_features(raw_frame: pd.DataFrame) -> None:
    metadata = {
        "features": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "text_features": TEXT_FEATURES,
        "raw_columns": [column for column in RAW_COLUMNS if column != TARGET],
    }
    X = prepare_input(raw_frame.head(10), metadata)

    assert list(X.columns) == FEATURES
    assert not X[CATEGORICAL_FEATURES + TEXT_FEATURES].isna().any().any()


@pytest.mark.skipif(
    not (MODEL_PATH.exists() and METADATA_PATH.exists()),
    reason="model artifacts are missing; run the notebook first",
)
def test_predict_frame_returns_probabilities(raw_frame: pd.DataFrame) -> None:
    model, metadata = load_artifacts()
    output = predict_frame(raw_frame.head(25), model, metadata)

    assert len(output) == 25
    assert {"item_id", "prediction"}.issubset(output.columns)
    assert output["prediction"].between(0, 1).all()
