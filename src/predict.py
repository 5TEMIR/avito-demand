"""Инференс CatBoost по сырому csv/zip."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from src.config import ID_COLUMN, MODELS_DIR, TARGET
from src.data import add_features, read_raw


def load_artifacts(model_dir: Path = MODELS_DIR):
    model_path = model_dir / "catboost_text.cbm"
    metadata_path = model_dir / "model_metadata.json"
    missing = [str(path) for path in (model_path, metadata_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "нет модели, скачай catboost_text.cbm и model_metadata.json в models/"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    return model, metadata


def prepare_input(df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    # если на входе уже готовые фичи, add_features не трогаю
    raw_columns = metadata.get("raw_columns", [])
    if raw_columns and all(column in df.columns for column in raw_columns):
        df = add_features(df)

    features = metadata["features"]
    missing = [column for column in features if column not in df.columns]
    if missing:
        raise ValueError(f"в инпуте нет фич: {missing}")

    X = df[features].copy()
    for column in metadata.get("categorical_features", []):
        X[column] = X[column].astype(str)
    for column in metadata.get("text_features", []):
        X[column] = X[column].fillna("").astype(str)
    return X


def predict_frame(df: pd.DataFrame, model: CatBoostRegressor, metadata: dict) -> pd.DataFrame:
    X = prepare_input(df, metadata)
    pool = Pool(
        X,
        cat_features=metadata.get("categorical_features"),
        text_features=metadata.get("text_features"),
    )
    prediction = np.clip(model.predict(pool), 0.0, 1.0)

    output = pd.DataFrame({"prediction": prediction})
    if ID_COLUMN in df.columns:
        output.insert(0, ID_COLUMN, df[ID_COLUMN].astype(str).to_numpy())
    else:
        output.insert(0, ID_COLUMN, [f"row_{i:06d}" for i in range(1, len(df) + 1)])
    if TARGET in df.columns:
        output.insert(1, "y_true", df[TARGET].to_numpy())
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="raw CSV or zip")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/predictions.csv"),
        help="output CSV",
    )
    parser.add_argument("--model-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--limit", type=int, default=None, help="score only first N rows")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(args.input)
    df = read_raw(args.input, sample_frac=1.0, require_target=False)
    if args.limit:
        df = df.head(args.limit).copy()

    model, metadata = load_artifacts(args.model_dir)
    predictions = predict_frame(df, model, metadata)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"[predict] scored {len(predictions):,} rows -> {args.output}")
    print(f"[predict] mean prediction={predictions['prediction'].mean():.4f}")


if __name__ == "__main__":
    main()
