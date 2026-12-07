"""Читаю Avito, делаю фичи и делю по датам."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    AVITO_DIR,
    CATEGORICAL_FEATURES,
    FEATURES,
    HIGH_DEMAND_THRESHOLD,
    ID_COLUMN,
    MAX_DATE,
    MIN_DATE,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    RAW_COLUMNS,
    RAW_CSV,
    RAW_ZIP,
    SAMPLE_FRAC,
    SEED,
    SPLITS,
    TARGET,
    TEXT_FEATURES,
    TRAIN_END,
    VAL_END,
)

CHUNK_SIZE = 250_000


def _csv_source(path: Path):
    if path.suffix.lower() == ".zip":
        archive = zipfile.ZipFile(path)
        members = [name for name in archive.namelist() if name.endswith("train.csv")]
        member = members[0] if members else archive.namelist()[0]
        return archive, archive.open(member), f"{path}!{member}"
    return None, path.open("rb"), str(path)


def read_raw(
    path: Path | None = None,
    sample_frac: float = 1.0,
    require_target: bool = True,
) -> pd.DataFrame:
    """Читаю csv/zip кусками. Сэмплирую внутри чанков, чтобы не взять только первые дни."""
    path = Path(path) if path is not None else (RAW_ZIP if RAW_ZIP.exists() else RAW_CSV)
    if not path.exists():
        raise FileNotFoundError(
            f"нет файла {path}, положи train.csv.zip в {AVITO_DIR}"
        )
    if not 0 < sample_frac <= 1:
        raise ValueError("sample_frac должен быть в (0, 1]")

    archive = None
    handle = None
    try:
        archive, handle, display_name = _csv_source(path)
        parts: list[pd.DataFrame] = []
        for chunk in pd.read_csv(handle, chunksize=CHUNK_SIZE):
            # сэмплирую внутри чанков, иначе возьму только первые дни
            if sample_frac < 1.0:
                chunk = chunk.sample(frac=sample_frac, random_state=SEED)
            parts.append(chunk)
        if not parts:
            raise ValueError(f"{display_name} пустой")
        df = pd.concat(parts, ignore_index=True)
    finally:
        if handle is not None:
            handle.close()
        if archive is not None:
            archive.close()

    required = set(RAW_COLUMNS) if require_target else set(RAW_COLUMNS) - {TARGET}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"в файле нет колонок: {sorted(missing)}")

    if require_target:
        if df[TARGET].isna().any():
            raise ValueError("в deal_probability есть NaN")
        if not df[TARGET].between(0, 1).all():
            raise ValueError("deal_probability должен быть в [0, 1]")

    print(
        f"[data] {display_name}: {len(df):,} rows, "
        f"{len(df.columns)} columns, sample_frac={sample_frac:g}"
    )
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["activation_date"] = pd.to_datetime(out["activation_date"], errors="coerce")
    if out["activation_date"].isna().any():
        raise ValueError("не получилось распарсить activation_date")

    out["activation_dow"] = out["activation_date"].dt.day_of_week.astype("int8")
    out["activation_day"] = out["activation_date"].dt.day.astype("int8")
    out["is_weekend"] = out["activation_dow"].isin([5, 6]).astype("int8")

    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out["price_log"] = np.log1p(out["price"].clip(lower=0))
    out["price_missing"] = out["price"].isna().astype("int8")

    out["title"] = out["title"].fillna("").astype(str)
    out["description"] = out["description"].fillna("").astype(str)
    out["title_len"] = out["title"].str.len().astype("int32")
    out["description_len"] = out["description"].str.len().astype("int32")
    out["description_missing"] = (out["description_len"] == 0).astype("int8")

    if "image" in out.columns:
        out["has_image"] = (
            out["image"].fillna("").astype(str).str.len().gt(0).astype("int8")
        )
    else:
        out["has_image"] = out["image_top_1"].notna().astype("int8")

    for column in CATEGORICAL_FEATURES:
        if column not in out.columns:
            raise ValueError(f"нет категориальной колонки: {column}")
        # image_top_1 — категория, поэтому привожу к строке
        if column == "image_top_1":
            out[column] = (
                pd.to_numeric(out[column], errors="coerce")
                .astype("Int64")
                .astype("string")
                .fillna("NA")
            )
        else:
            out[column] = out[column].fillna("NA").astype(str)

    out["item_seq_number"] = pd.to_numeric(
        out["item_seq_number"], errors="coerce"
    ).astype("float64")

    return out


def prepare_dataset(
    sample_frac: float = SAMPLE_FRAC, require_target: bool = True
) -> pd.DataFrame:
    df = read_raw(sample_frac=sample_frac, require_target=require_target)
    df = add_features(df)

    # 14 полных дней
    before = len(df)
    df = df[df["activation_date"].between(MIN_DATE, MAX_DATE)].copy()
    dropped = before - len(df)
    if df.empty:
        raise ValueError("после фильтра по датам не осталось строк")

    if require_target:
        df = df[df[TARGET].notna() & df[TARGET].between(0, 1)].copy()
        print(
            f"[data] kept {len(df):,} rows in {MIN_DATE}..{MAX_DATE} "
            f"(dropped {dropped:,} rows outside the 14 full days); "
            f"target mean={df[TARGET].mean():.4f}"
        )
    return df


def temporal_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """train — прошлое, val/test — следующие два дня."""
    train_end = pd.Timestamp(TRAIN_END)
    val_end = pd.Timestamp(VAL_END)

    splits = {
        "train": df[df["activation_date"] <= train_end].copy(),
        "val": df[
            (df["activation_date"] > train_end) & (df["activation_date"] <= val_end)
        ].copy(),
        "test": df[df["activation_date"] > val_end].copy(),
    }
    for name, part in splits.items():
        if part.empty:
            raise ValueError(f"сплит {name} пустой, проверь даты")
        splits[name] = part.sort_values(
            ["activation_date", ID_COLUMN]
        ).reset_index(drop=True)
    return splits


def split_summary(
    splits: dict[str, pd.DataFrame], sample_frac: float = SAMPLE_FRAC
) -> dict:
    return {
        "dataset": "Avito Demand Prediction",
        "sample_frac": sample_frac,
        "target": TARGET,
        "id_column": ID_COLUMN,
        "date_boundaries": {
            "min": MIN_DATE,
            "train_end": TRAIN_END,
            "val_end": VAL_END,
            "max": MAX_DATE,
        },
        "rows": {name: len(part) for name, part in splits.items()},
        "date_range": {
            name: {
                "min": part["activation_date"].min().strftime("%Y-%m-%d"),
                "max": part["activation_date"].max().strftime("%Y-%m-%d"),
            }
            for name, part in splits.items()
        },
        "target_mean": {
            name: round(float(part[TARGET].mean()), 4) for name, part in splits.items()
        },
        "target_std": {
            name: round(float(part[TARGET].std()), 4) for name, part in splits.items()
        },
        "high_demand_rate": {
            name: round(float((part[TARGET] >= HIGH_DEMAND_THRESHOLD).mean()), 4)
            for name, part in splits.items()
        },
        "features": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "text_features": TEXT_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
    }


def save_splits(splits: dict[str, pd.DataFrame], sample_frac: float = SAMPLE_FRAC) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        path = PROCESSED_DIR / f"{name}.parquet"
        splits[name].to_parquet(path, index=False)
        print(f"[data] {name}: {len(splits[name]):,} rows -> {path}")

    summary = split_summary(splits, sample_frac=sample_frac)
    with (PROCESSED_DIR / "split_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"[data] summary -> {PROCESSED_DIR / 'split_summary.json'}")


def load_splits() -> dict[str, pd.DataFrame]:
    paths = {name: PROCESSED_DIR / f"{name}.parquet" for name in SPLITS}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "нет parquet-сплитов, сначала запусти python -m src.data"
        )
    return {name: pd.read_parquet(path) for name, path in paths.items()}


def select_features(
    df: pd.DataFrame, features: list[str] | None = None
) -> pd.DataFrame:
    features = list(FEATURES if features is None else features)
    missing = [column for column in features if column not in df.columns]
    if missing:
        raise ValueError(f"нет фич: {missing}")

    X = df[features].copy()
    for column in CATEGORICAL_FEATURES:
        if column in X.columns:
            X[column] = X[column].astype(str)
    for column in TEXT_FEATURES:
        if column in X.columns:
            X[column] = X[column].fillna("").astype(str)
    return X


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=SAMPLE_FRAC,
        help="fraction of rows to read (default: 0.5)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="use all rows (equivalent to --sample-frac 1.0)",
    )
    args = parser.parse_args()

    sample_frac = 1.0 if args.full else args.sample_frac
    df = prepare_dataset(sample_frac=sample_frac)
    splits = temporal_split(df)
    save_splits(splits, sample_frac=sample_frac)


if __name__ == "__main__":
    main()
