"""Собираю SQLite для SQL-отчёта."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DB_PATH,
    HIGH_DEMAND_THRESHOLD,
    ID_COLUMN,
    SEED,
    TARGET,
)
from src.data import load_splits

LISTING_COLUMNS = [
    ID_COLUMN,
    "activation_date",
    "region",
    "city",
    "parent_category_name",
    "category_name",
    "price",
    "user_type",
    "image_top_1",
    "title_len",
    "description_len",
    "price_missing",
    "has_image",
    TARGET,
]


def _dim_date(dates: pd.Series) -> pd.DataFrame:
    unique = pd.Series(sorted(dates.dropna().unique()), name="date")
    parsed = pd.to_datetime(unique)
    return pd.DataFrame(
        {
            "date": parsed.dt.strftime("%Y-%m-%d"),
            "year": parsed.dt.year.astype("int16"),
            "month": parsed.dt.month.astype("int8"),
            "day": parsed.dt.day.astype("int8"),
            "quarter": parsed.dt.quarter.astype("int8"),
            "day_of_week": parsed.dt.day_of_week.astype("int8"),
            "day_name": parsed.dt.day_name(),
            "is_weekend": parsed.dt.day_of_week.isin([5, 6]).astype("int8"),
        }
    )


def _build_frames(splits: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    for name in ("train", "val", "test"):
        part = splits[name][LISTING_COLUMNS].copy()
        part["split"] = name
        part["high_demand"] = (part[TARGET] >= HIGH_DEMAND_THRESHOLD).astype("int8")
        part["activation_date"] = (
            pd.to_datetime(part["activation_date"]).dt.strftime("%Y-%m-%d")
        )
        frames.append(part)

    listings = pd.concat(frames, ignore_index=True)
    listings["split"] = pd.Categorical(
        listings["split"], categories=["train", "val", "test"], ordered=True
    )
    listings = listings.sort_values(
        ["split", "activation_date", ID_COLUMN]
    ).reset_index(drop=True)
    listings["split"] = listings["split"].astype(str)

    dim_date = _dim_date(listings["activation_date"])
    dim_category = (
        listings[["parent_category_name", "category_name"]]
        .drop_duplicates()
        .sort_values(["parent_category_name", "category_name"])
        .reset_index(drop=True)
    )
    dim_category.insert(0, "category_id", np.arange(1, len(dim_category) + 1))

    listings = listings.merge(
        dim_category, on=["parent_category_name", "category_name"], how="left"
    )
    listings = listings.drop(columns=["parent_category_name", "category_name"])
    return listings, dim_date, dim_category


def build_database(
    db_path: Path = DB_PATH, splits: dict[str, pd.DataFrame] | None = None
) -> Path:
    splits = load_splits() if splits is None else splits
    missing = {"train", "val", "test"}.difference(splits)
    if missing:
        raise ValueError(f"нет сплитов: {sorted(missing)}")

    listings, dim_date, dim_category = _build_frames(splits)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    with sqlite3.connect(db_path) as conn:
        listings.to_sql("listings", conn, index=False, if_exists="replace", chunksize=20_000)
        dim_date.to_sql("dim_date", conn, index=False, if_exists="replace")
        dim_category.to_sql("dim_category", conn, index=False, if_exists="replace")
        # build_info — чтобы понимать, когда и на каких данных собрана база
        pd.DataFrame(
            [
                {
                    "built_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "rows": len(listings),
                    "seed": SEED,
                    "target": TARGET,
                }
            ]
        ).to_sql("build_info", conn, index=False, if_exists="replace")

        conn.executescript(
            """
            CREATE UNIQUE INDEX idx_dim_date ON dim_date(date);
            CREATE UNIQUE INDEX idx_dim_category ON dim_category(category_id);
            CREATE INDEX idx_listings_split ON listings(split);
            CREATE INDEX idx_listings_date ON listings(activation_date);
            CREATE INDEX idx_listings_category ON listings(category_id);
            CREATE INDEX idx_listings_region ON listings(region);
            CREATE INDEX idx_listings_user_type ON listings(user_type);
            """
        )
        conn.commit()

        checks = {
            "listings": conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0],
            "dim_date": conn.execute("SELECT COUNT(*) FROM dim_date").fetchone()[0],
            "dim_category": conn.execute(
                "SELECT COUNT(*) FROM dim_category"
            ).fetchone()[0],
        }
        orphan_dates = conn.execute(
            """
            SELECT COUNT(*) FROM listings l
            LEFT JOIN dim_date d ON l.activation_date = d.date
            WHERE d.date IS NULL
            """
        ).fetchone()[0]
        orphan_categories = conn.execute(
            """
            SELECT COUNT(*) FROM listings l
            LEFT JOIN dim_category c ON l.category_id = c.category_id
            WHERE c.category_id IS NULL
            """
        ).fetchone()[0]
        if orphan_dates or orphan_categories:
            raise RuntimeError(
                f"осиротевшие строки: dates={orphan_dates}, categories={orphan_categories}"
            )

    print(f"[db] {db_path}")
    for table, count in checks.items():
        print(f"[db]   {table}: {count:,} rows")
    return db_path


if __name__ == "__main__":
    build_database()
