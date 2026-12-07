"""Синтетические данные, чтобы не тащить 953 МБ."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import add_features, temporal_split

CATEGORIES = [
    ("Транспорт", "Автомобили"),
    ("Недвижимость", "Квартиры"),
    ("Электроника", "Телефоны"),
]
REGIONS = ["Москва", "Санкт-Петербург", "Саратов"]
USER_TYPES = ["Private", "Company"]
PRICES = [None, 100, 900, 3000, 15000, 50000, 150000]
DESCRIPTION_LENGTHS = [0, 50, 150, 400, 800]
TARGETS = [0.0, 0.1, 0.3, 0.7, 0.9]


def make_raw(n_rows: int = 7200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2017-03-15", "2017-03-28", freq="D")
    rows = []
    for i in range(n_rows):
        parent, category = CATEGORIES[i % len(CATEGORIES)]
        region = REGIONS[i % len(REGIONS)]
        desc_len = DESCRIPTION_LENGTHS[i % len(DESCRIPTION_LENGTHS)]
        rows.append(
            {
                "item_id": f"I{i:07d}",
                "user_id": f"U{i % 500:05d}",
                "region": region,
                "city": f"{region}-city",
                "parent_category_name": parent,
                "category_name": category,
                "param_1": None if i % 11 == 0 else f"p1_{i % 7}",
                "param_2": None if i % 5 == 0 else f"p2_{i % 5}",
                "param_3": None if i % 3 == 0 else f"p3_{i % 4}",
                "title": f"Объявление {i}",
                "description": "x" * desc_len,
                "price": PRICES[i % len(PRICES)],
                "item_seq_number": int(rng.integers(1, 20)),
                "activation_date": dates[i % len(dates)].strftime("%Y-%m-%d"),
                "user_type": USER_TYPES[i % len(USER_TYPES)],
                "image": None if i % 10 == 0 else f"hash_{i}",
                "image_top_1": None if i % 10 == 0 else float(i % 50),
                "deal_probability": TARGETS[i % len(TARGETS)],
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture()
def raw_frame() -> pd.DataFrame:
    return make_raw()


@pytest.fixture()
def prepared_frame(raw_frame: pd.DataFrame) -> pd.DataFrame:
    return add_features(raw_frame)


@pytest.fixture()
def prepared_splits(prepared_frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return temporal_split(prepared_frame)
