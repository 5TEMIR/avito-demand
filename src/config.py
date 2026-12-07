"""Пути и константы."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
AVITO_DIR = RAW_DIR / "avito"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SQL_DIR = PROJECT_ROOT / "sql"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

RAW_ZIP = AVITO_DIR / "train.csv.zip"
RAW_CSV = AVITO_DIR / "train.csv"
DB_PATH = DATA_DIR / "analytics.db"

SPLITS = ("train", "val", "test")
TARGET = "deal_probability"
ID_COLUMN = "item_id"
SEED = 42
SAMPLE_FRAC = 0.50

# в train.csv 14 полных дней (15–28 марта) и немного строк после;
# split по датам, чтобы не подглядывать в будущее
MIN_DATE = "2017-03-15"
TRAIN_END = "2017-03-24"
VAL_END = "2017-03-26"
MAX_DATE = "2017-03-28"

HIGH_DEMAND_THRESHOLD = 0.5

RAW_COLUMNS = [
    "item_id",
    "user_id",
    "region",
    "city",
    "parent_category_name",
    "category_name",
    "param_1",
    "param_2",
    "param_3",
    "title",
    "description",
    "price",
    "item_seq_number",
    "activation_date",
    "user_type",
    "image",
    "image_top_1",
    "deal_probability",
]

CATEGORICAL_FEATURES = [
    "region",
    "city",
    "parent_category_name",
    "category_name",
    "param_1",
    "param_2",
    "param_3",
    "user_type",
    "image_top_1",
]

TEXT_FEATURES = ["title", "description"]

NUMERIC_FEATURES = [
    "price",
    "price_log",
    "price_missing",
    "item_seq_number",
    "title_len",
    "description_len",
    "description_missing",
    "has_image",
    "activation_dow",
    "activation_day",
    "is_weekend",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + TEXT_FEATURES
