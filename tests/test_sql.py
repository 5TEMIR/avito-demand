"""Тесты SQL."""

from __future__ import annotations

import sqlite3

import pandas as pd

from src.build_db import build_database
from src.config import SQL_DIR
from src.sql_report import parse_statements


def test_analysis_sql_executes_against_temporary_db(
    tmp_path, prepared_splits: dict[str, pd.DataFrame]
) -> None:
    db_path = tmp_path / "analytics.db"
    build_database(db_path, splits=prepared_splits)

    sql_text = (SQL_DIR / "analysis.sql").read_text(encoding="utf-8")
    statements = parse_statements(sql_text)
    assert len(statements) == 9

    with sqlite3.connect(db_path) as conn:
        for statement in statements:
            frame = pd.read_sql_query(statement["sql"], conn)
            assert not frame.empty, statement["title"]


def test_sql_has_no_window_functions() -> None:
    sql_text = (SQL_DIR / "analysis.sql").read_text(encoding="utf-8").upper()
    assert " OVER (" not in sql_text
    assert "JOIN" in sql_text
    assert "GROUP BY" in sql_text
    assert "HAVING" in sql_text


def test_dimension_joins_have_no_orphans(
    tmp_path, prepared_splits: dict[str, pd.DataFrame]
) -> None:
    db_path = tmp_path / "analytics.db"
    build_database(db_path, splits=prepared_splits)

    with sqlite3.connect(db_path) as conn:
        dates = conn.execute(
            """
            SELECT COUNT(*) FROM listings l
            LEFT JOIN dim_date d ON l.activation_date = d.date
            WHERE d.date IS NULL
            """
        ).fetchone()[0]
        categories = conn.execute(
            """
            SELECT COUNT(*) FROM listings l
            LEFT JOIN dim_category c ON l.category_id = c.category_id
            WHERE c.category_id IS NULL
            """
        ).fetchone()[0]

    assert dates == 0
    assert categories == 0
