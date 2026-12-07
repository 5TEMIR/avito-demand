"""Гоняю sql/analysis.sql и складываю отчёт в Markdown."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

from src.config import DB_PATH, REPORTS_DIR, SQL_DIR

QUERY_TITLE = re.compile(r"^Q\d+\.")


def parse_statements(sql_text: str) -> list[dict[str, str]]:
    """Разбиваю .sql на запросы по заголовкам -- Qn."""
    statements: list[dict[str, str]] = []
    title: str | None = None
    description: list[str] = []
    sql_lines: list[str] = []

    for line in sql_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            comment = stripped.lstrip("-").strip()
            if QUERY_TITLE.match(comment):
                title = comment
                description = []
            elif title is not None:
                description.append(comment)
            continue

        if not stripped:
            continue

        sql_lines.append(line.rstrip())
        if stripped.endswith(";"):
            sql = "\n".join(sql_lines).rstrip(";").strip()
            if sql:
                statements.append(
                    {
                        "title": title or f"Query {len(statements) + 1}",
                        "description": " ".join(description),
                        "sql": sql,
                    }
                )
            title = None
            description = []
            sql_lines = []

    trailing = "\n".join(sql_lines).strip()
    if trailing:
        statements.append(
            {
                "title": title or f"Query {len(statements) + 1}",
                "description": " ".join(description),
                "sql": trailing,
            }
        )
    return statements


def run_report(
    sql_path: Path = SQL_DIR / "analysis.sql",
    db_path: Path = DB_PATH,
    output_path: Path | None = None,
) -> Path:
    if not db_path.exists():
        raise FileNotFoundError(
            "нет базы, сначала запусти python -m src.build_db"
        )
    statements = parse_statements(sql_path.read_text(encoding="utf-8"))
    if not statements:
        raise ValueError(f"в {sql_path} нет запросов")

    output = output_path or (REPORTS_DIR / "sql_results.md")
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# SQL-анализ Avito Demand Prediction",
        "",
        (
            f"База: `{db_path.name}`, файл запросов: `{sql_path.name}`. "
            "Только JOIN / GROUP BY / HAVING / подзапросы, без оконных функций."
        ),
        "",
    ]

    with sqlite3.connect(db_path) as conn:
        for number, statement in enumerate(statements, start=1):
            frame = pd.read_sql_query(statement["sql"], conn)
            lines.extend([f"## {statement['title']}", ""])
            if statement["description"]:
                lines.extend([statement["description"], ""])
            lines.extend(
                [
                    frame.to_markdown(index=False),
                    "",
                    f"<sub>строк: {len(frame)}</sub>",
                    "",
                ]
            )
            print(f"[sql] Q{number}: {len(frame)} rows")

    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"[sql] report -> {output}")
    return output


if __name__ == "__main__":
    run_report()
