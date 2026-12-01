"""Copy a whole StockSense database to another one (e.g. this Mac's SQLite → the server's PostgreSQL).

  python -m scripts.copy_db --source sqlite:////app/import/stocksense.db --target "$DATABASE_URL"

  • The target schema is first brought to the latest migration (Alembic).
  • CORE tables (prices, news, signals, trades, …) are copied row for row, ids included, so the
    frozen signal journal and paper-trading record move unchanged; PostgreSQL id sequences
    are then moved past the copied ids.
  • DERIVED tables (features, rules, backtests, …) are copied as-is.
  • Row counts are compared table by table; any mismatch stops with an error.
Refuses to overwrite a target that already has prices unless --force is given.
"""

from __future__ import annotations

import argparse
import os

import pandas as pd
from sqlalchemy import create_engine, inspect, text

from src.db.models import CORE_TABLES
from src.utils.logger import get_logger

log = get_logger("copy_db")
SKIP = {"alembic_version"}


def copy(source: str, target: str, force: bool = False) -> dict[str, tuple[int, int]]:
    os.environ["DATABASE_URL"] = target
    from src.utils.settings import get_settings

    get_settings.cache_clear()
    from src.utils.db import init_db

    init_db()
    src, dst = create_engine(source), create_engine(target)
    with dst.connect() as c:
        if not force and c.execute(text("SELECT COUNT(*) FROM prices")).scalar():
            raise SystemExit("Target already has prices — use --force to replace its data.")
    src_tables = [t for t in inspect(src).get_table_names() if t not in SKIP]
    core = [t for t in CORE_TABLES if t in src_tables]
    derived = [t for t in src_tables if t not in CORE_TABLES]
    report: dict[str, tuple[int, int]] = {}
    with dst.begin() as c:
        for t in reversed(core):  # clear in dependency-safe order
            c.execute(text(f'DELETE FROM "{t}"'))
    for t in core:
        df = pd.read_sql_table(t, src)
        cols = [x["name"] for x in inspect(dst).get_columns(t)]
        df = df[[x for x in df.columns if x in cols]]
        with dst.begin() as c:
            df.to_sql(t, c, if_exists="append", index=False, chunksize=2000, method="multi")
            if dst.dialect.name == "postgresql" and "id" in df.columns and len(df):
                c.execute(text(f"SELECT setval(pg_get_serial_sequence('{t}', 'id'), (SELECT MAX(id) FROM \"{t}\"))"))
        report[t] = (len(df), _count(dst, t))
    for t in derived:
        df = pd.read_sql_table(t, src)
        with dst.begin() as c:
            df.to_sql(t, c, if_exists="replace", index=False, chunksize=2000, method="multi")
        report[t] = (len(df), _count(dst, t))
    bad = {t: v for t, v in report.items() if v[0] != v[1]}
    for t, (a, b) in sorted(report.items()):
        log.info("%-22s source %7d → target %7d %s", t, a, b, "OK" if a == b else "MISMATCH")
    if bad:
        raise SystemExit(f"Row count mismatch: {bad}")
    return report


def _count(engine, table: str) -> int:
    with engine.connect() as c:
        return int(c.execute(text(f'SELECT COUNT(*) FROM "{table}"')).scalar())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", default=os.environ.get("DATABASE_URL"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    copy(a.source, a.target, a.force)
