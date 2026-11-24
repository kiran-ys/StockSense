"""Database layer (Module 5 · V2 Stage A.3).

One SQLAlchemy engine for SQLite (local default) or PostgreSQL (DATABASE_URL).
  • Schema of CORE tables: Alembic migrations (`alembic upgrade head`), see src/db/models.py.
  • `write_df`  — dialect-aware upsert (INSERT … ON CONFLICT) keyed on the table's PK/unique key.
  • `read_sql` / `execute` — accept `:name` params (dict) or legacy `?` params (tuple/list).
  • `get_connection()` — a transactional SQLAlchemy connection; pandas `to_sql` works with it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sqlalchemy import Connection, Engine, MetaData, Table, create_engine, event, inspect, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from src.utils.helpers import PROJECT_ROOT
from src.utils.logger import get_logger
from src.utils.settings import get_settings

log = get_logger(__name__)


@lru_cache(maxsize=4)
def _engine_for(url: str) -> Engine:
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        eng = create_engine(url, future=True)

        @event.listens_for(eng, "connect")
        def _pragmas(dbapi_conn, _):  # WAL = readers don't block the writer (dashboard + jobs)
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        return eng
    return create_engine(url, future=True, pool_pre_ping=True)


def get_engine() -> Engine:
    return _engine_for(get_settings().database_url)


@contextmanager
def get_connection() -> Iterator[Connection]:
    """Transactional connection: commits on success, rolls back on error."""
    with get_engine().begin() as conn:
        yield conn


def _qmark_to_named(sql: str, params: Sequence | dict | None) -> tuple[str, dict]:
    """Support legacy sqlite-style `?` placeholders by converting them to :p0, :p1 …"""
    if params is None or isinstance(params, dict):
        return sql, params or {}
    i = iter(range(len(params)))
    return re.sub(r"\?", lambda _: f":p{next(i)}", sql), {f"p{k}": v for k, v in enumerate(params)}


def read_sql(query: str, params: Sequence | dict | None = None) -> pd.DataFrame:
    sql, p = _qmark_to_named(query, params)
    with get_engine().connect() as conn:
        return pd.read_sql_query(text(sql), conn, params=p)


def execute(sql: str, params: Sequence | dict | list[dict] | None = None) -> int:
    """Run a write statement. A list of dicts executes many rows in one transaction."""
    with get_connection() as conn:
        if isinstance(params, list) and params and isinstance(params[0], dict):
            return conn.execute(text(sql), params).rowcount
        s, p = _qmark_to_named(sql, params)
        return conn.execute(text(s), p).rowcount


def _table(name: str) -> Table:
    return Table(name, MetaData(), autoload_with=get_engine())


def _conflict_cols(t: Table) -> list[str]:
    pk = [c.name for c in t.primary_key.columns]
    if pk and pk != ["id"]:  # a surrogate auto-number id is never the natural key
        return pk
    for uc in inspect(get_engine()).get_unique_constraints(t.name):
        return list(uc["column_names"])
    return []


def write_df(df: pd.DataFrame, table: str, if_exists: str = "append") -> int:
    """Upsert a DataFrame. if_exists='append' ignores duplicates; 'replace' updates them."""
    if df.empty:
        return 0
    t = _table(table)
    rows = df.astype(object).where(df.notna(), None).to_dict("records")
    keys = _conflict_cols(t)
    dialect = get_engine().dialect.name
    stmt = (pg_insert if dialect == "postgresql" else sqlite_insert)(t)
    if keys and if_exists == "replace":
        updates = {c: stmt.excluded[c] for c in df.columns if c not in keys}
        stmt = (
            stmt.on_conflict_do_update(index_elements=keys, set_=updates)
            if updates
            else stmt.on_conflict_do_nothing(index_elements=keys)
        )
    else:
        stmt = stmt.on_conflict_do_nothing()  # skip a row that violates ANY unique key
    n = 0
    with get_connection() as conn:
        for i in range(0, len(rows), 1000):  # chunk to stay under parameter limits
            n += conn.execute(stmt, rows[i : i + 1000]).rowcount or 0
    return n


def list_tables() -> list[str]:
    return sorted(inspect(get_engine()).get_table_names())


def init_db() -> list[str]:
    """Apply all Alembic migrations (creates/updates CORE tables). Safe to run repeatedly."""
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", get_settings().database_url.replace("%", "%%"))
    command.upgrade(cfg, "head")
    tables = list_tables()
    log.info("Database at head (%s): %s", get_engine().dialect.name, ", ".join(tables))
    return tables


def checkpoint() -> None:
    """SQLite only: fold the write-ahead log into the main file, so recent writes never live
    solely in the -wal side file (which tools like git or file sync can delete or overwrite)."""
    if get_engine().dialect.name == "sqlite":
        with get_engine().connect() as conn:
            conn.exec_driver_sql("PRAGMA wal_checkpoint(TRUNCATE)")
