"""SQLite database layer (Module 5: Interacting with Databases).

Holds the schema for every StockSense table and small helpers so that
pandas DataFrames can be written to / read from the database.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterator

import pandas as pd

from src.utils.helpers import get_path
from src.utils.logger import get_logger

log = get_logger(__name__)

SCHEMA: dict[str, str] = {
    # Daily OHLCV prices per stock
    "prices": """
        CREATE TABLE IF NOT EXISTS prices (
            symbol TEXT NOT NULL, date TEXT NOT NULL,
            open REAL, high REAL, low REAL, close REAL, volume INTEGER,
            PRIMARY KEY (symbol, date))""",
    # Scraped headlines with sentiment and News Surprise score
    "news": """
        CREATE TABLE IF NOT EXISTS news (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL, date TEXT NOT NULL, published_at TEXT,
            source TEXT, headline TEXT NOT NULL, url TEXT,
            sentiment REAL, surprise REAL,
            UNIQUE (symbol, headline))""",
    # Global market features (Nifty, VIX, S&P 500, USD/INR, crude ...)
    "global_indicators": """
        CREATE TABLE IF NOT EXISTS global_indicators (
            ticker TEXT NOT NULL, name TEXT, date TEXT NOT NULL, close REAL,
            PRIMARY KEY (ticker, date))""",
    # Basic fundamentals snapshot (long-term screener)
    "fundamentals": """
        CREATE TABLE IF NOT EXISTS fundamentals (
            symbol TEXT NOT NULL, as_of TEXT NOT NULL,
            pe REAL, roe REAL, debt_to_equity REAL, market_cap REAL, sector TEXT,
            PRIMARY KEY (symbol, as_of))""",
    # Engineered features + label; columns are added by preprocessing via pandas
    "features": """
        CREATE TABLE IF NOT EXISTS features (
            symbol TEXT NOT NULL, date TEXT NOT NULL, label TEXT,
            PRIMARY KEY (symbol, date))""",
    # Association rules (Apriori / FP-Growth) + Rule Health status
    "rules": """
        CREATE TABLE IF NOT EXISTS rules (
            rule_id INTEGER PRIMARY KEY AUTOINCREMENT,
            antecedent TEXT NOT NULL, consequent TEXT NOT NULL,
            support REAL, confidence REAL, lift REAL,
            algorithm TEXT, scope TEXT DEFAULT 'market',
            mined_on TEXT, status TEXT DEFAULT 'healthy')""",
    # Model predictions vs actual outcome (Signal Journal)
    "predictions": """
        CREATE TABLE IF NOT EXISTS predictions (
            symbol TEXT NOT NULL, date TEXT NOT NULL, model TEXT NOT NULL,
            predicted TEXT, probability REAL, actual TEXT,
            PRIMARY KEY (symbol, date, model))""",
    # Investor's own trades + market context (Mirror Mode)
    "trades": """
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL, symbol TEXT NOT NULL,
            side TEXT CHECK (side IN ('BUY','SELL')),
            qty REAL, price REAL, reason TEXT, context_json TEXT, is_paper INTEGER DEFAULT 1)""",
    # Current holdings
    "portfolio": """
        CREATE TABLE IF NOT EXISTS portfolio (
            symbol TEXT PRIMARY KEY, qty REAL, avg_price REAL, updated_on TEXT)""",
}

INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_news_symbol_date ON news (symbol, date)",
    "CREATE INDEX IF NOT EXISTS idx_pred_date ON predictions (date)",
]


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Open a connection to data/db/stocksense.db, commit on success, always close."""
    conn = sqlite3.connect(get_path("db"))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> list[str]:
    """Create every table and index if missing. Safe to run repeatedly."""
    with get_connection() as conn:
        for ddl in SCHEMA.values():
            conn.execute(ddl)
        for idx in INDEXES:
            conn.execute(idx)
    tables = list_tables()
    log.info("Database ready at %s with tables: %s", get_path("db"), ", ".join(tables))
    return tables


def list_tables() -> list[str]:
    with get_connection() as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table' "
                            "AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
    return [r[0] for r in rows]


def write_df(df: pd.DataFrame, table: str, if_exists: str = "append") -> int:
    """Write a DataFrame to a table. Duplicate keys are ignored via INSERT OR IGNORE."""
    if df.empty:
        return 0
    cols = list(df.columns)
    placeholders = ",".join("?" * len(cols))
    sql = f"INSERT OR {'REPLACE' if if_exists == 'replace' else 'IGNORE'} INTO {table} " \
          f"({','.join(cols)}) VALUES ({placeholders})"
    with get_connection() as conn:
        cur = conn.executemany(sql, df.astype(object).where(df.notna(), None).values.tolist())
        return cur.rowcount


def read_sql(query: str, params: tuple | None = None) -> pd.DataFrame:
    """Run a SELECT and return a DataFrame (Module 4/5: pandas + databases)."""
    with get_connection() as conn:
        return pd.read_sql_query(query, conn, params=params)
