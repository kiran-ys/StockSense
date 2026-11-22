"""Core schema (Stage A.3) — SQLAlchemy Core tables, versioned with Alembic.

Two kinds of tables:
  • CORE (here, migrated by Alembic): raw data and user data that must never be
    lost or silently reshaped — prices, news, global_indicators, fundamentals,
    trades, portfolio, job_runs.
  • DERIVED (written by the pipeline with pandas, rebuilt every run):
    master, features, categorical, rules, predictions. They can always be
    regenerated from CORE tables, so they are not migrated.
"""

from __future__ import annotations

from sqlalchemy import Column, DateTime, Float, Integer, MetaData, String, Table, Text, UniqueConstraint, func

metadata = MetaData()

prices = Table(
    "prices",
    metadata,
    Column("symbol", String(32), primary_key=True),
    Column("date", String(10), primary_key=True),  # ISO YYYY-MM-DD (exchange date)
    Column("open", Float),
    Column("high", Float),
    Column("low", Float),
    Column("close", Float),
    Column("volume", Float),
)

news = Table(
    "news",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("symbol", String(32), nullable=False, index=True),
    Column("date", String(10), nullable=False, index=True),
    Column("published_at", String(40)),
    Column("source", String(200)),
    Column("headline", Text, nullable=False),
    Column("url", Text),
    Column("sentiment", Float),
    Column("surprise", Float),
    UniqueConstraint("symbol", "headline", name="uq_news_symbol_headline"),
)

global_indicators = Table(
    "global_indicators",
    metadata,
    Column("ticker", String(32), primary_key=True),
    Column("date", String(10), primary_key=True),
    Column("name", String(64)),
    Column("close", Float),
)

fundamentals = Table(
    "fundamentals",
    metadata,
    Column("symbol", String(32), primary_key=True),
    Column("as_of", String(10), primary_key=True),
    Column("pe", Float),
    Column("roe", Float),
    Column("debt_to_equity", Float),
    Column("market_cap", Float),
    Column("sector", String(64)),
)

trades = Table(
    "trades",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("date", String(10), nullable=False),
    Column("symbol", String(32), nullable=False),
    Column("side", String(4), nullable=False),  # BUY / SELL
    Column("qty", Float),
    Column("price", Float),
    Column("reason", Text),
    Column("context_json", Text),
    Column("is_paper", Integer, server_default="1"),
)

portfolio = Table(
    "portfolio",
    metadata,
    Column("symbol", String(32), primary_key=True),
    Column("qty", Float),
    Column("avg_price", Float),
    Column("updated_on", String(10)),
)

job_runs = Table(
    "job_runs",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("job", String(64), nullable=False, index=True),
    Column("started_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    Column("finished_at", DateTime(timezone=True)),
    Column("status", String(16), nullable=False),  # running / success / failed
    Column("rows", Integer),
    Column("attempts", Integer, server_default="1"),
    Column("error", Text),
)

CORE_TABLES = [t.name for t in metadata.sorted_tables]
DERIVED_TABLES = ["master", "features", "categorical", "rules", "predictions"]
