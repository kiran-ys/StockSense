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
    Column("source", String(16), server_default="yfinance"),  # yfinance / bhavcopy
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
    # Stage F: broker imports
    Column("source", String(32)),  # manual / SAMPLE / zerodha / groww / generic
    Column("external_id", String(64)),  # broker trade id → re-imports never duplicate
    UniqueConstraint("source", "external_id", name="uq_trade_source_external_id"),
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

# ---- Stage B: reliable daily data -------------------------------------------------------
trading_calendar = Table(
    "trading_calendar",
    metadata,
    Column("date", String(10), primary_key=True),
    Column("is_trading", Integer, nullable=False),  # 1 trading day, 0 holiday/weekend
    Column("description", String(200)),
    Column("source", String(32)),  # nse_holiday_api / weekend / derived
)

universe_membership = Table(
    "universe_membership",
    metadata,
    Column("index_name", String(32), primary_key=True),  # NIFTY50, WATCHLIST …
    Column("symbol", String(32), primary_key=True),
    Column("from_date", String(10), primary_key=True),  # first date seen as a member
    Column("to_date", String(10)),  # NULL = still a member
    Column("company", String(200)),
    Column("industry", String(100)),
    Column("isin", String(16)),
)

corporate_actions = Table(
    "corporate_actions",
    metadata,
    Column("symbol", String(32), primary_key=True),
    Column("date", String(10), primary_key=True),
    Column("action", String(16), primary_key=True),  # dividend / split
    Column("value", Float),
    Column("detected_on", String(10)),
)

symbol_map = Table(
    "symbol_map",
    metadata,
    Column("old_symbol", String(32), primary_key=True),
    Column("new_symbol", String(32), nullable=False),
    Column("effective_date", String(10)),
    Column("note", Text),
)

dq_results = Table(
    "dq_results",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    Column("check_name", String(64), nullable=False),
    Column("table_name", String(64)),
    Column("severity", String(8), nullable=False),  # error blocks downstream; warn only logs
    Column("status", String(8), nullable=False),  # pass / fail
    Column("n_issues", Integer),
    Column("detail", Text),
)

# ---- Stage C: model registry -------------------------------------------------------------
model_registry = Table(
    "model_registry",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("name", String(64), nullable=False),
    Column("horizon", Integer, nullable=False),
    Column("version", String(32), nullable=False),  # YYYYmmdd_HHMMSS
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    Column("train_start", String(10)),
    Column("train_end", String(10)),
    Column("n_train", Integer),
    Column("features", Text),  # JSON list
    Column("metrics", Text),  # JSON walk-forward summary
    Column("path", Text),  # models/<name>_h<h>/<version>/
    Column("status", String(16), nullable=False),  # champion / challenger / rejected / retired
    Column("reason", Text),
    UniqueConstraint("name", "horizon", "version", name="uq_model_version"),
)

# ---- Stage E: frozen signals (signal journal) + delivered messages -----------------------
signals = Table(
    "signals",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("generated_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    Column("as_of_date", String(10), nullable=False),  # last close used
    Column("target_date", String(10)),  # first trading day the call is about
    Column("symbol", String(32), nullable=False),
    Column("model_name", String(64)),
    Column("model_version", String(32)),
    Column("horizon", Integer),
    Column("score", Float),
    Column("p_beat", Float),
    Column("score_pct", Float),
    Column("rank", Integer),
    Column("strength", String(16)),
    Column("up_rules", Integer),
    Column("down_rules", Integer),
    Column("twin_up", Integer),
    Column("twin_flat", Integer),
    Column("twin_down", Integer),
    Column("twin_median", Float),
    Column("sentiment", Float),
    Column("news_count", Integer),
    Column("close", Float),
    Column("alert_eligible", Integer, server_default="0"),
    # outcome — filled once, after the horizon has passed; never changes the call itself
    Column("actual_ret", Float),
    Column("actual_excess", Float),
    Column("beat", Integer),
    Column("outcome_filled_at", DateTime(timezone=True)),
    UniqueConstraint("as_of_date", "symbol", "model_version", name="uq_signal_day_symbol_model"),
)

deliveries = Table(
    "deliveries",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("sent_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    Column("as_of_date", String(10)),
    Column("channel", String(16), nullable=False),  # telegram / email / file
    Column("kind", String(16), nullable=False),  # brief / alert
    Column("status", String(16), nullable=False),  # sent / dry_run / failed
    Column("text", Text),
    Column("error", Text),
    UniqueConstraint("as_of_date", "channel", "kind", name="uq_delivery_once_per_day"),
)

CORE_TABLES = [t.name for t in metadata.sorted_tables]
DERIVED_TABLES = ["master", "features", "categorical", "rules", "predictions"]
