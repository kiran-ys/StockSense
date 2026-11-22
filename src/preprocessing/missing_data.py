"""Milestone 3.1b — Missing data handling (Module 1).

Strategies, each chosen for a reason (explain in the report):
  • Global indicators: forward-fill within time (holidays in US/India differ;
    last known value is the correct information at that time). Never back-fill
    because that would use future values.
  • Sentiment on no-news days: fill 0 (neutral) AND keep a `has_news` flag so the
    model can distinguish "neutral news" from "no news".
  • Rows still missing values (warm-up period of moving averages): dropped.
"""

from __future__ import annotations

import pandas as pd

from src.utils.logger import get_logger

log = get_logger(__name__)


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and % of missing values per column (for the report)."""
    r = pd.DataFrame({"missing": df.isna().sum(), "pct": df.isna().mean().mul(100).round(2)})
    return r[r.missing > 0].sort_values("missing", ascending=False)


def fill_global(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.sort_values(["symbol", "date"]).copy()
    df[cols] = df.groupby("symbol")[cols].ffill()
    return df


def fill_sentiment(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    df["has_news"] = (df["news_count"] > 0).astype(int)
    df[cols] = df[cols].fillna(0.0)
    return df


def drop_incomplete(df: pd.DataFrame, required: list[str]) -> pd.DataFrame:
    before = len(df)
    out = df.dropna(subset=required)
    log.info("Dropped %d incomplete rows (indicator warm-up / no next-day label)", before - len(out))
    return out
