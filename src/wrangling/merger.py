"""Milestone 2.2 — Build the master DataFrame (Module 4: combining data).

One row per (symbol, trading date) with:
  • OHLCV prices
  • news aggregated per trading day (count + headlines joined)
  • global indicators (wide format)

Time-alignment rules (avoid look-ahead / data leakage):
  • News published on a weekend/holiday is assigned to the NEXT trading day
    (that is the first session where the market can react to it).
  • US markets and crude close after Indian markets, so for Indian date t we
    use their close from the last session strictly BEFORE t.
  • Indian indices (Nifty, VIX) and USD/INR use the same day t.
"""
from __future__ import annotations

import pandas as pd

from src.utils.db import get_connection
from src.utils.helpers import get_path
from src.utils.logger import get_logger
from src.wrangling.loaders import load_table

log = get_logger(__name__)
US_SESSION = {"sp500", "nasdaq", "crude_oil"}   # close after NSE → use previous day


def align_news_to_trading_days(news: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Map every news date to the first trading day on or after it."""
    days = pd.DataFrame({"trade_date": trading_days.sort_values().unique()})
    n = news.sort_values("date")
    aligned = pd.merge_asof(n, days, left_on="date", right_on="trade_date", direction="forward")
    return aligned.dropna(subset=["trade_date"])


def aggregate_news(news: pd.DataFrame) -> pd.DataFrame:
    """Daily news per (symbol, trade_date): headline count + all headlines joined by ' || '."""
    return (news.groupby(["symbol", "trade_date"])
                .agg(news_count=("headline", "size"),
                     headlines=("headline", lambda h: " || ".join(h)))
                .reset_index()
                .rename(columns={"trade_date": "date"}))


def global_wide(glob: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Pivot global indicators to one column each and align them to NSE trading days."""
    wide = glob.pivot_table(index="date", columns="name", values="close").sort_index()
    base = pd.DataFrame({"date": pd.DatetimeIndex(trading_days).unique().sort_values()})
    out = base.copy()
    for col in wide.columns:
        s = wide[[col]].dropna().reset_index()
        merged = pd.merge_asof(base, s, on="date", direction="backward",
                               allow_exact_matches=col not in US_SESSION)
        out[col] = merged[col].values
    return out


def build_master(source: str = "sql", save: bool = True) -> pd.DataFrame:
    prices = load_table("prices", source)
    news = load_table("news", source)
    glob = load_table("global_indicators", source)
    trading_days = pd.DatetimeIndex(prices["date"].unique())

    daily_news = aggregate_news(align_news_to_trading_days(news, trading_days))
    master = (prices.merge(daily_news, on=["symbol", "date"], how="left")
                    .merge(global_wide(glob, trading_days), on="date", how="left")
                    .sort_values(["symbol", "date"])
                    .reset_index(drop=True))
    master["news_count"] = master["news_count"].fillna(0).astype(int)
    master["headlines"] = master["headlines"].fillna("")
    log.info("Master DataFrame: %d rows × %d cols, %d stocks, %.1f%% days with news",
             *master.shape, master.symbol.nunique(), 100 * (master.news_count > 0).mean())
    if save:
        save_master(master)
    return master


def save_master(master: pd.DataFrame) -> None:
    out = get_path("processed")
    out.mkdir(parents=True, exist_ok=True)
    m = master.assign(date=master["date"].dt.strftime("%Y-%m-%d"))
    m.to_csv(out / "master.csv", index=False)
    m.to_hdf(out / "master.h5", key="master", mode="w", format="table",
             min_itemsize={"headlines": 20000})
    with get_connection() as conn:
        m.to_sql("master", conn, if_exists="replace", index=False)
    log.info("Saved master to processed/master.csv, master.h5 and DB table 'master'")


if __name__ == "__main__":
    print(build_master().head())
