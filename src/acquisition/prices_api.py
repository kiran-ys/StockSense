"""Milestone 1.1 — Stock prices via Web API (Module 5: Interacting with Web APIs).

Uses Yahoo Finance (yfinance) to download daily OHLCV data for the watchlist,
stores it in SQLite (`prices`) and keeps raw copies in CSV/JSON/HDF5.
Run: python -m src.acquisition.prices_api
"""

from __future__ import annotations

import time

import pandas as pd
import yfinance as yf

from src.utils.db import write_df
from src.utils.helpers import load_config, ticker
from src.utils.logger import get_logger
from src.wrangling.storage import save_raw

log = get_logger(__name__)
COLS = ["symbol", "date", "open", "high", "low", "close", "volume"]


def fetch_ohlcv(yf_ticker: str, period: str, interval: str, retries: int = 3) -> pd.DataFrame:
    """Download OHLCV for one ticker and return a tidy DataFrame (date as YYYY-MM-DD)."""
    for attempt in range(1, retries + 1):
        try:
            raw = yf.Ticker(yf_ticker).history(period=period, interval=interval, auto_adjust=True)
            if raw.empty:
                raise ValueError("empty response")
            df = raw.reset_index().rename(columns=str.lower)
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            return df[["date", "open", "high", "low", "close", "volume"]]
        except Exception as exc:  # network/API errors must not crash the pipeline
            log.warning("%s attempt %d/%d failed: %s", yf_ticker, attempt, retries, exc)
            time.sleep(2 * attempt)
    return pd.DataFrame()


def collect_prices(symbols: list[str] | None = None) -> pd.DataFrame:
    """Fetch every watchlist stock, store in DB + raw files, return combined DataFrame."""
    cfg = load_config()
    symbols = symbols or cfg["market"]["watchlist"]
    frames = []
    for sym in symbols:
        df = fetch_ohlcv(ticker(sym), cfg["market"]["history_period"], cfg["market"]["interval"])
        if df.empty:
            log.error("No data for %s — skipped", sym)
            continue
        df.insert(0, "symbol", sym)
        frames.append(df[COLS])
        log.info("%s: %d rows (%s → %s)", sym, len(df), df.date.min(), df.date.max())
    if not frames:
        return pd.DataFrame(columns=COLS)
    prices = pd.concat(frames, ignore_index=True)
    write_df(prices, "prices", if_exists="replace")
    save_raw(prices, "prices", "prices_all")
    return prices


if __name__ == "__main__":
    collect_prices()
