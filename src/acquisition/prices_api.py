"""Stage B.1/B.2 — Incremental, idempotent daily prices (Module 5: Web APIs).

For each symbol in the universe:
  1. Corporate actions (dividends, splits) are read from Yahoo and stored. A NEW action
     changes the adjusted history, so that symbol is fully re-downloaded.
  2. No history, or a gap longer than `ingest.max_gap_days_incremental` → full download.
     Otherwise only the missing days (+5 days overlap, upserted).
  3. Bars on non-trading days (e.g. a vendor bar on an NSE holiday) are dropped.
Then any expected trading day still missing is filled from the official NSE bhavcopy.
Re-running is safe: writes are upserts.
Run: python -m src.acquisition.prices_api [--full]
"""

from __future__ import annotations

import argparse
import time
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from src.acquisition.nse import fetch_bhavcopy, session_closed, trading_days
from src.utils.db import execute, read_sql, write_df
from src.utils.helpers import load_config, ticker
from src.utils.logger import get_logger
from src.wrangling.storage import save_raw

log = get_logger(__name__)
COLS = ["symbol", "date", "open", "high", "low", "close", "volume"]


def resolve(symbol: str) -> str:
    """Follow symbol changes (e.g. TATAMOTORS → TMPV after the 2025 demerger)."""
    m = read_sql("SELECT new_symbol FROM symbol_map WHERE old_symbol = :s", {"s": symbol})
    return m.new_symbol[0] if not m.empty else symbol


def universe() -> list[str]:
    from src.acquisition.universe import active_symbols

    syms = active_symbols() or load_config()["market"]["watchlist"]
    return sorted({resolve(s) for s in syms})


def fetch_ohlcv(
    yf_ticker: str, period: str | None = None, start: str | None = None, interval: str = "1d", retries: int = 3
) -> pd.DataFrame:
    """Download OHLCV for one ticker (date as YYYY-MM-DD). Empty frame if unavailable."""
    for attempt in range(1, retries + 1):
        try:
            kw = {"start": start} if start else {"period": period}
            raw = yf.Ticker(yf_ticker).history(interval=interval, auto_adjust=True, **kw)
            if raw.empty:
                raise ValueError("empty response")
            df = raw.reset_index().rename(columns=str.lower)
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            return df[["date", "open", "high", "low", "close", "volume"]]
        except Exception as exc:  # network/API errors must not crash the pipeline
            log.warning("%s attempt %d/%d failed: %s", yf_ticker, attempt, retries, exc)
            time.sleep(2 * attempt)
    return pd.DataFrame()


def sync_corporate_actions(symbol: str) -> bool:
    """Store dividends/splits; return True if an action we had not seen before appeared."""
    try:
        acts = yf.Ticker(ticker(symbol)).actions
    except Exception as exc:
        log.warning("%s: corporate actions unavailable (%s)", symbol, exc)
        return False
    if acts is None or acts.empty:
        return False
    rows = []
    for d, r in acts.iterrows():
        ds = pd.Timestamp(d).strftime("%Y-%m-%d")
        if r.get("Dividends", 0):
            rows.append({"symbol": symbol, "date": ds, "action": "dividend", "value": float(r["Dividends"])})
        if r.get("Stock Splits", 0):
            rows.append({"symbol": symbol, "date": ds, "action": "split", "value": float(r["Stock Splits"])})
    if not rows:
        return False
    known = read_sql("SELECT COUNT(*) n FROM corporate_actions WHERE symbol = :s", {"s": symbol}).n[0]
    new = write_df(pd.DataFrame(rows).assign(detected_on=date.today().isoformat()), "corporate_actions")
    return bool(known) and new > 0  # first sync seeds history; later inserts = new actions


def _last_date(symbol: str) -> str | None:
    return read_sql("SELECT MAX(date) d FROM prices WHERE symbol = :s", {"s": symbol}).d[0]


def _drop_non_trading(df: pd.DataFrame) -> pd.DataFrame:
    """Drop vendor bars on holidays, today's still-forming intraday bar, and bars without prices
    (the vendor sometimes returns volume with empty OHLC — the gap is then filled from bhavcopy)."""
    if df.empty:
        return df
    empty = df[["open", "high", "low", "close"]].isna().any(axis=1)
    if empty.any():
        log.warning("Dropped %d bars with empty prices: %s", int(empty.sum()), sorted(set(df.date[empty]))[:5])
        df = df[~empty]
    if df.empty:
        return df
    partial = ~df.date.map(session_closed)
    if partial.any():
        log.info(
            "Skipped %d partial bar(s) for %s (session not closed yet)",
            int(partial.sum()),
            sorted(set(df.date[partial])),
        )
        df = df[~partial]
    if df.empty:
        return df
    days = set(trading_days(df.date.min(), df.date.max()))
    bad = ~df.date.isin(days)
    if bad.any():
        log.info("Dropped %d bars on non-trading days: %s", int(bad.sum()), sorted(set(df.date[bad]))[:5])
    return df[~bad]


def update_symbol(symbol: str, full: bool = False) -> int:
    cfg = load_config()
    new_action = sync_corporate_actions(symbol)
    last = _last_date(symbol)
    gap = (date.today() - date.fromisoformat(last)).days if last else None
    if full or new_action or last is None or gap > cfg["ingest"]["max_gap_days_incremental"]:
        reason = (
            "full"
            if full
            else "new corporate action"
            if new_action
            else "no history"
            if last is None
            else f"gap {gap}d"
        )
        df = fetch_ohlcv(ticker(symbol), period=cfg["market"]["history_period"])
        if not df.empty:
            execute("DELETE FROM prices WHERE symbol = :s", {"s": symbol})  # adjusted history changed
        log.info("%s: full download (%s) → %d rows", symbol, reason, len(df))
    else:
        start = (date.fromisoformat(last) - timedelta(days=5)).isoformat()
        df = fetch_ohlcv(ticker(symbol), start=start)
    if df.empty:
        return 0
    df = _drop_non_trading(df.assign(symbol=symbol, source="yfinance"))
    write_df(df[[*COLS, "source"]], "prices", if_exists="replace")
    return len(df)


def fill_from_bhavcopy(symbols: list[str], lookback_days: int = 10) -> int:
    """Fill expected trading days that are still missing using NSE's official bhavcopy."""
    start = (date.today() - timedelta(days=lookback_days)).isoformat()
    filled = 0
    for d in [d for d in trading_days(start, date.today().isoformat()) if session_closed(d)]:
        have = set(read_sql("SELECT symbol FROM prices WHERE date = :d", {"d": d}).symbol)
        missing = [s for s in symbols if s not in have]
        if not missing:
            continue
        try:
            bc = fetch_bhavcopy(date.fromisoformat(d))
        except Exception as exc:
            log.warning("bhavcopy %s unavailable: %s", d, exc)
            continue
        from src.acquisition.quality import adjust_to_history

        hist = read_sql("SELECT symbol, date, close, volume FROM prices WHERE date >= :d", {"d": start})
        rows = adjust_to_history(bc[bc.symbol.isin(missing)], hist)
        if rows.empty:
            continue
        filled += write_df(rows[[*COLS, "source"]], "prices")
        log.info("bhavcopy %s: filled %d of %d missing symbols", d, len(rows), len(missing))
    return filled


def purge_invalid_bars() -> int:
    """Remove stored bars on non-trading days or for sessions not yet closed (e.g. left by V1)."""
    n = execute("DELETE FROM prices WHERE date IN (SELECT date FROM trading_calendar WHERE is_trading = 0)")
    today = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d")
    if not session_closed(today):
        n += execute("DELETE FROM prices WHERE date >= :d", {"d": today})
    if n:
        log.info("Purged %d invalid stored bars (holiday / unfinished session)", n)
    return n


def collect_prices(symbols: list[str] | None = None, full: bool = False) -> pd.DataFrame:
    symbols = symbols or universe()
    purge_invalid_bars()
    total = sum(update_symbol(s, full) for s in symbols)
    total += fill_from_bhavcopy(symbols)
    prices = read_sql("SELECT * FROM prices")
    save_raw(prices, "prices", "prices_all")
    log.info(
        "Prices: %d rows written this run; table now %d rows, %d symbols, latest %s",
        total,
        len(prices),
        prices.symbol.nunique(),
        prices.date.max(),
    )
    return prices


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    collect_prices(full=ap.parse_args().full)
