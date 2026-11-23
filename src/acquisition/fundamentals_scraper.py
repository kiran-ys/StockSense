"""Milestone 1.4 — Basic fundamentals snapshot (Module 5: Web APIs + Excel files).

Pulls P/E, ROE, debt-to-equity, market cap and sector for each watchlist stock
from the Yahoo Finance quote API, stores a dated snapshot in SQLite and writes
an Excel workbook (then reads it back to demonstrate reading Excel files).
Run: python -m src.acquisition.fundamentals_scraper
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import yfinance as yf

from src.utils.db import write_df
from src.utils.helpers import get_path, ticker
from src.utils.logger import get_logger

log = get_logger(__name__)


def _pct(v):
    return round(v * 100, 2) if isinstance(v, (int, float)) else None


def collect_fundamentals(symbols: list[str] | None = None) -> pd.DataFrame:
    from src.acquisition.prices_api import universe

    symbols = symbols or universe()
    today = date.today().isoformat()
    rows = []
    for sym in symbols:
        try:
            info = yf.Ticker(ticker(sym)).info
        except Exception as exc:
            log.warning("%s fundamentals failed: %s", sym, exc)
            continue
        rows.append(
            {
                "symbol": sym,
                "as_of": today,
                "pe": info.get("trailingPE"),
                "roe": _pct(info.get("returnOnEquity")),
                "debt_to_equity": info.get("debtToEquity"),
                "market_cap": info.get("marketCap"),
                "sector": info.get("sector"),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    write_df(df, "fundamentals", if_exists="replace")
    xlsx = get_path("raw") / "fundamentals" / f"fundamentals_{today}.xlsx"
    xlsx.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(xlsx, index=False, sheet_name="fundamentals")
    check = pd.read_excel(xlsx, sheet_name="fundamentals")  # Module 5: reading Excel
    log.info("Fundamentals for %d stocks saved to %s (read back %d rows)", len(df), xlsx.name, len(check))
    return df


if __name__ == "__main__":
    print(collect_fundamentals().to_string(index=False))
