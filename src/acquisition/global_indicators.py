"""Milestone 1.3 — Global market indicators via Web API (Module 5).

Nifty 50, India VIX, S&P 500, NASDAQ, USD/INR and crude oil are used later as
features (Indian stocks react to overnight US moves, currency and oil).
Run: python -m src.acquisition.global_indicators
"""

from __future__ import annotations

import pandas as pd

from src.acquisition.nse import session_closed
from src.acquisition.prices_api import fetch_ohlcv
from src.utils.db import write_df
from src.utils.helpers import load_config
from src.utils.logger import get_logger
from src.wrangling.storage import save_raw

log = get_logger(__name__)


def collect_global() -> pd.DataFrame:
    cfg = load_config()
    frames = []
    for tkr, name in cfg["global_indicators"].items():
        df = fetch_ohlcv(tkr, period=cfg["market"]["history_period"], interval=cfg["market"]["interval"])
        df = df[df.date.map(session_closed)]  # no still-forming bar for today
        if df.empty:
            log.error("No data for %s (%s)", tkr, name)
            continue
        frames.append(pd.DataFrame({"ticker": tkr, "name": name, "date": df["date"], "close": df["close"]}))
        log.info("%s (%s): %d rows", tkr, name, len(df))
    if not frames:
        return pd.DataFrame(columns=["ticker", "name", "date", "close"])
    out = pd.concat(frames, ignore_index=True)
    write_df(out, "global_indicators", if_exists="replace")
    save_raw(out, "global", "global_indicators")
    return out


if __name__ == "__main__":
    collect_global()
