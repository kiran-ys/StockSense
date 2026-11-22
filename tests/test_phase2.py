"""Phase 2 checks: loaders agree across formats, news alignment, no look-ahead in global data."""

import pandas as pd
import pytest

from src.wrangling.loaders import load_table
from src.wrangling.merger import align_news_to_trading_days, build_master, global_wide

pytestmark = pytest.mark.integration  # needs downloaded data + pipeline outputs


def test_formats_agree():
    shapes = {s: load_table("prices", s).shape for s in ("sql", "csv", "json", "h5")}
    assert len(set(shapes.values())) == 1


def test_weekend_news_moves_to_next_trading_day():
    days = pd.DatetimeIndex(["2026-11-20", "2026-11-23"])  # Fri, Mon
    news = pd.DataFrame({"symbol": ["TCS"], "headline": ["x"], "date": pd.to_datetime(["2026-11-22"])})  # Sunday
    out = align_news_to_trading_days(news, days)
    assert out.trade_date.iloc[0] == pd.Timestamp("2026-11-23")


def test_us_markets_use_previous_session():
    glob = pd.DataFrame(
        {
            "name": ["sp500", "sp500", "nifty50", "nifty50"],
            "date": pd.to_datetime(["2026-11-19", "2026-11-20"] * 2),
            "close": [100, 200, 10, 20],
        }
    )
    out = global_wide(glob, pd.DatetimeIndex(["2026-11-20"]))
    assert out.sp500.iloc[0] == 100  # US close of 20th not known at NSE close on 20th
    assert out.nifty50.iloc[0] == 20  # Indian index: same day


def test_master_one_row_per_symbol_date():
    m = build_master(save=False)
    assert not m.duplicated(["symbol", "date"]).any()
    assert len(m) == len(load_table("prices"))
