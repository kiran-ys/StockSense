"""Phase 0 checks: config loads, DB schema exists, read/write round-trip works."""

import pandas as pd
import pytest

from src.utils.db import init_db, read_sql, write_df
from src.utils.helpers import load_config, ticker

EXPECTED = {"prices", "news", "global_indicators", "fundamentals", "trades", "portfolio", "job_runs"}


def test_config_loads():
    cfg = load_config()
    assert len(cfg["market"]["watchlist"]) >= 1
    assert cfg["labels"]["up_threshold"] > cfg["labels"]["down_threshold"]


def test_ticker_suffix():
    assert ticker("TCS") == "TCS.NS"


@pytest.mark.integration
def test_schema_created():
    assert EXPECTED.issubset(set(init_db()))


@pytest.mark.integration
def test_round_trip():
    init_db()
    df = pd.DataFrame(
        [{"symbol": "_TEST", "date": "2000-01-01", "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 100}]
    )
    write_df(df, "prices")
    out = read_sql("SELECT * FROM prices WHERE symbol = ?", ("_TEST",))
    assert out.loc[0, "close"] == 1.5
    from src.utils.db import execute

    execute("DELETE FROM prices WHERE symbol = '_TEST'")
