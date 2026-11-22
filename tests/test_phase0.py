"""Phase 0 checks: config loads, DB schema exists, read/write round-trip works."""
import pandas as pd

from src.utils.db import init_db, read_sql, write_df
from src.utils.helpers import load_config, ticker

EXPECTED = {"prices", "news", "global_indicators", "fundamentals", "features",
            "rules", "predictions", "trades", "portfolio"}


def test_config_loads():
    cfg = load_config()
    assert len(cfg["market"]["watchlist"]) >= 1
    assert cfg["labels"]["up_threshold"] > cfg["labels"]["down_threshold"]


def test_ticker_suffix():
    assert ticker("TCS") == "TCS.NS"


def test_schema_created():
    assert EXPECTED.issubset(set(init_db()))


def test_round_trip():
    df = pd.DataFrame([{"symbol": "_TEST", "date": "2000-01-01", "open": 1.0,
                        "high": 2.0, "low": 0.5, "close": 1.5, "volume": 100}])
    write_df(df, "prices")
    out = read_sql("SELECT * FROM prices WHERE symbol = ?", ("_TEST",))
    assert out.loc[0, "close"] == 1.5
    from src.utils.db import get_connection
    with get_connection() as c:
        c.execute("DELETE FROM prices WHERE symbol = '_TEST'")
