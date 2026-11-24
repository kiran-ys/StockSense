"""Stage B checks (offline; run on SQLite locally and PostgreSQL in CI)."""

import pandas as pd

from src.acquisition.nse import build_calendar, session_closed
from src.acquisition.quality import adjust_to_history, check_price_jumps, missing_days
from src.acquisition.universe import members_on, sync_index
from src.utils.db import execute, write_df


def teardown_function():
    execute("DELETE FROM universe_membership WHERE index_name = '_TEST'")
    execute("DELETE FROM prices WHERE symbol IN ('_T1', '_T2', '_T3', '_TNIFTY')")
    execute("DELETE FROM global_indicators WHERE ticker = '_TNIFTY'")
    execute("DELETE FROM corporate_actions WHERE symbol IN ('_T1', '_T2', '_T3', '_TNIFTY')")


def test_calendar_holidays_weekends_and_special_sessions():
    write_df(
        pd.DataFrame([{"ticker": "_TNIFTY", "name": "nifty50", "date": "2025-02-01", "close": 1.0}]),
        "global_indicators",
    )
    hol = pd.DataFrame([{"date": "2026-01-26", "description": "Republic Day"}])
    cal = build_calendar("2025-01-31", "2025-02-03", None).set_index("date")
    assert cal.loc["2025-02-01", "is_trading"] == 1  # Budget-day Saturday session (has a Nifty bar)
    assert cal.loc["2025-02-02", "is_trading"] == 0  # ordinary Sunday
    cal26 = build_calendar("2026-01-24", "2026-01-27", hol).set_index("date")
    assert cal26.loc["2026-01-26", "is_trading"] == 0 and cal26.loc["2026-01-27", "is_trading"] == 1


def test_session_closed():
    assert session_closed("2000-01-03")
    assert not session_closed("2999-01-01")


def test_point_in_time_membership():
    m1 = pd.DataFrame({"symbol": ["AAA", "BBB"], "company": None, "industry": None, "isin": None})
    sync_index("_TEST", m1, today="2026-01-01")
    m2 = pd.DataFrame({"symbol": ["AAA", "CCC"], "company": None, "industry": None, "isin": None})
    r = sync_index("_TEST", m2, today="2026-06-01")
    assert r["added"] == ["CCC"] and r["removed"] == ["BBB"]
    assert members_on("2026-03-01", ["_TEST"]) == ["AAA", "BBB"]  # BBB was a member then
    assert members_on("2026-07-01", ["_TEST"]) == ["AAA", "CCC"]  # no look-ahead, no survivorship


def test_bhavcopy_scaled_onto_adjusted_history():
    # Stored history is adjusted for a later 1:1 bonus (prices halved, volume doubled).
    hist = pd.DataFrame([{"symbol": "_T1", "date": "2025-03-17", "close": 500.0, "volume": 2000}])
    raw = pd.DataFrame(
        [
            {
                "symbol": "_T1",
                "date": "2025-03-18",
                "open": 990.0,
                "high": 1030.0,
                "low": 980.0,
                "close": 1020.0,
                "volume": 1000,
                "prev_close": 1000.0,
            }
        ]
    )
    out = adjust_to_history(raw, hist).iloc[0]
    assert out.close == 510.0 and out.volume == 2000 and out.source == "bhavcopy_adj"


def test_unexplained_jump_flagged_but_split_accepted():
    p = pd.DataFrame(
        {
            "symbol": ["_T2"] * 3,
            "date": ["2026-01-01", "2026-01-02", "2026-01-05"],
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": [100.0, 50.0, 51.0],
            "volume": 10,
        }
    )
    ok, n, _ = check_price_jumps(p)
    assert not ok and n == 1 and check_price_jumps.symbols == ["_T2"]
    write_df(
        pd.DataFrame([{"symbol": "_T2", "date": "2026-01-02", "action": "split", "value": 2.0}]), "corporate_actions"
    )
    ok, n, _ = check_price_jumps(p)
    assert ok and n == 0


def test_missing_days_detected():
    from datetime import date, timedelta

    days = [(date.today() - timedelta(days=k)).isoformat() for k in range(20, 0, -1)]
    write_df(
        pd.DataFrame({"date": days, "is_trading": 1, "description": None, "source": "test"}),
        "trading_calendar",
        if_exists="replace",
    )
    p = pd.DataFrame({"symbol": "_T3", "date": days[::2]})  # every other day missing
    m = missing_days(p)
    assert len(m[m.symbol == "_T3"]) == len(days[1::2])
    execute("DELETE FROM trading_calendar WHERE source = 'test'")


def test_empty_price_bars_are_caught():
    from src.acquisition.quality import check_null_prices

    p = pd.DataFrame(
        {
            "symbol": ["_T1", "_T2"],
            "date": ["2026-11-23"] * 2,
            "open": [1.0, None],
            "high": [1.0, None],
            "low": [1.0, None],
            "close": [1.0, None],
            "volume": [10, 792417],
        }
    )
    ok, n, _ = check_null_prices(p)
    assert not ok and n == 1  # NaN comparisons are False, so the OHLC check alone missed this
