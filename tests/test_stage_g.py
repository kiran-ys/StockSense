"""Stage G checks on an isolated database: live-signal rule, paper portfolio, review logic."""

import pandas as pd
import pytest

from src.investor.paper import live_signals, paper_portfolio, review, wilson_lower
from src.utils.db import execute, write_df


def _seed(generated_at: str):
    for t in ("signals", "prices", "global_indicators"):
        execute(f"DELETE FROM {t}")
    days = pd.bdate_range("2026-01-05", periods=5).strftime("%Y-%m-%d")
    write_df(
        pd.DataFrame(
            [
                {"symbol": s, "date": d, "open": 100.0 + i, "high": 101, "low": 99, "close": 100.0 + i, "volume": 10}
                for s in ("AAA", "BBB")
                for i, d in enumerate(days)
            ]
        ),
        "prices",
    )
    write_df(
        pd.DataFrame([{"ticker": "^NSEI", "name": "nifty50", "date": d, "close": 100.0} for d in days]),
        "global_indicators",
    )
    write_df(
        pd.DataFrame(
            [
                {
                    "as_of_date": days[0],
                    "target_date": days[1],
                    "symbol": "AAA",
                    "model_name": "nb",
                    "model_version": "v1",
                    "horizon": 1,
                    "rank": 1,
                    "score_pct": 0.9,
                    "p_beat": 0.6,
                }
            ]
        ),
        "signals",
    )
    execute("UPDATE signals SET generated_at = :g", {"g": generated_at})
    return days


def test_live_only_if_generated_before_target_open():
    _seed("2026-01-05 13:00:00")  # evening of as_of day (UTC) → before 6 Jan 09:15 IST
    assert live_signals().is_live.all()
    _seed("2026-01-06 05:00:00")  # 10:30 IST on the target day → too late
    assert not live_signals().is_live.any()


def test_paper_portfolio_trades_live_signals_with_next_open():
    days = _seed("2026-01-05 13:00:00")
    pp = paper_portfolio(k=1)
    assert pp["live_days"] == 1
    t = pp["gross"].trades.iloc[0]
    assert str(t.entry_date.date()) == days[1] and str(t.exit_date.date()) == days[2]
    assert t.ret_pct == pytest.approx((102 / 101 - 1) * 100)
    assert pp["net"].equity.iloc[-1] < pp["gross"].equity.iloc[-1]  # costs applied


def test_review_not_yet_before_minimum_days():
    _seed("2026-01-05 13:00:00")
    assert review()["decision"] == "NOT YET"


def test_wilson_lower_bound():
    assert wilson_lower(60, 100) == pytest.approx(0.502, abs=0.002)  # 60% of 100 barely clears 50%
    assert wilson_lower(30, 50) < 0.5 and wilson_lower(0, 0) == 0
