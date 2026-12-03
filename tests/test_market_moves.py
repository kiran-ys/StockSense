"""Market Mood: each instrument's change uses its own last two closes (no +0.00% from ffill)."""

import pandas as pd

from src.investor.market import latest_moves


def _g(rows):
    return pd.DataFrame(rows, columns=["date", "name", "close"]).assign(date=lambda d: pd.to_datetime(d.date))


def test_missing_us_day_does_not_show_zero():
    g = _g(
        [
            ("2026-11-30", "nifty50", 100.0),
            ("2026-12-01", "nifty50", 101.0),
            ("2026-12-02", "nifty50", 99.0),
            ("2026-11-30", "sp500", 200.0),
            ("2026-12-01", "sp500", 210.0),  # no 2 Dec row yet
        ]
    )
    m = latest_moves(g)
    assert round(m.loc["sp500", "change_pct"], 6) == 5.0
    assert m.loc["sp500", "as_of"] == pd.Timestamp("2026-12-01")
    assert bool(m.loc["sp500", "behind"]) is True
    assert round(m.loc["nifty50", "change_pct"], 4) == round((99 / 101 - 1) * 100, 4)
    assert bool(m.loc["nifty50", "behind"]) is False


def test_single_observation_has_no_change():
    m = latest_moves(_g([("2026-12-02", "crude_oil", 80.0)]))
    assert pd.isna(m.loc["crude_oil", "change_pct"])


def test_nan_close_is_skipped():
    g = _g([("2026-12-01", "nasdaq", 10.0), ("2026-12-02", "nasdaq", 11.0), ("2026-12-03", "nasdaq", None)])
    m = latest_moves(g)
    assert m.loc["nasdaq", "as_of"] == pd.Timestamp("2026-12-02")
    assert round(m.loc["nasdaq", "change_pct"], 6) == 10.0
