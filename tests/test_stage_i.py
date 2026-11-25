"""Stage I checks: pre-registered variant selection rules and Ripple Effect binning."""

import pandas as pd

from src.backtest.variants import conviction_top1, hold_while_top10, weekly_top3
from src.novel.ripple_effect import _bin


def _oos():
    d = pd.bdate_range("2026-01-05", periods=6)  # Mon..Fri, Mon
    rows = []
    for i, day in enumerate(d):
        for j, s in enumerate("ABCDEFGHIJKL"):
            rows.append({"date": day, "symbol": s, "score": (12 - j) / 12 if i != 2 else (j + 1) / 12})
    o = pd.DataFrame(rows)
    o["pct"] = o.score.rank(pct=True)
    o["rank"] = o.groupby("date").score.rank(ascending=False, method="first")
    return o


def test_hold_while_top10_keeps_positions_inside_band():
    sel = hold_while_top10(_oos(), k=3, keep=10)
    by_day = sel.groupby("date").symbol.apply(list).tolist()
    assert by_day[0] == ["A", "B", "C"]
    # day 3 reverses the ranking: A, B, C drop to ranks 12, 11, 10 → A and B leave, C is kept
    assert "C" in by_day[2] and "A" not in by_day[2] and len(by_day[2]) == 3


def test_weekly_trades_only_on_first_day_of_week():
    sel = weekly_top3(_oos())
    assert sorted(sel.date.dt.day_name().unique()) == ["Monday"] and sel.date.nunique() == 2


def test_conviction_requires_top_percentile():
    o = _oos()
    assert set(conviction_top1(o).symbol) <= {"A", "L"}
    o["pct"] = 0.5
    assert conviction_top1(o).empty


def test_ripple_bins():
    assert _bin(pd.Series([-2.0, 0.0, 2.0]), -0.7, 0.7, ("Down", "Flat", "Up")).tolist() == ["Down", "Flat", "Up"]
