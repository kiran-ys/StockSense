"""Leakage regression tests (AUDIT_REPORT.md §4): nothing may use information from after its decision time."""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import pytest

from src.utils.db import execute, read_sql, write_df


def _panel(n_days: int = 300) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    return pd.DataFrame({"date": np.repeat(dates, 2), "symbol": ["A", "B"] * n_days})


# ---- feature selection / tuning period -----------------------------------------------------


def test_feature_selection_period_ends_before_holdout():
    from src.classification.split import holdout_split
    from src.preprocessing.feature_selection import train_part

    df = _panel()
    _, test = holdout_split(df)
    assert train_part(df).date.max() < test.date.min()


def test_walk_forward_months_seen_by_selection_are_flagged():
    from src.classification.evaluate import flag_selection_overlap

    wf = pd.DataFrame({"month": ["2026-06", "2026-07", "2026-08"], "macro_f1": [0.3, 0.3, 0.3]})
    out = flag_selection_overlap(wf, pd.Timestamp("2026-07-14"))
    # July is partly inside the selection period, so it is NOT clean
    assert out.seen_by_feature_selection.tolist() == [True, True, False]
    out = flag_selection_overlap(wf, pd.Timestamp("2026-07-01"))
    assert out.seen_by_feature_selection.tolist() == [True, False, False]


@pytest.mark.integration
def test_published_walk_forward_table_carries_the_flag():
    from src.utils.helpers import get_path

    p = get_path("tables") / "walk_forward.csv"
    if not p.exists():
        pytest.skip("no walk-forward table yet")
    wf = pd.read_csv(p)
    assert "seen_by_feature_selection" in wf.columns


# ---- calibration is measured out of sample ------------------------------------------------


def test_calibration_error_is_measured_on_later_months_only():
    """If the check half were in-sample, a regime flip in it could not show up as a large ECE."""
    from src.research.registry import calibrate

    rng = np.random.default_rng(1)
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    score = rng.uniform(0, 1, len(dates))
    first = dates < pd.Timestamp("2025-07-01")
    y = np.where(first, rng.uniform(0, 1, len(dates)) < score, rng.uniform(0, 1, len(dates)) > score)
    _, report, _ = calibrate(pd.DataFrame({"date": dates, "score": score, "y": y.astype(int)}))
    assert report["check_rows"] == int((~first).sum())
    assert report["ece_calibrated"] > 0.2  # the flip in the later half is visible → not fit on it


# ---- signal timing: next-day targets, pending outcomes, late signals -----------------------


def test_journal_target_is_the_next_trading_day_never_the_same_day():
    from src.investor.journal import _next_trading_day

    execute("DELETE FROM trading_calendar")
    cal = pd.DataFrame({"date": pd.date_range("2026-01-05", "2026-01-16").strftime("%Y-%m-%d")})
    cal["is_trading"] = [
        int(pd.Timestamp(d).weekday() < 5 and d != "2026-01-12") for d in cal.date
    ]  # Mon 12th: holiday
    write_df(cal, "trading_calendar")
    assert _next_trading_day("2026-01-05") == "2026-01-06"
    assert _next_trading_day("2026-01-09") == "2026-01-13"  # Fri → skips weekend and the Monday holiday


def _seed_prices(days):
    for t in ("signals", "prices", "global_indicators"):
        execute(f"DELETE FROM {t}")
    write_df(
        pd.DataFrame(
            [
                {"symbol": "AAA", "date": d, "open": 100, "high": 100, "low": 100, "close": 100.0, "volume": 1}
                for d in days
            ]
        ),
        "prices",
    )
    write_df(
        pd.DataFrame([{"ticker": "^NSEI", "name": "nifty50", "date": d, "close": 100.0} for d in days]),
        "global_indicators",
    )


def test_outcomes_stay_pending_until_the_horizon_has_passed():
    from src.investor.journal import fill_outcomes

    days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    _seed_prices(days)
    write_df(
        pd.DataFrame(
            [
                {
                    "as_of_date": "2026-01-07",
                    "target_date": "2026-01-08",
                    "symbol": "AAA",
                    "model_name": "m",
                    "model_version": "v",
                    "horizon": 1,
                    "p_beat": 0.6,
                },  # latest day: next close unknown
                {
                    "as_of_date": "2026-01-05",
                    "target_date": "2026-01-06",
                    "symbol": "AAA",
                    "model_name": "m",
                    "model_version": "v",
                    "horizon": 5,
                    "p_beat": 0.6,
                },  # 5-day horizon not finished
            ]
        ),
        "signals",
    )
    assert fill_outcomes() == 0
    r = read_sql("SELECT actual_ret, actual_excess, beat, outcome_filled_at FROM signals")
    assert r.isna().all().all(), "no outcome field may be filled before the horizon ends"


@pytest.mark.parametrize("tz", ["UTC", "Asia/Kolkata", "America/New_York"])
def test_late_signal_cutoff_is_0915_ist_whatever_the_server_timezone(tz, monkeypatch):
    from src.investor.paper import live_signals

    monkeypatch.setenv("TZ", tz)
    time.tzset()
    try:
        execute("DELETE FROM signals")
        base = {"target_date": "2026-01-06", "model_name": "m", "model_version": "v", "horizon": 1, "p_beat": 0.6}
        write_df(
            pd.DataFrame(
                [
                    {
                        **base,
                        "as_of_date": "2026-01-05",
                        "symbol": "EARLY",
                        "generated_at": pd.Timestamp("2026-01-06 03:44:00"),
                    },
                    {
                        **base,
                        "as_of_date": "2026-01-05",
                        "symbol": "LATE",
                        "generated_at": pd.Timestamp("2026-01-06 03:46:00"),
                    },
                ]
            ),
            "signals",
        )  # generated_at is stored in UTC: 03:44 UTC = 09:14 IST, 03:46 UTC = 09:16 IST
        s = live_signals().set_index("symbol")
        assert bool(s.loc["EARLY", "is_live"]) is True
        assert bool(s.loc["LATE", "is_live"]) is False
    finally:
        os.environ.pop("TZ", None)
        time.tzset()
