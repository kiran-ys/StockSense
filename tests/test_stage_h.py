"""Stage H checks: alert cooldown, watchdog rules, container scheduler timing."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from scripts.scheduler import DAILY_AT, due
from src.utils.db import execute, write_df

IST = ZoneInfo("Asia/Kolkata")


def test_scheduler_runs_once_per_weekday_after_time():
    wed_1840 = datetime(2026, 11, 25, 18, 40, tzinfo=IST)
    wed_1850 = datetime(2026, 11, 25, 18, 50, tzinfo=IST)
    sat_1900 = datetime(2026, 11, 28, 19, 0, tzinfo=IST)
    assert not due(wed_1840, DAILY_AT, None)
    assert due(wed_1850, DAILY_AT, None)
    assert not due(wed_1850, DAILY_AT, "2026-11-25")  # already ran today
    assert not due(sat_1900, DAILY_AT, None)  # weekend


def test_alert_cooldown(monkeypatch, tmp_path):
    import src.utils.notify as n

    monkeypatch.setattr(n, "_state_file", lambda: tmp_path / "state.json")
    monkeypatch.setattr(n, "_macos", lambda t, m: False)
    monkeypatch.setattr(n, "get_path", lambda k: tmp_path)
    assert n.notify("x", "first", key="k", cooldown_hours=6) == ["log"]
    assert n.notify("x", "again", key="k", cooldown_hours=6) == []  # suppressed
    assert (tmp_path / "alerts.log").read_text().count("first") == 1


def test_watchdog_flags_missed_trading_day():
    from scripts.watchdog import check

    for t in ("trading_calendar", "job_runs", "prices", "signals"):
        execute(f"DELETE FROM {t}")
    write_df(
        pd.DataFrame([{"date": "2026-01-05", "is_trading": 1, "description": None, "source": "test"}]),
        "trading_calendar",
    )
    problems = check("2026-01-05")
    assert any("no successful daily update" in p for p in problems)
    assert any("prices are missing" in p for p in problems)
    assert any("no signals" in p for p in problems)
