"""Stage E checks on an isolated database: API, journal immutability, alert gating,
one delivery per channel per day."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.utils.db import execute, read_sql, write_df


def _seed(eligible: int = 0):
    for t in ("signals", "deliveries", "prices", "global_indicators", "job_runs"):
        execute(f"DELETE FROM {t}")
    days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    write_df(
        pd.DataFrame(
            [
                {
                    "symbol": s,
                    "date": d,
                    "open": 100,
                    "high": 100,
                    "low": 100,
                    "close": 100 * (1.02 if (s == "AAA" and d == days[1]) else 1),
                    "volume": 10,
                }
                for s in ("AAA", "BBB")
                for d in days
            ]
        ),
        "prices",
    )
    write_df(
        pd.DataFrame(
            [
                {"ticker": t, "name": n, "date": d, "close": c}
                for d in days
                for t, n, c in (("^NSEI", "nifty50", 100.0), ("^INDIAVIX", "india_vix", 15.0))
            ]
        ),
        "global_indicators",
    )
    write_df(
        pd.DataFrame(
            [
                {
                    "as_of_date": days[0],
                    "target_date": days[1],
                    "symbol": s,
                    "model_name": "naive_bayes",
                    "model_version": "v1",
                    "horizon": 1,
                    "score": sc,
                    "p_beat": p,
                    "score_pct": sc,
                    "rank": r,
                    "strength": "Strong",
                    "up_rules": 1,
                    "down_rules": 0,
                    "twin_up": 1,
                    "twin_flat": 0,
                    "twin_down": 0,
                    "twin_median": 0.1,
                    "sentiment": 0.1,
                    "news_count": 1,
                    "close": 100,
                    "alert_eligible": eligible,
                }
                for s, sc, p, r in (("AAA", 0.95, 0.60, 1), ("BBB", 0.10, 0.45, 2))
            ]
        ),
        "signals",
    )


def test_api_endpoints_and_key(monkeypatch):
    _seed()
    from src.api.main import app
    from src.utils.settings import get_settings

    c = TestClient(app)
    assert c.get("/health").json()["database"] is True
    s = c.get("/signals").json()
    assert s["as_of_date"] == "2026-01-05" and s["signals"][0]["symbol"] == "AAA"
    assert c.get("/stock/NOPE").status_code == 404
    monkeypatch.setenv("API_KEY", "secret-test-key")
    get_settings.cache_clear()
    assert c.get("/signals").status_code == 401
    assert c.get("/signals", headers={"X-API-Key": "secret-test-key"}).status_code == 200
    assert c.get("/health").status_code == 200  # health stays open
    monkeypatch.delenv("API_KEY")
    get_settings.cache_clear()


def test_journal_is_append_only_and_outcomes_fill_once():
    _seed()
    from src.investor.journal import fill_outcomes

    changed = pd.DataFrame([{"as_of_date": "2026-01-05", "symbol": "AAA", "model_version": "v1", "p_beat": 0.99}])
    write_df(changed, "signals")  # same key → ignored
    assert read_sql("SELECT p_beat FROM signals WHERE symbol='AAA'").p_beat[0] == pytest.approx(0.60)
    assert fill_outcomes() == 2
    r = read_sql("SELECT symbol, actual_excess, beat FROM signals ORDER BY symbol")
    assert r.actual_excess[0] == pytest.approx(2.0) and r.beat.tolist() == [1, 0]
    assert fill_outcomes() == 0  # never recomputed


@pytest.mark.parametrize("eligible,expected", [(0, 0), (1, 1)])
def test_alerts_only_when_backtest_gate_passed(eligible, expected):
    _seed(eligible)
    from src.investor.brief import compose_brief

    _, brief, alerts = compose_brief()
    assert len(alerts) == expected  # BBB (45%) is below min_p_beat
    assert ("Research only" in brief) == (eligible == 0)


def test_one_delivery_per_channel_per_day(monkeypatch):
    _seed()
    import src.investor.brief as b
    from src.utils.settings import get_settings

    sent = []
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    get_settings.cache_clear()
    monkeypatch.setattr(b, "send_telegram", lambda text: sent.append(text))
    b.deliver()
    b.deliver()
    assert len(sent) == 1
    assert read_sql("SELECT COUNT(*) n FROM deliveries WHERE channel='telegram' AND status='sent'").n[0] == 1
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    monkeypatch.delenv("TELEGRAM_CHAT_ID")
    get_settings.cache_clear()
