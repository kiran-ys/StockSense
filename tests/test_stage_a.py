"""Stage A checks — run on SQLite locally and on PostgreSQL in CI (DATABASE_URL).
Need no downloaded market data."""

import pandas as pd
import pytest

from src.db.models import CORE_TABLES
from src.utils.db import _qmark_to_named, execute, get_engine, list_tables, read_sql, write_df
from src.utils.jobs import last_success, run_job
from src.utils.settings import get_settings


def teardown_function():
    execute("DELETE FROM prices WHERE symbol IN ('_T1', '_T2', '_T3', '_TNIFTY')")
    execute("DELETE FROM news WHERE symbol IN ('_T1', '_T2', '_T3', '_TNIFTY')")
    execute("DELETE FROM job_runs WHERE job IN ('_test_ok', '_test_fail', '_test_recover')")


def test_migrations_create_core_tables():
    assert set(CORE_TABLES) <= set(list_tables())


def test_qmark_conversion():
    sql, p = _qmark_to_named("SELECT * FROM t WHERE a = ? AND b = ?", ("x", 2))
    assert sql.endswith(":p0 AND b = :p1") and p == {"p0": "x", "p1": 2}


def test_upsert_append_ignores_and_replace_updates():
    row = {"symbol": "_T1", "date": "2000-01-03", "open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 10}
    write_df(pd.DataFrame([row]), "prices")
    write_df(pd.DataFrame([{**row, "close": 9.9}]), "prices")  # duplicate → ignored
    assert read_sql("SELECT close FROM prices WHERE symbol='_T1'").close[0] == 1.5
    write_df(pd.DataFrame([{**row, "close": 9.9}]), "prices", if_exists="replace")  # → updated
    assert read_sql("SELECT close FROM prices WHERE symbol = ?", ("_T1",)).close[0] == 9.9


def test_news_unique_constraint_dedupes():
    n = pd.DataFrame([{"symbol": "_T2", "date": "2000-01-03", "headline": "Same story"}] * 2)
    write_df(n, "news")
    assert read_sql("SELECT COUNT(*) c FROM news WHERE symbol='_T2'").c[0] == 1


def test_job_success_is_recorded():
    run_job("_test_ok", lambda: 42)
    r = read_sql("SELECT status, rows FROM job_runs WHERE job='_test_ok'")
    assert r.status[0] == "success" and r.rows[0] == 42
    assert last_success("_test_ok") is not None


def test_job_retries_then_fails_loudly():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        raise ConnectionError("network down")

    with pytest.raises(ConnectionError):
        run_job("_test_fail", flaky, retries=2, backoff=0.01)
    r = read_sql("SELECT status, attempts, error FROM job_runs WHERE job='_test_fail'")
    assert calls["n"] == 3 and r.status[0] == "failed" and r.attempts[0] == 3
    assert "network down" in r.error[0]


def test_job_retry_recovers():
    calls = {"n": 0}

    def once_flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError
        return pd.DataFrame({"x": [1, 2]})

    run_job("_test_recover", once_flaky, retries=1, backoff=0.01)
    r = read_sql("SELECT status, attempts, rows FROM job_runs WHERE job='_test_recover'")
    assert r.status[0] == "success" and r.attempts[0] == 2 and r.rows[0] == 2


def test_settings_default_and_dialect():
    s = get_settings()
    assert s.database_url.split(":")[0].startswith(get_engine().dialect.name[:6])
    assert s.telegram_bot_token is None or s.telegram_bot_token.get_secret_value() != ""
