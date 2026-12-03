"""System health: data-quality failures and stale data must change the status."""

import pytest

from src.api.main import LEVELS, health_level

ERR = {"check_name": "duplicates", "severity": "error", "status": "fail", "n_issues": 3, "detail": "x"}
WARN = {"check_name": "zero_volume", "severity": "warn", "status": "fail", "n_issues": 2, "detail": None}
OK = {"check_name": "freshness", "severity": "error", "status": "pass", "n_issues": 0}


@pytest.mark.parametrize(
    "db,failed,dq,stale,want",
    [
        (True, [], [OK], 1, "healthy"),
        (True, [], [OK, WARN], 1, "warnings"),  # used to be "ok"
        (True, [], [OK], 9, "stale"),
        (True, [], [WARN], 9, "stale"),
        (True, [], [ERR], 1, "degraded"),  # used to be "ok"
        (True, ["news"], [OK], 1, "degraded"),
        (True, ["news"], [ERR], 9, "degraded"),
        (False, [], [], None, "failed"),
        (True, [], [], None, "failed"),
    ],
)
def test_levels(db, failed, dq, stale, want):
    level, reasons = health_level(db, failed, dq, stale)
    assert level == want
    assert level in LEVELS
    assert bool(reasons) == (want != "healthy")


def test_reasons_name_the_check_and_detail():
    _, reasons = health_level(True, [], [ERR], 1)
    assert reasons == ["duplicates: 3 issue(s) (x)"]


def test_health_endpoint_shape():
    from fastapi.testclient import TestClient

    from src.api.main import app

    h = TestClient(app).get("/health").json()
    assert {"status", "level", "reasons", "next_action", "last_good_daily_update"} <= set(h)
    assert h["status"] in LEVELS
