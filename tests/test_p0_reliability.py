"""P0 reliability regressions: JSON-safe API, non-blocking snapshot sync, pages render."""

from __future__ import annotations

import glob
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic_core import to_json

ROOT = Path(__file__).resolve().parents[1]

ENDPOINTS = [
    ("/health", {}),
    ("/signals", {}),
    ("/stock/TCS", {}),
    ("/backtest", {}),
    ("/journal", {}),
    ("/mirror", {}),
    ("/portfolio", {}),
    ("/paper", {}),
    ("/pretrade", {"symbol": "TCS", "side": "BUY"}),
]


def test_to_jsonable_handles_numpy_and_pandas():
    from src.api.main import to_jsonable

    raw = {
        "b": np.bool_(True),
        "i": np.int64(3),
        "f": np.float64(0.5),
        "nan": np.float64("nan"),
        "inf": float("inf"),
        "ts": pd.Timestamp("2026-12-02"),
        "nat": pd.NaT,
        "arr": np.array([1, 2]),
        "nested": [{"x": np.bool_(False)}],
    }
    out = to_jsonable(raw)
    assert out == {
        "b": True,
        "i": 3,
        "f": 0.5,
        "nan": None,
        "inf": None,
        "ts": "2026-12-02T00:00:00",
        "nat": None,
        "arr": [1, 2],
        "nested": [{"x": False}],
    }
    json.dumps(out, allow_nan=False)
    to_json(out)  # pydantic's strict serializer accepts it too


def test_numpy_values_from_an_endpoint_never_crash():
    """A route returning raw NumPy values must still produce valid JSON."""
    from src.api.main import app

    @app.get("/_test_numpy")
    def _numpy():
        return {"ok": np.bool_(True), "n": np.int64(7), "x": np.float64("nan")}

    try:
        r = TestClient(app).get("/_test_numpy")
        assert r.status_code == 200
        assert r.json() == {"ok": True, "n": 7, "x": None}
    finally:
        app.router.routes[:] = [rt for rt in app.router.routes if getattr(rt, "path", "") != "/_test_numpy"]


@pytest.mark.integration
@pytest.mark.parametrize("path,params", ENDPOINTS)
def test_every_endpoint_returns_valid_json(path, params):
    from src.api.main import app

    r = TestClient(app).get(path, params=params)
    assert r.status_code in (200, 404), r.text[:200]
    json.loads(r.content)  # strict: no NaN / numpy leftovers


def test_background_sync_never_blocks_and_runs_once(monkeypatch):
    from scripts import hf_sync

    calls = []
    started = threading.Event()

    def slow_sync():
        calls.append(1)
        started.set()
        time.sleep(0.3)
        return True

    monkeypatch.setattr(hf_sync, "sync_once", slow_sync)
    monkeypatch.setattr(hf_sync, "_worker", None)
    t0 = time.time()
    hf_sync.start_background(interval_s=3600)
    hf_sync.start_background(interval_s=3600)  # second call is a no-op
    assert time.time() - t0 < 0.1, "starting the sync must not block a page"
    assert started.wait(2)
    assert len(calls) == 1


def test_data_version_reads_state(tmp_path, monkeypatch):
    from scripts import hf_sync

    state = tmp_path / ".snapshot_sha"
    monkeypatch.setattr(hf_sync, "STATE", state)
    assert hf_sync.data_version() is None
    state.write_text("abc123\n")
    assert hf_sync.data_version() == "abc123"


def test_sync_holds_the_swap_lock(monkeypatch):
    from scripts import hf_sync

    seen = {}

    def fake_locked():
        seen["locked"] = hf_sync.SWAP_LOCK.locked()
        return False

    monkeypatch.setattr(hf_sync, "_sync_locked", fake_locked)
    hf_sync.sync_once()
    assert seen["locked"] is True


PAGES = [str(ROOT / "app/Home.py")] + sorted(glob.glob(str(ROOT / "app/pages/*.py")))


def _run_page(page, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("STOCKSENSE_READ_ONLY", "1")
    from streamlit import config

    config.set_option("client.showErrorDetails", "full")  # .streamlit/config.toml hides them online
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    at = AppTest.from_file(page, default_timeout=120).run()
    # st.page_link only resolves inside the real multipage app, not in AppTest
    return at, [e.value for e in at.exception if "Could not find page" not in e.value]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: Path(p).stem)
def test_every_page_handles_an_empty_database(page, monkeypatch):
    """Missing-data case: a fresh database must give a friendly message, never a traceback."""
    at, errors = _run_page(page, monkeypatch)
    assert not errors, errors
    assert any("No market data is available yet" in i.value for i in at.info)


@pytest.mark.integration
@pytest.mark.parametrize("page", PAGES, ids=lambda p: Path(p).stem)
def test_every_page_renders_read_only(page, monkeypatch):
    """Smoke test on the real data: each page runs top to bottom in read-only mode with no uncaught exception."""
    _, errors = _run_page(page, monkeypatch)
    assert not errors, errors


def test_api_client_returns_none_on_failure(monkeypatch):
    sys.path.insert(0, str(ROOT / "app"))
    import api_client

    class Boom:
        def get(self, *a, **k):
            raise RuntimeError("down")

    api_client.reset()
    monkeypatch.setattr(api_client, "_client", lambda: Boom())
    assert api_client.get("/does-not-matter", x=1) is None
    api_client.reset()
