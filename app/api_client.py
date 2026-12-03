"""Dashboard → API client (Stage E.1/E.3).

If STOCKSENSE_API_URL is set (e.g. http://127.0.0.1:8000 or the docker `api` service),
pages call the HTTP API. Otherwise the same FastAPI app is called in-process, so the
dashboard still works with a single `streamlit run`.

Responses are cached for 10 minutes (the data changes once a day), so reruns and widget
clicks do not recompute the paper portfolio or the journal. A failed call returns None and
is logged; pages show a friendly message instead of a traceback.
"""

from __future__ import annotations

import os
from functools import lru_cache

import httpx
import streamlit as st

from src.utils.logger import get_logger

log = get_logger("api_client")


@lru_cache(maxsize=1)
def _client():
    url = os.environ.get("STOCKSENSE_API_URL")
    key = os.environ.get("API_KEY")
    headers = {"X-API-Key": key} if key else {}
    if url:
        return httpx.Client(base_url=url, headers=headers, timeout=30)
    from fastapi.testclient import TestClient

    from src.api.main import app

    return TestClient(app, headers=headers)


@st.cache_data(ttl=600, show_spinner=False)
def _get_cached(path: str, params: tuple) -> dict | None:
    try:
        r = _client().get(path, params=dict(params))
    except Exception as exc:  # network error or an exception inside the in-process API
        log.error("API %s failed: %s", path, type(exc).__name__)
        return None
    if r.status_code != 200:
        log.error("API %s returned HTTP %s", path, r.status_code)
        return None
    return r.json()


def get(path: str, **params) -> dict | None:
    clean = tuple(sorted((k, v) for k, v in params.items() if v is not None))
    return _get_cached(path, clean)


def reset() -> None:
    """Drop cached responses and the client (called after a new data snapshot is loaded)."""
    _get_cached.clear()
    getattr(_client, "cache_clear", lambda: None)()


def unavailable(what: str) -> None:
    """Standard message when an API section could not be loaded."""
    st.warning(f"{what} could not be loaded right now. The rest of the page still works; try again in a minute.")
