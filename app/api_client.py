"""Dashboard → API client (Stage E.1/E.3).

If STOCKSENSE_API_URL is set (e.g. http://127.0.0.1:8000 or the docker `api` service),
pages call the HTTP API. Otherwise the same FastAPI app is called in-process, so the
dashboard still works with a single `streamlit run`.
"""

from __future__ import annotations

import os
from functools import lru_cache

import httpx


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


def get(path: str, **params) -> dict | None:
    r = _client().get(path, params={k: v for k, v in params.items() if v is not None})
    return r.json() if r.status_code == 200 else None
