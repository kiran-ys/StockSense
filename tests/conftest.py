"""Test isolation.

Unit tests (everything NOT marked `integration`) run against a throwaway SQLite
database in a temp folder — they can never touch the real data. CI sets
DATABASE_URL to its own PostgreSQL service, which is used instead.
Integration tests read the real project database (pipeline outputs).
"""

import os
import tempfile

import pytest

_REAL_URL = os.environ.get("DATABASE_URL")
_TMP = tempfile.mkdtemp(prefix="stocksense-test-")
_TEST_URL = _REAL_URL if os.environ.get("CI") and _REAL_URL else f"sqlite:///{_TMP}/test.db"


def _use(url: str | None):
    from src.utils.settings import get_settings

    if url:
        os.environ["DATABASE_URL"] = url
    else:
        os.environ.pop("DATABASE_URL", None)
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _isolated_db(request):
    if request.node.get_closest_marker("integration"):
        _use(_REAL_URL)
        yield
        return
    _use(_TEST_URL)
    from src.utils.db import init_db

    init_db()
    yield
    _use(_REAL_URL)
