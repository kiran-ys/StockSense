"""Phase 1 checks (offline): RSS parsing, monthly windows, multi-format storage round-trip."""

from datetime import date

import pandas as pd
import pytest

from src.acquisition.news_scraper import month_windows, parse_rss
from src.utils.db import read_sql
from src.wrangling.storage import load_raw, save_raw

SAMPLE_RSS = """<?xml version="1.0"?><rss><channel>
<item><title>TCS wins large deal from European bank - Mint</title>
<link>https://example.com/a</link><pubDate>Mon, 05 Oct 2026 08:30:00 GMT</pubDate>
<description>&lt;a href="#"&gt;TCS wins&lt;/a&gt;</description><source url="https://mint">Mint</source></item>
</channel></rss>"""


def test_parse_rss_strips_source_suffix():
    df = parse_rss(SAMPLE_RSS, "TCS")
    assert df.loc[0, "headline"] == "TCS wins large deal from European bank"
    assert df.loc[0, "date"] == "2026-10-05" and df.loc[0, "source"] == "Mint"


def test_month_windows():
    w = month_windows(3, today=date(2026, 11, 22))
    assert w == [("2026-09-01", "2026-10-01"), ("2026-10-01", "2026-11-01"), ("2026-11-01", "2026-12-01")]


def test_storage_round_trip_all_formats():
    df = pd.DataFrame({"symbol": ["A", "B"], "close": [1.5, 2.5]})
    save_raw(df, "_test", "roundtrip", formats=("csv", "json", "h5", "xlsx"))
    for fmt in ("csv", "json", "h5", "xlsx"):
        assert load_raw("_test", "roundtrip", fmt)["close"].tolist() == [1.5, 2.5]


@pytest.mark.integration
def test_prices_collected():
    n = read_sql("SELECT COUNT(DISTINCT symbol) n FROM prices")["n"][0]
    assert n >= 1, "run: python -m src.acquisition.prices_api"
