"""Milestone 1.2 — Financial news scraping (Module 5: XML and HTML, Web scraping).

Source: Google News RSS search (an XML feed). Each <item> is parsed with
BeautifulSoup's XML parser; the HTML inside <description> is parsed with the
HTML parser to strip tags. History is built by querying month-by-month windows
with the `after:` / `before:` search operators.

Polite scraping: fixed delay between requests, identifying User-Agent, retries,
and failures are logged instead of crashing the pipeline.
Run: python -m src.acquisition.news_scraper
"""

from __future__ import annotations

import time
from datetime import date
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.utils.db import write_df
from src.utils.helpers import load_config
from src.utils.logger import get_logger
from src.wrangling.storage import save_raw

log = get_logger(__name__)
COLS = ["symbol", "date", "published_at", "source", "headline", "url"]


def month_windows(months: int, today: date | None = None) -> list[tuple[str, str]]:
    """Return [(after, before), ...] monthly date windows, oldest first."""
    today = today or date.today()
    ends = pd.date_range(end=pd.Timestamp(today) + pd.offsets.MonthBegin(1), periods=months + 1, freq="MS")
    return [(a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")) for a, b in zip(ends[:-1], ends[1:])]


def fetch_rss(url: str, user_agent: str, retries: int = 3) -> str:
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, headers={"User-Agent": user_agent}, timeout=20)
            r.raise_for_status()
            return r.text
        except requests.RequestException as exc:
            log.warning("RSS attempt %d/%d failed: %s", attempt, retries, exc)
            time.sleep(3 * attempt)
    return ""


def parse_rss(xml_text: str, symbol: str) -> pd.DataFrame:
    """Parse RSS XML into rows of (symbol, date, published_at, source, headline, url)."""
    soup = BeautifulSoup(xml_text, "xml")
    rows = []
    for item in soup.find_all("item"):
        title = item.title.get_text(strip=True) if item.title else ""
        source = item.source.get_text(strip=True) if item.source else ""
        # Google appends " - Source" to titles; remove it so the headline is clean text
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        if not title and item.description:  # fall back to HTML description
            title = BeautifulSoup(item.description.get_text(), "html.parser").get_text(" ", strip=True)
        try:
            published = parsedate_to_datetime(item.pubDate.get_text())
        except Exception:
            continue
        rows.append(
            {
                "symbol": symbol,
                "date": published.strftime("%Y-%m-%d"),
                "published_at": published.isoformat(),
                "source": source,
                "headline": title,
                "url": item.link.get_text(strip=True) if item.link else "",
            }
        )
    return pd.DataFrame(rows, columns=COLS)


def collect_news(symbols: list[str] | None = None, months: int | None = None) -> pd.DataFrame:
    """Scrape monthly news windows for each symbol, deduplicate, store in DB + raw files."""
    cfg = load_config()
    ncfg = cfg["news"]
    symbols = symbols or cfg["market"]["watchlist"]
    windows = month_windows(months or ncfg["history_months"])
    frames = []
    for sym in symbols:
        name = ncfg["company_names"].get(sym, sym)
        count = 0
        for after, before in windows:
            query = quote_plus(f'"{name}" share after:{after} before:{before}')
            xml = fetch_rss(ncfg["rss_template"].format(query=query), ncfg["user_agent"])
            if xml:
                df = parse_rss(xml, sym)
                frames.append(df)
                count += len(df)
            time.sleep(ncfg["request_delay_sec"])
        log.info("%s (%s): %d headlines over %d months", sym, name, count, len(windows))
    if not frames:
        return pd.DataFrame(columns=COLS)
    news = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["headline"])
        .loc[lambda d: d.headline.str.len() > 15]
        .drop_duplicates(subset=["symbol", "headline"])
        .sort_values(["symbol", "published_at"])
        .reset_index(drop=True)
    )
    write_df(news, "news")  # INSERT OR IGNORE keeps re-runs idempotent
    save_raw(news, "news", "news_all")
    log.info("Total unique headlines: %d", len(news))
    return news


def company_query(symbol: str) -> str:
    """Search name for a symbol: config override, else NSE company name without 'Ltd.'."""
    names = load_config()["news"]["company_names"]
    if symbol in names:
        return names[symbol]
    from src.utils.db import read_sql

    r = read_sql(
        "SELECT company FROM universe_membership WHERE symbol = :s AND company IS NOT NULL LIMIT 1", {"s": symbol}
    )
    if r.empty:
        return symbol
    import re

    return re.sub(r"\s+(Ltd\.?|Limited)$", "", r.company[0]).strip()


def update_news(symbols: list[str] | None = None) -> pd.DataFrame:
    """Stage B.3 — incremental news.

    • Symbol with no stored news → backfill `ingest.news_backfill_months` month windows.
    • Otherwise one query for the last `ingest.news_lookback_days` days (`when:Nd`).
    New rows only: (symbol, headline) is unique, so overlaps are ignored by the upsert.
    """
    from src.acquisition.prices_api import universe
    from src.utils.db import read_sql

    cfg = load_config()
    ncfg, icfg = cfg["news"], cfg["ingest"]
    symbols = symbols or universe()
    have = set(read_sql("SELECT DISTINCT symbol FROM news").symbol)
    before = int(read_sql("SELECT COUNT(*) n FROM news").n[0])
    per_source: dict[str, int] = {}
    for sym in symbols:
        name = company_query(sym)
        if sym in have:
            queries = [f'"{name}" share when:{icfg["news_lookback_days"]}d']
        else:
            queries = [f'"{name}" share after:{a} before:{b}' for a, b in month_windows(icfg["news_backfill_months"])]
            log.info("%s: backfilling %d months of news", sym, len(queries))
        frames = []
        for q in queries:
            xml = fetch_rss(ncfg["rss_template"].format(query=quote_plus(q)), ncfg["user_agent"])
            if xml:
                frames.append(parse_rss(xml, sym))
            time.sleep(ncfg["request_delay_sec"])
        if frames:
            df = (
                pd.concat(frames)
                .dropna(subset=["headline"])
                .loc[lambda d: d.headline.str.len() > 15]
                .drop_duplicates(subset=["symbol", "headline"])
            )
            write_df(df, "news")
            for src, n in df.source.value_counts().items():
                per_source[src] = per_source.get(src, 0) + int(n)
    after = int(read_sql("SELECT COUNT(*) n FROM news").n[0])
    top = sorted(per_source.items(), key=lambda kv: -kv[1])[:5]
    log.info(
        "News: +%d new headlines (%d total) for %d symbols; top sources fetched: %s",
        after - before,
        after,
        len(symbols),
        top,
    )
    return read_sql("SELECT * FROM news WHERE id > (SELECT COALESCE(MAX(id), 0) - :n FROM news)", {"n": after - before})


if __name__ == "__main__":
    import sys

    update_news() if "--incremental" in sys.argv else collect_news()
