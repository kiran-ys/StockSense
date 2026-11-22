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
    ends = pd.date_range(end=pd.Timestamp(today) + pd.offsets.MonthBegin(1),
                         periods=months + 1, freq="MS")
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
        rows.append({"symbol": symbol,
                     "date": published.strftime("%Y-%m-%d"),
                     "published_at": published.isoformat(),
                     "source": source,
                     "headline": title,
                     "url": item.link.get_text(strip=True) if item.link else ""})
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
    news = (pd.concat(frames, ignore_index=True)
              .dropna(subset=["headline"])
              .loc[lambda d: d.headline.str.len() > 15]
              .drop_duplicates(subset=["symbol", "headline"])
              .sort_values(["symbol", "published_at"])
              .reset_index(drop=True))
    write_df(news, "news")  # INSERT OR IGNORE keeps re-runs idempotent
    save_raw(news, "news", "news_all")
    log.info("Total unique headlines: %d", len(news))
    return news


if __name__ == "__main__":
    collect_news()
