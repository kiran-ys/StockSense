"""Official NSE sources (Stage B): trading-holiday calendar, index constituents, daily bhavcopy.

NSE blocks bare scripts, so requests use a browser User-Agent and (for the JSON API) a
session cookie from the home page. All calls are polite (delay), retried by the job
framework, and never crash the pipeline on their own.
"""

from __future__ import annotations

import io
import time
import zipfile
from datetime import date, datetime, timedelta
from functools import lru_cache

import pandas as pd
import requests

from src.utils.db import read_sql, write_df
from src.utils.helpers import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


@lru_cache(maxsize=1)
def session() -> requests.Session:
    cfg = load_config()["nse"]
    s = requests.Session()
    s.headers.update({"User-Agent": cfg["user_agent"], "Accept": "*/*", "Referer": "https://www.nseindia.com/"})
    return s


def _get(url: str, timeout: int = 30) -> requests.Response:
    time.sleep(load_config()["nse"]["request_delay_sec"])
    return session().get(url, timeout=timeout)


# ------------------------------------------------------------------ trading calendar
def fetch_holidays() -> pd.DataFrame:
    """Equity-segment trading holidays for the current year from NSE's holiday API."""
    session().get("https://www.nseindia.com/", timeout=20)  # sets the cookie the API needs
    r = _get(load_config()["nse"]["holiday_api"])
    r.raise_for_status()
    rows = [
        {
            "date": datetime.strptime(h["tradingDate"], "%d-%b-%Y").strftime("%Y-%m-%d"),
            "description": h.get("description"),
        }
        for h in r.json().get("CM", [])
    ]
    return pd.DataFrame(rows)


def build_calendar(start: str, end: str, holidays: pd.DataFrame | None = None) -> pd.DataFrame:
    """Calendar rows for every day in [start, end]: weekends and NSE holidays are non-trading.

    For years the holiday API does not cover, a weekday is marked trading if the Nifty 50
    index has a bar that day (source = derived).
    """
    days = pd.date_range(start, end, freq="D")
    hol = {} if holidays is None or holidays.empty else dict(zip(holidays.date, holidays.description))
    hol_years = {d[:4] for d in hol}
    nifty = set(read_sql("SELECT date FROM global_indicators WHERE name = 'nifty50'").date)
    rows = []
    for d in days:
        ds = d.strftime("%Y-%m-%d")
        if d.weekday() >= 5:
            if ds in nifty:  # special weekend session, e.g. Union Budget day 1 Feb 2025
                rows.append((ds, 1, f"Special {d.day_name()} session", "derived"))
            else:
                rows.append((ds, 0, d.day_name(), "weekend"))
        elif ds in hol:
            rows.append((ds, 0, hol[ds], "nse_holiday_api"))
        elif ds[:4] in hol_years or d.date() > date.today() - timedelta(days=1):
            rows.append((ds, 1, None, "nse_holiday_api"))
        else:
            rows.append((ds, int(ds in nifty), None if ds in nifty else "no Nifty bar", "derived"))
    return pd.DataFrame(rows, columns=["date", "is_trading", "description", "source"])


def update_calendar(years_back: int = 3, days_ahead: int = 60) -> int:
    start = f"{date.today().year - years_back}-01-01"
    end = (date.today() + timedelta(days=days_ahead)).isoformat()
    try:
        hol = fetch_holidays()
    except Exception as exc:  # keep going with derived calendar
        log.warning("NSE holiday API unavailable (%s); calendar derived from Nifty bars", exc)
        hol = None
    cal = build_calendar(start, end, hol)
    write_df(cal, "trading_calendar", if_exists="replace")
    n_hol = int(((cal.source == "nse_holiday_api") & (cal.is_trading == 0)).sum())
    log.info(
        "Trading calendar %s → %s: %d trading days, %d official NSE holidays",
        start,
        end,
        int(cal.is_trading.sum()),
        n_hol,
    )
    return len(cal)


def session_closed(d: str | date) -> bool:
    """True once the day's official close is final (after 18:00 IST, or any past day)."""
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    ds = str(d)
    return ds < now.strftime("%Y-%m-%d") or (ds == now.strftime("%Y-%m-%d") and now.hour >= 18)


def trading_days(start: str, end: str) -> list[str]:
    return read_sql(
        "SELECT date FROM trading_calendar WHERE is_trading = 1 AND date BETWEEN :a AND :b ORDER BY date",
        {"a": start, "b": end},
    ).date.tolist()


def is_trading_day(d: str | date) -> bool:
    r = read_sql("SELECT is_trading FROM trading_calendar WHERE date = :d", {"d": str(d)})
    if r.empty:
        return pd.Timestamp(d).weekday() < 5
    return bool(r.is_trading[0])


# ------------------------------------------------------------------ index constituents
def fetch_index_members(index_name: str) -> pd.DataFrame:
    url = load_config()["nse"]["index_lists"][index_name]
    r = _get(url)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df = df.rename(columns={"Company Name": "company", "Industry": "industry", "Symbol": "symbol", "ISIN Code": "isin"})
    if len(df) < 40:
        raise ValueError(f"{index_name}: only {len(df)} constituents — refusing a suspicious list")
    return df[["symbol", "company", "industry", "isin"]]


# ------------------------------------------------------------------ bhavcopy
def fetch_bhavcopy(d: date) -> pd.DataFrame:
    """Official end-of-day prices for all EQ-series stocks on date d (raises if not published)."""
    url = load_config()["nse"]["bhavcopy_url"].format(yyyymmdd=d.strftime("%Y%m%d"))
    r = _get(url)
    if r.status_code == 404:
        raise FileNotFoundError(f"bhavcopy not published for {d}")
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        raw = pd.read_csv(z.open(z.namelist()[0]))
    eq = raw[raw.SctySrs == "EQ"]
    return pd.DataFrame(
        {
            "symbol": eq.TckrSymb,
            "date": pd.to_datetime(eq.TradDt).dt.strftime("%Y-%m-%d"),
            "open": eq.OpnPric,
            "high": eq.HghPric,
            "low": eq.LwPric,
            "close": eq.ClsPric,
            "volume": eq.TtlTradgVol,
            "prev_close": eq.PrvsClsgPric,
            "source": "bhavcopy",
        }
    ).reset_index(drop=True)
