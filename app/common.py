"""Shared, cached data access for all dashboard pages."""

from __future__ import annotations

import hmac
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.utils.db import read_sql
from src.utils.helpers import get_path, load_config

DISCLAIMER = (
    "⚠️ **Decision-support tool, not investment advice.** Signals are statistical "
    "patterns from past data and are often wrong. Do your own research."
)
COLORS = {"UP": "#2e9e44", "DOWN": "#d9534f", "FLAT": "#8a8a8a"}
# Online copy (Hugging Face Space): data is a nightly snapshot, so pages hide anything that writes.
READ_ONLY = os.environ.get("STOCKSENSE_READ_ONLY") == "1"


def _require_login() -> None:
    """Optional password gate: off by default (open project). Turn it on with
    STOCKSENSE_REQUIRE_LOGIN=1 plus DASHBOARD_PASSWORD."""
    expected = os.environ.get("DASHBOARD_PASSWORD")
    if os.environ.get("STOCKSENSE_REQUIRE_LOGIN") != "1" or not expected or st.session_state.get("authed"):
        return
    st.title("🔒 StockSense")
    st.caption("Private research dashboard. Decision-support tool, not investment advice.")
    with st.form("login"):
        pw = st.text_input("Password", type="password")
        ok = st.form_submit_button("Open dashboard")
    if ok:
        if hmac.compare_digest(pw.encode(), expected.encode()):
            st.session_state["authed"] = True
            st.rerun()
        time.sleep(1.5)  # slow down guessing
        st.error("Wrong password.")
    st.stop()


_seen_version: str | None = None  # snapshot id this process's caches were built from


def _drop_stale_caches() -> None:
    """After a new snapshot lands, forget every cached frame, model and DB connection built from the old one."""
    import api_client

    from src.utils.db import _engine_for, get_engine

    st.cache_data.clear()
    st.cache_resource.clear()
    get_engine().dispose()  # pooled SQLite connections still point at the replaced file
    _engine_for.cache_clear()
    api_client.reset()


def _online_snapshot() -> None:
    """Online copy: keep the data fresh in a background thread; pages never wait on the download.

    Only the very first visit after a cold start waits, because there is no data at all yet.
    """
    from scripts import hf_sync

    global _seen_version
    hf_sync.start_background()
    if hf_sync.data_version() is None:
        with st.spinner("Loading the latest data snapshot (first start, about a minute)…"):
            for _ in range(120):
                if hf_sync.data_version() is not None or hf_sync.last_error():
                    break
                time.sleep(1)
        if hf_sync.data_version() is None:
            err = hf_sync.last_error()
            if err:
                st.error(f"Could not download the data snapshot. {err} It retries every minute.")
            else:
                st.warning("The data snapshot is still downloading. Refresh this page in a minute.")
            st.stop()
    v = hf_sync.data_version()
    if _seen_version is not None and v != _seen_version:
        _drop_stale_caches()
    _seen_version = v


def page(title: str, icon: str = "📈") -> None:
    st.set_page_config(page_title=f"StockSense · {title}", page_icon=icon, layout="wide")
    _require_login()
    if os.environ.get("HF_DATASET_ID") and os.environ.get("HF_DATA_TOKEN"):
        _online_snapshot()
    import components

    components.css()
    st.title(f"{icon} {title}")
    if not _data_ready():
        st.info(
            "No market data is available yet. Run the daily update (`python -m scripts.daily_update`) "
            "locally, or wait for the online copy to finish loading its data snapshot."
        )
        st.stop()
    if READ_ONLY:
        st.caption("Online copy · data refreshed after each trading day's update · read-only")


@st.cache_data(ttl=300, show_spinner=False)
def _data_ready() -> bool:
    """True when the core tables exist and hold rows; every page needs them."""
    try:
        return (
            bool(read_sql("SELECT COUNT(*) AS n FROM prices").n[0])
            and not read_sql("SELECT * FROM features LIMIT 1").empty
        )
    except Exception:
        return False


def show_table(df: pd.DataFrame, column_config: dict | None = None, *, where=None, **kwargs) -> None:
    """st.dataframe with the project's number formats (₹, %, signed %, dates in IST, lift ×).

    Formats are picked per column by `src.utils.format.column_kind`; anything passed in
    `column_config` wins. `where` is an optional container such as a column.
    """
    from src.utils.format import column_kind

    df = df.copy()
    cfg: dict = {}
    for col in df.columns:
        kind = column_kind(col, df[col])
        if kind == "fraction":
            cfg[col] = st.column_config.NumberColumn(format="percent")
        elif kind == "signed_pct":
            cfg[col] = st.column_config.NumberColumn(format="%+.2f%%")
        elif kind == "rupee":
            cfg[col] = st.column_config.NumberColumn(format="₹%.2f")
        elif kind == "lift":
            cfg[col] = st.column_config.NumberColumn(format="%.2f×")
        elif kind == "int":
            cfg[col] = st.column_config.NumberColumn(format="%d")
        elif kind == "float":
            cfg[col] = st.column_config.NumberColumn(format="%.3f" if df[col].abs().max() < 10 else "%.2f")
        elif kind == "date":
            df[col] = pd.to_datetime(df[col], errors="coerce")
            cfg[col] = st.column_config.DateColumn(format="DD MMM YYYY")
        elif kind == "timestamp":
            ts = pd.to_datetime(df[col], errors="coerce", utc=True)
            df[col] = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
            cfg[col] = st.column_config.DatetimeColumn(f"{col} (IST)", format="DD MMM YYYY, HH:mm")
    cfg.update(column_config or {})
    kwargs.setdefault("hide_index", True)
    kwargs.setdefault("width", "stretch")
    (where or st).dataframe(df, column_config=cfg, **kwargs)


def disclaimer() -> None:
    st.caption(DISCLAIMER)


@st.cache_data(ttl=600)
def prices() -> pd.DataFrame:
    df = read_sql("SELECT * FROM prices")
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=600)
def features() -> pd.DataFrame:
    df = read_sql("SELECT * FROM features")
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=600)
def news() -> pd.DataFrame:
    df = read_sql(
        "SELECT symbol, date, source, headline, url, sentiment, surprise FROM news "
        "WHERE sentiment IS NOT NULL ORDER BY date DESC"
    )
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=600)
def global_ind() -> pd.DataFrame:
    df = read_sql("SELECT * FROM global_indicators")
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=600)
def rules() -> pd.DataFrame:
    return read_sql("SELECT * FROM rules")


@st.cache_data(ttl=600)
def table(name: str) -> pd.DataFrame | None:
    p = get_path("tables") / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_resource(ttl=600)
def signals():
    from src.investor.signals import compute_signals

    return compute_signals()


def watchlist() -> list[str]:
    return load_config()["market"]["watchlist"]


def figure(name: str):
    p = get_path("figures") / name
    if p.exists():
        st.image(str(p), use_container_width=True)
