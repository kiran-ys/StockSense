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


@st.cache_resource(ttl=1800, show_spinner="Loading the latest data snapshot…")
def _sync_snapshot() -> str:
    """Online copy: pull the newest nightly snapshot from the private dataset (at most every 30 min)."""
    from scripts.hf_sync import sync_once

    try:
        return "updated" if sync_once() else "current"
    except Exception as exc:  # keep serving the previous snapshot
        return f"sync failed: {exc}"


def page(title: str, icon: str = "📈") -> None:
    st.set_page_config(page_title=f"StockSense · {title}", page_icon=icon, layout="wide")
    _require_login()
    if os.environ.get("HF_DATASET_ID") and os.environ.get("HF_DATA_TOKEN"):
        _sync_snapshot()
    st.title(f"{icon} {title}")
    if READ_ONLY:
        st.caption("Online copy · data refreshed after each trading day's update · read-only")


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
