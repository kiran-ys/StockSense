"""Shared, cached data access for all dashboard pages."""

from __future__ import annotations

import sys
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


def page(title: str, icon: str = "📈") -> None:
    st.set_page_config(page_title=f"StockSense · {title}", page_icon=icon, layout="wide")
    st.title(f"{icon} {title}")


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
