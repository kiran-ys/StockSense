"""Milestone 2.1 — Loading data into pandas (Module 4).

Demonstrates Series, DataFrame and Index objects, and loading the same data
from SQLite, CSV, JSON and HDF5. Also shows reading a large text file in
pieces with `chunksize`.
"""
from __future__ import annotations

from typing import Literal

import pandas as pd

from src.utils.db import read_sql
from src.utils.helpers import get_path
from src.utils.logger import get_logger

log = get_logger(__name__)
Source = Literal["sql", "csv", "json", "h5"]
_RAW = {"prices": ("prices", "prices_all"),
        "news": ("news", "news_all"),
        "global_indicators": ("global", "global_indicators")}


def load_table(name: str, source: Source = "sql") -> pd.DataFrame:
    """Load prices / news / global_indicators from the chosen source.

    Dates are parsed to datetime64 so they can be used as an index.
    """
    if source == "sql":
        df = read_sql(f"SELECT * FROM {name}")
    else:
        folder, stem = _RAW[name]
        path = get_path("raw") / folder / f"{stem}.{source}"
        if source == "csv":
            df = pd.read_csv(path)
        elif source == "json":
            df = pd.read_json(path, orient="records", dtype={"date": str})
        else:
            df = pd.read_hdf(path, key="data")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if "date" in df and getattr(df["date"].dt, "tz", None) is not None:
        df["date"] = df["date"].dt.tz_localize(None)
    log.info("Loaded %s from %s: %d rows × %d cols", name, source, *df.shape)
    return df


def load_prices_indexed(source: Source = "sql") -> pd.DataFrame:
    """Prices with a (symbol, date) MultiIndex — an Index-object demo."""
    return load_table("prices", source).set_index(["symbol", "date"]).sort_index()


def close_series(symbol: str) -> pd.Series:
    """Closing prices of one stock as a pandas Series indexed by date."""
    df = load_table("prices")
    s = df.loc[df.symbol == symbol].set_index("date")["close"].sort_index()
    s.name = f"{symbol}_close"
    return s


def read_in_chunks(name: str = "news", chunksize: int = 1000) -> pd.DataFrame:
    """Read a raw CSV in pieces and aggregate per chunk (Module 4: reading text files in pieces).

    Returns headline counts per symbol, computed without loading the whole file at once.
    """
    folder, stem = _RAW[name]
    path = get_path("raw") / folder / f"{stem}.csv"
    total: pd.Series | None = None
    n_chunks = 0
    for chunk in pd.read_csv(path, chunksize=chunksize):
        counts = chunk["symbol"].value_counts()
        total = counts if total is None else total.add(counts, fill_value=0)
        n_chunks += 1
    log.info("Read %s.csv in %d chunks of %d rows", stem, n_chunks, chunksize)
    return total.astype(int).sort_values(ascending=False).rename("rows").to_frame()
