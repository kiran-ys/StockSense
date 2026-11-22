"""Milestone 5.1 — Time-based splits (Module 3: evaluation of classifiers).

Stock data is a time series, so random shuffling would let the model "see the
future" (train on Wednesday, test on Tuesday). We therefore use:
  • Hold-out: oldest 80% of DATES → train, newest 20% → test (all stocks share the cut).
  • Walk-forward: expanding window; train on everything before month m, test on month m.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from src.preprocessing.features import NUMERIC_FEATURES
from src.utils.db import read_sql
from src.utils.helpers import get_path, load_config

LABELS = ["DOWN", "FLAT", "UP"]


def load_dataset() -> pd.DataFrame:
    df = read_sql("SELECT * FROM features")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["date", "symbol"]).reset_index(drop=True)


def selected_features() -> list[str]:
    """Features chosen in Phase 3 (fallback: all)."""
    p = get_path("tables") / "selected_features.csv"
    return pd.read_csv(p)["feature"].tolist() if p.exists() else NUMERIC_FEATURES


def holdout_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = np.sort(df["date"].unique())
    cut = dates[int(len(dates) * (1 - load_config()["classification"]["test_size"]))]
    return df[df.date < cut], df[df.date >= cut]


def walk_forward(df: pd.DataFrame, min_train_months: int = 9) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    months = df["date"].dt.to_period("M").unique()
    for m in months[min_train_months:]:
        period = df["date"].dt.to_period("M")
        yield str(m), df[period < m], df[period == m]
