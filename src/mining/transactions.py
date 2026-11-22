"""Milestone 4.1 — Transaction database (Module 2).

Each trading day of a stock is one transaction (a "basket"); its items are the
discretized market conditions, e.g. {RSI=Oversold, Sent=Neg, Volume=Spike, NEXT=DOWN}.
Rules are mined on the TRAINING period and validated on the later TEST period.
"""
from __future__ import annotations

import pandas as pd

from src.preprocessing.discretize import binarize, discretize
from src.preprocessing.feature_selection import train_part
from src.utils.db import read_sql


def load_transactions(split: str = "train") -> pd.DataFrame:
    """Boolean one-hot transaction matrix for 'train', 'test' or 'all' rows."""
    f = read_sql("SELECT * FROM features")
    f["date"] = pd.to_datetime(f["date"])
    train = train_part(f)
    rows = {"train": train, "test": f.drop(train.index), "all": f}[split]
    # cut-offs always come from the training period (consistent meaning, no leakage)
    items = binarize(discretize(rows, ref=train), rows["label"]).reset_index(drop=True)
    return items.reindex(columns=binarize(discretize(train, ref=train), train["label"]).columns,
                         fill_value=False)


def as_lists(items: pd.DataFrame) -> list[list[str]]:
    """Transaction matrix → list of item lists (textbook representation)."""
    cols = items.columns.to_numpy()
    return [list(cols[row]) for row in items.to_numpy()]
