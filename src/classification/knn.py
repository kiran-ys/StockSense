"""Milestone 5.4 — K-Nearest Neighbour (Module 3).

Distance-based, so features are Min-Max normalised (fit on train only — Phase 3).
Euclidean distance (Module 1 similarity measure); distance-weighted voting.
K is chosen on a time-ordered validation slice of the training period.
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from src.utils.helpers import load_config


def make_knn(k: int) -> object:
    return make_pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=k, weights="distance",
                                                              metric="euclidean"))


def tune_knn(train: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, int]:
    dates = train["date"].sort_values().unique()
    vcut = dates[int(len(dates) * 0.8)]
    tr, va = train[train.date < vcut], train[train.date >= vcut]
    ks = sorted(set(load_config()["classification"]["knn_k_values"] + [15, 25, 41]))
    rows = [{"k": k, "val_macro_f1": f1_score(va["label"],
                                              make_knn(k).fit(tr[feats], tr["label"]).predict(va[feats]),
                                              average="macro")} for k in ks]
    grid = pd.DataFrame(rows)
    return grid, int(grid.loc[grid.val_macro_f1.idxmax(), "k"])
