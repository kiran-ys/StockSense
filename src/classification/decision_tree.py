"""Milestone 5.2 — Decision Tree (Module 3).

Split measures compared: Gini index vs Entropy (information gain).
Depth is tuned on the last 20% of the TRAINING period (validation), never on test.
class_weight='balanced' because UP/DOWN days are rarer than FLAT.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from src.utils.helpers import load_config


def make_tree(criterion: str = "gini", depth: int | None = None) -> DecisionTreeClassifier:
    c = load_config()["classification"]
    return DecisionTreeClassifier(
        criterion=criterion,
        max_depth=depth or c["tree_max_depth"],
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=c["random_state"],
    )


def tune_tree(train: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, dict]:
    """Grid over criterion × depth using a time-ordered validation slice of train."""
    dates = train["date"].sort_values().unique()
    vcut = dates[int(len(dates) * 0.8)]
    tr, va = train[train.date < vcut], train[train.date >= vcut]
    rows = []
    for crit in ("gini", "entropy"):
        for d in (2, 3, 4, 5, 6, 8, 10):
            m = make_tree(crit, d).fit(tr[feats], tr["label"])
            rows.append(
                {
                    "criterion": crit,
                    "max_depth": d,
                    "val_macro_f1": f1_score(va["label"], m.predict(va[feats]), average="macro"),
                }
            )
    grid = pd.DataFrame(rows)
    best = grid.loc[grid.val_macro_f1.idxmax()]
    return grid, {"criterion": best.criterion, "depth": int(best.max_depth)}
