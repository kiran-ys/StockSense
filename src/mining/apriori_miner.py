"""Milestone 4.2 — Apriori (Module 2).

Two implementations:
  • `apriori_from_scratch` — level-wise candidate generation with the APRIORI
    PRINCIPLE (every subset of a frequent itemset must be frequent → prune).
    Written for understanding / the viva.
  • `apriori_mlxtend` — the optimised library version used in the pipeline.
"""

from __future__ import annotations

from itertools import combinations

import pandas as pd
from mlxtend.frequent_patterns import apriori

from src.utils.logger import get_logger

log = get_logger(__name__)


def apriori_from_scratch(items: pd.DataFrame, min_support: float, max_len: int = 3) -> pd.DataFrame:
    """Return frequent itemsets with support, using the Apriori principle for pruning."""
    n = len(items)
    cols = {c: items[c].to_numpy() for c in items.columns}
    support = lambda iset: float(sum_and(cols, iset)) / n

    # L1: frequent single items
    level = {frozenset([c]) for c in items.columns if cols[c].mean() >= min_support}
    result = {s: support(s) for s in level}
    k = 2
    while level and k <= max_len:
        # Join step: combine frequent (k-1)-itemsets that differ by one item
        cands = {a | b for a in level for b in level if len(a | b) == k}
        # Prune step (Apriori principle): all (k-1)-subsets must be frequent
        cands = {c for c in cands if all(frozenset(s) in level for s in combinations(c, k - 1))}
        level = set()
        for c in cands:
            s = support(c)
            if s >= min_support:
                level.add(c)
                result[c] = s
        log.debug("k=%d: %d frequent", k, len(level))
        k += 1
    return (
        pd.DataFrame({"support": list(result.values()), "itemsets": list(result.keys())})
        .sort_values("support", ascending=False)
        .reset_index(drop=True)
    )


def sum_and(cols: dict, iset) -> int:
    it = iter(iset)
    acc = cols[next(it)].copy()
    for c in it:
        acc &= cols[c]
    return int(acc.sum())


def apriori_mlxtend(items: pd.DataFrame, min_support: float, max_len: int) -> pd.DataFrame:
    return apriori(items, min_support=min_support, use_colnames=True, max_len=max_len)
