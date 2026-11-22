"""Milestone 4.4–4.5 — Compact representations and the Partition algorithm (Module 2).

  • Closed frequent itemset: no superset has the SAME support.
  • Maximal frequent itemset: no superset is frequent at all.
    Maximal ⊆ Closed ⊆ Frequent.
  • Partition algorithm: split the database into P parts, find locally frequent
    itemsets in each (any globally frequent itemset must be locally frequent in
    at least one part), then one more full scan counts the global support.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.mining.fpgrowth_miner import fpgrowth_mlxtend
from src.utils.logger import get_logger

log = get_logger(__name__)


def closed_and_maximal(freq: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sets = list(freq["itemsets"])
    sup = dict(zip(sets, freq["support"]))
    by_len: dict[int, list] = {}
    for s in sets:
        by_len.setdefault(len(s), []).append(s)
    closed, maximal = [], []
    for s in sets:
        supersets = [t for t in by_len.get(len(s) + 1, []) if s < t]
        if not supersets:
            maximal.append(s); closed.append(s)
        elif all(not np.isclose(sup[t], sup[s]) for t in supersets):
            closed.append(s)
    pick = lambda xs: freq[freq["itemsets"].isin(xs)].reset_index(drop=True)
    return pick(closed), pick(maximal)


def partition_algorithm(items: pd.DataFrame, min_support: float, max_len: int,
                        partitions: int) -> tuple[pd.DataFrame, dict]:
    """Two-phase Partition algorithm; returns global frequent itemsets + stats."""
    parts = np.array_split(np.arange(len(items)), partitions)
    candidates: set = set()
    local_counts = []
    for idx in parts:                                     # Phase 1: local mining
        local = fpgrowth_mlxtend(items.iloc[idx], min_support, max_len)
        candidates |= set(local["itemsets"]); local_counts.append(len(local))
    arr = {c: items[c].to_numpy() for c in items.columns}
    rows = []
    for c in candidates:                                   # Phase 2: one global scan
        mask = np.logical_and.reduce([arr[i] for i in c])
        s = mask.mean()
        if s >= min_support:
            rows.append({"support": s, "itemsets": c})
    out = pd.DataFrame(rows).sort_values("support", ascending=False).reset_index(drop=True)
    stats = {"partitions": partitions, "local_frequent": local_counts,
             "global_candidates": len(candidates), "global_frequent": len(out)}
    log.info("Partition algorithm: %s", stats)
    return out, stats
