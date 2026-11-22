"""Milestone 4.3 — FP-Growth and Apriori vs FP-Growth comparison (Module 2).

FP-Growth compresses transactions into an FP-tree and mines it recursively,
avoiding Apriori's candidate generation and repeated database scans.
"""

from __future__ import annotations

import time

import pandas as pd
from mlxtend.frequent_patterns import fpgrowth

from src.mining.apriori_miner import apriori_from_scratch, apriori_mlxtend
from src.utils.logger import get_logger

log = get_logger(__name__)


def fpgrowth_mlxtend(items: pd.DataFrame, min_support: float, max_len: int) -> pd.DataFrame:
    return fpgrowth(items, min_support=min_support, use_colnames=True, max_len=max_len)


def _timed(fn, *args, repeats: int = 3):
    best, out = float("inf"), None
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn(*args)
        best = min(best, time.perf_counter() - t)
    return out, best


def compare_algorithms(items: pd.DataFrame, supports: list[float], max_len: int) -> pd.DataFrame:
    """Runtime + itemset count for each algorithm at several minimum supports."""
    rows = []
    for s in supports:
        fi_a, t_a = _timed(apriori_mlxtend, items, s, max_len)
        fi_f, t_f = _timed(fpgrowth_mlxtend, items, s, max_len)
        # the teaching implementation is slow at very low support, so only time it for s >= 0.05
        t_s = _timed(apriori_from_scratch, items, s, min(max_len, 3), repeats=1)[1] if s >= 0.05 else None
        assert len(fi_a) == len(fi_f), "Apriori and FP-Growth must find identical itemsets"
        rows.append(
            {
                "min_support": s,
                "itemsets": len(fi_a),
                "apriori_s": round(t_a, 4),
                "fpgrowth_s": round(t_f, 4),
                "apriori_scratch_s(max_len3)": round(t_s, 4) if t_s else None,
                "speedup_fp_vs_apriori": round(t_a / t_f, 2) if t_f else None,
            }
        )
        log.info("support=%.3f: %d itemsets | Apriori %.3fs | FP-Growth %.3fs", s, len(fi_a), t_a, t_f)
    return pd.DataFrame(rows)
