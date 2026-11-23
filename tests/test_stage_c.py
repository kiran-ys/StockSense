"""Stage C checks (offline, synthetic data): purging, overlap-adjusted t-stats, gates,
calibration error, PSI."""

import numpy as np
import pandas as pd

from src.research.evaluation import ic_tstat, purged_folds
from src.research.monitoring import psi
from src.research.registry import ece, select_champion


def _panel(months=14, stocks=20, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=months * 21)
    df = pd.DataFrame([(d, f"S{i}") for d in dates for i in range(stocks)], columns=["date", "symbol"])
    df["x"] = rng.normal(size=len(df))
    df["excess_5"] = 0.3 * df.x + rng.normal(size=len(df))
    df["y_5"] = (df.excess_5 > 0).astype(float)
    return df


def test_purged_folds_never_overlap_label_windows():
    df = _panel()
    dates = np.sort(df.date.unique())
    for _, train, test in purged_folds(df, horizon=5):
        last_train = np.searchsorted(dates, train.date.max())
        first_test = np.searchsorted(dates, test.date.min())
        assert first_test - last_train > 5  # label window + embargo fully before test month


def test_overlap_adjusted_tstat_is_smaller():
    ic = pd.Series(np.random.default_rng(1).normal(0.02, 0.1, 300))
    assert abs(ic_tstat(ic, 20)) < abs(ic_tstat(ic, 1)) / 4  # ≈ sqrt(20) smaller


def test_champion_gates():
    s = pd.DataFrame(
        [
            {"model": "naive_bayes", "mean_ic": 0.03, "ic_tstat": 2.5, "pct_months_ic_pos": 0.8},
            {"model": "knn", "mean_ic": 0.05, "ic_tstat": 1.0, "pct_months_ic_pos": 0.9},  # not significant
            {"model": "decision_tree", "mean_ic": 0.01, "ic_tstat": 3.0, "pct_months_ic_pos": 0.7},  # ≤ baseline
            {"model": "baseline_random", "mean_ic": 0.015, "ic_tstat": 1.0, "pct_months_ic_pos": 0.6},
        ]
    )
    champ, verdicts = select_champion(s)
    assert champ == "naive_bayes"
    assert "t-stat" in verdicts["knn"] and "baseline" in verdicts["decision_tree"]
    assert select_champion(s[s.model != "naive_bayes"])[0] is None  # nobody passes → no champion


def test_ece_perfect_vs_overconfident():
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 5000)
    y = (rng.uniform(0, 1, 5000) < p).astype(float)
    assert ece(p, y) < 0.03
    assert ece(np.clip(p * 1.6 - 0.3, 0, 1), y) > 0.08


def test_psi_detects_shift_only():
    rng = np.random.default_rng(3)
    ref = rng.normal(size=2000)
    assert psi(ref, rng.normal(size=500)) < 0.1
    assert psi(ref, rng.normal(1.0, 1, size=500)) > 0.3
