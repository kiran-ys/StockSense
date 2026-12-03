"""Signal labels follow the evidence (calibrated edge + gates), not the rank alone."""

import numpy as np
import pytest

from src.investor.signals import CATEGORIES, evidence_category


def test_51_percent_top_rank_is_not_strong():
    # the audited case: top-decile rank, P(beat) = 51.25%
    assert evidence_category(0.5125, 0.99, backtest_ok=True, live_ok=True) == "Weak evidence"


@pytest.mark.parametrize(
    "p,pct,bt,live,want",
    [
        (np.nan, 0.99, True, True, "No model"),
        (0.60, 0.70, True, True, "No signal"),
        (0.505, 0.95, True, True, "No signal"),
        (0.56, 0.99, False, True, "Weak evidence"),
        (0.56, 0.85, True, True, "Weak evidence"),
        (0.54, 0.92, True, True, "Qualified"),
        (0.56, 0.99, True, False, "Qualified"),
        (0.56, 0.99, True, True, "High-conviction"),
    ],
)
def test_categories(p, pct, bt, live, want):
    assert evidence_category(p, pct, backtest_ok=bt, live_ok=live) == want


def test_no_model_and_known_labels():
    assert evidence_category(0.7, 0.99, has_model=False) == "No model"
    for p in np.linspace(0.3, 0.8, 11):
        for pct in np.linspace(0, 1, 11):
            assert evidence_category(p, pct, backtest_ok=True, live_ok=True) in CATEGORIES


def test_default_gates_cap_at_weak_evidence():
    assert evidence_category(0.9, 1.0) == "Weak evidence"
