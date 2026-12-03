"""Display formatters: ₹ with Indian grouping, percentages, signed returns, dates in IST, dashes."""

import numpy as np
import pandas as pd
import pytest

from src.utils.format import DASH, column_kind, date_ist, inr, num, pct, signed_pct


@pytest.mark.parametrize(
    "x,want",
    [
        (585.4500122070312, "₹585.45"),
        (1234567.891, "₹12,34,567.89"),
        (100000, "₹1,00,000.00"),
        (999, "₹999.00"),
        (-2500.5, "-₹2,500.50"),
        (None, DASH),
        (np.nan, DASH),
    ],
)
def test_inr(x, want):
    assert inr(x) == want


def test_percentages():
    assert pct(0.5124575311438277) == "51.2%"
    assert pct(None) == DASH
    assert signed_pct(1.234) == "+1.23%"
    assert signed_pct(-0.5) == "−0.50%"
    assert signed_pct(0) == "+0.00%"
    assert signed_pct(float("nan")) == DASH
    assert num(1234.5678) == "1,234.57"


def test_dates_in_ist():
    assert date_ist("2026-12-02") == "02 Dec 2026"
    assert date_ist("2026-12-02 13:28:18") == "02 Dec 2026, 18:58 IST"  # stored UTC → IST
    assert date_ist(pd.Timestamp("2026-12-02 13:28", tz="UTC")) == "02 Dec 2026, 18:58 IST"
    assert date_ist(pd.NaT) == DASH


@pytest.mark.parametrize(
    "col,values,kind",
    [
        ("p_beat", [0.51], "fraction"),
        ("score_pct", [0.99], "fraction"),
        ("confidence", [0.57], "fraction"),
        ("precision_UP", [0.3], "fraction"),
        ("total_return_pct", [-31.5], "signed_pct"),
        ("next_ret", [0.6], "signed_pct"),
        ("actual_excess", [1.2], "signed_pct"),
        ("close", [585.45], "rupee"),
        ("tax_rs", [120.0], "rupee"),
        ("unrealised_pnl", [-50.0], "rupee"),
        ("test_lift", [1.15], "lift"),
        ("as_of_date", ["2026-12-02"], "date"),
        ("finished_at", ["2026-12-02 13:28:18"], "timestamp"),
        ("trades", [12], "int"),
        ("rows", [10.0, None, 7.0], "int"),
        ("sharpe", [0.4], "float"),
        ("symbol", ["TCS"], None),
        ("beat", [True], None),
    ],
)
def test_column_kind(col, values, kind):
    assert column_kind(col, pd.Series(values)) == kind
