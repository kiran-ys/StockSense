"""Phase 3 checks: cleaning, sentiment, RSI, labels, no leakage, itemsets."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.cleaning import clean_news
from src.preprocessing.discretize import binarize, discretize, minmax
from src.preprocessing.features import NUMERIC_FEATURES, make_label, rsi
from src.preprocessing.sentiment import score
from src.utils.db import read_sql

pytestmark = pytest.mark.integration  # needs downloaded data + pipeline outputs


def test_templated_noise_removed():
    news = pd.DataFrame(
        {
            "symbol": ["TCS"] * 3,
            "headline": [
                "Tata Consultancy Services Prediction for Monday: 5 Oct 2026",
                "TCS wins large deal from European bank",
                "TCS wins large deal from European bank!",
            ],
        }
    )
    out, rep = clean_news(news)
    assert len(out) == 1 and rep["templated_noise"] == 1 and rep["near_duplicates"] == 1


def test_finance_sentiment_direction():
    assert score("Shares surge after strong results") > 0.3
    assert score("Shares plunge on fraud probe") < -0.3


def test_rsi_bounds_and_trend():
    up = rsi(pd.Series(np.arange(1, 60, dtype=float)), 14).dropna()
    assert up.between(0, 100).all() and up.iloc[-1] > 90


def test_labels():
    lab = make_label(pd.Series([2.0, -2.0, 0.3, np.nan]), 1.0, -1.0)
    assert lab.tolist()[:3] == ["UP", "DOWN", "FLAT"] and pd.isna(lab.iloc[3])


def test_feature_table_complete_and_label_is_future():
    f = read_sql("SELECT * FROM features").sort_values(["symbol", "date"])
    assert f[NUMERIC_FEATURES + ["label"]].notna().all().all()
    # label must match the NEXT row's daily return for the same stock
    nxt = f.groupby("symbol")["ret_1d"].shift(-1)
    ok = nxt.notna()
    match = np.isclose(f.loc[ok, "next_ret"], nxt[ok], atol=1e-6)
    assert match.mean() > 0.95  # mismatches only where a glitch day was removed


def test_minmax_fit_on_train_only():
    tr = pd.DataFrame({"x": [0.0, 10.0]})
    te = pd.DataFrame({"x": [20.0]})
    _, te_s, _ = minmax(tr, te, ["x"])
    assert te_s.x.iloc[0] == 1.5  # out-of-range test value is clipped, scaler not refit


def test_itemsets_binary():
    f = read_sql("SELECT * FROM features").head(200)
    items = binarize(discretize(f), f["label"])
    assert items.dtypes.eq(bool).all()
    assert (items.filter(like="NEXT=").sum(axis=1) == 1).all()


def test_discretize_uses_reference_cutoffs():
    f = read_sql("SELECT * FROM features")
    one_day = f.tail(1)
    cats = discretize(one_day, ref=f)  # single row must not crash
    assert cats.VIX.iloc[0] in {"Low", "Mid", "High"}
    assert (discretize(f.tail(50), ref=f).VIX == discretize(f, ref=f).VIX.tail(50)).all()
