"""Milestone 3.4 — Transformation, discretization and binarization (Module 1).

• Normalisation: Min-Max scaling (for KNN / distance-based methods).
  The scaler is FIT ON TRAINING ROWS ONLY to avoid leakage.
• Discretization: domain-knowledge bins (RSI <30 / 30–70 / >70 …).
• Binarization: each "attribute=bin" becomes a 0/1 item column, which is the
  transaction format needed by Apriori / FP-Growth (Module 2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.utils.db import get_connection
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


def minmax(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]):
    """Fit Min-Max on train, apply to both. Returns (train_scaled, test_scaled, scaler)."""
    scaler = MinMaxScaler().fit(train[cols])
    tr, te = train.copy(), test.copy()
    tr[cols] = scaler.transform(train[cols])
    te[cols] = np.clip(scaler.transform(test[cols]), -0.5, 1.5)
    return tr, te, scaler


def _cut(s: pd.Series, edges: list[float], names: list[str]) -> pd.Series:
    return pd.cut(s, bins=[-np.inf, *edges, np.inf], labels=names).astype(str)


def discretize(df: pd.DataFrame, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Map numeric features to categorical bins with readable names.

    Data-driven cut-offs (volatility / VIX terciles) are computed on `ref`
    (the TRAINING history) so that "VIX=High" means the same thing for training
    rows, test rows and today's live row. Defaults to df itself.
    """
    ref = df if ref is None else ref
    f = load_config()["features"]
    spike = f["volume_spike_ratio"]
    d = pd.DataFrame(index=df.index)
    d["RSI"] = _cut(df.rsi14, [f["rsi_low"], f["rsi_high"]], ["Oversold", "Neutral", "Overbought"])
    d["Trend"] = _cut(df.close_ma20, [-2, 2], ["BelowMA20", "NearMA20", "AboveMA20"])
    d["MAcross"] = np.where(df.ma5_ma20 > 0, "MA5>MA20", "MA5<MA20")
    d["Ret1d"] = _cut(df.ret_1d, [-1.5, -0.5, 0.5, 1.5], ["BigDrop", "Drop", "Flat", "Rise", "BigRise"])
    d["Ret5d"] = _cut(df.ret_5d, [-3, 3], ["WeekDown", "WeekFlat", "WeekUp"])
    d["Volume"] = _cut(df.vol_ratio, [0.7, spike], ["Low", "Normal", "Spike"])
    d["Volatility"] = _cut(
        df.volatility_10d, list(ref.volatility_10d.quantile([0.33, 0.67])), ["Calm", "Normal", "Wild"]
    )
    d["Gap"] = _cut(df.gap_pct, [-0.5, 0.5], ["GapDown", "NoGap", "GapUp"])
    d["Nifty"] = _cut(df.nifty_ret, [-0.5, 0.5], ["Down", "Flat", "Up"])
    d["US"] = _cut(df.sp500_ret_prev, [-0.5, 0.5], ["Down", "Flat", "Up"])
    d["VIX"] = _cut(df.vix_level, list(ref.vix_level.quantile([0.33, 0.67])), ["Low", "Mid", "High"])
    d["Crude"] = _cut(df.crude_ret_prev, [-1.5, 1.5], ["Down", "Flat", "Up"])
    d["USDINR"] = _cut(df.usdinr_ret, [-0.2, 0.2], ["RupeeUp", "Flat", "RupeeDown"])
    sent = _cut(df.sent_mean, [f["sentiment_neg"], f["sentiment_pos"]], ["Neg", "Neu", "Pos"])
    d["Sent"] = np.where(df.has_news == 1, sent, "NoNews")
    d["NewsFlow"] = _cut(df.news_count, [0, 2], ["None", "Some", "Heavy"])
    return d


def binarize(cats: pd.DataFrame, label: pd.Series | None = None) -> pd.DataFrame:
    """One-hot 'Attr=Bin' items (bool) — Apriori/FP-Growth transaction matrix."""
    items = pd.get_dummies(cats, prefix_sep="=").astype(bool)
    if label is not None:
        items = items.join(pd.get_dummies(label, prefix="NEXT", prefix_sep="=").astype(bool))
    return items


def build_itemsets(features: pd.DataFrame, save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    from src.preprocessing.feature_selection import train_part

    f = features.assign(date=pd.to_datetime(features["date"]))
    cats = discretize(features, ref=train_part(f))
    items = binarize(cats, features["label"])
    if save:
        meta = features[["symbol", "date"]].astype(str)
        out = get_path("processed")
        pd.concat([meta, cats, features[["label"]]], axis=1).to_csv(out / "categorical.csv", index=False)
        items_out = pd.concat([meta, items.astype(int)], axis=1)
        items_out.to_csv(out / "transactions.csv", index=False)
        with get_connection() as conn:
            pd.concat([meta, cats, features[["label"]]], axis=1).to_sql(
                "categorical", conn, if_exists="replace", index=False
            )
        log.info(
            "Itemsets: %d transactions × %d items (avg %.1f items/day)",
            len(items),
            items.shape[1],
            items.sum(axis=1).mean(),
        )
    return cats, items
