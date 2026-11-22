"""Live signal engine used by the dashboard (and later by alerts).

For each stock's LATEST day (no label yet):
  • P(UP) from Gaussian Naive Bayes trained on ALL labelled history
    (the best UP model in Phase 5), plus its percentile vs history
  • matched validated association rules (Phase 4)
  • Market Déjà Vu twin-day summary (Phase 6)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.classification.naive_bayes import gaussian_nb
from src.classification.split import load_dataset
from src.novel.deja_vu import DejaVu
from src.preprocessing.discretize import discretize
from src.preprocessing.features import NUMERIC_FEATURES
from src.utils.db import read_sql
from src.utils.helpers import get_path


def load_latest() -> pd.DataFrame:
    df = pd.read_csv(get_path("processed") / "latest.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.dropna(subset=NUMERIC_FEATURES).reset_index(drop=True)


def strength(pct: float) -> str:
    return "Strong" if pct >= 0.9 else "Moderate" if pct >= 0.8 else "Weak" if pct >= 0.6 else "None"


def matched_rules(latest: pd.DataFrame, hist: pd.DataFrame) -> dict[str, pd.DataFrame]:
    from src.preprocessing.feature_selection import train_part

    rules = read_sql("SELECT * FROM rules WHERE status = 'validated'")
    rules["items"] = rules.antecedent.str.split(", ").map(set)
    cats = discretize(latest, ref=train_part(hist))  # same cut-offs the rules were mined with
    out = {}
    for i, row in latest.iterrows():
        have = {f"{c}={v}" for c, v in cats.loc[i].items()}
        m = rules[rules["items"].map(lambda s: s <= have)]
        out[row.symbol] = m.sort_values("test_lift", ascending=False).drop(columns="items")
    return out


def compute_signals() -> tuple[pd.DataFrame, dict, DejaVu]:
    hist = load_dataset()
    latest = load_latest()
    model = gaussian_nb().fit(hist[NUMERIC_FEATURES], hist.label == "UP")
    hist_p = model.predict_proba(hist[NUMERIC_FEATURES])[:, 1]
    p = model.predict_proba(latest[NUMERIC_FEATURES])[:, 1]
    pct = np.array([(hist_p < x).mean() for x in p])
    rules = matched_rules(latest, hist)
    dv = DejaVu(hist)
    rows = []
    for i, r in latest.iterrows():
        s = dv.summary(r)
        mr = rules[r.symbol]
        rows.append(
            {
                "symbol": r.symbol,
                "date": r.date.date(),
                "close": r.close,
                "p_up": p[i],
                "p_up_pct": pct[i],
                "signal": strength(pct[i]),
                "up_rules": int((mr.consequent == "NEXT=UP").sum()),
                "down_rules": int((mr.consequent == "NEXT=DOWN").sum()),
                "twin_up": s["up"],
                "twin_flat": s["flat"],
                "twin_down": s["down"],
                "twin_median": s["median_next_ret"],
                "sentiment": r.sent_mean if r.has_news else np.nan,
                "news_count": int(r.news_count),
                "rsi": r.rsi14,
                "vix": r.vix_level,
                "headlines": r.get("headlines", ""),
            }
        )
    sig = pd.DataFrame(rows).sort_values("p_up", ascending=False).reset_index(drop=True)
    sig["rank_today"] = np.arange(1, len(sig) + 1)
    # Breadth: the UP model is driven largely by market-wide features (VIX, Nifty, US),
    # so many stocks often light up together. Report that honestly.
    breadth = int((sig.p_up_pct >= 0.8).sum())
    meta = {
        "rules": rules,
        "base_up": (hist.label == "UP").mean(),
        "breadth": breadth,
        "n": len(sig),
        "date": str(sig.date.max()),
        "breadth_history": _breadth_history(hist, model),
    }
    return sig, meta, dv


def _breadth_history(hist: pd.DataFrame, model) -> pd.DataFrame:
    """How past days with k stocks flagged (top 20%) actually turned out."""
    h = hist.assign(pct=pd.Series(model.predict_proba(hist[NUMERIC_FEATURES])[:, 1]).rank(pct=True).values)
    d = h.groupby("date").agg(
        flagged=("pct", lambda s: int((s >= 0.8).sum())),
        up_rate=("label", lambda l: (l == "UP").mean()),
        avg_ret=("next_ret", "mean"),
    )
    d["bucket"] = pd.cut(d.flagged, [-1, 2, 5, 8, 100], labels=["0-2", "3-5", "6-8", "9-10"])
    return (
        d.groupby("bucket", observed=True)
        .agg(days=("avg_ret", "size"), up_rate=("up_rate", "mean"), avg_next_ret=("avg_ret", "mean"))
        .round(3)
    )
