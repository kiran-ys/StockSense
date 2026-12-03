"""Live signal engine used by the dashboard (and later by alerts).

For each stock's LATEST day (no label yet):
  • P(UP) from Gaussian Naive Bayes trained on ALL labelled history
    (the best UP model in Phase 5), plus its percentile vs history
  • matched validated association rules (Phase 4)
  • Market Déjà Vu twin-day summary (Phase 6)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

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


BASE_RATE = 0.5  # cross-sectional: about half of stocks beat the Nifty on any day
CATEGORIES = ["No model", "No signal", "Weak evidence", "Qualified", "High-conviction"]


def evidence_category(
    p: float, pct: float, *, has_model: bool = True, backtest_ok: bool = False, live_ok: bool = False
) -> str:
    """Label a signal by the evidence behind it, not by its rank alone.

    • No model         – no champion passed the walk-forward gates
    • No signal        – outside the top 20% of scores, or calibrated edge over 50% under 1 point
    • Weak evidence    – in the top 20% with some edge, but no cost-aware backtest strategy passed
                         its gates, or the edge is under 3 points
    • Qualified        – top 10%, edge ≥ 3 points and a strategy is alert-eligible after costs
    • High-conviction  – top 5%, edge ≥ 5 points, alert-eligible AND a GO paper-trading review
    """
    if not has_model or p is None or np.isnan(p):
        return "No model"
    edge = p - BASE_RATE
    if pct < 0.8 or edge < 0.01:
        return "No signal"
    if not backtest_ok or edge < 0.03 or pct < 0.9:
        return "Weak evidence"
    if not live_ok or edge < 0.05 or pct < 0.95:
        return "Qualified"
    return "High-conviction"


def _backtest_gate() -> bool:
    """True when at least one cost-aware backtest strategy is alert-eligible."""
    try:
        return bool(read_sql("SELECT COUNT(*) n FROM backtest_results WHERE alert_eligible = 1").n[0])
    except Exception:
        return False


def _live_gate() -> bool:
    """True only after the paper-trading go/no-go review says GO (read from its saved report)."""
    try:
        p = get_path("tables").parent / "paper_review.json"
        return p.exists() and json.loads(p.read_text()).get("decision") == "GO"
    except Exception:
        return False


def matched_rules(latest: pd.DataFrame, hist: pd.DataFrame) -> dict[str, pd.DataFrame]:
    from src.preprocessing.feature_selection import train_part

    rules = read_sql("SELECT * FROM rules WHERE status = 'validated'")
    try:  # Stage C.6: drop rules that have stopped working
        dead = set(read_sql("SELECT rule_id FROM rule_health WHERE health = 'dead'").rule_id)
        rules = rules[~rules.rule_id.isin(dead)]
    except Exception:
        pass
    rules["items"] = rules.antecedent.str.split(", ").map(set)
    cats = discretize(latest, ref=train_part(hist))  # same cut-offs the rules were mined with
    out = {}
    for i, row in latest.iterrows():
        have = {f"{c}={v}" for c, v in cats.loc[i].items()}
        m = rules[rules["items"].map(lambda s: s <= have)]
        out[row.symbol] = m.sort_values("test_lift", ascending=False).drop(columns="items")
    return out


def _latest_v2(latest: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Research (v2) features for the latest day, computed together with recent history
    so that cross-sectional ranks and rolling windows are correct."""
    from src.research.dataset import add_features_v2

    hist = read_sql("SELECT * FROM features")
    hist["date"] = pd.to_datetime(hist["date"])
    both = pd.concat([hist[hist.date >= hist.date.max() - pd.Timedelta(days=10)], latest], ignore_index=True)
    v2 = add_features_v2(both)
    out = v2[v2.date == latest.date.max()].drop_duplicates("symbol").set_index("symbol")
    return out.reindex(latest.symbol)[feats].replace([np.inf, -np.inf], np.nan).fillna(0)


def compute_signals() -> tuple[pd.DataFrame, dict, DejaVu]:
    """Live signals from the CHAMPION model (Stage C). No champion → no probabilities shown."""
    from src.research.dataset import build_dataset
    from src.research.registry import load_champion

    hist = load_dataset()
    latest = load_latest()
    champ = load_champion()
    if champ is not None:
        h, feats = champ["horizon"], champ["features"]
        research, _ = build_dataset()
        hist_score = champ["model"].score(research[feats])
        score = champ["model"].score(_latest_v2(latest, feats))
        p = champ["calibrator"].predict(score)
        pct = np.array([(hist_score < x).mean() for x in score])
        breadth_hist = _breadth_history(research.assign(score=hist_score), h)
    else:
        h, p, pct, breadth_hist = None, np.full(len(latest), np.nan), np.zeros(len(latest)), pd.DataFrame()
    backtest_ok, live_ok = _backtest_gate(), _live_gate()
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
                "p_up": p[i],  # calibrated P(stock beats Nifty over the champion's horizon)
                "p_up_pct": pct[i],
                "signal": evidence_category(
                    p[i], pct[i], has_model=champ is not None, backtest_ok=backtest_ok, live_ok=live_ok
                ),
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
    sig = pd.DataFrame(rows).sort_values(["p_up_pct", "p_up"], ascending=False).reset_index(drop=True)
    sig["rank_today"] = np.arange(1, len(sig) + 1)
    breadth = int((sig.p_up_pct >= 0.8).sum())
    meta = {
        "rules": rules,
        "base_up": 0.5 if champ is not None else (hist.label == "UP").mean(),
        "breadth": breadth,
        "n": len(sig),
        "date": str(sig.date.max()),
        "breadth_history": breadth_hist,
        "gates": {"backtest_alert_eligible": backtest_ok, "paper_review_go": live_ok},
        "champion": None
        if champ is None
        else {
            "name": champ["name"],
            "horizon": h,
            "version": champ["version"],
            "ic": champ["metrics"].get("mean_ic"),
            "ic_tstat": champ["metrics"].get("ic_tstat"),
            "ece": champ["metrics"].get("ece_calibrated"),
        },
    }
    return sig, meta, dv


def _breadth_history(research: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """How past days with k stocks in the champion's top 20% actually turned out."""
    h = research.assign(pct=research.score.rank(pct=True))
    h = h[h.pct >= 0.8]
    d = h.groupby("date").agg(
        flagged=("pct", "size"), beat_rate=(f"y_{horizon}", "mean"), avg_excess=(f"excess_{horizon}", "mean")
    )
    d["bucket"] = pd.cut(d.flagged, [-1, 5, 10, 20, 100], labels=["1-5", "6-10", "11-20", "21+"])
    return (
        d.groupby("bucket", observed=True)
        .agg(days=("avg_excess", "size"), beat_rate=("beat_rate", "mean"), avg_excess_pct=("avg_excess", "mean"))
        .round(3)
    )
