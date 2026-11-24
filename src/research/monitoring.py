"""Stage C.6 Rule Health Monitor + C.7 Drift Monitor.

Rule Health (C.6): markets change, so a rule that worked last year can stop working.
For every validated rule we measure, month by month, its lift = P(outcome | rule) /
P(outcome) on the days it matched. Status from the most recent 3 months:
    healthy    lift ≥ 1.1
    weakening  0.9 ≤ lift < 1.1
    dead       lift < 0.9   → no longer used to explain live signals
    dormant    fewer than 10 matching days recently (cannot judge)

Drift (C.7):
    • feature drift — Population Stability Index of each champion feature,
      last 20 trading days vs the training history (PSI > 0.2 warn, > 0.3 alert)
    • performance drift — champion's mean out-of-sample IC over the last 2 months vs
      its full walk-forward mean
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.db import get_connection, read_sql
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


# ------------------------------------------------------------------ C.6 rule health
def rule_health(recent_months: int = 3, min_days: int = 10) -> pd.DataFrame:
    rules = read_sql("SELECT rule_id, antecedent, consequent, test_lift FROM rules WHERE status = 'validated'")
    cats = read_sql("SELECT * FROM categorical")
    if rules.empty or cats.empty:
        return pd.DataFrame()
    cats["month"] = pd.to_datetime(cats.date).dt.to_period("M").astype(str)
    attrs = [c for c in cats.columns if c not in ("symbol", "date", "label", "month")]
    items = pd.get_dummies(cats[attrs].astype(str), prefix_sep="=").astype(bool)
    months = sorted(cats.month.unique())
    recent = set(months[-recent_months:])
    window = set(months[-load_config()["research"]["rule_health_months"] :])
    rows = []
    for r in rules.itertuples():
        ante = r.antecedent.split(", ")
        if not all(a in items for a in ante):
            continue
        match = np.logical_and.reduce([items[a].to_numpy() for a in ante])
        outcome = r.consequent.replace("NEXT=", "")
        hit = (cats.label == outcome).to_numpy()
        by_month = []
        for m in months:
            mm = (cats.month == m).to_numpy()
            n = int((match & mm).sum())
            base = hit[mm].mean() if mm.any() else np.nan
            conf = hit[match & mm].mean() if n else np.nan
            by_month.append((m, n, conf / base if n and base else np.nan))
        bm = pd.DataFrame(by_month, columns=["month", "n", "lift"])
        rec = bm[bm.month.isin(recent)]
        n_rec = int(rec.n.sum())
        rec_lift = float((rec.lift * rec.n).sum() / n_rec) if n_rec else np.nan
        status = (
            "dormant"
            if n_rec < min_days
            else "healthy"
            if rec_lift >= 1.1
            else "weakening"
            if rec_lift >= 0.9
            else "dead"
        )
        trend = bm[bm.month.isin(window)].dropna()
        rows.append(
            {
                "rule_id": r.rule_id,
                "rule": f"{r.antecedent} → {outcome}",
                "test_lift": r.test_lift,
                "recent_days": n_rec,
                "recent_lift": round(rec_lift, 3) if n_rec else None,
                "lift_trend": " ".join(f"{x:.2f}" for x in trend.lift.tail(6)),
                "health": status,
            }
        )
    out = pd.DataFrame(rows)
    with get_connection() as conn:
        out.to_sql("rule_health", conn, if_exists="replace", index=False)
    out.to_csv(get_path("tables") / "rule_health.csv", index=False)
    log.info("Rule health: %s", out.health.value_counts().to_dict())
    return out


# ------------------------------------------------------------------ C.7 drift
def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between a reference and a current sample."""
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < 50 or len(cur) < 15:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-4
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))


def _is_market_wide(df: pd.DataFrame, f: str) -> bool:
    """A feature with one value per date for all stocks (VIX, Nifty, US markets …)."""
    return bool((df.groupby("date")[f].nunique() <= 1).mean() > 0.95)


def drift_report(recent_days: int = 20, recent_days_market: int = 60) -> pd.DataFrame:
    from src.research.dataset import build_dataset
    from src.research.registry import load_champion

    champ = load_champion()
    if champ is None:
        log.warning("Drift: no champion model to monitor")
        return pd.DataFrame()
    cfg = load_config()["research"]
    df, _ = build_dataset()
    dates = np.sort(df.date.unique())
    rows = []
    for f in champ["features"]:
        if _is_market_wide(df, f):
            # one value per date over a longer window: repeated values would inflate PSI
            per_date = df.drop_duplicates("date").set_index("date")[f].sort_index()
            cut = dates[-recent_days_market]
            ref, cur, kind = per_date[per_date.index < cut], per_date[per_date.index >= cut], "feature_market"
        else:
            cut = dates[-recent_days]
            ref, cur, kind = df.loc[df.date < cut, f], df.loc[df.date >= cut, f], "feature_stock"
        rows.append({"kind": kind, "name": f, "value": psi(ref.to_numpy(float), cur.to_numpy(float))})
    # performance drift from the champion's latest walk-forward folds
    folds = pd.read_csv(get_path("tables") / f"research_folds_h{champ['horizon']}.csv")
    f = folds[folds.model == champ["name"]].sort_values("month")
    rows.append({"kind": "performance", "name": "ic_last_2_months", "value": f.ic.tail(2).mean()})
    rows.append({"kind": "performance", "name": "ic_walk_forward_mean", "value": f.ic.mean()})
    rep = pd.DataFrame(rows)
    rep["status"] = "ok"
    feat = rep.kind.str.startswith("feature")
    rep.loc[feat & (rep.value > cfg["drift_psi_warn"]), "status"] = "warn"
    rep.loc[feat & (rep.value > cfg["drift_psi_alert"]), "status"] = "alert"
    perf_recent = rep.loc[rep.name == "ic_last_2_months", "value"].iloc[0]
    if perf_recent < 0:
        rep.loc[rep.name == "ic_last_2_months", "status"] = "warn"
    rep["model"] = f"{champ['name']} h={champ['horizon']}d v{champ['version']}"
    rep["as_of"] = str(pd.Timestamp(dates[-1]).date())
    with get_connection() as conn:
        rep.to_sql("drift_report", conn, if_exists="replace", index=False)
    rep.round(4).to_csv(get_path("tables") / "drift_report.csv", index=False)
    top = rep[feat].sort_values("value", ascending=False).head(5)
    log.info(
        "Drift (%s): %d alert, %d warn features; top PSI %s; IC last 2m %.4f vs %.4f overall",
        rep.model[0],
        int((rep.status == "alert").sum()),
        int((rep.status == "warn").sum()),
        dict(zip(top.name, top.value.round(3))),
        perf_recent,
        rep.loc[rep.name == "ic_walk_forward_mean", "value"].iloc[0],
    )
    return rep
