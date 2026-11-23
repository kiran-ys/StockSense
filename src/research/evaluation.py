"""Stage C.4 — Purged walk-forward evaluation of every candidate model, per horizon.

For each month m after `min_train_months`:
    train = rows with date < start(m), MINUS rows whose label window (h trading days)
            reaches into the test month, MINUS an embargo of `embargo_days`  (purging)
    test  = rows in month m
Models output a score; higher = more likely to beat the Nifty over h days.

Metrics (computed per test DATE, then averaged — the cross-sectional view a stock picker needs):
    IC       Spearman rank correlation between score and realised excess return
    spread   avg excess return of the top 20% of stocks minus the bottom 20%
    AUC      ranking quality for y_h (beat the index or not)
    hit_top  share of top-20% picks that beat the index
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.utils.helpers import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


class FactorModel:
    """A single-signal baseline: score = sign × feature (no fitting)."""

    def __init__(self, feature: str, sign: float = 1.0):
        self.feature, self.sign = feature, sign

    def fit(self, X, y):
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.sign * X[self.feature].to_numpy()


class RandomModel:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def fit(self, X, y):
        return self

    def score(self, X):
        return self.rng.random(len(X))


class SkModel:
    def __init__(self, est):
        self.est = est

    def fit(self, X, y):
        self.est.fit(X, y)
        return self

    def score(self, X):
        return self.est.predict_proba(X)[:, 1]


def candidates() -> dict[str, callable]:
    """Fresh model per fold. Syllabus models + simple factor baselines they must beat."""
    rs = load_config()["classification"]["random_state"]
    return {
        "decision_tree": lambda: SkModel(DecisionTreeClassifier(max_depth=4, min_samples_leaf=100, random_state=rs)),
        "naive_bayes": lambda: SkModel(GaussianNB()),
        "knn": lambda: SkModel(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=100))),
        "baseline_momentum_20d": lambda: FactorModel("rs_20d", +1),
        "baseline_reversal_5d": lambda: FactorModel("rs_5d", -1),
        "baseline_random": lambda: RandomModel(rs),
    }


def purged_folds(df: pd.DataFrame, horizon: int):
    cfg = load_config()["research"]
    dates = np.sort(df.date.unique())
    months = pd.PeriodIndex(df.date, freq="M")
    uniq = months.unique().sort_values()
    for m in uniq[cfg["min_train_months"] :]:
        test = df[months == m]
        start = test.date.min()
        pos = np.searchsorted(dates, start)
        cutoff = dates[max(pos - horizon - cfg["embargo_days"], 0)]  # last train date allowed
        train = df[df.date < cutoff]
        if len(train) and len(test):
            yield str(m), train, test


def per_date_metrics(test: pd.DataFrame, score: np.ndarray, horizon: int) -> dict:
    t = test.assign(score=score)
    ics, spreads, hits, dates = [], [], [], []
    for d, g in t.groupby("date"):
        g = g.dropna(subset=[f"excess_{horizon}"])
        if len(g) < 10 or g.score.nunique() < 2:
            continue
        ics.append(spearmanr(g.score, g[f"excess_{horizon}"]).statistic)
        dates.append(d)
        q = g.score.rank(pct=True)
        top, bot = g[q >= 0.8], g[q <= 0.2]
        spreads.append(top[f"excess_{horizon}"].mean() - bot[f"excess_{horizon}"].mean())
        hits.append((top[f"excess_{horizon}"] > 0).mean())
    y = t[f"y_{horizon}"]
    ok = y.notna()
    auc = roc_auc_score(y[ok], t.score[ok]) if y[ok].nunique() == 2 else np.nan
    return {"ic_by_date": ics, "spread_by_date": spreads, "hit_by_date": hits, "auc": auc, "dates": dates}


def ic_tstat(ic: pd.Series, horizon: int) -> float:
    """t-stat of the mean daily IC with an overlap-adjusted sample size.

    Daily ICs of an h-day target share h−1 days of returns, so they are not independent;
    the effective number of observations is about N / h. Using N overstates
    significance by roughly sqrt(h).
    """
    x = ic.dropna()
    n_eff = len(x) / horizon
    return float(x.mean() / x.std() * np.sqrt(n_eff)) if n_eff > 2 and x.std() > 0 else 0.0


def walk_forward(df: pd.DataFrame, feats: list[str], horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-fold metrics, summary per model)."""
    data = df.dropna(subset=[f"y_{horizon}"])
    folds, daily, oos = [], [], []
    for month, train, test in purged_folds(data, horizon):
        for name, make in candidates().items():
            model = make().fit(train[feats], train[f"y_{horizon}"].astype(int))
            score = model.score(test[feats])
            oos.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "date": test.date.values,
                        "symbol": test.symbol.values,
                        "score": score,
                        "y": test[f"y_{horizon}"].values,
                        "excess": test[f"excess_{horizon}"].values,
                    }
                )
            )
            m = per_date_metrics(test, score, horizon)
            folds.append(
                {
                    "horizon": horizon,
                    "model": name,
                    "month": month,
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "auc": m["auc"],
                    "ic": np.nanmean(m["ic_by_date"]) if m["ic_by_date"] else np.nan,
                    "spread": float(np.mean(m["spread_by_date"])) if m["spread_by_date"] else np.nan,
                    "hit_top": np.nanmean(m["hit_by_date"]) if m["hit_by_date"] else np.nan,
                }
            )
            daily += [{"model": name, "date": d, "ic": v} for d, v in zip(m["dates"], m["ic_by_date"])]
    folds = pd.DataFrame(folds)
    d = pd.DataFrame(daily)
    summary = []
    for name, g in d.groupby("model"):
        ic = g.sort_values("date").ic.dropna()
        f = folds[folds.model == name]
        summary.append(
            {
                "horizon": horizon,
                "model": name,
                "mean_ic": ic.mean(),
                "ic_tstat": ic_tstat(ic, horizon),
                "n_independent": round(len(ic) / horizon),
                "pct_months_ic_pos": (f.ic > 0).mean(),
                "mean_spread_pct": f.spread.mean(),
                "mean_auc": f.auc.mean(),
                "hit_top": f.hit_top.mean(),
                "months": len(f),
            }
        )
    summary = pd.DataFrame(summary).sort_values("mean_ic", ascending=False).reset_index(drop=True)
    log.info(
        "Walk-forward h=%dd (%d months):\n%s",
        horizon,
        summary.months.max(),
        summary.drop(columns="horizon").round(4).to_string(index=False),
    )
    walk_forward.oos = pd.concat(oos, ignore_index=True)  # out-of-sample predictions (for calibration)
    return folds, summary
