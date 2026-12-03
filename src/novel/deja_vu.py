"""Milestone 6.2 — Market Déjà Vu: historical twin days  (USP · Module 3 KNN + Module 1 similarity).

Instead of a single "UP" label, show WHAT ACTUALLY HAPPENED after the most similar
past situations — across all stocks:

  "Today resembles 20 past days. Next day: 11 rose, 6 flat, 3 fell. Median +0.6%."

Similarity: Euclidean distance on standardised selected features. The scaler is
fit only on rows strictly before the query date, and only those rows can be twins
(no look-ahead). Twins on the query's own date (other stocks, same market) are
excluded so the answer is not just "today's market".
Run: python -m src.novel.deja_vu
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.classification.split import holdout_split, load_dataset, selected_features
from src.utils.helpers import get_path
from src.utils.logger import get_logger

log = get_logger(__name__)


class DejaVu:
    def __init__(self, history: pd.DataFrame, features: list[str] | None = None, k: int = 20):
        self.feats = features or selected_features()
        self.k = k
        self.hist = history.dropna(subset=self.feats).sort_values("date").reset_index(drop=True)
        self._index: dict = {}  # cut-off date → (scaler, nearest-neighbour index, rows before it)

    def _index_before(self, date):
        """Scaler and neighbour index built ONLY from rows strictly before `date` (no look-ahead).

        Cached per cut-off date: all stocks on the same day share one index.
        """
        date = pd.Timestamp(date)
        if date not in self._index:
            past = self.hist[pd.to_datetime(self.hist.date) < date]
            if past.empty:
                self._index[date] = (None, None, past)
            else:
                scaler = StandardScaler().fit(past[self.feats])
                nn = NearestNeighbors().fit(scaler.transform(past[self.feats]))
                self._index[date] = (scaler, nn, past)
        return self._index[date]

    def twins(self, row: pd.Series) -> pd.DataFrame:
        """Return the k most similar past (symbol, date) situations with their outcomes.

        Distance is Euclidean on features standardised with earlier data only; lower = more similar.
        """
        cols = ["symbol", "date", "distance", "label", "next_ret"]
        scaler, nn, past = self._index_before(row.date)
        if nn is None:
            return pd.DataFrame(columns=cols)
        x = scaler.transform(row[self.feats].to_frame().T.astype(float))
        dist, idx = nn.kneighbors(x, n_neighbors=min(self.k, len(past)))
        return past.iloc[idx[0]].assign(distance=dist[0])[cols].reset_index(drop=True)

    def summary(self, row: pd.Series) -> dict:
        t = self.twins(row)
        counts = t.label.value_counts().reindex(["UP", "FLAT", "DOWN"], fill_value=0)
        return {
            "n": len(t),
            "up": int(counts.UP),
            "flat": int(counts.FLAT),
            "down": int(counts.DOWN),
            "p_up": counts.UP / max(len(t), 1),
            "p_down": counts.DOWN / max(len(t), 1),
            "median_next_ret": float(t.next_ret.median()) if len(t) else float("nan"),
            "next_ret_p25": float(t.next_ret.quantile(0.25)) if len(t) else float("nan"),
            "next_ret_p75": float(t.next_ret.quantile(0.75)) if len(t) else float("nan"),
            "twins": t,
        }

    def explain(self, row: pd.Series) -> str:
        s = self.summary(row)
        ex = ", ".join(f"{r.symbol} {pd.Timestamp(r.date).date()}" for r in s["twins"].head(3).itertuples())
        return (
            f"{row.symbol} on {pd.Timestamp(row.date).date()} resembles {s['n']} past days "
            f"(e.g. {ex}). Next day: {s['up']} rose, {s['flat']} flat, {s['down']} fell. "
            f"Median {s['median_next_ret']:+.2f}%."
        )


def evaluate_deja_vu(k: int = 20) -> pd.DataFrame:
    """Use the training period as the memory; ask Déjà Vu about every test day."""
    df = load_dataset()
    train, test = holdout_split(df)
    dv = DejaVu(train, k=k)
    rows = []
    for _, r in test.iterrows():
        s = dv.summary(r)
        rows.append(
            {
                "symbol": r.symbol,
                "date": r.date,
                "actual": r.label,
                "next_ret": r.next_ret,
                "p_up": s["p_up"],
                "p_down": s["p_down"],
                "twin_median": s["median_next_ret"],
            }
        )
    res = pd.DataFrame(rows)
    y_up, y_down = res.actual == "UP", res.actual == "DOWN"
    top = res.p_up >= res.p_up.quantile(0.8)
    metrics = pd.DataFrame(
        [
            {
                "k": k,
                "test_days": len(res),
                "up_roc_auc": roc_auc_score(y_up, res.p_up),
                "down_roc_auc": roc_auc_score(y_down, res.p_down),
                "top20_up_precision": y_up[top].mean(),
                "base_up": y_up.mean(),
                "top20_avg_next_ret": res.next_ret[top].mean(),
                "all_avg_next_ret": res.next_ret.mean(),
                "corr_twin_median_vs_actual": res.twin_median.corr(res.next_ret),
            }
        ]
    ).round(4)
    tab, fig = get_path("tables"), get_path("figures")
    metrics.to_csv(tab / "deja_vu_evaluation.csv", index=False)

    res["bucket"] = pd.qcut(res.p_up.rank(method="first"), 5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"])
    b = res.groupby("bucket", observed=True).agg(
        actual_up_rate=("actual", lambda a: (a == "UP").mean()), avg_next_ret=("next_ret", "mean")
    )
    f, ax = plt.subplots(1, 2, figsize=(12, 4))
    b.actual_up_rate.plot.bar(ax=ax[0], rot=0, color="#2e9e44", title="Actual UP rate by twin-day P(UP) quintile")
    ax[0].axhline(y_up.mean(), ls="--", c="grey")
    b.avg_next_ret.plot.bar(ax=ax[1], rot=0, color="#3a6ea5", title="Avg next-day return % by quintile")
    plt.tight_layout()
    plt.savefig(fig / "usp_deja_vu.png", dpi=150)
    plt.close()
    b.round(4).to_csv(tab / "deja_vu_quintiles.csv")
    log.info("Déjà Vu evaluation:\n%s\n%s", metrics.T, b.round(3))
    example = test.iloc[-1]
    log.info("Example: %s", dv.explain(example))
    return metrics


if __name__ == "__main__":
    evaluate_deja_vu()
