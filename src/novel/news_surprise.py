"""Milestone 6.1 — News Surprise Score  (USP · Module 1: similarity & dissimilarity).

Idea: markets react to NEW information, not to a story that has been running for
days. For every headline we measure how similar it is to the same stock's
headlines from the PREVIOUS `surprise_window_days` days (same-day articles excluded):

    surprise = 1 − max cosine similarity (TF-IDF vectors)      ∈ [0, 1]
    (Jaccard similarity on word sets is also computed for comparison.)

Finding from v1 (kept in the report): when same-day articles were included,
"echo" days moved MOST — because a big event is reported by many outlets on the
same day. So same-day repetition is a separate signal: COVERAGE INTENSITY.

Daily features:
    surprise_mean     — average novelty vs previous days
    surprise_max      — the most novel headline of the day
    sent_x_surprise   — sentiment weighted by novelty (old stories count less)
    coverage          — avg number of OTHER same-day headlines similar to each one (cos ≥ 0.3)
Run: python -m src.novel.news_surprise
"""

from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from src.utils.db import execute
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger

log = get_logger(__name__)
STOP = {
    "the",
    "a",
    "an",
    "of",
    "to",
    "in",
    "on",
    "for",
    "and",
    "is",
    "at",
    "as",
    "by",
    "with",
    "share",
    "shares",
    "stock",
    "stocks",
    "price",
    "ltd",
    "india",
    "s",
}


def tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def score_surprise(news: pd.DataFrame, window_days: int | None = None) -> pd.DataFrame:
    """Add `surprise` (cosine-based) and `surprise_jaccard` to each headline."""
    window = pd.Timedelta(days=window_days or load_config()["news"]["surprise_window_days"])
    out = []
    for _sym, g in news.sort_values("published_at").groupby("symbol"):
        g = g.reset_index(drop=True)
        tfidf = TfidfVectorizer(stop_words=list(STOP), ngram_range=(1, 2), min_df=1).fit(g.headline)
        X = tfidf.transform(g.headline)
        ts = pd.to_datetime(g.published_at, utc=True)
        toks = g.headline.map(tokens)
        day = ts.dt.normalize()
        cos_s, jac_s, cov = [], [], []
        for i in range(len(g)):
            prev = np.where((ts >= day[i] - window) & (day < day[i]))[0]  # previous days only
            same = np.where((day == day[i]) & (np.arange(len(g)) != i))[0]  # same-day others
            cov.append(int(((X[same] @ X[i].T).toarray().ravel() >= 0.3).sum()) if len(same) else 0)
            if len(prev) == 0:
                cos_s.append(1.0)
                jac_s.append(1.0)
                continue
            sims = (X[prev] @ X[i].T).toarray().ravel()
            cos_s.append(1 - float(sims.max()))
            jac_s.append(1 - max(jaccard(toks[i], toks[j]) for j in prev))
        g["surprise"] = np.clip(cos_s, 0, 1)
        g["surprise_jaccard"] = jac_s
        g["coverage"] = cov
        out.append(g)
    res = pd.concat(out, ignore_index=True)
    log.info(
        "Surprise scored for %d headlines: mean %.2f, %.0f%% are near-echoes (surprise < 0.3)",
        len(res),
        res.surprise.mean(),
        100 * (res.surprise < 0.3).mean(),
    )
    return res


def write_back(news: pd.DataFrame) -> None:
    if "id" in news:
        execute(
            "UPDATE news SET surprise = :s WHERE id = :i",
            [{"s": float(s), "i": int(i)} for s, i in zip(news["surprise"], news["id"])],
        )


def daily_surprise(aligned: pd.DataFrame) -> pd.DataFrame:
    g = aligned.assign(w=aligned.sentiment * aligned.surprise).groupby(["symbol", "trade_date"])
    return (
        pd.DataFrame(
            {
                "surprise_mean": g["surprise"].mean(),
                "surprise_max": g["surprise"].max(),
                "sent_x_surprise": g["w"].sum() / g["surprise"].sum().replace(0, np.nan),
                "coverage": g["coverage"].mean(),
            }
        )
        .fillna(0)
        .reset_index()
        .rename(columns={"trade_date": "date"})
    )


def evaluate_surprise() -> pd.DataFrame:
    """Does novelty matter?  Compare plain sentiment vs surprise-weighted sentiment."""
    from src.classification.naive_bayes import gaussian_nb
    from src.classification.split import holdout_split, load_dataset
    from src.preprocessing.features import NUMERIC_FEATURES

    df = load_dataset()
    news = df[df.has_news == 1]
    fig, tab = get_path("figures"), get_path("tables")

    # 1. Do high-surprise news days move more? (absolute next-day return & volume)
    agg = dict(
        days=("symbol", "size"),
        abs_ret_today=("ret_1d", lambda r: r.abs().mean()),
        abs_next_ret=("next_ret", lambda r: r.abs().mean()),
        vol_ratio=("vol_ratio", "median"),
    )
    news = news.assign(
        surprise_bucket=pd.qcut(news.surprise_mean.rank(method="first"), 3, labels=["Old story", "Mixed", "New story"]),
        coverage_bucket=pd.cut(news.coverage, [-1, 0, 1, np.inf], labels=["Single", "Some", "Heavy"]),
    )
    move = news.groupby("surprise_bucket", observed=True).agg(**agg).round(3)
    cover = news.groupby("coverage_bucket", observed=True).agg(**agg).round(3)
    cover.to_csv(tab / "coverage_vs_move.csv")

    # 2. Does adding surprise improve the UP signal? (same model, with vs without)
    tr, te = holdout_split(df)
    base_feats = [f for f in NUMERIC_FEATURES if f not in SURPRISE_FEATURES]
    rows = []
    for name, feats in (("without surprise", base_feats), ("with surprise", NUMERIC_FEATURES)):
        p = gaussian_nb().fit(tr[feats], tr.label == "UP").predict_proba(te[feats])[:, 1]
        rows.append({"features": name, "up_roc_auc": round(roc_auc_score(te.label == "UP", p), 4)})
    auc = pd.DataFrame(rows)

    # 3. Correlation of plain vs surprise-weighted sentiment with today's return (reaction)
    corr = pd.DataFrame(
        {
            "feature": ["sent_mean", "sent_x_surprise"],
            "corr_with_today_return": [news.sent_mean.corr(news.ret_1d), news.sent_x_surprise.corr(news.ret_1d)],
            "corr_with_next_return": [news.sent_mean.corr(news.next_ret), news.sent_x_surprise.corr(news.next_ret)],
        }
    ).round(4)
    move.to_csv(tab / "surprise_vs_move.csv")
    auc.to_csv(tab / "surprise_auc.csv", index=False)
    corr.to_csv(tab / "surprise_correlation.csv", index=False)

    f, ax = plt.subplots(1, 3, figsize=(16, 4))
    move["abs_ret_today"].plot.bar(
        ax=ax[0], color=["#bbb", "#888", "#e07b39"], rot=0, title="Avg |return| by novelty vs previous days"
    )
    cover["abs_ret_today"].plot.bar(
        ax=ax[1], color=["#bbb", "#888", "#c0392b"], rot=0, title="Avg |return| by same-day coverage"
    )
    for a in ax[:2]:
        a.set_ylabel("%")
    corr.set_index("feature")[["corr_with_today_return", "corr_with_next_return"]].plot.bar(
        ax=ax[2], rot=0, title="Sentiment vs return correlation"
    )
    plt.tight_layout()
    plt.savefig(fig / "usp_news_surprise.png", dpi=150)
    plt.close()
    log.info("Coverage vs move:\n%s", cover)
    log.info("Surprise vs move:\n%s\nUP AUC:\n%s\nCorrelation:\n%s", move, auc, corr)
    return move


SURPRISE_FEATURES = ["surprise_mean", "surprise_max", "sent_x_surprise", "coverage"]

if __name__ == "__main__":
    evaluate_surprise()
