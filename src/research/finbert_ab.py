"""Stage I — FinBERT vs VADER: does a finance-trained language model read the news better,
and does that improve the champion?  (optional: needs requirements-nlp.txt)

Model: ProsusAI/finbert (Hugging Face). Score = P(positive) − P(negative) ∈ [−1, 1].
Scores are cached in the derived table `news_finbert` (id, finbert) — scored once, reused.

Two tests, both on information available at the close of each day:
  1. Reading quality — correlation of each day's average headline score with the
     stock's SAME-day return (does the score agree with how the market reacted?).
  2. Usefulness — swap the five VADER sentiment features for FinBERT versions in the
     research dataset and rerun the champion's purged walk-forward (1-day excess return).
Production switches to FinBERT only if (2) improves the IC t-stat; otherwise VADER stays.
Run: python -m src.research.finbert_ab
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.db import get_connection, read_sql
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger

log = get_logger(__name__)
MODEL = "ProsusAI/finbert"


def score_headlines(batch_size: int = 64) -> pd.DataFrame:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    news = read_sql("SELECT id, headline FROM news")
    try:
        done = read_sql("SELECT id, finbert FROM news_finbert")
    except Exception:
        done = pd.DataFrame(columns=["id", "finbert"])
    todo = news[~news.id.isin(done.id)]
    if len(todo):
        tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
        labels = {v.lower(): k for k, v in model.config.id2label.items()}
        scores = []
        with torch.no_grad():
            for i in range(0, len(todo), batch_size):
                enc = tok(
                    list(todo.headline.iloc[i : i + batch_size]),
                    padding=True,
                    truncation=True,
                    max_length=64,
                    return_tensors="pt",
                )
                p = torch.softmax(model(**enc).logits, dim=-1).numpy()
                scores.extend(p[:, labels["positive"]] - p[:, labels["negative"]])
                if (i // batch_size) % 20 == 0:
                    log.info("FinBERT scored %d / %d headlines", i + len(enc["input_ids"]), len(todo))
        new = pd.DataFrame({"id": todo.id.values, "finbert": np.array(scores, dtype=float)})
        with get_connection() as conn:
            new.to_sql("news_finbert", conn, if_exists="append", index=False)
        done = pd.concat([done, new], ignore_index=True)
    return done


def _daily(news: pd.DataFrame, col: str) -> pd.DataFrame:
    from src.wrangling.merger import align_news_to_trading_days

    days = pd.DatetimeIndex(read_sql("SELECT DISTINCT date FROM prices").date.pipe(pd.to_datetime))
    a = align_news_to_trading_days(news.assign(date=pd.to_datetime(news.date)), days)
    g = a.groupby(["symbol", "trade_date"])[col]
    return (
        pd.DataFrame(
            {
                "sent_mean": g.mean(),
                "sent_min": g.min(),
                "sent_max": g.max(),
                "sent_pos_share": g.apply(lambda s: (s > 0.05).mean()),
                "sent_neg_share": g.apply(lambda s: (s < -0.05).mean()),
            }
        )
        .reset_index()
        .rename(columns={"trade_date": "date"})
    )


def run_ab() -> dict:
    from src.research.dataset import build_dataset
    from src.research.evaluation import walk_forward

    fb = score_headlines()
    news = read_sql("SELECT id, symbol, date, sentiment FROM news WHERE sentiment IS NOT NULL").merge(fb, on="id")
    agree = news[["sentiment", "finbert"]].corr().iloc[0, 1]
    sign_agree = float((np.sign(news.sentiment.round(2)) == np.sign(news.finbert.round(2))).mean())

    df, feats = build_dataset()
    sent_cols = ["sent_mean", "sent_min", "sent_max", "sent_pos_share", "sent_neg_share"]
    fbd = _daily(news, "finbert")
    alt = df.drop(columns=sent_cols).merge(fbd, on=["symbol", "date"], how="left")
    alt[sent_cols] = alt[sent_cols].fillna(0.0)

    # 1. reading quality: same-day return vs daily sentiment, news days only
    news_days = df.has_news == 1
    read_vader = df.loc[news_days, "sent_mean"].corr(df.loc[news_days, "ret_1d"])
    read_fin = alt.loc[alt.has_news == 1, "sent_mean"].corr(alt.loc[alt.has_news == 1, "ret_1d"])

    # 2. usefulness: champion walk-forward with each sentiment version
    _, s_v = walk_forward(df, feats, 1)
    _, s_f = walk_forward(alt, feats, 1)
    nb_v, nb_f = (s[s.model == "naive_bayes"].iloc[0] for s in (s_v, s_f))
    better = nb_f.ic_tstat > nb_v.ic_tstat and nb_f.mean_ic > nb_v.mean_ic
    res = {
        "headlines": len(news),
        "corr_vader_finbert": round(float(agree), 3),
        "same_sign_share": round(sign_agree, 3),
        "reading_corr_same_day_return": {"vader": round(float(read_vader), 4), "finbert": round(float(read_fin), 4)},
        "champion_walk_forward_1d": {
            "vader": {"mean_ic": round(float(nb_v.mean_ic), 4), "ic_tstat": round(float(nb_v.ic_tstat), 2)},
            "finbert": {"mean_ic": round(float(nb_f.mean_ic), 4), "ic_tstat": round(float(nb_f.ic_tstat), 2)},
        },
        "decision": "switch to FinBERT" if better else "keep VADER (FinBERT did not improve the champion)",
    }
    pd.json_normalize(res).T.to_csv(get_path("tables") / "finbert_vs_vader.csv", header=["value"])
    log.info("FinBERT A/B: %s", res)
    if load_config().get("nlp", {}).get("auto_switch", False) and better:
        log.warning("auto_switch is on, but switching production sentiment is left as a manual decision")
    return res


if __name__ == "__main__":
    import json

    print(json.dumps(run_ab(), indent=1))
