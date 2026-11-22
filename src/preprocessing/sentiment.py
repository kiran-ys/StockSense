"""Milestone 3.2 — News sentiment (Module 1: Data Transformation, text → number).

VADER gives each headline a compound score in [-1, +1]. Generic VADER does not
know market language, so a small finance lexicon is added (domain adaptation):
"surges", "beats estimates", "downgrade", "plunges" etc.

Daily features per (symbol, trading day):
  sent_mean, sent_min, sent_max, sent_pos_share, sent_neg_share
"""

from __future__ import annotations

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.utils.db import execute
from src.utils.helpers import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)

FINANCE_LEXICON = {
    # positive
    "surge": 2.5,
    "surges": 2.5,
    "soar": 2.5,
    "soars": 2.5,
    "rally": 2.0,
    "rallies": 2.0,
    "jumps": 2.0,
    "gains": 1.5,
    "upgrade": 2.0,
    "upgraded": 2.0,
    "outperform": 1.8,
    "beats": 1.8,
    "record": 1.2,
    "bullish": 2.2,
    "buyback": 1.5,
    "dividend": 1.0,
    "rebound": 1.5,
    "rebounds": 1.5,
    "high": 0.8,
    "acquire": 0.8,
    "wins": 1.8,
    "profit": 1.2,
    # negative
    "plunge": -2.8,
    "plunges": -2.8,
    "crash": -3.0,
    "slump": -2.5,
    "slumps": -2.5,
    "tumbles": -2.5,
    "falls": -1.8,
    "fall": -1.5,
    "drops": -1.8,
    "decline": -1.6,
    "declines": -1.6,
    "downgrade": -2.2,
    "downgraded": -2.2,
    "bearish": -2.2,
    "misses": -1.8,
    "loss": -2.0,
    "losses": -2.0,
    "selloff": -2.5,
    "slips": -1.5,
    "worst": -2.5,
    "probe": -1.8,
    "penalty": -2.0,
    "fraud": -3.0,
    "layoffs": -2.0,
    "weak": -1.5,
    "cut": -1.0,
}

_analyzer: SentimentIntensityAnalyzer | None = None


def analyzer() -> SentimentIntensityAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
        _analyzer.lexicon.update(FINANCE_LEXICON)
    return _analyzer


def score(text: str) -> float:
    return analyzer().polarity_scores(text)["compound"]


def score_news(news: pd.DataFrame, write_back: bool = True) -> pd.DataFrame:
    """Add `sentiment` to every headline; optionally persist into the news table."""
    df = news.copy()
    df["sentiment"] = df["headline"].map(score)
    if write_back and "id" in df:
        execute(
            "UPDATE news SET sentiment = :s WHERE id = :i",
            [{"s": float(s), "i": int(i)} for s, i in zip(df["sentiment"], df["id"])],
        )
    log.info(
        "Scored %d headlines: mean %.3f, %.0f%% positive, %.0f%% negative",
        len(df),
        df.sentiment.mean(),
        100 * (df.sentiment > 0.05).mean(),
        100 * (df.sentiment < -0.05).mean(),
    )
    return df


def daily_sentiment(news_aligned: pd.DataFrame) -> pd.DataFrame:
    """Aggregate scored, trading-day-aligned news to daily features."""
    cfg = load_config()["features"]
    g = news_aligned.groupby(["symbol", "trade_date"])["sentiment"]
    out = (
        pd.DataFrame(
            {
                "sent_mean": g.mean(),
                "sent_min": g.min(),
                "sent_max": g.max(),
                "sent_pos_share": g.apply(lambda s: (s > cfg["sentiment_pos"]).mean()),
                "sent_neg_share": g.apply(lambda s: (s < cfg["sentiment_neg"]).mean()),
            }
        )
        .reset_index()
        .rename(columns={"trade_date": "date"})
    )
    return out
