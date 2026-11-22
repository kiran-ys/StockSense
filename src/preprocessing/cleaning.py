"""Milestone 3.1a — Data cleaning (Module 1: Data Cleaning / noise removal).

News noise handled:
  • whitespace / HTML entities / non-printable characters
  • exact and near-duplicate headlines (same text after normalisation)
  • templated, auto-generated headlines with no new information
    (e.g. "TCS Prediction for Monday: 5 Oct 2026")
  • very short or mostly non-English headlines
Price noise handled: non-positive prices, zero volume, duplicated dates.
"""
from __future__ import annotations

import html
import re

import pandas as pd

from src.utils.logger import get_logger

log = get_logger(__name__)

NOISE_PATTERNS = [
    r"\bprediction for (today|tomorrow|monday|tuesday|wednesday|thursday|friday)\b",
    r"\bshare price (?:today|live)\b",
    r"\bstocks? to (?:buy|watch) today\b",
]
_NOISE_RE = re.compile("|".join(NOISE_PATTERNS), re.IGNORECASE)


def normalise_text(s: str) -> str:
    s = html.unescape(str(s))
    s = re.sub(r"[^\x20-\x7E₹]", " ", s)        # keep printable ASCII + ₹
    return re.sub(r"\s+", " ", s).strip()


def ascii_ratio(s: str) -> float:
    return sum(c.isascii() for c in s) / max(len(s), 1)


def clean_news(news: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return cleaned news and a report of how many rows each step removed."""
    report: dict[str, int] = {"input": len(news)}
    df = news.copy()
    df = df[df["headline"].astype(str).map(ascii_ratio) >= 0.9]
    report["non_english"] = report["input"] - len(df)

    df["headline"] = df["headline"].map(normalise_text)
    before = len(df)
    df = df[~df["headline"].str.contains(_NOISE_RE)]
    report["templated_noise"] = before - len(df)

    before = len(df)
    df = df[df["headline"].str.split().str.len() >= 4]
    report["too_short"] = before - len(df)

    before = len(df)
    key = df["headline"].str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True)
    df = df.loc[~pd.concat([df["symbol"], key], axis=1).duplicated()]
    report["near_duplicates"] = before - len(df)

    report["output"] = len(df)
    log.info("News cleaning: %s", report)
    return df.reset_index(drop=True), report


def clean_prices(prices: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    report = {"input": len(prices)}
    df = prices.drop_duplicates(["symbol", "date"])
    report["duplicates"] = report["input"] - len(df)
    bad = (df[["open", "high", "low", "close"]] <= 0).any(axis=1) | (df["volume"] <= 0)
    report["invalid_rows"] = int(bad.sum())
    df = df[~bad]
    report["output"] = len(df)
    log.info("Price cleaning: %s", report)
    return df.sort_values(["symbol", "date"]).reset_index(drop=True), report
