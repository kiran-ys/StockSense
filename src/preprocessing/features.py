"""Milestone 3.3 + 3.6 — Feature engineering and target labels (Module 1).

Every feature for date t uses only information available at NSE close on t.
The label is the NEXT day's return (t → t+1), so it is the only forward-looking column.

Run the whole preprocessing stage: python -m src.preprocessing.features
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.novel.news_surprise import daily_surprise, score_surprise
from src.novel.news_surprise import write_back as write_surprise
from src.preprocessing.cleaning import clean_news, clean_prices
from src.preprocessing.missing_data import drop_incomplete, fill_global, fill_sentiment, missing_report
from src.preprocessing.sentiment import daily_sentiment, score_news
from src.utils.db import get_connection
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger
from src.wrangling.loaders import load_table
from src.wrangling.merger import aggregate_news, align_news_to_trading_days, global_wide

log = get_logger(__name__)

GLOBAL_COLS = ["nifty50", "india_vix", "sp500", "nasdaq", "usd_inr", "crude_oil"]
SENT_COLS = ["sent_mean", "sent_min", "sent_max", "sent_pos_share", "sent_neg_share"]
NUMERIC_FEATURES = [
    "ret_1d",
    "ret_5d",
    "gap_pct",
    "range_pct",
    "close_ma5",
    "close_ma20",
    "ma5_ma20",
    "rsi14",
    "vol_ratio",
    "volatility_10d",
    "nifty_ret",
    "vix_level",
    "vix_chg",
    "sp500_ret_prev",
    "nasdaq_ret_prev",
    "usdinr_ret",
    "crude_ret_prev",
    "news_count",
    "has_news",
    *SENT_COLS,
    "surprise_mean",
    "surprise_max",
    "sent_x_surprise",
    "coverage",  # USP: News Surprise (Phase 6)
]


def rsi(close: pd.Series, period: int) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing), 0–100."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(~(loss == 0) | gain.isna(), 100.0)  # no losses at all → RSI = 100


def make_label(next_ret: pd.Series, up: float, down: float) -> pd.Series:
    lab = pd.Series(np.where(next_ret > up, "UP", np.where(next_ret < down, "DOWN", "FLAT")), index=next_ret.index)
    return lab.where(next_ret.notna())


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    f = load_config()["features"]
    g = df.groupby("symbol", group_keys=False)
    df["ret_1d"] = g["close"].pct_change() * 100
    df["ret_5d"] = g["close"].pct_change(5) * 100
    df["gap_pct"] = (df["open"] / g["close"].shift(1) - 1) * 100
    df["range_pct"] = (df["high"] - df["low"]) / df["close"] * 100
    ma_s = g["close"].transform(lambda s: s.rolling(f["ma_short"]).mean())
    ma_l = g["close"].transform(lambda s: s.rolling(f["ma_long"]).mean())
    df["close_ma5"] = (df["close"] / ma_s - 1) * 100
    df["close_ma20"] = (df["close"] / ma_l - 1) * 100
    df["ma5_ma20"] = (ma_s / ma_l - 1) * 100
    df["rsi14"] = g["close"].transform(lambda s: rsi(s, f["rsi_period"]))
    df["vol_ratio"] = df["volume"] / g["volume"].transform(lambda v: v.rolling(f["ma_long"]).mean())
    df["volatility_10d"] = g["ret_1d"].transform(lambda r: r.rolling(10).std())
    return df


def add_global_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("symbol", group_keys=False)
    df["nifty_ret"] = g["nifty50"].pct_change() * 100
    df["vix_level"] = df["india_vix"]
    df["vix_chg"] = g["india_vix"].pct_change() * 100
    df["sp500_ret_prev"] = g["sp500"].pct_change() * 100  # already previous-session aligned
    df["nasdaq_ret_prev"] = g["nasdaq"].pct_change() * 100
    df["usdinr_ret"] = g["usd_inr"].pct_change() * 100
    df["crude_ret_prev"] = g["crude_oil"].pct_change() * 100
    return df


def build_features(save: bool = True) -> pd.DataFrame:
    cfg = load_config()
    prices, _ = clean_prices(load_table("prices"))
    from src.acquisition.quality import quarantined_symbols

    q = quarantined_symbols()
    if q:
        log.warning("Excluding quarantined symbols from analysis: %s", q)
        prices = prices[~prices.symbol.isin(q)]
    news_raw = load_table("news")
    news, _ = clean_news(news_raw)
    news = score_news(news)
    news = score_surprise(news)
    write_surprise(news)

    days = pd.DatetimeIndex(prices["date"].unique())
    aligned = align_news_to_trading_days(news, days)
    df = (
        prices.merge(aggregate_news(aligned), on=["symbol", "date"], how="left")
        .merge(daily_sentiment(aligned), on=["symbol", "date"], how="left")
        .merge(daily_surprise(aligned), on=["symbol", "date"], how="left")
        .merge(global_wide(load_table("global_indicators"), days), on="date", how="left")
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    df["news_count"] = df["news_count"].fillna(0).astype(int)
    df["headlines"] = df["headlines"].fillna("")

    log.info("Missing values before handling:\n%s", missing_report(df))
    df = fill_global(df, GLOBAL_COLS)
    df = fill_sentiment(df, SENT_COLS + ["surprise_mean", "surprise_max", "sent_x_surprise", "coverage"])
    df = add_price_features(df)
    df = add_global_features(df)

    lab = cfg["labels"]
    df["next_ret"] = df.groupby("symbol")["close"].pct_change().shift(-1) * 100
    df["next_ret"] = df["next_ret"].where(df["symbol"].eq(df["symbol"].shift(-1)))
    df["label"] = make_label(df["next_ret"], lab["up_threshold"], lab["down_threshold"])

    # Latest day per stock has no label yet → keep it separately for live prediction
    latest = df.groupby("symbol").tail(1).copy()
    df = drop_incomplete(df, NUMERIC_FEATURES + ["label"])
    log.info(
        "Feature table: %d rows × %d features. Labels: %s",
        len(df),
        len(NUMERIC_FEATURES),
        df["label"].value_counts().to_dict(),
    )
    if save:
        save_features(df, latest)
    return df


def save_features(df: pd.DataFrame, latest: pd.DataFrame) -> None:
    out = get_path("processed")
    cols = ["symbol", "date", "close", *NUMERIC_FEATURES, "next_ret", "label"]
    t = df[cols].assign(date=df["date"].dt.strftime("%Y-%m-%d"))
    t.to_csv(out / "features.csv", index=False)
    t.to_hdf(out / "features.h5", key="features", mode="w", format="table")
    latest[["symbol", "date", "close", *NUMERIC_FEATURES, "headlines"]].assign(
        date=latest["date"].dt.strftime("%Y-%m-%d")
    ).to_csv(out / "latest.csv", index=False)
    with get_connection() as conn:
        t.to_sql("features", conn, if_exists="replace", index=False)
    log.info("Saved features.csv/.h5, latest.csv and DB table 'features'")


if __name__ == "__main__":
    build_features()
