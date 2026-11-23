"""Stage C.1/C.2 — research dataset: features v2 + multi-horizon excess-return targets.

Targets (C.2) for horizon h trading days:
    fwd_ret_h    = stock return from close t to close t+h
    excess_h     = fwd_ret_h − Nifty 50 return over the same window
    y_h          = 1 if excess_h > 0 (the stock beat the index) else 0
Removing the index return takes out the market-wide effect that dominated V1 signals,
so models must find STOCK-SPECIFIC information.

Features v2 (C.1), all known at the close of day t:
    • V1 features (price, technical, global, sentiment, news coverage)
    • cross-sectional ranks per date (0–1): momentum, volatility, volume, RSI, sentiment
    • relative strength vs Nifty over 5/20/60 days, distance from 52-week high/low
    • sector one-hot + return relative to the sector's same-day average
Earnings-date proximity is NOT included: no reliable free source of historical
results dates was found (documented limitation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.features import NUMERIC_FEATURES
from src.utils.db import read_sql
from src.utils.helpers import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)

RANK_COLS = ["ret_1d", "ret_5d", "ret_20d", "volatility_10d", "vol_ratio", "rsi14", "sent_mean", "news_count"]


def _prices() -> pd.DataFrame:
    p = read_sql("SELECT symbol, date, close FROM prices")
    p["date"] = pd.to_datetime(p["date"])
    return p.sort_values(["symbol", "date"])


def _nifty() -> pd.Series:
    g = read_sql("SELECT date, close FROM global_indicators WHERE name = 'nifty50'")
    return g.assign(date=pd.to_datetime(g.date)).set_index("date").close.sort_index()


def add_targets(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    p = _prices()
    nifty = _nifty()
    out = df.copy()
    for h in horizons:
        fwd = p.assign(fwd=p.groupby("symbol").close.shift(-h) / p.close - 1)[["symbol", "date", "fwd"]]
        n_fwd = (nifty.shift(-h) / nifty - 1).rename("n_fwd")
        fwd = fwd.merge(n_fwd, left_on="date", right_index=True, how="left")
        fwd[f"fwd_ret_{h}"] = fwd.fwd * 100
        fwd[f"excess_{h}"] = (fwd.fwd - fwd.n_fwd) * 100
        out = out.merge(fwd[["symbol", "date", f"fwd_ret_{h}", f"excess_{h}"]], on=["symbol", "date"], how="left")
        out[f"y_{h}"] = (out[f"excess_{h}"] > 0).astype(float).where(out[f"excess_{h}"].notna())
    return out


def add_features_v2(df: pd.DataFrame) -> pd.DataFrame:
    p = _prices()
    nifty = _nifty()
    g = p.groupby("symbol").close
    extra = p.assign(
        ret_20d=g.pct_change(20) * 100,
        ret_60d=g.pct_change(60) * 100,
        dist_52w_high=(p.close / g.transform(lambda s: s.rolling(250, min_periods=60).max()) - 1) * 100,
        dist_52w_low=(p.close / g.transform(lambda s: s.rolling(250, min_periods=60).min()) - 1) * 100,
    )[["symbol", "date", "ret_20d", "ret_60d", "dist_52w_high", "dist_52w_low"]]
    out = df.merge(extra, on=["symbol", "date"], how="left")
    for w in (5, 20, 60):
        n_ret = (nifty / nifty.shift(w) - 1).mul(100).rename(f"nifty_ret_{w}")
        out = out.merge(n_ret, left_on="date", right_index=True, how="left")
        src = "ret_5d" if w == 5 else f"ret_{w}d"
        out[f"rs_{w}d"] = out[src] - out[f"nifty_ret_{w}"]
        out = out.drop(columns=f"nifty_ret_{w}")
    # cross-sectional ranks (same date, across stocks) — robust to market-wide moves
    for c in RANK_COLS:
        out[f"xs_{c}"] = out.groupby("date")[c].rank(pct=True)
    # sector features
    sec = read_sql("SELECT DISTINCT symbol, industry FROM universe_membership WHERE industry IS NOT NULL")
    out = out.merge(sec.drop_duplicates("symbol"), on="symbol", how="left")
    out["industry"] = out["industry"].fillna("Other")
    out["sector_rel_1d"] = out.ret_1d - out.groupby(["date", "industry"]).ret_1d.transform("mean")
    out["sector_rel_5d"] = out.ret_5d - out.groupby(["date", "industry"]).ret_5d.transform("mean")
    return out


def feature_list(df: pd.DataFrame) -> list[str]:
    v2 = [
        "ret_20d",
        "ret_60d",
        "dist_52w_high",
        "dist_52w_low",
        "rs_5d",
        "rs_20d",
        "rs_60d",
        "sector_rel_1d",
        "sector_rel_5d",
        *[f"xs_{c}" for c in RANK_COLS],
    ]
    return [c for c in [*NUMERIC_FEATURES, *v2] if c in df.columns]


def build_dataset() -> tuple[pd.DataFrame, list[str]]:
    f = read_sql("SELECT * FROM features")
    f["date"] = pd.to_datetime(f["date"])
    horizons = load_config()["research"]["horizons"]
    df = add_features_v2(f)
    df = add_targets(df, horizons)
    feats = feature_list(df)
    df = df.dropna(subset=feats).sort_values(["date", "symbol"]).reset_index(drop=True)
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    log.info(
        "Research dataset: %d rows, %d stocks, %d features, %s → %s; target base rates %s",
        len(df),
        df.symbol.nunique(),
        len(feats),
        df.date.min().date(),
        df.date.max().date(),
        {h: round(df[f"y_{h}"].mean(), 3) for h in horizons},
    )
    return df, feats
