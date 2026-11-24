"""Stage F.1/F.2 — Holdings, P&L and portfolio risk from your trades.

Holdings use FIFO lots (sales are matched against the oldest purchase first — also how
Indian capital-gains holding periods are counted). Realised P&L is before charges.
Gains on lots held < 1 year are short-term (STCG), otherwise long-term (LTCG).

Risk view (F.2): sector weights + concentration (HHI), portfolio beta to the Nifty 50,
drawdown of the reconstructed daily portfolio value, and recent news mood per holding.
SAMPLE (demo) trades are excluded unless no real trades exist.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src.utils.db import read_sql, write_df
from src.utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class Lot:
    qty: float
    price: float
    date: pd.Timestamp


def real_trades(include_paper: bool = True) -> tuple[pd.DataFrame, bool]:
    """Your trades (imported or logged). Falls back to SAMPLE trades only if there are none."""
    t = read_sql("SELECT * FROM trades")
    t["date"] = pd.to_datetime(t["date"])
    real = t[t.reason.fillna("") != "SAMPLE"]
    if not include_paper:
        real = real[real.is_paper == 0]
    return (real, False) if len(real) else (t, True)


def fifo(trades: pd.DataFrame) -> tuple[dict[str, deque], pd.DataFrame]:
    """Replay trades in date order. Returns open lots per symbol and realised P&L rows."""
    lots: dict[str, deque] = {}
    realised = []
    for r in trades.sort_values(["date", "id"]).itertuples():
        q = lots.setdefault(r.symbol, deque())
        if r.side == "BUY":
            q.append(Lot(r.qty, r.price, r.date))
            continue
        left = r.qty
        while left > 1e-9 and q:
            lot = q[0]
            used = min(lot.qty, left)
            held = (r.date - lot.date).days
            realised.append(
                {
                    "symbol": r.symbol,
                    "sell_date": r.date,
                    "buy_date": lot.date,
                    "qty": used,
                    "buy_price": lot.price,
                    "sell_price": r.price,
                    "pnl": used * (r.price - lot.price),
                    "holding_days": held,
                    "term": "LTCG" if held >= 365 else "STCG",
                }
            )
            lot.qty -= used
            left -= used
            if lot.qty <= 1e-9:
                q.popleft()
        if left > 1e-9:
            log.warning(
                "%s: sold %.0f more than held on %s (short or missing buy in the import)", r.symbol, left, r.date.date()
            )
    return lots, pd.DataFrame(realised)


def holdings(trades: pd.DataFrame | None = None) -> pd.DataFrame:
    trades = real_trades()[0] if trades is None else trades
    lots, _ = fifo(trades)
    last = read_sql(
        "SELECT p.symbol, p.close, p.date FROM prices p JOIN (SELECT symbol, MAX(date) d FROM prices "
        "GROUP BY symbol) m ON p.symbol = m.symbol AND p.date = m.d"
    )
    sector = read_sql("SELECT DISTINCT symbol, industry FROM universe_membership WHERE industry IS NOT NULL")
    rows = []
    for sym, q in lots.items():
        qty = sum(lot.qty for lot in q)
        if qty <= 1e-9:
            continue
        cost = sum(lot.qty * lot.price for lot in q)
        oldest = min(lot.date for lot in q)
        rows.append(
            {
                "symbol": sym,
                "qty": qty,
                "avg_price": cost / qty,
                "invested": cost,
                "first_buy": oldest.date().isoformat(),
                "days_held_oldest": (pd.Timestamp(date.today()) - oldest).days,
            }
        )
    h = pd.DataFrame(rows, columns=["symbol", "qty", "avg_price", "invested", "first_buy", "days_held_oldest"])
    h = h.merge(last.rename(columns={"close": "last_price", "date": "price_date"}), on="symbol", how="left")
    h = h.merge(sector.drop_duplicates("symbol"), on="symbol", how="left")
    h["industry"] = h.industry.fillna("Other")
    h["market_value"] = h.qty * h.last_price.fillna(h.avg_price)
    h["unrealised_pnl"] = h.market_value - h.invested
    h["unrealised_pct"] = h.unrealised_pnl / h.invested * 100
    total = h.market_value.sum()
    h["weight_pct"] = h.market_value / total * 100 if total else 0.0
    # A demerger after the first buy splits the cost basis between two companies; the price
    # history is not adjusted for that, so this holding's P&L is not reliable until you
    # apportion the cost (your broker's contract note / the company's cost-split notice).
    dem = read_sql("SELECT symbol, date FROM corporate_actions WHERE action = 'demerger'")
    flagged = {
        s
        for s, d in zip(dem.symbol, dem.date)
        if (h.symbol == s).any() and h.loc[h.symbol == s, "first_buy"].iloc[0] < d
    }
    h["note"] = h.symbol.map(
        lambda s: "demerger after purchase — cost basis needs splitting, P&L unreliable" if s in flagged else ""
    )
    return h.sort_values("market_value", ascending=False).reset_index(drop=True)


def save_holdings(h: pd.DataFrame) -> None:
    from src.utils.db import execute

    execute("DELETE FROM portfolio")
    if len(h):
        write_df(h[["symbol", "qty", "avg_price"]].assign(updated_on=date.today().isoformat()), "portfolio")


def value_history(trades: pd.DataFrame) -> pd.Series:
    """Daily market value of the positions you held (from your trades and closing prices)."""
    px = read_sql("SELECT symbol, date, close FROM prices")
    px["date"] = pd.to_datetime(px.date)
    closes = px.pivot(index="date", columns="symbol", values="close").sort_index().ffill()
    closes = closes[closes.index >= trades.date.min()]
    signed = trades.assign(q=np.where(trades.side == "BUY", trades.qty, -trades.qty))
    pos = signed.pivot_table(index="date", columns="symbol", values="q", aggfunc="sum").reindex(closes.index).fillna(0)
    pos = pos.cumsum().clip(lower=0)
    syms = [s for s in pos.columns if s in closes.columns]
    return (pos[syms] * closes[syms]).sum(axis=1)


def risk_report(trades: pd.DataFrame | None = None) -> dict:
    trades, is_sample = real_trades() if trades is None else (trades, False)
    h = holdings(trades)
    _, realised = fifo(trades)
    out: dict = {"is_sample": is_sample, "holdings": h, "realised": realised}
    if h.empty:
        return out
    sectors = h.groupby("industry").weight_pct.sum().sort_values(ascending=False)
    hhi = float(((h.weight_pct / 100) ** 2).sum())
    out["sectors"] = sectors
    out["concentration"] = {
        "hhi": hhi,
        "effective_stocks": 1 / hhi if hhi else 0,
        "top_holding_pct": float(h.weight_pct.max()),
        "top_sector_pct": float(sectors.max()),
        "warnings": [
            w
            for w in [
                f"{sectors.index[0]} is {sectors.iloc[0]:.0f}% of the portfolio" if sectors.iloc[0] > 40 else None,
                f"{h.symbol[0]} alone is {h.weight_pct[0]:.0f}%" if h.weight_pct[0] > 25 else None,
            ]
            if w
        ],
    }
    # beta of each holding vs Nifty over the last 120 trading days, then value-weighted
    px = read_sql("SELECT symbol, date, close FROM prices")
    nifty = read_sql("SELECT date, close FROM global_indicators WHERE name = 'nifty50'").set_index("date").close
    rets = px.pivot(index="date", columns="symbol", values="close").sort_index().pct_change().tail(120)
    n_ret = nifty.reindex(rets.index).pct_change()
    betas = {s: rets[s].cov(n_ret) / n_ret.var() for s in h.symbol if s in rets.columns and n_ret.var() > 0}
    h["beta"] = h.symbol.map(betas)
    out["beta"] = float((h.beta.fillna(1) * h.weight_pct / 100).sum())
    hist = value_history(trades)
    if len(hist) > 2 and hist.max() > 0:
        out["value_history"] = hist
        out["max_drawdown_pct"] = float((hist / hist.cummax() - 1).min() * 100)
    news = read_sql(
        "SELECT symbol, AVG(sentiment) mood, COUNT(*) n FROM news WHERE date >= :d GROUP BY symbol",
        {"d": (pd.Timestamp(date.today()) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")},
    )
    out["holdings"] = h.merge(
        news.rename(columns={"mood": "news_mood_7d", "n": "headlines_7d"}), on="symbol", how="left"
    )
    if len(realised):
        out["realised_by_term"] = realised.groupby("term").pnl.sum().to_dict()
    return out


if __name__ == "__main__":
    r = risk_report()
    print("sample data" if r["is_sample"] else "your trades")
    print(r["holdings"].round(2).to_string(index=False))
    for k in ("concentration", "beta", "max_drawdown_pct", "realised_by_term"):
        print(k, r.get(k))
