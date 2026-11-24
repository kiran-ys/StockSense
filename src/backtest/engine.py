"""Stage D.1 — Daily backtester with realistic execution.

Timeline for a signal computed after the close of day t (data is final ~18:00 IST):
    buy  at the OPEN of the next trading day (t+1)
    sell at the OPEN of trading day t+1+hold   (hold = horizon in trading days)
Capital is split into `hold` tranches so overlapping holds never use more than 100%.
A stock still selected when its tranche rolls over is KEPT (no needless round trip).
Every buy and sell pays the CostModel; tax is charged per financial year on net gains.

Only out-of-sample scores (walk-forward, model trained on earlier data) may be fed in.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.backtest.costs import CostModel, stcg_tax


@dataclass
class BacktestResult:
    name: str
    equity: pd.Series  # portfolio value at each trading day's open (₹)
    trades: pd.DataFrame  # one row per closed position
    costs_rs: float
    tax_rs: float
    params: dict = field(default_factory=dict)


def open_prices() -> pd.DataFrame:
    from src.utils.db import read_sql

    p = read_sql("SELECT symbol, date, open, close FROM prices")
    p["date"] = pd.to_datetime(p["date"])
    return p


def run_backtest(
    selections: pd.DataFrame,
    prices: pd.DataFrame,
    hold: int = 1,
    capital: float = 100_000,
    costs: CostModel | None = None,
    name: str = "strategy",
) -> BacktestResult:
    """selections: rows (date, symbol) = stocks to own, decided after the close of `date`."""
    costs = costs or CostModel.from_config()
    opens = prices.pivot(index="date", columns="symbol", values="open").sort_index()
    days = opens.index
    pos_of = {d: i for i, d in enumerate(days)}
    picks: dict[int, list[str]] = {}
    for d, g in selections.groupby("date"):
        i = pos_of.get(pd.Timestamp(d))
        if i is not None and i + 1 < len(days):
            picks[i + 1] = list(g.symbol)  # executed at the next open

    cash = [capital / hold] * hold  # tranche cash
    holdings: list[dict[str, tuple[float, float, pd.Timestamp]]] = [
        {} for _ in range(hold)
    ]  # sym → (shares, cost basis, entry)
    trades, equity, total_cost = [], {}, 0.0
    start = min(picks) if picks else len(days)
    for i in range(start, len(days)):
        day, px = days[i], opens.iloc[i]
        t = (i - start) % hold
        if i in picks or holdings[t]:
            target = [s for s in picks.get(i, []) if pd.notna(px.get(s))]
            # sell what is no longer wanted
            for s in list(holdings[t]):
                if s in target or pd.isna(px.get(s)):
                    continue
                sh, basis, entry = holdings[t].pop(s)
                value = sh * px[s]
                c = costs.sell_cost(value)
                cash[t] += value - c
                total_cost += c
                trades.append(
                    {
                        "symbol": s,
                        "entry_date": entry,
                        "exit_date": day,
                        "pnl": value - c - basis,
                        "ret_pct": (value - c) / basis * 100 - 100,
                    }
                )
            # buy new names with equal shares of the tranche's value
            new = [s for s in target if s not in holdings[t]]
            if new:
                tranche_value = cash[t] + sum(
                    sh * px.get(s, np.nan) for s, (sh, _, _) in holdings[t].items() if pd.notna(px.get(s))
                )
                per = min(tranche_value / max(len(target), 1), cash[t] / len(new))
                for s in new:
                    gross = per / (1 + costs.buy_cost(per) / per) if per > 0 else 0
                    if gross <= 0:
                        continue
                    c = costs.buy_cost(gross)
                    holdings[t][s] = (gross / px[s], gross + c, day)
                    cash[t] -= gross + c
                    total_cost += c
        equity[day] = sum(cash) + sum(
            sh * px.get(s, np.nan) if pd.notna(px.get(s)) else basis
            for h in holdings
            for s, (sh, basis, _) in h.items()
        )
    trades = pd.DataFrame(trades, columns=["symbol", "entry_date", "exit_date", "pnl", "ret_pct"])
    eq = pd.Series(equity, dtype=float).sort_index()
    tax_by_fy = stcg_tax(trades, costs.stcg_tax_pct)
    tax = float(tax_by_fy.sum()) if len(tax_by_fy) else 0.0
    if len(eq) and tax:
        eq.iloc[-1] -= tax  # charged when due; shown at the end
    return BacktestResult(name, eq, trades, total_cost, tax, {"hold": hold, "capital": capital})


def buy_and_hold(
    prices: pd.DataFrame,
    symbols: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    capital: float = 100_000,
    costs: CostModel | None = None,
    name: str = "buy_and_hold",
) -> BacktestResult:
    """Equal-weight buy at the first open, hold to the end (one round of costs)."""
    costs = costs or CostModel.from_config()
    opens = prices.pivot(index="date", columns="symbol", values="open").sort_index().loc[start:end]
    first = opens.iloc[0]
    syms = [s for s in symbols if pd.notna(first.get(s))]
    per = capital / len(syms)
    shares, total_cost = {}, 0.0
    for s in syms:
        gross = per / (1 + costs.buy_cost(per) / per)
        shares[s] = gross / first[s]
        total_cost += costs.buy_cost(gross)
    eq = opens[syms].ffill().mul(pd.Series(shares)).sum(axis=1)
    exit_cost = sum(costs.sell_cost(eq.iloc[-1] / len(syms)) for _ in syms)
    eq.iloc[-1] -= exit_cost
    total_cost += exit_cost
    gain = eq.iloc[-1] - capital
    trades = pd.DataFrame(
        [
            {
                "symbol": "ALL",
                "entry_date": opens.index[0],
                "exit_date": opens.index[-1],
                "pnl": gain,
                "ret_pct": gain / capital * 100,
            }
        ]
    )
    tax = max(gain, 0) * costs.stcg_tax_pct / 100 if (opens.index[-1] - opens.index[0]).days < 365 else 0.0
    eq.iloc[-1] -= tax
    return BacktestResult(name, eq, trades, total_cost, tax, {"symbols": len(syms)})


def index_hold(
    index_close: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    capital: float = 100_000,
    name: str = "nifty50_index",
) -> BacktestResult:
    """Nifty 50 price index (proxy for a low-cost index ETF; dividends and ETF fees ignored)."""
    s = index_close.loc[start:end].dropna()
    eq = s / s.iloc[0] * capital
    return BacktestResult(name, eq, pd.DataFrame(), 0.0, 0.0, {})
