"""Stage I — Lower-turnover strategy variants (pre-registered).

The daily champion strategy has a real edge (~0.19%/trade) but costs ~0.37% per round
trip. These variants try to keep the edge while trading less. They were FIXED IN CODE
BEFORE THEIR RESULTS WERE SEEN; adding more variants after looking would be data
snooping. Because four ideas are tested on the same period, the bar is raised:
a variant must beat 99% of random-entry runs (not 95%), plus the usual benchmark checks.

  conviction_top1   only days whose best score is in the model's top 1% historically; buy that 1 stock
  hold_while_top10  buy the top 3; keep a stock while it stays in the day's top 10 (fewer round trips)
  weekly_top3_h5    first trading day of each week: buy the top 3, hold 5 trading days
  rule_and_model    mean-reversion rule days, only stocks the model ranks in its top half (max 3)
Run: python -m src.backtest.variants
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.costs import CostModel
from src.backtest.engine import buy_and_hold, index_hold, open_prices, run_backtest
from src.backtest.lab import metrics, random_selections, rule_selections
from src.utils.db import get_connection, read_sql
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger

log = get_logger(__name__)
MIN_RANDOM_PCT = 99  # stricter than 95: four variants tested on one period


def _champion_oos() -> pd.DataFrame:
    oos = pd.read_csv(get_path("processed") / "oos_scores_h1.csv.gz", parse_dates=["date"])
    champ = read_sql("SELECT name FROM model_registry WHERE status = 'champion' AND horizon = 1")
    o = oos[oos.model == (champ.name[0] if len(champ) else "naive_bayes")].copy()
    o["pct"] = o.score.rank(pct=True)  # position in the whole out-of-sample history
    o["rank"] = o.groupby("date").score.rank(ascending=False, method="first")
    return o


def conviction_top1(o: pd.DataFrame) -> pd.DataFrame:
    best = o.sort_values("score", ascending=False).groupby("date").head(1)
    return best[best.pct >= 0.99][["date", "symbol"]]


def hold_while_top10(o: pd.DataFrame, k: int = 3, keep: int = 10) -> pd.DataFrame:
    rows, held = [], []
    for d, g in o.sort_values(["date", "rank"]).groupby("date"):
        top_keep = set(g[g["rank"] <= keep].symbol)
        held = [s for s in held if s in top_keep]
        for s in g.symbol:
            if len(held) >= k:
                break
            if s not in held:
                held.append(s)
        rows += [(d, s) for s in held]
    return pd.DataFrame(rows, columns=["date", "symbol"])


def weekly_top3(o: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    first = o.groupby(o.date.dt.to_period("W")).date.transform("min")
    w = o[o.date == first]
    return w.sort_values(["date", "rank"]).groupby("date").head(k)[["date", "symbol"]]


def rule_and_model(o: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    rules = rule_selections(50, o.date.min(), o.date.max())
    m = rules.merge(o[["date", "symbol", "rank", "score"]], on=["date", "symbol"])
    n = o.groupby("date").symbol.size().rename("n")
    m = m.merge(n, left_on="date", right_index=True)
    return m[m["rank"] <= m.n / 2].sort_values(["date", "rank"]).groupby("date").head(k)[["date", "symbol"]]


VARIANTS = {  # name → (selection builder, hold days)
    "conviction_top1": (conviction_top1, 1),
    "hold_while_top10": (hold_while_top10, 1),
    "weekly_top3_h5": (weekly_top3, 5),
    "rule_and_model": (rule_and_model, 1),
}


def run_variants(random_runs: int | None = None) -> pd.DataFrame:
    cfg = load_config()["backtest"]
    capital, rf = cfg["initial_capital_rs"], cfg["risk_free_pct"]
    runs = random_runs or cfg["random_runs"]
    costs = CostModel.from_config()
    prices = open_prices()
    o = _champion_oos()
    universe = {d: list(g.symbol) for d, g in o.groupby("date")}
    rows = []
    for name, (build, hold) in VARIANTS.items():
        sel = build(o)
        if sel.empty:
            rows.append({"strategy": name, "trades": 0, "verdict": "no trades"})
            continue
        net = run_backtest(sel, prices, hold=hold, capital=capital, costs=costs, name=name)
        gross = run_backtest(sel, prices, hold=hold, capital=capital, costs=CostModel.zero(), name=name)
        m, g = metrics(net, capital, rf), metrics(gross, capital, rf)
        sims = np.array(
            [
                run_backtest(
                    random_selections(sel, universe, s), prices, hold=hold, capital=capital, costs=costs
                ).equity.iloc[-1]
                / capital
                * 100
                - 100
                for s in range(runs)
            ]
        )
        start, end = net.equity.index[0], net.equity.index[-1]
        nifty = read_sql("SELECT date, close FROM global_indicators WHERE name = 'nifty50'")
        nifty = nifty.assign(date=pd.to_datetime(nifty.date)).set_index("date").close.sort_index()
        bench = [
            metrics(index_hold(nifty, start, end, capital), capital, rf),
            metrics(buy_and_hold(prices, sorted(o.symbol.unique()), start, end, capital, costs), capital, rf),
        ]
        best_ret, best_sharpe = max(b["total_return_pct"] for b in bench), max(b["sharpe"] for b in bench)
        pct = float((sims < m["total_return_pct"]).mean() * 100)
        fails = [
            f
            for f in [
                f"return {m['total_return_pct']:+.1f}% ≤ benchmark {best_ret:+.1f}%"
                if m["total_return_pct"] <= best_ret
                else None,
                f"Sharpe {m['sharpe']:.2f} ≤ benchmark {best_sharpe:.2f}" if m["sharpe"] <= best_sharpe else None,
                f"beats only {pct:.0f}% of random (needs {MIN_RANDOM_PCT}%)" if pct < MIN_RANDOM_PCT else None,
            ]
            if f
        ]
        rows.append(
            {
                **m,
                "strategy": name,
                "hold_days": hold,
                "trade_days": sel.date.nunique(),
                "gross_total_return_pct": g["total_return_pct"],
                "gross_avg_trade_pct": g["avg_trade_pct"],
                "benchmark_return_pct": best_ret,
                "random_percentile": pct,
                "alert_eligible": not fails,
                "verdict": "ALERT-ELIGIBLE" if not fails else "; ".join(fails),
            }
        )
    t = pd.DataFrame(rows)
    t.round(3).to_csv(get_path("tables") / "backtest_variants.csv", index=False)
    with get_connection() as conn:
        t.to_sql("backtest_variants", conn, if_exists="replace", index=False)
    log.info("Variants: %s", dict(zip(t.strategy, t.verdict)))
    return t


if __name__ == "__main__":
    t = run_variants()
    cols = [
        "strategy",
        "trades",
        "trade_days",
        "gross_total_return_pct",
        "total_return_pct",
        "gross_avg_trade_pct",
        "cost_drag_pct",
        "sharpe",
        "max_drawdown_pct",
        "random_percentile",
        "verdict",
    ]
    print(t[[c for c in cols if c in t]].round(2).to_string(index=False))
