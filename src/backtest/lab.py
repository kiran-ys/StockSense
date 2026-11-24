"""Stage D.3–D.5 — Strategies, benchmarks, metrics and the promotion gate.

Strategies (all on OUT-OF-SAMPLE walk-forward scores, so no look-ahead):
  • model_top{k}_h{h}   — buy the k stocks a model ranks highest, hold h days
  • rule_mean_reversion — buy stocks with a big daily drop on a high-VIX day (the validated
                          rule family from Phase 4 / Stage C), at most k per day, hold 1 day
Benchmarks:
  • nifty50_index       — hold the index (proxy for a cheap index ETF)
  • equal_weight_hold   — buy all universe stocks once, hold
  • random              — same number of picks per day chosen at random, same engine and
                          costs, repeated `random_runs` times → a distribution
Promotion gate (D.5): a strategy is ALERT-ELIGIBLE only if, after costs and tax, it
  beats the Nifty AND equal-weight hold on total return, has a higher Sharpe than both,
  and beats `min_random_percentile`% of random strategies.
Run: python -m src.backtest.lab
"""

from __future__ import annotations

import json
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest.costs import CostModel
from src.backtest.engine import BacktestResult, buy_and_hold, index_hold, open_prices, run_backtest
from src.utils.db import get_connection, read_sql
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


# ------------------------------------------------------------------ metrics
def metrics(r: BacktestResult, capital: float, rf_pct: float, days: int | None = None) -> dict:
    eq = r.equity.dropna()
    if len(eq) < 2:
        return {"strategy": r.name}
    rets = eq.pct_change().dropna()
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    total = eq.iloc[-1] / capital - 1
    vol = rets.std() * np.sqrt(252)
    rf_d = rf_pct / 100 / 252
    downside = rets[rets < rf_d].std() * np.sqrt(252)
    dd = (eq / eq.cummax() - 1).min()
    t = r.trades
    return {
        "strategy": r.name,
        "total_return_pct": total * 100,
        "cagr_pct": ((1 + total) ** (1 / years) - 1) * 100,
        "volatility_pct": vol * 100,
        "sharpe": (rets.mean() - rf_d) / rets.std() * np.sqrt(252) if rets.std() > 0 else 0.0,
        "sortino": (rets.mean() - rf_d) * 252 / downside if downside > 0 else 0.0,
        "max_drawdown_pct": dd * 100,
        "trades": len(t),
        "win_rate_pct": (t.pnl > 0).mean() * 100 if len(t) else np.nan,
        "avg_trade_pct": t.ret_pct.mean() if len(t) else np.nan,
        "costs_rs": r.costs_rs,
        "tax_rs": r.tax_rs,
        "cost_drag_pct": r.costs_rs / capital * 100,
        "start": str(eq.index[0].date()),
        "end": str(eq.index[-1].date()),
    }


# ------------------------------------------------------------------ strategy selections
def model_selections(oos: pd.DataFrame, model: str, k: int) -> pd.DataFrame:
    o = oos[oos.model == model]
    return o.sort_values(["date", "score"], ascending=[True, False]).groupby("date").head(k)[["date", "symbol"]]


def rule_selections(k: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    cats = read_sql("SELECT symbol, date, Ret1d, VIX FROM categorical")
    feats = read_sql("SELECT symbol, date, ret_1d FROM features")
    c = cats.merge(feats, on=["symbol", "date"])
    c["date"] = pd.to_datetime(c.date)
    c = c[(c.date >= start) & (c.date <= end) & (c.Ret1d == "BigDrop") & (c.VIX == "High")]
    return c.sort_values(["date", "ret_1d"]).groupby("date").head(k)[["date", "symbol"]]


def random_selections(template: pd.DataFrame, universe_by_date: dict, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d, g in template.groupby("date"):
        pool = universe_by_date.get(d, [])
        if pool:
            rows += [(d, s) for s in rng.choice(pool, size=min(len(g), len(pool)), replace=False)]
    return pd.DataFrame(rows, columns=["date", "symbol"])


# ------------------------------------------------------------------ the lab
def run_lab(horizon: int = 1) -> dict:
    cfg = load_config()["backtest"]
    capital, rf = cfg["initial_capital_rs"], cfg["risk_free_pct"]
    costs = CostModel.from_config()
    prices = open_prices()
    oos = pd.read_csv(get_path("processed") / f"oos_scores_h{horizon}.csv.gz", parse_dates=["date"])
    start, end = oos.date.min(), prices.date.max()
    universe_by_date = {d: list(g.symbol) for d, g in oos.groupby("date")}
    champ = read_sql("SELECT name FROM model_registry WHERE status = 'champion' AND horizon = :h", {"h": horizon})
    models = sorted({*champ.name, "decision_tree", "baseline_reversal_5d"})

    strategies: dict[str, pd.DataFrame] = {}
    for k in cfg["top_k"]:
        for m in models:
            strategies[f"{m}_top{k}_h{horizon}"] = model_selections(oos, m, k)
        strategies[f"rule_mean_reversion_top{k}"] = rule_selections(k, start, end)

    results = [
        run_backtest(sel, prices, hold=horizon, capital=capital, costs=costs, name=n) for n, sel in strategies.items()
    ]
    gross = {
        n: run_backtest(sel, prices, hold=horizon, capital=capital, costs=CostModel.zero(), name=n)
        for n, sel in strategies.items()
    }
    first_trade = min(r.equity.index[0] for r in results if len(r.equity))
    universe = sorted(oos.symbol.unique())
    nifty = read_sql("SELECT date, close FROM global_indicators WHERE name = 'nifty50'")
    nifty = nifty.assign(date=pd.to_datetime(nifty.date)).set_index("date").close.sort_index()
    benches = [
        index_hold(nifty, first_trade, end, capital),
        buy_and_hold(prices, universe, first_trade, end, capital, costs, "equal_weight_hold"),
    ]

    rows = [metrics(r, capital, rf) | {"kind": "strategy"} for r in results]
    for r in rows:
        g = metrics(gross[r["strategy"]], capital, rf)
        r["gross_total_return_pct"] = g.get("total_return_pct")
        r["gross_avg_trade_pct"] = g.get("avg_trade_pct")  # = break-even round-trip cost
        r["round_trip_cost_pct"] = costs.round_trip_pct(capital / max(int(r["strategy"].split("top")[1][0]), 1))
    rows += [metrics(b, capital, rf) | {"kind": "benchmark"} for b in benches]
    table = pd.DataFrame(rows)

    # random benchmark distribution, matched to each strategy's pick frequency
    rand_dist = {}
    for n, sel in strategies.items():
        sims = [
            run_backtest(
                random_selections(sel, universe_by_date, seed),
                prices,
                hold=horizon,
                capital=capital,
                costs=costs,
                name="random",
            ).equity.iloc[-1]
            / capital
            * 100
            - 100
            for seed in range(cfg["random_runs"])
        ]
        rand_dist[n] = np.array(sims)
    table["random_median_return_pct"] = table.strategy.map(
        lambda n: np.median(rand_dist[n]) if n in rand_dist else np.nan
    )
    table["random_percentile"] = [
        (rand_dist[r.strategy] < r.total_return_pct).mean() * 100 if r.strategy in rand_dist else np.nan
        for r in table.itertuples()
    ]

    # D.5 promotion gate
    b = table[table.kind == "benchmark"].set_index("strategy")
    best_ret, best_sharpe = b.total_return_pct.max(), b.sharpe.max()
    verdicts = []
    for r in table.itertuples():
        if r.kind != "strategy":
            verdicts.append("benchmark")
            continue
        fails = []
        if r.total_return_pct <= best_ret:
            fails.append(f"return {r.total_return_pct:+.1f}% ≤ best benchmark {best_ret:+.1f}%")
        if r.sharpe <= best_sharpe:
            fails.append(f"Sharpe {r.sharpe:.2f} ≤ benchmark {best_sharpe:.2f}")
        if r.random_percentile < cfg["min_random_percentile"]:
            fails.append(f"beats only {r.random_percentile:.0f}% of random")
        verdicts.append("ALERT-ELIGIBLE" if not fails else "; ".join(fails))
    table["verdict"] = verdicts
    table["alert_eligible"] = table.verdict == "ALERT-ELIGIBLE"
    table["run_at"] = datetime.now().isoformat(timespec="seconds")
    table["horizon"] = horizon

    tab, fig = get_path("tables"), get_path("figures")
    table.round(3).to_csv(tab / f"backtest_h{horizon}.csv", index=False)
    with get_connection() as conn:
        table.to_sql("backtest_results", conn, if_exists="replace", index=False)
        curves = pd.concat([r.equity.rename(r.name) for r in [*results, *benches]], axis=1).sort_index().ffill()
        curves.reset_index(names="date").to_sql("backtest_equity", conn, if_exists="replace", index=False)
    _plot(results, benches, rand_dist, table, capital, fig, horizon)
    eligible = table[table.alert_eligible].strategy.tolist()
    log.info(
        "Backtest h=%dd %s → %s: %d strategies, alert-eligible: %s",
        horizon,
        first_trade.date(),
        end.date(),
        len(results),
        eligible or "NONE",
    )
    return {"table": table, "eligible": eligible, "costs_round_trip_pct": costs.round_trip_pct(capital / 3)}


def _plot(results, benches, rand_dist, table, capital, fig, horizon):
    plt.figure(figsize=(11, 5.5))
    for r in benches:
        plt.plot(r.equity / capital * 100 - 100, lw=2.2, ls="--", label=r.name)
    best = table[table.kind == "strategy"].sort_values("total_return_pct", ascending=False).strategy.head(4)
    for r in results:
        if r.name in set(best):
            plt.plot(r.equity / capital * 100 - 100, lw=1.3, label=r.name)
    plt.axhline(0, c="grey", lw=0.8)
    plt.ylabel("return % (after costs & tax)")
    plt.legend(fontsize=8)
    plt.title(f"Backtest (out-of-sample, next-open execution, Indian delivery costs), h={horizon}d")
    plt.tight_layout()
    plt.savefig(fig / f"backtest_equity_h{horizon}.png", dpi=150)
    plt.close()
    top = best.iloc[0]
    plt.figure(figsize=(8, 4.5))
    plt.hist(rand_dist[top], bins=30, color="#bbb", label="random picks (same frequency)")
    plt.axvline(table.set_index("strategy").loc[top, "total_return_pct"], c="tab:red", lw=2, label=top)
    plt.xlabel("total return % after costs")
    plt.legend()
    plt.title("Strategy vs random-entry distribution")
    plt.tight_layout()
    plt.savefig(fig / f"backtest_vs_random_h{horizon}.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    out = run_lab()
    t = out["table"]
    cols = [
        "strategy",
        "total_return_pct",
        "gross_total_return_pct",
        "sharpe",
        "max_drawdown_pct",
        "trades",
        "win_rate_pct",
        "cost_drag_pct",
        "tax_rs",
        "random_percentile",
        "verdict",
    ]
    print(t[cols].round(2).to_string(index=False))
    print(json.dumps({"alert_eligible": out["eligible"]}))
