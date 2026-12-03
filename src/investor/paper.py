"""Stage G — Paper trading and the go / no-go review.

G.1 Live signals only. A frozen signal counts as LIVE only if it was generated before the
    target day's market open (09:15 IST). Anything generated later (catch-up runs, rebuilt
    data) stays in the journal but is excluded from the live record — no hindsight.
G.2 Paper portfolio. Every day the paper portfolio is RECOMPUTED from the frozen live
    signals with the Stage D engine (next-open execution, Indian delivery costs, STCG tax).
    Inputs are append-only, so the result cannot be edited or drift.
G.3 Review. After `paper.min_live_days` live trading days the review compares live with the
    backtest and gives GO / NO-GO; before that it says NOT YET. GO needs ALL of:
      • ≥ min_live_days of live signals
      • paper net return (after costs + tax) above the Nifty over the same days
      • live top-20% beat rate significantly above 50% (95% lower bound > 0.5)
      • the strategy is alert-eligible in the latest Stage D backtest
    Even GO means "small, fixed amounts, manual orders" — a documented decision, not automation.
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

from src.backtest.costs import CostModel
from src.backtest.engine import index_hold, open_prices, run_backtest
from src.backtest.lab import metrics
from src.utils.db import get_connection, read_sql
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger

log = get_logger(__name__)
OPEN_IST = "09:15"


def live_signals() -> pd.DataFrame:
    """Frozen signals that were generated before their target day's open."""
    s = read_sql("SELECT * FROM signals")
    if s.empty:
        return s
    gen = pd.to_datetime(s.generated_at, utc=True)
    open_utc = pd.to_datetime(s.target_date + " " + OPEN_IST).dt.tz_localize("Asia/Kolkata").dt.tz_convert("UTC")
    s["is_live"] = gen < open_utc
    return s


def paper_portfolio(k: int | None = None) -> dict:
    cfg = load_config()
    k = k or cfg["paper"]["top_k"]
    capital = cfg["backtest"]["initial_capital_rs"]
    s = live_signals()
    live = s[s.is_live] if len(s) else s
    out = {
        "k": k,
        "live_days": int(live.as_of_date.nunique()) if len(live) else 0,
        "excluded_late_signals": int((~s.is_live).sum()) if len(s) else 0,
    }
    if live.empty:
        return out
    sel = (
        # score_pct (vs full history) is comparable even if a day's signals were recorded in two batches
        live.sort_values(["as_of_date", "score_pct"], ascending=[True, False])
        .groupby("as_of_date")
        .head(k)
        .assign(date=lambda d: pd.to_datetime(d.as_of_date))[["date", "symbol"]]
    )
    prices = open_prices()
    horizon = int(live.horizon.iloc[0])
    net = run_backtest(sel, prices, hold=horizon, capital=capital, costs=CostModel.from_config(), name="paper_net")
    gross = run_backtest(sel, prices, hold=horizon, capital=capital, costs=CostModel.zero(), name="paper_gross")
    out["net"], out["gross"] = net, gross
    if len(net.equity) >= 2:
        nifty = read_sql("SELECT date, close FROM global_indicators WHERE name = 'nifty50'")
        nifty = nifty.assign(date=pd.to_datetime(nifty.date)).set_index("date").close.sort_index()
        out["nifty"] = index_hold(nifty, net.equity.index[0], net.equity.index[-1], capital)
        rf = cfg["backtest"]["risk_free_pct"]
        out["metrics"] = {
            "net": metrics(net, capital, rf),
            "gross": metrics(gross, capital, rf),
            "nifty": metrics(out["nifty"], capital, rf),
        }
        with get_connection() as conn:
            curves = (
                pd.concat(
                    [
                        net.equity.rename("paper_net"),
                        gross.equity.rename("paper_gross"),
                        out["nifty"].equity.rename("nifty50"),
                    ],
                    axis=1,
                )
                .sort_index()
                .ffill()
            )
            curves.reset_index(names="date").to_sql("paper_equity", conn, if_exists="replace", index=False)
            net.trades.to_sql("paper_trades", conn, if_exists="replace", index=False)
    return out


def wilson_lower(successes: int, n: int, z: float = 1.96) -> float:
    """95% lower confidence bound of a proportion (Wilson score interval)."""
    if n == 0:
        return 0.0
    p = successes / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def review() -> dict:
    cfg = load_config()["paper"]
    pp = paper_portfolio()
    s = live_signals()
    live = s[s.is_live & s.beat.notna()] if len(s) else s
    top = live[live.score_pct >= 0.8] if len(live) else live
    beats, n = (int(top.beat.sum()), len(top)) if len(top) else (0, 0)
    try:
        bt = read_sql("SELECT * FROM backtest_results WHERE kind = 'strategy' AND strategy LIKE 'naive_bayes_top3%'")
        bt_row = bt.iloc[0] if len(bt) else None
    except Exception:
        bt_row = None
    m = pp.get("metrics", {})
    checks = {
        f"≥ {cfg['min_live_days']} live days": pp["live_days"] >= cfg["min_live_days"],
        "paper net return > Nifty": bool(m) and m["net"]["total_return_pct"] > m["nifty"]["total_return_pct"],
        "top-20% beat rate significantly > 50%": n > 0 and wilson_lower(beats, n) > 0.5,
        "alert-eligible in the backtest": bool(bt_row is not None and bt_row.alert_eligible),
    }
    decision = "NOT YET" if pp["live_days"] < cfg["min_live_days"] else "GO" if all(checks.values()) else "NO-GO"
    live_edge = pp["gross"].trades.ret_pct.mean() if "gross" in pp and len(pp["gross"].trades) else np.nan
    bt_edge = float(bt_row.gross_avg_trade_pct) if bt_row is not None else np.nan
    rep = {
        "decision": decision,
        "checks": {k: bool(v) for k, v in checks.items()},  # numpy.bool is not JSON-serialisable
        "live_days": pp["live_days"],
        "excluded_late_signals": pp["excluded_late_signals"],
        "live_top20_beat_rate": beats / n if n else None,
        "live_top20_n": n,
        "live_top20_beat_rate_lower95": wilson_lower(beats, n) if n else None,
        "live_edge_per_trade_pct": live_edge,
        "backtest_edge_per_trade_pct": bt_edge,
        "edge_decay_pct": (1 - live_edge / bt_edge) * 100 if bt_edge and not np.isnan(live_edge) else None,
        "paper": {k: m.get(k, {}).get("total_return_pct") for k in ("net", "gross", "nifty")},
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    _write_markdown(rep)
    log.info(
        "Paper review: %s (%d live days, %d late signals excluded)",
        decision,
        rep["live_days"],
        rep["excluded_late_signals"],
    )
    return rep


def _fmt(x, pct=True):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:+.2f}%" if pct else f"{x:.0%}")


def _write_markdown(r: dict) -> None:
    lines = [
        f"# StockSense paper-trading review — {r['generated_at'][:10]}",
        "",
        f"**Decision: {r['decision']}**",
        "",
        f"Live days: {r['live_days']} (late signals excluded: {r['excluded_late_signals']})",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    lines += [f"| {k} | {'✅' if v else '❌'} |" for k, v in r["checks"].items()]
    lines += [
        "",
        "| Measure | Live (paper) | Backtest |",
        "|---|---|---|",
        f"| Edge per trade before costs | {_fmt(r['live_edge_per_trade_pct'])} "
        f"| {_fmt(r['backtest_edge_per_trade_pct'])} |",
        f"| Top-20% beat the Nifty | {_fmt(r['live_top20_beat_rate'], False)} (n={r['live_top20_n']}, "
        f"95% lower bound {_fmt(r['live_top20_beat_rate_lower95'], False)}) | – |",
        f"| Paper return after costs & tax | {_fmt(r['paper']['net'])} | – |",
        f"| Paper return before costs | {_fmt(r['paper']['gross'])} | – |",
        f"| Nifty 50 over the same days | {_fmt(r['paper']['nifty'])} | – |",
        "",
        "NOT YET = keep the system running daily. NO-GO = do not trade it with real money. "
        "GO = small, fixed amounts, manual orders only, and keep reviewing.",
        "",
        "_Decision-support tool, not investment advice._",
    ]
    path = get_path("tables").parent / "paper_review.md"
    path.write_text("\n".join(lines))
    # machine-readable decision, read by the live signal labels (High-conviction needs GO)
    (path.parent / "paper_review.json").write_text(
        json.dumps({"decision": r["decision"], "generated_at": r["generated_at"]})
    )


if __name__ == "__main__":
    import json

    print(json.dumps({k: v for k, v in review().items()}, indent=1, default=str))
