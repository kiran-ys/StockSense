"""Milestone 6.3 — Mirror Mode: mine the INVESTOR, not just the market  (USP · Module 2).

Every trade you log is stored with the market context at that moment
(RSI, trend, last-week move, news sentiment, VIX ... from the `categorical` table)
and its real outcome from price data:

  BUY  → Win if the stock rose > +1% within `horizon` trading days, Loss if it fell < −1%
  SELL → Win if the stock then fell (you avoided a drop), Loss if it rose (missed gain)

Apriori/FP-Growth then finds YOUR habits that lead to losses, e.g.
  {Action=BUY, Ret5d=WeekUp, Sent=Pos} → {Outcome=Loss}   ("buying the hype")
  {Action=SELL, VIX=High, Ret1d=BigDrop} → {Outcome=Loss}  ("panic selling")

A clearly-labelled SAMPLE investor (reason='SAMPLE') can be generated for the demo;
real trades are logged with `log_trade()`.
Run: python -m src.novel.mirror_mode
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

from src.utils.db import execute, read_sql
from src.utils.helpers import get_path
from src.utils.logger import get_logger

log = get_logger(__name__)
HORIZON = 5
CONTEXT_ATTRS = ["RSI", "Trend", "Ret1d", "Ret5d", "Volume", "Sent", "VIX", "Nifty"]
FRIENDLY = {
    ("Ret5d", "WeekUp"): "buying after a strong week (chasing)",
    ("Sent", "Pos"): "acting on positive hype news",
    ("RSI", "Overbought"): "buying when RSI says overbought",
    ("VIX", "High"): "trading on high-fear days",
    ("Ret1d", "BigDrop"): "acting right after a big drop",
    ("Ret1d", "BigRise"): "acting right after a big jump",
    ("Sent", "Neg"): "reacting to negative news",
    ("Sent", "NoNews"): "trading with no news to justify it",
    ("Trend", "BelowMA20"): "the stock is in a downtrend",
    ("Trend", "AboveMA20"): "the stock is in an uptrend",
    ("Volume", "Spike"): "volume is spiking",
    ("Nifty", "Down"): "the whole market is falling",
    ("Nifty", "Up"): "the whole market is rising",
    ("RSI", "Oversold"): "RSI says oversold",
    ("RSI", "Neutral"): "RSI gives no signal",
    ("Ret5d", "WeekDown"): "after a falling week",
    ("Ret1d", "Rise"): "the stock rose that day",
    ("Ret1d", "Drop"): "the stock dipped that day",
    ("VIX", "Low"): "the market is complacent (low fear)",
}


def _context(symbol: str, date: str) -> dict:
    """Market conditions for a trade. Empty if the pipeline has not built them yet (fresh install)
    or the stock is outside the analysed universe — the trade is still stored."""
    try:
        row = read_sql(
            "SELECT * FROM categorical WHERE symbol = ? AND date <= ? ORDER BY date DESC LIMIT 1", (symbol, date)
        )
    except Exception:
        return {}
    return {} if row.empty else {a: row.iloc[0][a] for a in CONTEXT_ATTRS}


def log_trade(
    date: str, symbol: str, side: str, qty: float, price: float, reason: str = "", is_paper: bool = True
) -> None:
    """Record a trade; market context is captured automatically."""
    ctx = _context(symbol, date)
    execute(
        "INSERT INTO trades (date, symbol, side, qty, price, reason, context_json, is_paper) "
        "VALUES (:date, :symbol, :side, :qty, :price, :reason, :ctx, :paper)",
        {
            "date": str(date),
            "symbol": symbol,
            "side": side.upper(),
            "qty": float(qty),
            "price": float(price),
            "reason": reason,
            "ctx": json.dumps(ctx),
            "paper": int(is_paper),
        },
    )


def trade_outcomes(horizon: int = HORIZON) -> pd.DataFrame:
    """Outcome of each trade after `horizon` days. Uses YOUR trades (imported or logged);
    the SAMPLE investor is only used when no real trades exist (Stage F.3)."""
    from src.investor.portfolio import real_trades

    trades, is_sample = real_trades()
    trade_outcomes.is_sample = is_sample
    if trades.empty:
        return trades
    trades = trades.assign(date=trades.date.dt.strftime("%Y-%m-%d"))
    px = read_sql("SELECT symbol, date, close FROM prices").sort_values(["symbol", "date"])
    px["fwd_ret"] = px.groupby("symbol")["close"].transform(lambda c: c.shift(-horizon) / c - 1) * 100
    t = trades.merge(px[["symbol", "date", "fwd_ret"]], on=["symbol", "date"], how="left").dropna(subset=["fwd_ret"])
    signed = np.where(t.side == "BUY", t.fwd_ret, -t.fwd_ret)
    t["outcome"] = np.select([signed > 1, signed < -1], ["Win", "Loss"], "Neutral")
    t["signed_ret"] = signed
    return t


def generate_sample_investor(n: int = 220, seed: int = 7) -> int:
    """Create a SAMPLE impulsive investor for the demo (FOMO buying + panic selling).

    Behaviour is simulated; outcomes come from REAL price history.
    """
    if read_sql("SELECT COUNT(*) n FROM trades WHERE COALESCE(reason, '') != 'SAMPLE'").n[0]:
        log.info("Real trades exist — the SAMPLE investor is not generated")
        return 0
    rng = np.random.default_rng(seed)
    cat = read_sql("SELECT * FROM categorical")
    px = read_sql("SELECT symbol, date, close FROM prices")
    cat = cat.merge(px, on=["symbol", "date"])
    fomo = cat[(cat.Ret5d == "WeekUp") | (cat.Sent == "Pos") | (cat.RSI == "Overbought")]
    panic = cat[(cat.VIX == "High") & cat.Ret1d.isin(["BigDrop", "Drop"])]
    calm = cat
    picks = [
        ("BUY", fomo.sample(int(n * 0.5), random_state=seed)),
        ("SELL", panic.sample(min(len(panic), int(n * 0.25)), random_state=seed)),
        ("BUY", calm.sample(int(n * 0.25), random_state=seed + 1)),
    ]
    execute("DELETE FROM trades WHERE reason = 'SAMPLE'")
    count = 0
    for side, rows in picks:
        for r in rows.itertuples():
            log_trade(r.date, r.symbol, side, float(rng.integers(1, 20)), r.close, "SAMPLE")
            count += 1
    log.info("Generated %d SAMPLE trades (simulated behaviour, real outcomes)", count)
    return count


def mine_behaviour(min_support: float = 0.04, min_lift: float = 1.2, min_trades: int = 10) -> tuple[pd.DataFrame, dict]:
    t = trade_outcomes()
    is_sample = getattr(trade_outcomes, "is_sample", True)
    t = t[t.outcome != "Neutral"] if len(t) else t
    if len(t) < 20:
        # too few decisive trades for reliable habits: report that instead of inventing patterns
        log.warning("Mirror Mode: only %d decisive trades — need about 20+ for habit mining", len(t))
        stats = {
            "trades": len(t),
            "win_rate": float((t.outcome == "Win").mean()) if len(t) else float("nan"),
            "avg_signed_ret": float(t.signed_ret.mean()) if len(t) else float("nan"),
            "is_sample": is_sample,
            "enough_data": False,
        }
        empty = pd.DataFrame(columns=["habit", "outcome", "n_trades", "support", "confidence", "lift", "antecedents"])
        return empty, stats
    ctx = pd.DataFrame([json.loads(c) if c else {} for c in t.context_json], index=t.index)
    basket = pd.concat(
        [
            ("Action=" + t.side).rename("Action"),
            ctx.apply(lambda s: s.name + "=" + s.astype(str)),
            ("Outcome=" + t.outcome).rename("Outcome"),
        ],
        axis=1,
    )
    items = pd.get_dummies(basket, prefix="", prefix_sep="").astype(bool)
    freq = fpgrowth(items, min_support=min_support, use_colnames=True, max_len=4)
    rules = association_rules(freq, metric="lift", min_threshold=min_lift)
    rules = rules[
        rules.consequents.map(lambda c: len(c) == 1 and next(iter(c)).startswith("Outcome="))
        & rules.antecedents.map(lambda a: any(i.startswith("Action=") for i in a))
    ]
    rules = rules.assign(
        outcome=rules.consequents.map(lambda c: next(iter(c)).split("=")[1]),
        n_trades=(rules.support * len(items)).round().astype(int),
        habit=rules.antecedents.map(lambda a: ", ".join(sorted(a))),
    )
    rules = rules[rules.n_trades >= min_trades].sort_values(["outcome", "lift"], ascending=[True, False])
    stats = {
        "trades": len(t),
        "win_rate": (t.outcome == "Win").mean(),
        "avg_signed_ret": t.signed_ret.mean(),
        "is_sample": is_sample,
        "enough_data": True,
    }
    rules[["habit", "outcome", "n_trades", "support", "confidence", "lift"]].round(3).to_csv(
        get_path("tables") / "mirror_mode_rules.csv", index=False
    )
    log.info(
        "Mirror Mode: %d decisive trades, win rate %.0f%%, %d habit rules",
        stats["trades"],
        100 * stats["win_rate"],
        len(rules),
    )
    return rules, stats


def bias_report(rules: pd.DataFrame, top: int = 5) -> list[str]:
    """Plain-language warnings from the strongest loss rules."""
    msgs = []
    for r in rules[rules.outcome == "Loss"].head(top).itertuples():
        parts = [FRIENDLY.get(tuple(i.split("=", 1)), i) for i in sorted(r.antecedents) if not i.startswith("Action=")]
        action = next(i for i in r.antecedents if i.startswith("Action=")).split("=")[1]
        msgs.append(
            f"When you {action} while "
            + " + ".join(parts)
            + f", you lost {r.confidence:.0%} of the time ({r.n_trades} trades, {r.lift:.1f}× your normal loss rate)."
        )
    return msgs


if __name__ == "__main__":
    if read_sql("SELECT COUNT(*) n FROM trades").n[0] == 0:
        generate_sample_investor()
    rules, stats = mine_behaviour()
    print(stats)
    print("\n".join(bias_report(rules)))
