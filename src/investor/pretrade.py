"""Stage F.4 — Pre-trade check: "before you buy or sell, here is what the data says".

For a stock and an action (BUY/SELL) on the latest data day it gathers:
  • YOUR habits (Mirror Mode) that match today's conditions + this action
  • validated, still-healthy market rules that match today (Rule Health)
  • Market Déjà Vu: what happened after the most similar past situations
  • the champion's calibrated probability of beating the Nifty
  • portfolio effects: weight / sector after a buy; holding period and tax term before a sell
It never says "buy" or "sell" — it lists evidence for and against so you decide.
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd

from src.utils.db import read_sql
from src.utils.logger import get_logger

log = get_logger(__name__)


def _today_context(symbol: str) -> tuple[str, dict]:
    from src.investor.signals import load_latest
    from src.novel.mirror_mode import CONTEXT_ATTRS
    from src.preprocessing.discretize import discretize
    from src.preprocessing.feature_selection import train_part

    # Latest day (no outcome yet), binned with the SAME cut-offs the rules were mined with
    latest = load_latest()
    row = latest[latest.symbol == symbol]
    if row.empty:
        return "", {}
    hist = read_sql("SELECT * FROM features")
    hist["date"] = pd.to_datetime(hist["date"])
    cats = discretize(row, ref=train_part(hist)).iloc[0]
    return str(row.date.iloc[0].date()), {a: cats[a] for a in CONTEXT_ATTRS if a in cats.index}


def pretrade_check(symbol: str, side: str, amount_rs: float | None = None) -> dict:
    from src.investor.portfolio import fifo, holdings, real_trades
    from src.novel.mirror_mode import bias_report, mine_behaviour

    symbol, side = symbol.upper(), side.upper()
    if side not in ("BUY", "SELL"):
        raise ValueError("side must be BUY or SELL")
    as_of, ctx = _today_context(symbol)
    if not ctx:
        raise ValueError(f"no data for {symbol}")
    items = {f"{k}={v}" for k, v in ctx.items()} | {f"Action={side}"}
    out: dict = {
        "symbol": symbol,
        "side": side,
        "as_of": as_of,
        "conditions": ctx,
        "for": [],
        "against": [],
        "notes": [],
    }

    # 1. your own habits
    rules, stats = mine_behaviour()
    out["habits_basis"] = {
        "trades": stats.get("trades", 0),
        "sample_data": stats.get("is_sample", True),
        "enough_data": stats.get("enough_data", False),
    }
    if len(rules) and "antecedents" in rules:
        mine = rules[rules.antecedents.map(lambda a: set(a) <= items and f"Action={side}" in a)]
        for msg in bias_report(mine[mine.outcome == "Loss"], top=3):
            out["against"].append(f"Your habit: {msg}")
        for r in mine[mine.outcome == "Win"].head(2).itertuples():
            out["for"].append(
                f"Your habit: in similar conditions this action won {r.confidence:.0%} "
                f"of the time ({r.n_trades} trades)"
            )
    if not out["habits_basis"]["enough_data"]:
        out["notes"].append(f"Mirror Mode needs ~20 decisive trades; it has {stats.get('trades', 0)}.")
    if out["habits_basis"]["sample_data"]:
        out["notes"].append("Habits are from the SAMPLE investor, not you — import your tradebook.")

    # 2. market rules that match today (validated and not dead)
    mr = read_sql(
        "SELECT r.antecedent, r.consequent, r.test_lift, h.health FROM rules r "
        "LEFT JOIN rule_health h ON h.rule_id = r.rule_id WHERE r.status = 'validated'"
    )
    mr = mr[mr.health.fillna("healthy") != "dead"]
    mr = mr[mr.antecedent.str.split(", ").map(lambda a: set(a) <= items)]
    good, bad = ("NEXT=UP", "NEXT=DOWN") if side == "BUY" else ("NEXT=DOWN", "NEXT=UP")
    for r in mr[mr.consequent == good].sort_values("test_lift", ascending=False).head(2).itertuples():
        out["for"].append(f"Market rule: {r.antecedent} → {r.consequent[5:]} (lift {r.test_lift:.1f}× on unseen data)")
    for r in mr[mr.consequent == bad].sort_values("test_lift", ascending=False).head(2).itertuples():
        out["against"].append(
            f"Market rule: {r.antecedent} → {r.consequent[5:]} (lift {r.test_lift:.1f}× on unseen data)"
        )

    # 3. champion signal + twin days (frozen journal)
    s = read_sql("SELECT * FROM signals WHERE symbol = :s ORDER BY as_of_date DESC LIMIT 1", {"s": symbol})
    if len(s):
        r = s.iloc[0]
        out["signal"] = {
            "p_beat_nifty": r.p_beat,
            "rank": int(r["rank"]),
            "horizon": int(r.horizon),
            "twins": {"up": int(r.twin_up), "flat": int(r.twin_flat), "down": int(r.twin_down)},
            "alert_eligible": bool(r.alert_eligible),
        }
        # only a clear lean counts: ≥55% supports buying, ≤45% supports selling
        bullish, bearish = r.p_beat >= 0.55, r.p_beat <= 0.45
        lean = None
        if bullish or bearish:
            lean = "for" if bullish == (side == "BUY") else "against"
        if lean:
            out[lean].append(
                f"Model: {r.p_beat:.0%} chance to beat the Nifty over {int(r.horizon)}d "
                f"(rank {int(r['rank'])}; research-only, not an after-cost edge)"
            )
        tw = r.twin_up - r.twin_down
        if abs(tw) >= 4:
            (out["for"] if (tw > 0) == (side == "BUY") else out["against"]).append(
                f"Similar past days: {int(r.twin_up)} rose, {int(r.twin_down)} fell next day"
            )

    # 4. portfolio effects
    trades, is_sample = real_trades()
    if not is_sample:
        h = holdings(trades)
        held = h[h.symbol == symbol]
        if side == "SELL":
            if held.empty:
                out["notes"].append("You do not hold this stock.")
            else:
                lots, _ = fifo(trades)
                oldest = min(lot.date for lot in lots[symbol])
                days = (pd.Timestamp(date.today()) - oldest).days
                term = "LTCG" if days >= 365 else "STCG"
                out["notes"].append(
                    f"Oldest lot held {days} days → {term} tax"
                    + (f"; {365 - days} days until it becomes long-term" if term == "STCG" else "")
                )
                if held.note.iloc[0]:
                    out["notes"].append(held.note.iloc[0])
        elif amount_rs:
            sec = read_sql(
                "SELECT industry FROM universe_membership WHERE symbol = :s AND industry IS NOT NULL LIMIT 1",
                {"s": symbol},
            )
            industry = sec.industry[0] if len(sec) else "Other"
            total = h.market_value.sum() + amount_rs
            new_w = (held.market_value.sum() + amount_rs) / total * 100
            sector_w = (h[h.industry == industry].market_value.sum() + amount_rs) / total * 100
            out["notes"].append(
                f"After this buy: {symbol} = {new_w:.0f}% of the portfolio, {industry} = {sector_w:.0f}%"
            )
            if new_w > 25 or sector_w > 40:
                out["against"].append(f"Concentration: {symbol} {new_w:.0f}% / {industry} {sector_w:.0f}% after buying")
    out["notes"].append("Decision support only — not investment advice.")
    return json.loads(json.dumps(out, default=str))
