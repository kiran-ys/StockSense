"""Stage E.2 / G.1 — Signal journal.

`record_signals()` freezes today's champion signals into the `signals` table. Rows are
insert-only (unique per as_of_date × symbol × model version), so a call can never be
edited after the fact. `fill_outcomes()` later writes the realised return / excess
return once the horizon has passed — the only columns that are ever updated, and only
while still empty.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.acquisition.nse import trading_days
from src.utils.db import execute, read_sql, write_df
from src.utils.logger import get_logger

log = get_logger(__name__)


def _next_trading_day(d: str) -> str | None:
    nxt = [x for x in trading_days(d, (pd.Timestamp(d) + pd.Timedelta(days=10)).strftime("%Y-%m-%d")) if x > d]
    return nxt[0] if nxt else None


def record_signals() -> pd.DataFrame:
    from src.investor.signals import compute_signals

    sig, meta, _ = compute_signals()
    ch = meta.get("champion")
    if ch is None:
        log.warning("No champion model — nothing recorded in the signal journal")
        return pd.DataFrame()
    try:
        eligible = set(read_sql("SELECT strategy FROM backtest_results WHERE alert_eligible = 1").strategy)
    except Exception:
        eligible = set()
    as_of = str(sig.date.max())
    rows = pd.DataFrame(
        {
            "as_of_date": as_of,
            "target_date": _next_trading_day(as_of),
            "symbol": sig.symbol,
            "model_name": ch["name"],
            "model_version": ch["version"],
            "horizon": ch["horizon"],
            "score": sig.p_up_pct,
            "p_beat": sig.p_up,
            "score_pct": sig.p_up_pct,
            "rank": sig.rank_today,
            "strength": sig.signal,
            "up_rules": sig.up_rules,
            "down_rules": sig.down_rules,
            "twin_up": sig.twin_up,
            "twin_flat": sig.twin_flat,
            "twin_down": sig.twin_down,
            "twin_median": sig.twin_median,
            "sentiment": sig.sentiment,
            "news_count": sig.news_count,
            "close": sig.close,
            "alert_eligible": int(any(s.startswith(ch["name"]) for s in eligible)),
        }
    )
    n = write_df(rows, "signals")  # append-only: a re-run the same day changes nothing
    log.info(
        "Signal journal: %d new frozen signals for %s (target %s, model %s v%s)",
        n,
        as_of,
        rows.target_date.iloc[0],
        ch["name"],
        ch["version"],
    )
    return rows


def fill_outcomes() -> int:
    """Fill realised outcomes for signals whose horizon has passed (close as_of → close as_of+h)."""
    pending = read_sql("SELECT id, as_of_date, symbol, horizon FROM signals WHERE outcome_filled_at IS NULL")
    if pending.empty:
        return 0
    px = read_sql("SELECT symbol, date, close FROM prices")
    nifty = read_sql("SELECT date, close FROM global_indicators WHERE name = 'nifty50'").set_index("date").close
    closes = px.pivot(index="date", columns="symbol", values="close").sort_index()
    days = list(closes.index)
    updates = []
    for r in pending.itertuples():
        if r.as_of_date not in days:
            continue
        i = days.index(r.as_of_date)
        if i + r.horizon >= len(days):
            continue  # horizon not finished yet
        d0, d1 = days[i], days[i + r.horizon]
        p0, p1 = closes.at[d0, r.symbol], closes.at[d1, r.symbol]
        n0, n1 = nifty.get(d0), nifty.get(d1)
        if any(pd.isna(x) for x in (p0, p1, n0, n1)):
            continue
        ret, exc = (p1 / p0 - 1) * 100, (p1 / p0 - n1 / n0) * 100
        updates.append({"i": int(r.id), "r": float(ret), "e": float(exc), "b": int(exc > 0)})
    if updates:
        execute(
            "UPDATE signals SET actual_ret = :r, actual_excess = :e, beat = :b, "
            "outcome_filled_at = CURRENT_TIMESTAMP WHERE id = :i AND outcome_filled_at IS NULL",
            updates,
        )
    log.info(
        "Signal journal: outcomes filled for %d signals (%d still pending)", len(updates), len(pending) - len(updates)
    )
    return len(updates)


def journal_stats() -> dict:
    s = read_sql("SELECT * FROM signals WHERE beat IS NOT NULL")
    if s.empty:
        return {"evaluated": 0}
    top = s[s.score_pct >= 0.8]
    return {
        "evaluated": len(s),
        "days": s.as_of_date.nunique(),
        "beat_rate_all": float(s.beat.mean()),
        "beat_rate_top20": float(top.beat.mean()) if len(top) else np.nan,
        "avg_excess_top20": float(top.actual_excess.mean()) if len(top) else np.nan,
    }
