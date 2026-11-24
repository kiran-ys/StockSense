"""Stage B.5 — Data-quality gates.

Each check returns (status, n_issues, detail) and is stored in `dq_results`.
  severity "error" → `run_gates()` raises DataQualityError, so downstream jobs
                     (features, models, signals) never run on bad data.
  severity "warn"  → logged and stored only.
Some issues are auto-repaired first from NSE's official bhavcopy (zero-volume vendor
bars, missing trading days), then re-checked.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from src.acquisition.nse import fetch_bhavcopy, session_closed, trading_days
from src.utils.db import read_sql, write_df
from src.utils.helpers import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


class DataQualityError(RuntimeError):
    pass


def _prices() -> pd.DataFrame:
    return read_sql("SELECT symbol, date, open, high, low, close, volume, source FROM prices")


# ------------------------------------------------------------------ checks
def check_duplicates(p: pd.DataFrame):
    n = int(p.duplicated(["symbol", "date"]).sum())
    return n == 0, n, "duplicate (symbol, date) rows"


def check_null_prices(p: pd.DataFrame):
    """Empty OHLC values (comparisons with NaN are silently False, so test them explicitly)."""
    bad = p[p[["open", "high", "low", "close"]].isna().any(axis=1)]
    return bad.empty, len(bad), f"bars with empty prices, e.g. {bad.head(3)[['symbol', 'date']].values.tolist()}"


def check_ohlc_sane(p: pd.DataFrame):
    bad = p[
        (p[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (p.high < p.low)
        | (p.close > p.high * 1.001)
        | (p.close < p.low * 0.999)
    ]
    return bad.empty, len(bad), f"impossible OHLC, e.g. {bad.head(3)[['symbol', 'date']].values.tolist()}"


def check_zero_volume(p: pd.DataFrame):
    bad = p[p.volume <= 0]
    return bad.empty, len(bad), f"zero-volume bars on dates {sorted(bad.date.unique())[:5]}"


def check_non_trading_bars(p: pd.DataFrame):
    hol = set(read_sql("SELECT date FROM trading_calendar WHERE is_trading = 0").date)
    bad = p[p.date.isin(hol)]
    return bad.empty, len(bad), f"bars on holidays/weekends {sorted(bad.date.unique())[:5]}"


def missing_days(p: pd.DataFrame, lookback_days: int = 30) -> pd.DataFrame:
    """(symbol, date) pairs expected in the recent window but absent."""
    start = (date.today() - timedelta(days=lookback_days)).isoformat()
    days = [d for d in trading_days(start, date.today().isoformat()) if session_closed(d)]
    have = set(zip(p.symbol, p.date))
    first = p.groupby("symbol").date.min()
    rows = [(s, d) for s in first.index for d in days if d >= first[s] and (s, d) not in have]
    return pd.DataFrame(rows, columns=["symbol", "date"])


def check_missing_recent(p: pd.DataFrame):
    m = missing_days(p)
    return m.empty, len(m), f"missing recent trading days, e.g. {m.head(5).values.tolist()}"


def check_freshness(p: pd.DataFrame):
    days = [
        d
        for d in trading_days((date.today() - timedelta(days=10)).isoformat(), date.today().isoformat())
        if session_closed(d)
    ]
    expected = days[-1] if days else None
    stale = p.groupby("symbol").date.max().loc[lambda s: s < expected] if expected else pd.Series(dtype=str)
    return stale.empty, len(stale), f"expected data up to {expected}; stale: {stale.to_dict()}"


def check_price_jumps(p: pd.DataFrame):
    limit = load_config()["ingest"]["price_jump_pct"]
    q = p.sort_values(["symbol", "date"]).assign(ret=lambda d: d.groupby("symbol").close.pct_change().abs() * 100)
    jumps = q[q.ret > limit]
    ca = read_sql("SELECT symbol, date FROM corporate_actions WHERE action IN ('split', 'demerger', 'bonus')")
    splits = set(zip(ca.symbol, ca.date))
    unexplained = jumps[[(s, d) not in splits for s, d in zip(jumps.symbol, jumps.date)]]
    check_price_jumps.symbols = sorted(set(unexplained.symbol))
    return (
        unexplained.empty,
        len(unexplained),
        f"moves > {limit}% without a corporate action: "
        f"{unexplained[['symbol', 'date', 'ret']].round(1).values.tolist()[:5]}",
    )


def check_news_flow():
    since = (date.today() - timedelta(days=4)).isoformat()
    n = int(read_sql("SELECT COUNT(*) n FROM news WHERE date >= :d", {"d": since}).n[0])
    return n > 0, 0 if n else 1, f"{n} headlines in the last 4 days"


CHECKS = [  # name, table, severity, function
    ("duplicates", "prices", "error", check_duplicates),
    ("null_prices", "prices", "error", check_null_prices),
    ("ohlc_sane", "prices", "error", check_ohlc_sane),
    ("non_trading_bars", "prices", "error", check_non_trading_bars),
    ("zero_volume", "prices", "warn", check_zero_volume),
    ("missing_recent_days", "prices", "error", check_missing_recent),
    ("freshness", "prices", "error", check_freshness),
    ("price_jumps", "prices", "warn", check_price_jumps),
]


# ------------------------------------------------------------------ repairs
def adjust_to_history(bc: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """Put raw bhavcopy bars on the same split/bonus/dividend-adjusted scale as stored history.

    factor = stored adjusted close of the previous trading day / NSE's raw previous close.
    Prices are multiplied by it and volume divided by it (a 1:1 bonus halves past prices
    and doubles past volume). Rows without a stored previous close are dropped.
    """
    prev = p.sort_values("date")
    out = []
    for r in bc.itertuples():
        earlier = prev[(prev.symbol == r.symbol) & (prev.date < r.date) & (prev.volume > 0)]
        if earlier.empty or not r.prev_close:
            continue
        f = earlier.close.iloc[-1] / r.prev_close
        out.append(
            {
                "symbol": r.symbol,
                "date": r.date,
                "open": r.open * f,
                "high": r.high * f,
                "low": r.low * f,
                "close": r.close * f,
                "volume": r.volume / f,
                "source": "bhavcopy_adj",
            }
        )
    return pd.DataFrame(out)


def repair_from_bhavcopy(p: pd.DataFrame) -> int:
    """Replace zero-volume vendor bars and fill missing recent days from NSE's official file
    (scaled onto the adjusted price history)."""
    empty = p[["open", "high", "low", "close"]].isna().any(axis=1)
    targets = pd.concat([p.loc[(p.volume <= 0) | empty, ["symbol", "date"]], missing_days(p)]).drop_duplicates()
    if targets.empty:
        return 0
    fixed = 0
    for d, grp in targets.groupby("date"):
        try:
            bc = fetch_bhavcopy(date.fromisoformat(d))
        except Exception as exc:
            log.warning("repair: bhavcopy %s unavailable (%s)", d, exc)
            continue
        rows = adjust_to_history(bc[bc.symbol.isin(set(grp.symbol)) & (bc.volume > 0)], p)
        if not rows.empty:
            fixed += write_df(
                rows[["symbol", "date", "open", "high", "low", "close", "volume", "source"]],
                "prices",
                if_exists="replace",
            )
    log.info("repair: %d bars replaced/filled from bhavcopy (%d targeted)", fixed, len(targets))
    return fixed


def run_gates(repair: bool = True) -> pd.DataFrame:
    p = _prices()
    if repair:
        if repair_from_bhavcopy(p):
            p = _prices()
    rows = []
    for name, table, sev, fn in CHECKS:
        ok, n, detail = fn(p)
        rows.append(
            {
                "check_name": name,
                "table_name": table,
                "severity": sev,
                "status": "pass" if ok else "fail",
                "n_issues": int(n),
                "detail": "" if ok else detail,
            }
        )
    ok, n, detail = check_news_flow()
    rows.append(
        {
            "check_name": "news_flow",
            "table_name": "news",
            "severity": "warn",
            "status": "pass" if ok else "fail",
            "n_issues": n,
            "detail": detail,
        }
    )
    # Unexplained jumps cannot be repaired safely → quarantine those symbols from analysis
    for sym in getattr(check_price_jumps, "symbols", []):
        rows.append(
            {
                "check_name": "quarantine",
                "table_name": sym,
                "severity": "warn",
                "status": "fail",
                "n_issues": 1,
                "detail": "excluded from analysis: unexplained price jump (vendor data?)",
            }
        )
    res = pd.DataFrame(rows)
    write_df(res, "dq_results")
    for r in res.itertuples():
        (log.info if r.status == "pass" else log.warning)(
            "DQ %-20s %-4s %s %s", r.check_name, r.status.upper(), f"({r.n_issues})" if r.n_issues else "", r.detail
        )
    errors = res[(res.status == "fail") & (res.severity == "error")]
    if not errors.empty:
        raise DataQualityError(
            "Data-quality gate failed: " + "; ".join(f"{r.check_name}: {r.detail}" for r in errors.itertuples())
        )
    return res


def quarantined_symbols() -> list[str]:
    """Symbols quarantined by the most recent gate run."""
    last = read_sql("SELECT MAX(run_at) t FROM dq_results WHERE check_name = 'price_jumps'").t[0]
    if last is None:
        return []
    return sorted(
        read_sql(
            "SELECT table_name FROM dq_results WHERE check_name = 'quarantine' AND run_at = :t", {"t": last}
        ).table_name
    )


if __name__ == "__main__":
    run_gates()
