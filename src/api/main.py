"""Stage E.1 — StockSense read-only API (FastAPI).

Single source of data for the dashboard, the Telegram/e-mail brief and future clients.
Run locally:  uvicorn src.api.main:app --host 127.0.0.1 --port 8000
Docs:         http://127.0.0.1:8000/docs
If API_KEY is set (env/.env), every endpoint except /health requires header `X-API-Key`.
"""

from __future__ import annotations

import functools
import json
import math
import os
import secrets
from datetime import date, datetime

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute

from src.utils.db import read_sql
from src.utils.helpers import get_path
from src.utils.settings import get_settings


def to_jsonable(obj):
    """Recursively turn NumPy / pandas values into plain JSON types (NaN/inf → None).

    Endpoints return dicts built from pandas and NumPy; one stray numpy.bool or numpy.int64 used to crash
    a whole dashboard page. Every response goes through this single function instead.
    """
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_ | bool):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        f = float(obj)
        return f if math.isfinite(f) else None
    if obj is pd.NaT:
        return None
    if isinstance(obj, pd.Timestamp | datetime | date):
        return obj.isoformat()
    return obj


class SafeJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        return json.dumps(to_jsonable(content), ensure_ascii=False, allow_nan=False).encode("utf-8")


class SafeRoute(APIRoute):
    """Return every endpoint's value through SafeJSONResponse, bypassing pydantic's strict serializer."""

    def __init__(self, path, endpoint, **kwargs):
        @functools.wraps(endpoint)
        def wrapped(*args, **kw):
            out = endpoint(*args, **kw)
            return out if isinstance(out, Response) else SafeJSONResponse(out)

        kwargs["response_model"] = None
        super().__init__(path, wrapped, **kwargs)


app = FastAPI(
    title="StockSense API",
    version="2.0",
    description="Explainable investment research data. Decision support only — not investment advice.",
    root_path=os.environ.get("API_ROOT_PATH", ""),  # "/api" behind the production reverse proxy
)
app.router.route_class = SafeRoute
DISCLAIMER = "Decision-support tool, not investment advice."


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    key = get_settings().api_key
    if key is not None and not (x_api_key and secrets.compare_digest(x_api_key, key.get_secret_value())):
        raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame → JSON-safe records (NaN → None)."""
    out = json.loads(df.to_json(orient="records", date_format="iso"))
    return [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()} for r in out]


def _safe(sql: str, params: dict | None = None) -> pd.DataFrame:
    try:
        return read_sql(sql, params)
    except Exception:
        return pd.DataFrame()


STALE_AFTER_DAYS = 4  # calendar days: covers a weekend plus one market holiday

LEVELS = {
    "healthy": ("Healthy", "Nothing to do."),
    "warnings": ("Healthy with warnings", "Review the warning checks below; data is still usable."),
    "stale": ("Stale", "Prices are older than expected: check that the 18:45 IST daily update ran."),
    "degraded": ("Degraded", "Fix the failed job or blocking data-quality check, then rerun the daily update."),
    "failed": ("Failed", "The database is unreachable or empty: restore it from the latest backup or snapshot."),
}


def health_level(db_ok: bool, failed_jobs: list[str], dq: list[dict], stale_days: int | None) -> tuple[str, list[str]]:
    """Overall status plus the reasons behind it. Worst problem wins:
    failed > degraded > stale > healthy with warnings > healthy."""
    if not db_ok or stale_days is None:
        return "failed", ["database unreachable or no prices"]
    errors = [d for d in dq if d.get("status") == "fail" and d.get("severity") == "error"]
    warns = [d for d in dq if d.get("status") == "fail" and d.get("severity") != "error"]

    def why(d):
        return f"{d['check_name']}: {d.get('n_issues') or 0} issue(s)" + (
            f" ({d['detail']})" if d.get("detail") else ""
        )

    if failed_jobs or errors:
        return "degraded", [f"job failed: {j}" for j in failed_jobs] + [why(d) for d in errors]
    if stale_days > STALE_AFTER_DAYS:
        return "stale", [f"latest prices are {stale_days} days old (limit {STALE_AFTER_DAYS})"]
    if warns:
        return "warnings", [why(d) for d in warns]
    return "healthy", []


@app.get("/health")
def health() -> dict:
    """Liveness + data freshness + latest job and data-quality status (no key needed)."""
    try:
        latest_price = read_sql("SELECT MAX(date) d FROM prices").d[0]
        db_ok = True
    except Exception:
        latest_price, db_ok = None, False
    jobs = _safe(
        "SELECT job, status, finished_at, rows FROM job_runs WHERE id IN "
        "(SELECT MAX(id) FROM job_runs GROUP BY job) ORDER BY job"
    )
    dq = _safe(
        "SELECT check_name, severity, status, n_issues, detail FROM dq_results WHERE run_at = "
        "(SELECT MAX(run_at) FROM dq_results WHERE check_name = 'duplicates')"
    )
    last_good = _safe("SELECT MAX(finished_at) t FROM job_runs WHERE job = 'daily_update' AND status = 'success'")
    failed = jobs[jobs.status == "failed"].job.tolist() if len(jobs) else []
    stale_days = (date.today() - date.fromisoformat(latest_price)).days if latest_price else None
    dq_rec = records(dq)
    level, reasons = health_level(db_ok, failed, dq_rec, stale_days)
    return {
        "status": level,
        "level": LEVELS[level][0],
        "reasons": reasons,
        "next_action": LEVELS[level][1],
        "database": db_ok,
        "latest_price_date": latest_price,
        "days_since_latest_price": stale_days,
        "last_good_daily_update": last_good.t.iloc[0] if len(last_good) else None,
        "failed_jobs": failed,
        "jobs": records(jobs),
        "data_quality": dq_rec,
    }


@app.get("/signals", dependencies=[Depends(require_key)])
def signals(as_of: str | None = Query(default=None, description="YYYY-MM-DD; default = latest")) -> dict:
    """Frozen champion signals for a day (from the signal journal)."""
    day = as_of
    if day is None:
        latest = _safe("SELECT MAX(as_of_date) d FROM signals")
        day = latest.d.iloc[0] if len(latest) else None
    s = _safe("SELECT * FROM signals WHERE as_of_date = :d ORDER BY rank", {"d": day})
    if s.empty:
        raise HTTPException(404, f"no signals recorded for {day}")
    r = s.iloc[0]
    return {
        "as_of_date": day,
        "target_date": r.target_date,
        "horizon_days": int(r.horizon),
        "model": f"{r.model_name} v{r.model_version}",
        "alert_eligible": bool(r.alert_eligible),
        "meaning": f"p_beat = calibrated probability the stock beats the Nifty 50 over {int(r.horizon)} day(s)",
        "disclaimer": DISCLAIMER,
        "signals": records(s.drop(columns=["id"])),
    }


@app.get("/stock/{symbol}", dependencies=[Depends(require_key)])
def stock(symbol: str, days: int = Query(default=120, le=500)) -> dict:
    sym = symbol.upper()
    p = read_sql(
        "SELECT date, open, high, low, close, volume FROM prices WHERE symbol = :s ORDER BY date DESC LIMIT :n",
        {"s": sym, "n": days},
    )
    if p.empty:
        raise HTTPException(404, f"unknown symbol {sym}")
    n = _safe(
        "SELECT date, source, headline, url, sentiment FROM news WHERE symbol = :s ORDER BY date DESC LIMIT 20",
        {"s": sym},
    )
    sig = _safe("SELECT * FROM signals WHERE symbol = :s ORDER BY as_of_date DESC LIMIT 30", {"s": sym})
    f = _safe("SELECT * FROM fundamentals WHERE symbol = :s ORDER BY as_of DESC LIMIT 1", {"s": sym})
    return {
        "symbol": sym,
        "prices": records(p.iloc[::-1]),
        "news": records(n),
        "signal_history": records(sig.drop(columns=["id"], errors="ignore")),
        "fundamentals": records(f)[0] if len(f) else None,
        "disclaimer": DISCLAIMER,
    }


@app.get("/backtest", dependencies=[Depends(require_key)])
def backtest() -> dict:
    t = _safe("SELECT * FROM backtest_results")
    if t.empty:
        raise HTTPException(404, "no backtest yet — run python -m src.backtest.lab")
    return {"alert_eligible": t[t.alert_eligible == 1].strategy.tolist(), "results": records(t)}


@app.get("/journal", dependencies=[Depends(require_key)])
def journal(limit: int = Query(default=200, le=5000)) -> dict:
    from src.investor.journal import journal_stats

    recent = _safe("SELECT * FROM signals WHERE beat IS NOT NULL ORDER BY as_of_date DESC, rank LIMIT :n", {"n": limit})
    return {"stats": journal_stats(), "evaluated": records(recent.drop(columns=["id"], errors="ignore"))}


@app.get("/mirror", dependencies=[Depends(require_key)])
def mirror() -> dict:
    p = get_path("tables") / "mirror_mode_rules.csv"
    trades = _safe("SELECT COUNT(*) n, SUM(CASE WHEN reason = 'SAMPLE' THEN 1 ELSE 0 END) sample FROM trades")
    return {
        "trades": int(trades.n[0]) if len(trades) else 0,
        "sample_only": bool(len(trades) and trades.n[0] == trades["sample"][0]),
        "habits": records(pd.read_csv(p)) if p.exists() else [],
    }


@app.get("/portfolio", dependencies=[Depends(require_key)])
def portfolio() -> dict:
    """Holdings (FIFO), realised P&L by tax term, sector concentration, beta, drawdown."""
    from src.investor.portfolio import risk_report

    r = risk_report()
    h = r["holdings"]
    return {
        "sample_data": r["is_sample"],
        "holdings": records(h) if len(h) else [],
        "sectors_pct": r.get("sectors", pd.Series(dtype=float)).round(2).to_dict(),
        "concentration": r.get("concentration"),
        "beta_vs_nifty": r.get("beta"),
        "max_drawdown_pct": r.get("max_drawdown_pct"),
        "realised_pnl_by_term": r.get("realised_by_term", {}),
        "disclaimer": DISCLAIMER,
    }


@app.get("/pretrade", dependencies=[Depends(require_key)])
def pretrade(symbol: str, side: str = Query(pattern="^(BUY|SELL|buy|sell)$"), amount_rs: float | None = None) -> dict:
    """Evidence for and against a BUY/SELL of `symbol` today (your habits, rules, model, portfolio)."""
    from src.investor.pretrade import pretrade_check

    try:
        return pretrade_check(symbol, side, amount_rs)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/paper", dependencies=[Depends(require_key)])
def paper() -> dict:
    """Stage G: live paper-trading record and the go / no-go review."""
    from src.investor.paper import review

    r = review()
    eq = _safe("SELECT * FROM paper_equity")
    return {**r, "equity": records(eq) if len(eq) else [], "disclaimer": DISCLAIMER}
