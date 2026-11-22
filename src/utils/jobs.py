"""Job framework (Stage A.4).

Every scheduled step runs through `run_job`, which:
  • writes a `job_runs` row (running → success / failed) with rows, attempts and error,
  • retries transient failures with exponential backoff,
  • re-raises the final error so the pipeline/scheduler stops loudly.

    @job("prices", retries=3)
    def collect_prices(): ...        # may return an int (rows) or a DataFrame

    collect_prices()                 # recorded in job_runs
"""

from __future__ import annotations

import functools
import time
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sqlalchemy import insert, update

from src.db.models import job_runs
from src.utils.db import get_connection, read_sql
from src.utils.logger import get_logger

log = get_logger("jobs")


def _rows(result: Any) -> int | None:
    if isinstance(result, int):
        return result
    if isinstance(result, pd.DataFrame):
        return len(result)
    if isinstance(result, dict) and "rows" in result:
        return int(result["rows"])
    return None


def run_job(
    name: str,
    fn: Callable[..., Any],
    *args,
    retries: int = 0,
    backoff: float = 2.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    **kwargs,
) -> Any:
    with get_connection() as conn:
        run_id = conn.execute(
            insert(job_runs).values(job=name, status="running", started_at=datetime.now(UTC))
        ).inserted_primary_key[0]
    attempt = 0
    while True:
        attempt += 1
        try:
            result = fn(*args, **kwargs)
        except retry_on as exc:
            if attempt <= retries:
                wait = backoff**attempt
                log.warning(
                    "job %s attempt %d failed (%s); retrying in %.0fs",
                    name,
                    attempt,
                    exc,
                    wait,
                    extra={"job": name, "attempt": attempt},
                )
                time.sleep(wait)
                continue
            with get_connection() as conn:
                conn.execute(
                    update(job_runs)
                    .where(job_runs.c.id == run_id)
                    .values(
                        status="failed",
                        finished_at=datetime.now(UTC),
                        attempts=attempt,
                        error="".join(traceback.format_exception(exc))[-4000:],
                    )
                )
            log.error(
                "job %s FAILED after %d attempt(s): %s", name, attempt, exc, extra={"job": name, "status": "failed"}
            )
            raise
        rows = _rows(result)
        with get_connection() as conn:
            conn.execute(
                update(job_runs)
                .where(job_runs.c.id == run_id)
                .values(status="success", finished_at=datetime.now(UTC), attempts=attempt, rows=rows)
            )
        log.info(
            "job %s succeeded (rows=%s, attempts=%d)",
            name,
            rows,
            attempt,
            extra={"job": name, "status": "success", "rows": rows},
        )
        return result


def job(name: str, retries: int = 0, backoff: float = 2.0):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            return run_job(name, fn, *a, retries=retries, backoff=backoff, **k)

        wrapper.__wrapped_job__ = fn
        return wrapper

    return deco


def recent_runs(limit: int = 50) -> pd.DataFrame:
    return read_sql("SELECT * FROM job_runs ORDER BY id DESC LIMIT :n", {"n": limit})


def last_success(name: str) -> str | None:
    r = read_sql("SELECT MAX(finished_at) t FROM job_runs WHERE job = :j AND status = 'success'", {"j": name})
    return r.t[0]
