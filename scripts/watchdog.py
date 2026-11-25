"""Stage H.3 — Evening watchdog: did today's update really happen?

Scheduled ~21:30 IST on weekdays (after the 18:45 daily update). On an NSE trading day it
alerts if:
  • no successful 'daily_update' job finished today (job missed: Mac asleep/off, crash), or
  • prices do not include today (data stale), or
  • today's signals were not frozen (paper trading would skip a day).
On any day it also alerts when the last successful update is more than 4 days old.
Run: python -m scripts.watchdog [--quiet]
"""

from __future__ import annotations

import sys
from datetime import date, datetime

import pandas as pd

from src.acquisition.nse import is_trading_day, session_closed
from src.utils.db import read_sql
from src.utils.logger import get_logger
from src.utils.notify import notify

log = get_logger("watchdog")


def check(today: str | None = None) -> list[str]:
    today = today or date.today().isoformat()
    problems: list[str] = []
    last_ok = read_sql("SELECT MAX(finished_at) t FROM job_runs WHERE job = 'daily_update' AND status = 'success'").t[0]
    last_ok_day = str(pd.Timestamp(last_ok).date()) if last_ok else None
    if is_trading_day(today) and session_closed(today):
        if last_ok_day != today:
            problems.append(f"no successful daily update today (last success: {last_ok_day or 'never'})")
        if read_sql("SELECT MAX(date) d FROM prices").d[0] != today:
            problems.append("today's prices are missing")
        if read_sql("SELECT COUNT(*) n FROM signals WHERE as_of_date = :d", {"d": today}).n[0] == 0:
            problems.append("no signals frozen for tomorrow")
    if last_ok and (datetime.now() - pd.Timestamp(last_ok).to_pydatetime().replace(tzinfo=None)).days > 4:
        problems.append(f"last successful update was on {last_ok_day}")
    return problems


def main() -> int:
    problems = check()
    if problems:
        notify(
            "Daily update check failed",
            "; ".join(problems) + ". Run: launchctl kickstart gui/$(id -u)/com.stocksense.daily",
            key=f"watchdog_{date.today()}",
        )
        return 1
    if "--quiet" not in sys.argv:
        log.info("Watchdog: all good for %s", date.today())
    return 0


if __name__ == "__main__":
    sys.exit(main())
