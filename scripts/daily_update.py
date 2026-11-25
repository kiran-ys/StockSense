"""Daily end-of-day update (Stage B). Schedule for ~18:30 IST on weekdays.

  • Exits quietly on NSE holidays/weekends (calendar-aware).
  • Runs the incremental pipeline; any failed job or data-quality gate stops the run
    and is recorded in job_runs / dq_results; a failure sends an alert (Stage H).
  • Takes a database backup afterwards.
Run: python -m scripts.daily_update [--force]
"""

import argparse
import sys
from datetime import date

from scripts.backup import create as backup
from scripts.run_pipeline import (
    phase1_acquisition,
    phase2_wrangling,
    phase3_preprocessing,
    phase4_mining,
    phase5_classification,
    phase6_novel,
    phase7_research,
    phase8_service,
)
from src.acquisition.nse import is_trading_day, session_closed
from src.utils.db import checkpoint, init_db
from src.utils.jobs import run_job
from src.utils.logger import get_logger

log = get_logger("daily_update")


def main(force: bool = False) -> int:
    init_db()
    today = date.today().isoformat()
    if not force and not is_trading_day(today):
        log.info("%s is not an NSE trading day — nothing to do.", today)
        return 0
    if not force and not session_closed(today):
        log.info("Session not closed yet (final data after 18:00 IST) — run again later.")
        return 0

    def _all() -> int:
        phase1_acquisition()
        phase2_wrangling()
        phase3_preprocessing()
        phase4_mining()
        phase5_classification()
        phase6_novel()
        phase7_research()
        phase8_service()
        checkpoint()
        run_job("backup", backup)
        return 1

    try:
        # recorded as one 'daily_update' job too — the watchdog checks it every evening
        run_job("daily_update", _all)
    except Exception as exc:
        log.error("Daily update stopped: %s", exc)
        from src.utils.db import read_sql
        from src.utils.notify import notify

        failed = read_sql(
            "SELECT job FROM job_runs WHERE status = 'failed' AND job != 'daily_update' ORDER BY id DESC LIMIT 1"
        )
        step = failed.job[0] if len(failed) else "unknown step"
        notify(
            "Daily update FAILED",
            f"{today}: stopped at '{step}' — {str(exc)[:160]}. "
            "Signals/paper trading not updated. See logs/stocksense.log.",
            key=f"daily_fail_{today}",
        )
        return 1
    log.info("Daily update complete for %s", today)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="run even on holidays / before the close")
    sys.exit(main(ap.parse_args().force))
