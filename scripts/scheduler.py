"""Stage H.1 — In-container scheduler for the Docker `worker` service.

Replaces launchd when StockSense runs on a server: every minute it checks the clock
(Asia/Kolkata) and on weekdays runs the daily update once after 18:45 and the watchdog
once after 21:30. A run that was missed because the container was down happens as soon
as it is back up (the daily update itself skips NSE holidays).
Run: python -m scripts.scheduler [--once-now]   (--once-now: run the daily update immediately, then exit)
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from src.utils.logger import get_logger

log = get_logger("scheduler")
IST = ZoneInfo("Asia/Kolkata")
DAILY_AT, WATCHDOG_AT = (18, 45), (21, 30)


def due(now: datetime, at: tuple[int, int], last_run_day: str | None) -> bool:
    return now.weekday() < 5 and (now.hour, now.minute) >= at and last_run_day != now.date().isoformat()


def loop(poll_seconds: int = 60) -> None:
    from scripts import daily_update, watchdog

    last_daily = last_watch = None
    log.info("Scheduler started: daily update %02d:%02d, watchdog %02d:%02d IST (Mon–Fri)", *DAILY_AT, *WATCHDOG_AT)
    while True:
        now = datetime.now(IST)
        if due(now, DAILY_AT, last_daily):
            last_daily = now.date().isoformat()
            log.info("Running daily update (exit %s)", daily_update.main())
        if due(now, WATCHDOG_AT, last_watch):
            last_watch = now.date().isoformat()
            log.info("Running watchdog (exit %s)", watchdog.main())
        time.sleep(poll_seconds)


if __name__ == "__main__":
    if "--once-now" in sys.argv:
        from scripts import daily_update

        sys.exit(daily_update.main(force=True))
    loop()
