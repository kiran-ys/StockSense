"""Central logging: console + rotating file in logs/stocksense.log.

LOG_FORMAT=json (env) switches to one JSON object per line — machine-readable
for the job dashboard / log shipping in later stages. Extra fields passed with
`log.info("...", extra={"job": "prices", "rows": 10})` are included.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler

from src.utils.helpers import get_path

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_STD = set(vars(logging.makeLogRecord({})).keys()) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update({k: v for k, v in vars(record).items() if k not in _STD})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _formatter() -> logging.Formatter:
    fmt = os.getenv("LOG_FORMAT", "text").lower()
    return JsonFormatter() if fmt == "json" else logging.Formatter(_FMT)


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger. Use instead of print() in library code."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    console = logging.StreamHandler()
    console.setFormatter(_formatter())
    logfile = RotatingFileHandler(
        get_path("logs") / "stocksense.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    logfile.setFormatter(_formatter())
    logger.addHandler(console)
    logger.addHandler(logfile)
    logger.propagate = False
    return logger
