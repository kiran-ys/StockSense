"""Central logging: console + rotating file in logs/stocksense.log."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from src.utils.helpers import get_path

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger. Use instead of print() in library code."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_FMT))
    logfile = RotatingFileHandler(get_path("logs") / "stocksense.log",
                                  maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    logfile.setFormatter(logging.Formatter(_FMT))
    logger.addHandler(console)
    logger.addHandler(logfile)
    logger.propagate = False
    return logger
