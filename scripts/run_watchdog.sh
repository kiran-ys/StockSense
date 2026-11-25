#!/bin/bash
# Launched by macOS launchd (com.stocksense.watchdog) on weekdays at 21:30 IST.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
./.venv/bin/python -m scripts.watchdog >> logs/launchd_watchdog.log 2>&1
