#!/bin/bash
# Launched by macOS launchd (com.stocksense.daily) on weekdays at 18:45 IST.
# daily_update itself skips NSE holidays and waits for the 18:00 IST close.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
{
  echo "=== $(date '+%Y-%m-%d %H:%M:%S %Z') run_daily start"
  ./.venv/bin/python -m scripts.daily_update
  echo "=== $(date '+%Y-%m-%d %H:%M:%S %Z') run_daily exit=$?"
} >> logs/launchd_daily.log 2>&1
