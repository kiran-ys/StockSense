#!/bin/bash
# Launched by macOS launchd (com.stocksense.daily) on weekdays at 18:45 IST.
# daily_update itself skips NSE holidays and waits for the 18:00 IST close.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
{
  echo "=== $(date '+%Y-%m-%d %H:%M:%S %Z') run_daily start"
  ./.venv/bin/python -m scripts.daily_update
  rc=$?
  # Online dashboard (Hugging Face): publish the fresh snapshot after a successful update
  if [ $rc -eq 0 ] && [ -f deploy/hf/.hf_target.json ]; then
    ./.venv/bin/python -m scripts.hf_publish data || echo "hf publish failed (dashboard keeps yesterday's data)"
  fi
  echo "=== $(date '+%Y-%m-%d %H:%M:%S %Z') run_daily exit=$rc"
} >> logs/launchd_daily.log 2>&1
