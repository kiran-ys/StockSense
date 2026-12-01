#!/bin/bash
# Space entrypoint: fetch the latest data snapshot, keep it fresh in the background, serve the dashboard.
set -e
python -m scripts.hf_sync --once || echo "first sync failed — the dashboard starts and retries in the background"
python -m scripts.hf_sync --loop &
exec streamlit run app/Home.py --server.port 7860 --server.address 0.0.0.0 --server.headless true \
  --browser.gatherUsageStats false --server.enableXsrfProtection true
