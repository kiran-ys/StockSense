# StockSense
**Mines the market *and* the investor.**
An explainable investment research platform that combines news-surprise sentiment,
historical twin-day analysis and behavioural pattern mining of the investor's own decisions.

Course: 24BECSE521 – Data Mining and Wrangling (Semester V)

> Decision-support tool only. Not investment advice.

## Folder structure

```
StockSense/
├── config/settings.yaml          # watchlist, markets, thresholds (support, confidence, K…)
├── data/
│   ├── raw/{prices,news,global,fundamentals}   # untouched downloads (CSV/JSON/XML/HDF5)
│   ├── processed/                # cleaned + feature tables
│   ├── db/stocksense.db          # SQLite master database
│   └── exports/                  # Excel/CSV exports
├── src/
│   ├── acquisition/      [Module 5] prices_api, news_scraper, global_indicators, fundamentals_scraper
│   ├── wrangling/        [Module 4] loaders, merger, storage (CSV/JSON/HDF5/SQL)
│   ├── preprocessing/    [Module 1] cleaning, missing_data, sentiment, features, discretize, feature_selection
│   ├── mining/           [Module 2] transactions, apriori_miner, fpgrowth_miner, itemset_compact (maximal/closed)
│   ├── classification/   [Module 3] split (time-based), decision_tree, naive_bayes, knn, evaluate
│   ├── novel/            [USP]      mirror_mode, news_surprise, deja_vu, rule_health, ripple_effect
│   ├── investor/         [Product]  backtest, signals, alerts, portfolio, journal
│   └── utils/                       db, logger, helpers
├── app/                  Streamlit dashboard
│   ├── Home.py
│   └── pages/ 1_Market_Mood … 8_Academic_Results
├── scripts/
│   ├── run_pipeline.py   # full build: collect → clean → mine → train
│   └── daily_update.py   # evening auto-update + alerts
├── notebooks/            01_EDA … 05_Report_Figures (graphs/tables for the report)
├── reports/{figures,tables}      # auto-generated outputs for the report
├── report/               # mini project report (college template)
├── tests/  logs/
└── requirements.txt
```

## Pipeline (KDD)
Acquire (M5) → Wrangle (M4) → Preprocess (M1) → Mine rules (M2) + Classify (M3)
→ Novel features (Mirror Mode, News Surprise, Déjà Vu) → Dashboard & Alerts

## Feature → syllabus map
| Feature | Technique | Module |
|---|---|---|
| Live prices/news/fundamentals | Web APIs, HTML/XML scraping, Excel, HDF5, SQLite | 5 |
| Unified dataset | Pandas Series/DataFrame, merge, JSON/CSV I/O | 4 |
| Clean signals, mood score | Cleaning, missing data, transformation, discretization, binarization | 1 |
| News Surprise Score | Jaccard / cosine similarity | 1 |
| Explainable rules, Mirror Mode | Apriori, FP-Growth, maximal/closed itemsets | 2 |
| Direction prediction, Déjà Vu | Decision Tree, Naive Bayes, KNN + evaluation | 3 |

## Build phases
1. Academic core (weeks 1–6): acquisition → wrangling → preprocessing → mining → classification → dashboard
2. USP features: News Surprise, Déjà Vu, Mirror Mode
3. Investor layer: daily update, alerts, backtest, portfolio, journal
4. Paper trading (2–3 months) before any real use

## V2 setup (Stage A — foundation)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env                  # local settings & secrets (never committed)
.venv/bin/python -m scripts.init_project        # applies Alembic migrations
.venv/bin/python -m scripts.run_pipeline        # every step is logged in job_runs
```

| Task | Command |
|---|---|
| Use PostgreSQL instead of SQLite | `docker compose up -d db`, then set `DATABASE_URL` in `.env` |
| One-time V1 → V2 data move | `python -m scripts.migrate_v1` (old file kept as `stocksense_v1.db`) |
| New schema change | edit `src/db/models.py`, then `alembic revision --autogenerate -m "..."` |
| Backup / verify / restore | `python -m scripts.backup create` · `verify <file>` · `restore <file>` |
| Lint + unit tests (as CI) | `ruff check .` · `pytest -m "not integration"` |
| Everything incl. data tests | `pytest` |

Core tables (prices, news, global_indicators, fundamentals, trades, portfolio, job_runs) are migrated
with Alembic; derived tables (master, features, categorical, rules, predictions) are rebuilt by the pipeline.

## Daily data (Stage B)

```bash
.venv/bin/python -m scripts.daily_update          # skips NSE holidays and runs only after 18:00 IST
.venv/bin/python -m scripts.daily_update --force  # run anyway
```

| Piece | How it works |
|---|---|
| Trading calendar | NSE holiday API for the current year; earlier years derived from Nifty bars (incl. special sessions such as Budget day 1 Feb 2025) |
| Universe | Nifty 50 from NSE, stored with membership dates (`universe_membership`) so backtests can use point-in-time members; watchlist kept too |
| Prices | Incremental from Yahoo (5-day overlap, upserts); full re-download on a new split/dividend or a long gap; today's bar ignored until the session closes; gaps filled from NSE bhavcopy, rescaled onto the adjusted history |
| News | Google News RSS: last 3 days per stock, 3-month backfill for new stocks; deduped on (symbol, headline) |
| Data quality | Duplicates, impossible OHLC, holiday bars, missing days, freshness (errors stop the pipeline); zero volume, unexplained >20% jumps (warnings). Zero-volume/missing bars are repaired from bhavcopy; symbols with unexplained jumps are quarantined from analysis |
| Symbol changes | `symbol_map` (TATAMOTORS→TMPV demerger, ZOMATO→ETERNAL rename) |

Known limitation: index membership before the first collection date is unknown, so older history keeps some survivorship bias.

## Research core (Stage C)

| Piece | How it works |
|---|---|
| Targets | 1/5/20-day **excess return vs Nifty 50** (removes the market-wide effect); `y_h` = beat the index |
| Features v2 | V1 features + cross-sectional ranks, relative strength vs Nifty (5/20/60d), 52-week high/low distance, sector-relative returns |
| Evaluation | Purged monthly walk-forward (label windows + embargo removed); IC, top–bottom spread, AUC; t-stats use an overlap-adjusted sample size |
| Champion | Per horizon, best model passing ALL gates: IC t-stat ≥ 2, positive IC in ≥ 60% of months, beats momentum/reversal/random baselines. No pass → no champion, no signal |
| Calibration | Isotonic on out-of-sample scores; checked on held-out months (ECE) |
| Registry | `model_registry` table + `models/<name>_h<h>/<version>/` |
| Monitoring | Rule Health (healthy / weakening / dead / dormant, dead rules hidden) and drift (PSI per feature, recent IC) |

`python -m src.research.registry` retrains and re-selects; the daily update does this weekly.

## Backtesting (Stage D)

`python -m src.backtest.lab` (also run weekly after retraining) tests strategies on **out-of-sample** walk-forward
scores, buying at the **next day's open**, with Indian delivery costs (STT, exchange, SEBI, stamp duty, GST, DP
charge, slippage) and 20% short-term capital-gains tax per financial year. Benchmarks: Nifty 50, equal-weight hold
and 200 random-entry runs. A strategy becomes **alert-eligible** only if it beats both benchmarks on return and
Sharpe after costs and tax, and beats 95% of random runs.

**Current result (Nov 2025 – Nov 2026, ₹1 lakh):** no strategy is alert-eligible. The champion's picks earn
+0.19% per trade before costs (+33.8% in the year), but a delivery round trip costs ~0.37%, so daily trading
loses money after costs (−31.5%) while the Nifty returned +0.8%.

## Service layer (Stage E)

| Piece | How to use |
|---|---|
| API | `uvicorn src.api.main:app --host 127.0.0.1 --port 8000` → docs at `/docs`. Endpoints: `/health`, `/signals`, `/stock/{symbol}`, `/backtest`, `/journal`, `/mirror`, `/portfolio`. Set `API_KEY` to require an `X-API-Key` header |
| Docker | `docker compose up -d` → PostgreSQL, API and dashboard, bound to this machine only (`API_PORT`, `DASHBOARD_PORT` if a port is taken). Run `docker compose run --rm api alembic upgrade head` once |
| Signal journal | Each day's champion signals are frozen (insert-only) and scored after their horizon; see the Signal Journal page |
| Daily brief | `python -m src.investor.brief` writes `reports/briefs/brief_<date>.md` and sends it to your own Telegram bot / e-mail if configured in `.env` (`--dry-run` = file only). One send per channel per day |
| Alerts | Only when the champion's strategy passed the Stage D after-cost gate; capped by `alerts.max_per_day`. Currently none |
| Health | System Health page and `/health`: job status, data freshness, data-quality checks |

## Portfolio & real Mirror Mode (Stage F)

| Piece | How to use |
|---|---|
| Import trades | Portfolio page → upload, or `python -m src.investor.importer path/to/tradebook.csv`. Detects **Zerodha** Console tradebook, **Groww** order history and a generic CSV (`date,symbol,side,qty,price[,trade_id]`). Equity only; re-imports never duplicate; files stay in `imports/` (git-ignored) |
| Holdings & P&L | FIFO lots, realised P&L split into STCG / LTCG by holding period, unrealised P&L at the latest close |
| Risk view | Sector weights + concentration warnings (> 40% sector, > 25% single stock), beta vs Nifty, drawdown, 7-day news mood per holding |
| Demergers | Holdings bought before a recorded demerger are flagged: cost basis must be split, so their P&L is not reliable until you do |
| Mirror Mode | Uses your real trades once imported (the SAMPLE investor is only for the demo, and never generated over real data); needs ~20 decisive trades |
| Pre-trade check | Portfolio page or `GET /pretrade?symbol=SBIN&side=BUY&amount_rs=20000`: evidence for and against from your habits, validated market rules, the model, similar past days, concentration and tax term |

## Paper trading (Stage G)

- Only **live** signals count: generated before 09:15 IST on their target day (catch-up or rebuilt signals stay in the journal but out of the record).
- The paper portfolio (₹1 lakh, top 3 by score each day, next-open execution, full Indian costs and tax) is recomputed daily from the frozen live signals — see the Signal Journal page or `GET /paper`.
- `python -m src.investor.paper` writes `reports/paper_review.md` with **NOT YET / NO-GO / GO**. GO needs ≥ 60 live days, paper return above the Nifty after costs, a top-20% beat rate significantly above 50%, and an alert-eligible backtest.
- This only works if `python -m scripts.daily_update` runs **every trading day after 18:00 IST**.

## Daily schedule (macOS)

`scripts/run_daily.sh` is run by the launchd job `com.stocksense.daily` (`~/Library/LaunchAgents/com.stocksense.daily.plist`)
Monday–Friday at 18:45 IST; holidays are skipped by `daily_update`, and a run missed while the Mac slept happens on wake.
Log: `logs/launchd_daily.log`. Keep the project **outside** Documents/Desktop/Downloads — macOS blocks background jobs there.

```bash
launchctl kickstart gui/$(id -u)/com.stocksense.daily        # run now
launchctl bootout gui/$(id -u)/com.stocksense.daily          # stop scheduling
```

## Deployment & monitoring (Stage H)

**On this Mac (current setup)** — two launchd jobs, both Monday–Friday:

| Job | Time (IST) | Does |
|---|---|---|
| `com.stocksense.daily` | 18:45 | full daily update (skips NSE holidays); a failure sends an alert |
| `com.stocksense.watchdog` | 21:30 | checks today's update succeeded, prices are current and signals were frozen; alerts if not |

Alerts go to a **macOS notification**, `logs/alerts.log`, and Telegram / e-mail if configured in `.env`. The same alert is
not repeated within 6 hours.

**On a server (Docker)** — `docker compose up -d` starts `db` → `migrate` (schema, then exits) → `worker` (in-container
scheduler: daily update 18:45, watchdog 21:30 IST) + `api` + `dashboard`, all bound to 127.0.0.1. Data lives in named
volumes. Run either the Mac jobs **or** the Docker worker, not both.
