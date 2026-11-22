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
