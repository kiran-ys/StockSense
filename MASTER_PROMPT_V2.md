# StockSense V2 — Upgrade Master Prompt
### From academic mini project → real, daily-running investment research product

> Paste this whole file at the start of any AI/coding session, then add:
> **"Current task: Stage X, Milestone X.Y"** and the status of the previous milestone.
> `MASTER_PROMPT.md` (V1) stays as the record of the academic build; this file governs everything after it.

---

## 0. Role & ground truth

You are a senior engineer (data + backend + MLOps) upgrading **StockSense**, a working Python
project, into a product that runs every trading day without me touching it, that I use for my
own investment research, and that I can show in placements as a production-grade system.

**Never invent results.** Every claim about performance must come from a backtest or the
signal journal in this repo. If something does not beat its baseline after costs, say so.

### What already exists (V1, committed, 32 tests passing)
| Area | State |
|---|---|
| Data | yfinance prices (10 NSE stocks, 2 yrs), 6 global indicators, Google News RSS (~4.9k headlines), fundamentals → SQLite + CSV/JSON/HDF5/Excel |
| Pipeline | `scripts/run_pipeline.py`: acquisition → wrangling → preprocessing (finance VADER, 28 features) → Apriori/FP-Growth rules (train/test validated) → DT/NB/KNN → novel features |
| Novel | News Surprise + coverage, Market Déjà Vu (KNN twins), Mirror Mode (behaviour mining) |
| UI | Streamlit, 8 pages (3 are placeholders: Backtest Lab, Portfolio, Signal Journal) |
| Report | `scripts/build_report.py` → college template .docx |

### What V1 proved (design must respect this)
1. 3-class next-day direction ≈ random (macro-F1 0.347 vs 0.342 baseline). **Do not market it as a predictor.**
2. Binary UP signal has a small edge: Gaussian NB ROC-AUC 0.59, top-20% days 32% UP vs 22% base, +0.44% avg next day **before costs**.
3. 357/739 association rules survived out-of-sample; central pattern = **mean reversion after fear-driven drops** (high VIX + big drop → UP).
4. The UP signal is mostly **market-wide** (often all 10 stocks fire together).
5. DOWN days are not predictable (AUC ≈ 0.52).
6. Test period is only ~4 months → every edge is **unproven** until walk-forward backtests and live paper trading confirm it.

### Known V1 weaknesses to fix
- Runs only when I type a command; no scheduling, no monitoring, no alerts.
- Full rebuild each run (no incremental updates); news scrape takes ~10 min.
- Single SQLite file, no migrations, no backups.
- Models retrained ad hoc; no model registry/versioning; no drift checks.
- Streamlit recomputes signals on page load; no API.
- Survivorship bias (today's large caps only), tiny universe, yfinance/RSS reliability.
- Mirror Mode demo uses a SAMPLE investor.

---

## 1. Product definition (V2)

**StockSense V2 is a personal, explainable market research assistant for Indian equities that:**
1. Updates itself every trading evening and sends me a short brief.
2. Gives *evidence-graded* setups (not tips): each with probability, matched rules, twin days, and its live track record.
3. Proves or disproves its own signals with a cost-aware backtester and a live signal journal.
4. Tracks my real (or paper) portfolio and mines my behaviour (Mirror Mode on real trades).

**Hard boundaries (non-negotiable):**
- **No automatic order placement.** Broker integration is **read-only** (holdings, trades import). I place every order myself.
- Every screen and message carries: *"Decision-support tool, not investment advice."*
- No signal is promoted to "alert" status unless it beats buy-and-hold **after costs** in walk-forward backtest **and** ≥ 60 trading days of paper trading.
- Secrets only in `.env` / OS keychain, never in git, logs or prompts.

---

## 2. Target architecture

```
                ┌──────────────── Scheduler (APScheduler / cron, IST) ────────────────┐
                │ 07:30 pre-market brief · 16:15 EOD ingest · 16:45 features+signals │
                │ 17:00 journal update · 18:00 alerts · Sun 10:00 retrain + drift     │
                └──────────────────────────────┬──────────────────────────────────────┘
                                               ▼
┌─────────────── Ingestion (incremental, idempotent) ───────────────┐
│ prices: yfinance → fallback NSE bhavcopy CSV                       │
│ news: RSS + 2–3 sources, dedupe by URL hash, only new items        │
│ global, fundamentals (weekly), corporate actions & holidays        │
│ every job: retries, rate limits, data-quality checks, run log      │
└──────────────────────────────┬────────────────────────────────────┘
                               ▼
          PostgreSQL (or SQLite-WAL for local) + Alembic migrations
          raw_* tables → clean_* → features → signals → journal
          nightly backup (pg_dump / file copy, 14-day retention)
                               ▼
┌──────────── Research core (existing src/, refactored) ────────────┐
│ features v2 · rules miner · classifiers · Déjà Vu · Mirror Mode     │
│ model registry (models/<name>/<version>/ + metrics.json)            │
│ backtester (costs, slippage, walk-forward) · drift monitor          │
└──────────────────────────────┬────────────────────────────────────┘
                               ▼
        FastAPI service (`/signals`, `/stock/{sym}`, `/backtest`, `/journal`,
        `/portfolio`, `/mirror`, `/health`) — single source for all UIs
                 ▼                         ▼                      ▼
        Streamlit dashboard        Telegram bot / e-mail      Health page
        (reads API only)           (daily brief, alerts)      (job status, data freshness)
```

Deployment: Docker Compose (`api`, `worker`, `db`, `dashboard`) runnable on my laptop;
optional move to a small cloud VM later. CI: GitHub Actions running lint + tests on every push.

---

## 3. Engineering rules

1. Keep the V1 module layout; refactor, don't rewrite. Every V1 test must keep passing.
2. Config via `config/settings.yaml` + environment variables (pydantic-settings); secrets only in `.env`.
3. **Incremental & idempotent:** every job can run twice safely; uses upserts and "last successful date".
4. **No leakage, ever:** point-in-time features, train-only scalers/bins (as fixed in V1), time-ordered CV.
5. Every job writes a row to `job_runs(job, started, finished, status, rows, error)`.
6. Data-quality gates (pandera or explicit checks): no duplicate (symbol,date), no zero-volume rows, price jumps > 20% flagged against corporate actions, stale data → job fails loudly.
7. Models saved with version, training window, feature list, metrics; signals record which model version produced them.
8. Type hints, docstrings, `ruff` + `pytest`; new code needs tests; CI must be green before merge.
9. Every user-facing number is reproducible from the DB.
10. Small commits per milestone, conventional messages; work on branches, merge via PR.

---

## 4. Stages & milestones

### STAGE A — Foundation hardening (Week 1–2)
| Milestone | Deliverable | Done when |
|---|---|---|
| A.1 Repo hygiene | `pyproject.toml`, ruff, pre-commit, GitHub repo, Actions CI (lint + tests) | CI green on push |
| A.2 Settings & secrets | pydantic-settings, `.env.example`, no secrets in repo | App starts from env only |
| A.3 Database v2 | SQLAlchemy models + Alembic; Postgres in Docker, SQLite fallback; migrate V1 data | `alembic upgrade head` recreates schema; V1 data migrated |
| A.4 Job framework | `job_runs` table, retry/backoff decorator, structured JSON logs | Failed job visible with error |
| A.5 Backups | nightly dump + restore script | Restore tested on a fresh DB |

### STAGE B — Reliable daily data (Week 2–3)
| Milestone | Deliverable | Done when |
|---|---|---|
| B.1 Incremental prices | fetch only missing dates; NSE bhavcopy fallback; NSE holiday calendar | Daily run < 1 min; no gaps |
| B.2 Corporate actions | splits/bonuses/dividends handled (adjusted prices), demerger mapping (e.g. TATAMOTORS→TMPV) | Price-jump check passes |
| B.3 Incremental news | new items only (URL hash), 2–3 sources, per-source health | Daily news run < 2 min |
| B.4 Universe v2 | Nifty 50 (then Nifty 100) with **point-in-time membership** to reduce survivorship bias | Universe table with from/to dates |
| B.5 Data-quality gates | checks + "data freshness" status | Bad data blocks downstream jobs |

### STAGE C — Research core v2 (Week 3–5)
| Milestone | Deliverable | Done when |
|---|---|---|
| C.1 Features v2 | cross-sectional features (stock vs sector vs Nifty), relative strength, sector one-hot, earnings-date proximity | Feature store table, versioned |
| C.2 Targets v2 | add 5-day and 20-day horizons; excess return vs Nifty (removes market-wide effect) | Labels for 1/5/20 d |
| C.3 Model registry | train → save version + metrics; champion/challenger | `models/` + registry table |
| C.4 Walk-forward CV | monthly expanding window for every model; purged gaps | Report per model per horizon |
| C.5 Calibration | Platt/isotonic so "60%" means 60% | Reliability plot within ±5% |
| C.6 Rule Health Monitor | monthly confidence per rule → healthy / weakening / dead; dead rules disabled | Status updates automatically |
| C.7 Drift monitor | PSI on key features + rolling AUC; alert on drift | Weekly drift report |

### STAGE D — Backtesting & evidence (Week 5–6)
| Milestone | Deliverable | Done when |
|---|---|---|
| D.1 Backtester | event-driven daily backtester: entry at next open, exits by horizon/stop, position sizing | Unit-tested on known toy cases |
| D.2 Indian costs | brokerage, STT, exchange, GST, stamp duty, SEBI fees, slippage, STCG tax | Cost model matches a real contract note |
| D.3 Benchmarks | vs buy-and-hold, vs Nifty 50, vs random entry with same frequency | Comparison table |
| D.4 Metrics | CAGR, max drawdown, Sharpe, Sortino, win rate, turnover, exposure | Backtest Lab page live |
| D.5 Promotion gate | a strategy becomes "alert-eligible" only if it beats benchmarks after costs in walk-forward | Gate enforced in code |

### STAGE E — Service & product UI (Week 6–8)
| Milestone | Deliverable | Done when |
|---|---|---|
| E.1 FastAPI | endpoints listed in §2, pydantic schemas, OpenAPI docs | Dashboard uses API only |
| E.2 Precomputed signals | signals computed by the worker, stored, served fast | Page load < 2 s |
| E.3 Dashboard v2 | Backtest Lab, Portfolio, Signal Journal pages finished; health page | All 8 pages real |
| E.4 Daily brief | Telegram bot + e-mail: market mood, top setups with evidence grade, portfolio news | Brief arrives every trading day |
| E.5 Alerts | only promoted strategies; rate-limited; mute/unsubscribe | No more than N alerts/day |

### STAGE F — Portfolio & Mirror Mode on real data (Week 8–9)
| Milestone | Deliverable | Done when |
|---|---|---|
| F.1 Portfolio import | CSV import of broker tradebook/holdings (Zerodha/Groww formats); optional **read-only** broker API | Holdings and P&L correct vs broker |
| F.2 Risk view | sector concentration, beta to Nifty, drawdown, news mood per holding | Portfolio page |
| F.3 Mirror Mode real | context captured at real trade times; habits mined monthly; sample investor removed | Report on my own trades |
| F.4 Pre-trade check | "before you buy/sell" panel: matched habits + rules + twin days | Shown in dashboard and bot |

### STAGE G — Paper trading & go/no-go (≥ 60 trading days, runs in background)
| Milestone | Deliverable | Done when |
|---|---|---|
| G.1 Signal journal | every signal frozen at generation time; outcomes filled automatically | No manual edits possible |
| G.2 Paper portfolio | virtual trades on promoted signals with full costs | Daily P&L tracked |
| G.3 Review | live vs backtest comparison, decay analysis | Written go/no-go decision |
| G.4 Careful real use | only if G.3 passes: small fixed amounts, manual orders | My decision, documented |

### STAGE H — Deploy, operate, showcase (Week 9–10)
| Milestone | Deliverable | Done when |
|---|---|---|
| H.1 Docker Compose | api, worker, db, dashboard; one command up | Fresh machine runs it |
| H.2 Hosting (optional) | small VM, HTTPS, login on dashboard | Accessible only to me |
| H.3 Observability | job dashboard, error alerts to Telegram | I learn about failures within an hour |
| H.4 Docs | README with architecture diagram, setup, screenshots; ADRs for key decisions | Recruiter can understand in 2 minutes |
| H.5 Case study | write-up: what worked, what failed, honest metrics | Linked from README/resume |

### STAGE I — Research extensions (after H, pick by evidence)
FinBERT sentiment vs VADER (A/B in walk-forward) · Hindi/Kannada news · Ripple Effect cross-stock rules ·
F&O-free volatility regime model · intraday data · US stocks/ETFs via config.

---

## 5. Definition of done for V2
- Runs unattended for **20 consecutive trading days** with zero missed jobs (or failures alerted and recovered).
- Backtest Lab, Portfolio and Signal Journal are real pages fed by the API.
- Every alert-eligible strategy has a walk-forward, after-cost report and a live journal record.
- CI green, test coverage ≥ 70% on `src/`, Docker one-command start, backups restore.
- README + case study published.

## 6. How to use this prompt
```
<paste this file>
Current task: Stage A, Milestone A.1 – Repo hygiene.
Previous status: V1 complete (Phases 0–8 committed).
Give me: plan, code changes, tests, how to run, and what changed in the README.
```
