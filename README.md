# StockSense

**An explainable research platform for Indian stocks that mines the market — and the investor.**

StockSense collects NSE prices, global indicators and financial news every evening, mines patterns with
association rules and classifiers, tests every idea honestly (out-of-sample, after Indian trading costs and tax),
and tracks its own live record through paper trading. It also mines **your** trading history for costly habits
and gives a pre-trade check before you buy or sell.

**Live dashboard:** https://stocksense-kiran.streamlit.app (read-only online copy, refreshed after each trading day)

> Decision-support and research tool. **Not investment advice**, and it never places orders.

Built as a B.E. CSE mini project for *Data Mining and Wrangling* (24BECSE521) and extended into a daily-running system.

---

## The honest headline

| Question | Answer |
|---|---|
| Can it predict tomorrow's UP / DOWN / FLAT? | **No** — no classifier beat a random baseline on three-class direction |
| Is there any real edge? | **Yes, small:** a calibrated Naive Bayes model ranks which stocks beat the Nifty 50 next day (IC 0.029, t = 2.48, positive in 11 of 13 months) |
| Can you trade that edge daily? | **No.** It earns ~**0.15%** per trade before costs; a delivery round trip costs ~**0.37%** (STT alone 0.20%). Daily trading made **+25.5%** before costs and **−37.0%** after, while the Nifty made +2.2% (backtest of 30 Nov 2026, Nov 2025 – Nov 2026) |
| What is it useful for then? | Explaining market conditions, flagging your own bad habits (e.g. panic selling), and testing ideas without fooling yourself |
| Is it running? | Yes — every weekday evening, with a live paper-trading record and a go / no-go review after 60 live days (6 of 60 live days done as of 3 Dec 2026: verdict NOT YET) |

Full story: **[docs/CASE_STUDY.md](docs/CASE_STUDY.md)**.

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        Y[Yahoo Finance API]
        N[NSE: holidays, Nifty 50 list, bhavcopy]
        G[Google News RSS]
    end
    subgraph Daily pipeline - 18:45 IST
        A[Acquire<br/>incremental + upserts] --> Q{Data-quality gates<br/>repair / quarantine}
        Q -->|pass| F[Wrangle + features<br/>sentiment, coverage, 45 features]
        F --> M[Mine rules<br/>Apriori, FP-Growth]
        F --> C[Classify<br/>purged walk-forward]
        C --> R[Champion registry<br/>calibration, drift]
        M --> H[Rule Health]
        R --> S[Frozen signals<br/>journal]
        S --> P[Paper portfolio<br/>+ go / no-go review]
        S --> B[Daily brief]
    end
    Y --> A
    N --> A
    G --> A
    T[Your broker tradebook] --> MM[Mirror Mode<br/>habit mining]
    DB[(SQLite / PostgreSQL<br/>Alembic migrations)]
    A & F & M & R & S & P --- DB
    DB --> API[FastAPI]
    API --> D[Streamlit dashboard]
    DB -.nightly snapshot.-> HF[(Private Hugging Face dataset)]
    HF --> SC[Streamlit Community Cloud<br/>online read-only copy]
    MM --> PT[Pre-trade check]
    W[Watchdog 21:30 IST] -.alerts.-> X[macOS / Telegram / e-mail]
    Q -.failure.-> X
```

| Layer | Technology |
|---|---|
| Data | yfinance, NSE archives & APIs, Google News RSS (XML), BeautifulSoup |
| Storage | SQLite (default) or PostgreSQL, SQLAlchemy, Alembic migrations, CSV / JSON / HDF5 / Excel copies |
| Mining & ML | pandas, mlxtend (Apriori, FP-Growth), scikit-learn (Decision Tree, Naive Bayes, KNN), VADER + finance lexicon |
| Evaluation | purged monthly walk-forward, overlap-adjusted t-stats, isotonic calibration, cost-aware backtester |
| Service | FastAPI, Streamlit, Docker Compose, launchd / in-container scheduler |
| Hosting | Streamlit Community Cloud (free) + private Hugging Face dataset for the data snapshot |
| Quality | 181 tests (133 unit, 48 integration), leakage regression tests, ruff, pinned dependencies, GitHub Actions on SQLite and PostgreSQL |

## Features

| Area | What it does |
|---|---|
| **Daily data** | 50 Nifty stocks with membership dates tracked from Nov 2026 (earlier history uses today's members, so some survivorship bias), incremental prices, NSE bhavcopy repair, corporate actions, holiday calendar |
| **Data-quality gates** | duplicates, empty or impossible prices, holiday bars, missing days, stale data, unexplained jumps → repair, quarantine or stop |
| **Pattern mining** | Apriori (from scratch + library), FP-Growth, Partition, closed / maximal itemsets; rules validated on unseen data |
| **Research core** | excess-return targets (1 / 5 / 20 days), champion gates vs factor baselines, calibration, Rule Health, drift monitor |
| **Backtest Lab** | next-open execution, STT / exchange / SEBI / stamp / GST / DP / slippage, STCG tax, Nifty and random benchmarks |
| **Signal journal & paper trading** | signals frozen before the open; outcomes scored once; live-only paper portfolio; go / no-go review |
| **Mirror Mode** | imports Zerodha / Groww tradebooks; mines *your* winning and losing habits |
| **Pre-trade check** | evidence for and against a buy / sell: your habits, healthy rules, the model, similar past days, concentration, tax term |
| **Monitoring** | failure alerts, 21:30 watchdog, System Health page, `/health` endpoint |
| **Experiments** | pre-registered lower-turnover variants, Ripple Effect cross-stock rules, FinBERT vs VADER (optional `requirements-nlp.txt`) |

## Quick start

```bash
git clone https://github.com/kiran-ys/StockSense.git && cd StockSense
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m scripts.init_project          # database schema
.venv/bin/python -m scripts.run_pipeline          # first full build (news scrape takes ~10 min)
.venv/bin/streamlit run app/Home.py               # dashboard
```

Online copy: see **[deploy/STREAMLIT_CLOUD.md](deploy/STREAMLIT_CLOUD.md)** (free, no card). Open to everyone by default; optional login: set `STOCKSENSE_REQUIRE_LOGIN = "1"` and `DASHBOARD_PASSWORD` secrets.
Server option: `docker compose up -d` (database, migrations, scheduled worker, API, dashboard).
Daily scheduling, imports, alerts and every other detail: **[docs/OPERATIONS.md](docs/OPERATIONS.md)**.

## Documentation

| Document | Contents |
|---|---|
| [docs/CASE_STUDY.md](docs/CASE_STUDY.md) | what was built, what worked, what failed, and why |
| [AUDIT_REPORT.md](AUDIT_REPORT.md) · [UPGRADE_REPORT.md](UPGRADE_REPORT.md) | December 2026 audit: problems found, fixes shipped, results that got weaker |
| [CHANGELOG.md](CHANGELOG.md) | what changed, release by release |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | setup, daily schedule, Docker, imports, alerts, stage by stage |
| [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) | presentation plan, live-demo order, likely viva questions with answers |
| [deploy/](deploy/) | online hosting (Streamlit Cloud), plus Docker server kits for Azure / Oracle / any Ubuntu host |
| [docs/adr/](docs/adr/) | the design decisions and their reasons |
| [MASTER_PROMPT.md](MASTER_PROMPT.md) · [MASTER_PROMPT_V2.md](MASTER_PROMPT_V2.md) | the academic build plan and the upgrade plan |

## Syllabus mapping (24BECSE521)

| Module | Where |
|---|---|
| M1 Preprocessing, similarity | `src/preprocessing/`, `src/novel/news_surprise.py` |
| M2 Association rules | `src/mining/`, `src/novel/mirror_mode.py` |
| M3 Classification | `src/classification/`, `src/research/`, `src/novel/deja_vu.py` |
| M4 pandas wrangling | `src/wrangling/` |
| M5 APIs, XML/HTML, HDF5, Excel, databases | `src/acquisition/`, `src/utils/db.py` |

## Project status (December 2026)

| Part | State |
|---|---|
| Academic build (Phases 0–8) and report | complete |
| Upgrade stages A–I (data, research core, backtests, API, portfolio, paper trading, monitoring, experiments) | complete |
| Daily automation on the Mac (18:45 run, 21:30 watchdog) | running |
| Online dashboard | live at https://stocksense-kiran.streamlit.app |
| December 2026 audit (reliability, honest labels, leakage tests, pinned deps, mobile layout) | complete — see [UPGRADE_REPORT.md](UPGRADE_REPORT.md) |
| Live paper-trading review | collecting evidence — decision after 60 live days |

Planned next: Telegram alerts, real tradebook import, Nifty 100 coverage, an always-on server, and FinBERT on Indian news.
