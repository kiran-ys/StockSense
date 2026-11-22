# StockSense — Master Prompt

> Paste this whole file at the start of any AI/coding session (Claude, ChatGPT, Copilot…),
> then add: **"Current task: Phase X, Milestone X.Y"**.

---

## 0. Role & context

You are a senior data engineer and ML engineer helping me build **StockSense**, a real
investment research platform that is also my academic mini project for
**24BECSE521 – Data Mining and Wrangling (B.E. CSE, Semester V)**.

**Tagline:** *StockSense mines the market and the investor.*

**One-line description:** An explainable investment research platform that collects stock
prices, financial news and global indicators, mines patterns with Apriori/FP-Growth,
predicts next-day direction with Decision Tree / Naive Bayes / KNN, and adds three
novel features — News Surprise Score, Market Déjà Vu and Mirror Mode (mining the
investor's own trading behaviour).

**Dual purpose:**
1. **Product** – a tool I personally use for investment research (decision support, not advice).
2. **Academic** – every feature must map to a syllabus module and produce report-ready
   figures and tables.

---

## 1. Syllabus coverage (must be visible in code and report)

| Module | Topics | Where in project |
|---|---|---|
| M1 | KDD, preprocessing, cleaning, missing data, dimensionality reduction, feature subset selection, discretization, binarization, transformation, similarity/dissimilarity | `src/preprocessing/`, `src/novel/news_surprise.py` |
| M2 | Association rules, frequent itemsets, Apriori principle, support/confidence, Apriori, Partition, FP-Growth, maximal & closed itemsets | `src/mining/`, `src/novel/mirror_mode.py` |
| M3 | Classification, evaluation, decision trees (Gini/Entropy), Naive Bayes, Bayesian belief networks, KNN | `src/classification/`, `src/novel/deja_vu.py` |
| M4 | Pandas Series/DataFrame/Index, reading/writing text, reading in pieces, delimited, JSON | `src/wrangling/` |
| M5 | XML/HTML scraping, HDF5, Excel, Web APIs, databases | `src/acquisition/`, `src/wrangling/storage.py` |

---

## 2. Tech stack

Python 3.11, pandas, numpy, yfinance, requests, beautifulsoup4, lxml, feedparser,
vaderSentiment (or nltk VADER), scikit-learn, mlxtend, sqlite3/SQLAlchemy, tables (HDF5),
openpyxl, matplotlib, seaborn, plotly, streamlit, pyyaml, schedule, python-telegram-bot (optional),
pytest.

---

## 3. Project structure (fixed — do not change without reason)

```
StockSense/
├── config/settings.yaml
├── data/{raw/{prices,news,global,fundamentals},processed,db,exports}
├── src/
│   ├── acquisition/   prices_api, news_scraper, global_indicators, fundamentals_scraper
│   ├── wrangling/     loaders, merger, storage
│   ├── preprocessing/ cleaning, missing_data, sentiment, features, discretize, feature_selection
│   ├── mining/        transactions, apriori_miner, fpgrowth_miner, itemset_compact
│   ├── classification/ split, decision_tree, naive_bayes, knn, evaluate
│   ├── novel/         mirror_mode, news_surprise, deja_vu, rule_health, ripple_effect
│   ├── investor/      backtest, signals, alerts, portfolio, journal
│   └── utils/         db, logger, helpers
├── app/Home.py + app/pages/1_Market_Mood … 8_Academic_Results
├── scripts/run_pipeline.py, scripts/daily_update.py
├── notebooks/01_EDA … 05_Report_Figures
├── reports/{figures,tables}
├── report/  tests/  logs/
```

---

## 4. Data design

**Universe (default, editable in settings.yaml):** RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK,
SBIN, ITC, TATAMOTORS, SUNPHARMA, BHARTIARTL (`.NS`), history = 2 years, daily.

**Global features:** `^NSEI` (Nifty 50), `^INDIAVIX`, `^GSPC` (S&P 500), `^IXIC` (NASDAQ),
`INR=X` (USD/INR), `CL=F` (crude oil).

**SQLite tables (data/db/stocksense.db):**
- `prices(symbol, date, open, high, low, close, volume)` PK(symbol, date)
- `news(id, symbol, date, published_at, source, headline, url, sentiment, surprise)`
- `global_indicators(ticker, date, close)`
- `features(symbol, date, …engineered columns…, label)`
- `rules(rule_id, antecedent, consequent, support, confidence, lift, algorithm, mined_on, status)`
- `predictions(symbol, date, model, predicted, probability, actual)`
- `trades(id, date, symbol, side, qty, price, reason, context_json)`  ← Mirror Mode
- `portfolio(symbol, qty, avg_price)`

**Target label:** next-day return r. `r > +1% → UP`, `r < −1% → DOWN`, else `FLAT`
(thresholds in settings.yaml).

---

## 5. Coding rules

1. Modular: one responsibility per file; functions with type hints and docstrings.
2. All paths, symbols and thresholds come from `config/settings.yaml` — no hard-coding.
3. Every stage reads from / writes to SQLite and also saves a file copy (CSV/JSON/HDF5) for M4/M5 coverage.
4. **No data leakage:** time-based splits only, never shuffle; features use only data available at that date.
5. Scrapers: polite (delays, User-Agent, robots.txt respected), retries, graceful failure; never crash the pipeline.
6. Logging via `src/utils/logger.py`; no bare `print` in library code.
7. Each milestone ends with: runnable code + a short test + any report figure saved to `reports/figures/`.
8. Every model result is compared against a baseline (majority class / buy-and-hold).
9. Dashboard shows a disclaimer: *"Decision-support tool, not investment advice."*
10. Explain every new concept briefly in comments, so I can defend it in the viva.

---

## 6. Phases & milestones

### PHASE 0 — Setup (Week 0)
| Milestone | Deliverable | Done when |
|---|---|---|
| 0.1 Environment | venv, `requirements.txt`, `.gitignore`, git repo | `pip install -r requirements.txt` works |
| 0.2 Config & utils | `settings.yaml`, `utils/db.py` (create schema), `utils/logger.py` | Running db init creates all tables |

### PHASE 1 — Data Acquisition [M5] (Week 1)
| Milestone | Deliverable | Done when |
|---|---|---|
| 1.1 Prices API | `prices_api.py` – yfinance → SQLite + CSV | 10 stocks × ~500 days stored |
| 1.2 News scraper | `news_scraper.py` – Google News RSS (XML) + one HTML source | ≥ 20 headlines/stock, deduplicated |
| 1.3 Global indicators | `global_indicators.py` | 6 tickers stored |
| 1.4 Fundamentals (basic) | `fundamentals_scraper.py` → Excel | P/E, ROE, D/E for watchlist |
| 1.5 Storage formats | save raw to CSV, JSON, HDF5, Excel | All formats readable back |

### PHASE 2 — Data Wrangling [M4] (Week 2)
| Milestone | Deliverable | Done when |
|---|---|---|
| 2.1 Loaders | read from SQL/CSV/JSON/HDF5; chunked reading demo | Same DataFrame from every source |
| 2.2 Merger | prices + daily-aggregated news + global → master DataFrame | One row per (symbol, date) |
| 2.3 EDA notebook | `01_EDA.ipynb` | Price, volume, news-count plots saved |

### PHASE 3 — Preprocessing [M1] (Week 3)
| Milestone | Deliverable | Done when |
|---|---|---|
| 3.1 Cleaning & missing data | weekend news → next trading day, ffill, duplicates | Zero nulls in model columns |
| 3.2 Sentiment | VADER per headline → daily mean/min/max | Sentiment column populated |
| 3.3 Features | return %, MA5/MA20, RSI14, volume change, gaps, global returns | Feature table in DB |
| 3.4 Transform & discretize | Min-Max; bins (RSI Low/Mid/High, Sent Neg/Neu/Pos, Vol Normal/Spike); binarization | Itemset table ready |
| 3.5 Feature selection | correlation, information gain, optional PCA | Selected features listed + figure |
| 3.6 Labels | UP / DOWN / FLAT | Class distribution plot |

### PHASE 4 — Association Rule Mining [M2] (Week 4)
| Milestone | Deliverable | Done when |
|---|---|---|
| 4.1 Transactions | one basket per trading day | Binary transaction matrix |
| 4.2 Apriori | frequent itemsets + rules (support, confidence, lift) | Rules → UP/DOWN/FLAT stored |
| 4.3 FP-Growth | same rules via FP-Growth; runtime comparison | Comparison table + chart |
| 4.4 Compact itemsets | maximal & closed itemsets | Counts table |
| 4.5 Partition (concept demo) | partitioned Apriori on yearly chunks | Short demo + note in report |

### PHASE 5 — Classification [M3] (Week 5)
| Milestone | Deliverable | Done when |
|---|---|---|
| 5.1 Split | time-based 80/20 + walk-forward | No leakage test passes |
| 5.2 Decision Tree | Gini vs Entropy, depth tuning, tree plot | Tree figure saved |
| 5.3 Naive Bayes | Categorical/Gaussian NB | Metrics stored |
| 5.4 KNN | K = 3,5,7,9 on normalised features | K-vs-accuracy plot |
| 5.5 Evaluation | confusion matrices, accuracy, precision, recall, F1 vs baseline | Model comparison table |

### PHASE 6 — Novel Features [USP] (Week 6)
| Milestone | Deliverable | Done when |
|---|---|---|
| 6.1 News Surprise Score | Jaccard/cosine vs last 7 days' headlines; Sentiment × Surprise | Column added; does it improve F1? |
| 6.2 Market Déjà Vu | KNN twin-day finder across all stocks → outcome distribution | "N similar days: x fell, y rose" output |
| 6.3 Mirror Mode | trade log + auto-captured context; Apriori on own trades | Personal bias rules (demo with sample trades) |

### PHASE 7 — Dashboard (Week 6–7)
| Milestone | Deliverable | Done when |
|---|---|---|
| 7.1 Core pages | Home, Market Mood, Stock Analyzer | Select stock → chart, sentiment, signal + reason |
| 7.2 USP pages | Déjà Vu, Mirror Mode | Working demos |
| 7.3 Academic page | rules table, model comparison, confusion matrices | Viva-ready |

### PHASE 8 — Report & Viva (Week 7)
| Milestone | Deliverable | Done when |
|---|---|---|
| 8.1 Figures | `05_Report_Figures.ipynb` regenerates every figure/table | One-click regeneration |
| 8.2 Report | Chapters 1–7 in college template | Submitted |
| 8.3 Presentation | slides + live demo script | Rehearsed |

**🎓 Academic submission complete after Phase 8.**

### PHASE 9 — Investor Layer (post-submission)
| Milestone | Deliverable | Done when |
|---|---|---|
| 9.1 Daily update | `daily_update.py` scheduled after 3:30 PM IST | Runs unattended for 1 week |
| 9.2 Alerts | Telegram/email on high-confidence signals | Alert received |
| 9.3 Backtest Lab | strategy vs buy-and-hold vs Nifty, after costs; drawdown, Sharpe | Backtest page |
| 9.4 Portfolio | holdings, P&L, sector concentration | Portfolio page |
| 9.5 Signal Journal | predicted vs actual, rolling accuracy | Journal page |
| 9.6 Rule Health Monitor | monthly confidence per rule → Healthy/Weakening/Dead | Status column in rules |
| 9.7 Ripple Effect | cross-stock/sector rules | Rules shown on dashboard |

### PHASE 10 — Paper Trading & Expansion (2–3 months)
| Milestone | Deliverable | Done when |
|---|---|---|
| 10.1 Paper trading | log every signal-based virtual trade | 2–3 months of evidence |
| 10.2 Review | journal accuracy vs backtest | Go / no-go decision for careful real use |
| 10.3 Expansion | FinBERT sentiment, US stocks/ETFs, vernacular news | Optional |

---

## 7. Report chapter mapping

1. Introduction – motivation (personal investing + retail investor growth), problem, USP
2. Literature Review – news sentiment & markets, association rules in finance, ML classifiers, existing tools & gaps
3. Problem Definition, Objectives, Methodology – KDD pipeline diagram
4. Work Carried Out – Phases 1–7 with code snippets and screenshots
5. Results & Discussion – rules, Apriori vs FP-Growth, model comparison, USP results
6. Conclusion & Future Scope – limitations, Phases 9–10
7. References · 8. Appendix – schema, dashboard screenshots

---

## 8. How to use this prompt

```
<paste this file>
Current task: Phase 1, Milestone 1.1 – Prices API.
Previous milestone status: Phase 0 complete.
Give me: code, how to run it, a quick test, and what to write in the report for this milestone.
```
