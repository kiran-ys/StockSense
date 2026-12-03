# StockSense — Audit Report (Phase 1)

Date: 3 December 2026 · Scope: whole repository at `main` = `12cbec9`, plus the live app at https://stocksense-kiran.streamlit.app.
This report records what was **observed or run**. Items marked *suspected* still need a test to confirm. No code was changed for this audit.

---

## 1. What was run

| Command / check | Result |
|---|---|
| `.venv/bin/python -m pytest -q` | 84 passed, 3 warnings (VADER `codecs.open` deprecation) |
| `.venv/bin/ruff check .` | All checks passed |
| Streamlit `AppTest` on all 10 pages (local DB, read-only mode) | 9 render with no exception; Stock Analyzer raises `StreamlitPageNotFoundError` from `st.page_link` (test-harness only; works in the real multipage app) |
| Page timings (local, first run) | 0.1–2.6 s per page — nothing expensive locally |
| All API endpoints via `TestClient` on (a) local DB and (b) the **live HF snapshot**, with `TZ=UTC`, on Python 3.14 **and** a fresh Python 3.12 env with the live-equivalent package versions | All return 200 |
| Live app, browser: Mirror Mode, Signal Journal, System Health | Mirror Mode renders; **Signal Journal shows `PydanticSerializationError`**; System Health shows "OK" |
| `sqlite3` on `global_indicators` | US index rows missing for 2026-12-02 (see P1-3) |

Not run yet (need setup or owner action): dependency-vulnerability scan (`pip-audit` not installed), Streamlit Cloud logs (need owner sign-in), viewport/responsive tests, screen-reader checks.

---

## 2. Architecture as it is today

```
Sources (yfinance, NSE bhavcopy/holidays, Google News RSS)
   └─ scripts/daily_update.py  (launchd 18:45 IST on the owner's Mac; watchdog 21:30)
        acquire → quality gates → features → rules / models → champion registry → frozen signals → paper portfolio → brief
        └─ SQLite data/db/stocksense.db (or PostgreSQL), Alembic migrations, models/*.joblib, reports/
             ├─ FastAPI src/api/main.py  (9 read-only endpoints)
             └─ Streamlit app/  (Home + 9 pages)
                  • pages 6, 7, 9 call the API **in-process** through app/api_client.py (FastAPI TestClient)
                  • other pages read SQLite directly through app/common.py
   └─ scripts/hf_publish.py → private HF dataset (snapshot.tgz) → scripts/hf_sync.py on Streamlit Cloud (every 30 min)
```

| Layer | Files |
|---|---|
| Ingestion | `src/acquisition/{prices_api,nse,news_scraper,quality}.py` |
| Wrangling / features | `src/wrangling/`, `src/preprocessing/{features,sentiment,discretize,feature_selection}.py` |
| Mining | `src/mining/rules.py`, `src/novel/{mirror_mode,ripple_effect}.py` |
| Models / research | `src/classification/`, `src/research/{dataset,evaluation,registry,monitoring}.py` |
| Inference | `src/investor/signals.py` |
| Backtest | `src/backtest/{engine,costs,lab,variants}.py` |
| Live record | `src/investor/{journal,paper,portfolio}.py` |
| UI | `app/Home.py`, `app/pages/*.py`, `app/common.py`, `app/api_client.py` |
| Ops | `scripts/*`, `deploy/*`, `.github/workflows/ci.yml` |

ML flow: excess-return label vs Nifty → purged monthly walk-forward → champion gates vs factor baselines → isotonic calibration → `models/` → `compute_signals()` ranks today's stocks.

---

## 3. Confirmed bugs

### P0 — breaks a page or misleads

**P0-1 · Signal Journal crashes on the live app (`PydanticSerializationError`).**
The fix for NumPy booleans in `/paper` (commit `608728a`) is on `main`, and the same code with the live snapshot returns 200 locally on Python 3.12 and 3.14. The most likely root cause is that Streamlit Cloud **pulled the new code but did not restart the process**: `src.investor.paper` and the `lru_cache`d in-process `TestClient` in `app/api_client.py` stay loaded from before the fix. Streamlit only re-executes page scripts, not already-imported `src` modules.
*Immediate owner action:* Manage app → **Reboot app**. *Code fix:* make every API response JSON-safe at one point (a NumPy-aware encoder in `src/api/main.py`), not per field, so any future NumPy scalar cannot crash a page; add a test that serialises every endpoint with `pydantic_core.to_json`.

**P0-2 · Intermittent near-blank pages (Mirror Mode, Portfolio, Signal Journal, Academic Results) — root cause identified, fix needed.**
Not reproducible locally (all pages < 3 s). The live design has three things that explain it:
1. `_sync_snapshot()` is `st.cache_resource(ttl=1800)` and is called at the top of **every** page. When the TTL expires, the next visitor's page blocks while a ~38 MB snapshot is downloaded and extracted; the page shows only its spinner — a "blank" page.
2. `hf_sync` **swaps `data/db` and `models/` in place while other sessions are running**, whose cached SQLAlchemy engine / `st.cache_data` frames / in-process API still point at the old files; reads in that window can fail or return partial data.
3. Pages 6, 7, 9 run the whole FastAPI app in-process per call (`TestClient`), recomputing the paper portfolio on every rerun with no caching.
Fix: sync in a background thread with a lock and an atomic swap into a new versioned folder, clear caches once after a swap, never block a page on the network; cache API results with `st.cache_data`; add explicit loading / empty / error states.

**P0-3 · "Strong" signal at ~51% probability.**
`src/investor/signals.py:30` labels by **percentile only** (`≥0.9` Strong, `≥0.8` Moderate, `≥0.6` Weak, else the string `"None"`). The live Home page shows POWERGRID "Strong" at P(beat Nifty) = 51.25%, while the cross-sectional base rate is ~50%. The label overstates the evidence. Fix: evidence-based categories (No validated edge / Weak evidence / Qualified / High-conviction) using calibrated edge over base rate, calibration bin size, champion gate status and live record; show "No signal" instead of `None`.

### P1 — wrong or misleading numbers

**P1-1 · System Health says "OK" while data-quality checks fail.** `src/api/main.py:71` sets `status = "ok" if db_ok and not failed_jobs else "degraded"`; data-quality failures (e.g. the two zero-volume warnings) and stale data are ignored. Needs Healthy / Healthy with warnings / Degraded / Failed / Stale, with the failing checks, affected symbols/dates, last good run and next action.

**P1-2 · Déjà Vu scaler sees the future.** `src/novel/deja_vu.py:38` fits `StandardScaler` on the **whole** history, although the docstring (line 8–9) says "fit only on rows strictly before the query date". Neighbours are filtered to earlier dates (line 48) *after* a `k*3` search, so a query can also return fewer than `k` twins. Low impact on rankings, but it contradicts the stated method. Fix: fit per query on strictly earlier rows (or per month, cached), search enough neighbours, show distance to 3 decimals with "lower = more similar", and report the outcome spread.

**P1-3 · Market Mood shows +0.00% for S&P 500 and NASDAQ.** `app/pages/1_Market_Mood.py:10-11` pivots all instruments and **forward-fills**, then compares the last two rows. US markets have no 2026-12-02 row at 18:45 IST, so `last == prev` → +0.00%. Each instrument must use its own last two observations, show its own timestamp and a "closed / stale" state.

**P1-4 · Raw floats in user-facing tables.** Values such as `585.4500122070312`, `0.5124575311438277` and long distances appear because tables are passed to `st.dataframe` unformatted. Needs one formatter module (₹, %, signed returns, dates in IST, "—").

### P2 — reliability, reproducibility, hygiene

| ID | Issue | Evidence |
|---|---|---|
| P2-1 | Dependencies unpinned (`>=` everywhere); Cloud installs whatever is newest on each build | `requirements.txt` |
| P2-2 | Deploy installs dev/notebook tools (jupyter, ruff, pre-commit, pytest, nbconvert) → slow builds, larger memory | `requirements.txt` (185 packages on Cloud) |
| P2-3 | Two requirements files → Streamlit warns "More than one requirements file" | Cloud build log |
| P2-4 | `joblib` model files loaded from the downloaded snapshot — safe only while the HF dataset stays private and trusted | `scripts/hf_sync.py`, `src/research/registry.py` |
| P2-5 | Stock Analyzer `st.page_link("pages/3_Deja_Vu.py")` breaks in tests; route coupling by file name | `app/pages/2_Stock_Analyzer.py:69` |
| P2-6 | Styling scattered (`COLORS` dict, emoji titles); no shared components or design tokens | `app/common.py`, pages |
| P2-7 | No page-level smoke tests in CI | `tests/` |
| P2-8 | Data dictionary, model card, reproducibility guide missing | `docs/` |

### P3 — polish

Emoji page titles, inconsistent units/labels, wide tables not built for mobile, no data-freshness badge on most pages, VADER deprecation warning.

---

## 4. Suspected issues that need a test

| Area | Suspicion | Test to write |
|---|---|---|
| Feature selection | Mutual-information selection uses `train_part(df)`; if early walk-forward test months fall inside that period, selection has seen their labels | Assert selection period ends before the first evaluated test month |
| Same-day close | Signals use day-T close features; check every backtest entry is T+1 open or later and every journal entry is T+1 | Regression test on `engine.py` and `journal.py` |
| Zero-volume rows | Two zero-volume warnings — real halts or vendor gaps? | Trace symbols/dates to NSE bhavcopy |
| Survivorship | Point-in-time Nifty membership is claimed — verify backtest universe per date | Test universe on a past date excludes later additions |
| Timezones | Server runs in UTC, pipeline in IST; journal "late signal" cut-off (09:15 IST) | Test with `TZ=UTC` |
| Pending outcomes | Ensure no outcome fields are populated before horizon end | Test on a fresh signal |
| Rules UI | Confirm support, confidence **and lift** are shown wherever rules appear | UI test |
| Calibration claims | ECE 13.8% → 4.1% — confirm measured on out-of-sample folds only | Recompute in a test |

### Step 6 results (leakage regression tests, `tests/test_leakage.py`)

| Suspicion | Result |
|---|---|
| Feature selection | **Confirmed leak.** Features and tree hyper-parameters were chosen on data up to 13 Jul 2026, and the Phase 5 walk-forward tested months from Sep 2025, so 11 of 16 months had already been seen. `walk_forward.csv` now flags them (`seen_by_feature_selection`). Seen months: tree macro-F1 0.333 vs random 0.318. Clean months (Aug–Dec 2026): tree 0.275 vs random 0.326 (Dec 2026 holds only a few days). The existing conclusion stands: no classifier beats random. The live champion uses its own purged walk-forward and is not affected. |
| Same-day close | Not a leak. Journal targets are the next trading day (holiday-aware test), and backtest entries are next-day open (`test_stage_d`). |
| Survivorship | **Confirmed limitation.** Membership tracking started 23 Nov 2026, and the backtest uses today's 49 stocks for all history. README and the case study no longer say "point-in-time". Fixing it needs historical Nifty 50 constituent lists. |
| Timezones | Not a leak. The 09:15 IST late-signal cut-off gives the same answer with the server in UTC, IST or New York time. |
| Pending outcomes | Not a leak. Outcome fields stay empty until the horizon has passed. |
| Calibration claims | Not a leak. ECE is measured on later months than the calibrator was fit on. |
| Zero-volume rows, Rules UI | Not covered by tests (need NSE bhavcopy tracing and a UI check); left open. |

---

## 5. Statistical risks

- Edge is small (IC 0.029, t = 2.48); multiple strategies/variants were tested, so significance should be adjusted for multiple comparisons or confirmed only on the untouched final test and live period.
- Live sample is tiny (6 of 60 days; top-20% n = 34) — any live hit rate must carry a confidence interval.
- Calibrated probabilities near 50% mean any label stronger than "weak evidence" needs justification from the gates, not the rank.
- The honest backtest result must stay visible (at audit time the docs quoted +33.8% gross, −31.5% net vs Nifty +0.8%; the 30 Nov 2026 run gives +25.5% / −37.0% vs +2.2%, and the docs now use it).

## 6. UX / accessibility

No shared design system; emoji headings; status shown by colour/emoji only in places (✅/❌ with words is fine, coloured bars alone are not); tables overflow on phones; headings oversized on mobile; no freshness timestamp on most pages; disclaimer present but small. Responsive testing at the five target sizes has **not** been done yet.

## 7. Security & privacy

- No secrets in the repository (checked `git ls-files`; only `.env.example`, `deploy/.env.prod.example`).
- Repo is public; Streamlit app is public and read-only; HF dataset private.
- **Owner action:** the old dashboard password and an HF read token were pasted in chat earlier — rotate the token (the password is now unused).
- Mirror Mode on the public app shows only the **sample investor**; personal tradebooks are git-ignored. Keep it that way.
- SQL: queries use bound parameters in the code checked; the `?`→named placeholder shim in `src/utils/db.py` should get a test.
- `unsafe_allow_html` usage and download sizes: to audit in Phase 6.

## 8. Performance

Locally fast. On Cloud the costs are: blocking snapshot sync (P0-2), in-process API without caching, 185 installed packages, and loading all prices/features into memory per session cache. Plan: background sync, cached API results, slimmer runtime requirements.

## 9. Dead or duplicated code

- `scripts/hf_publish.py setup` / `publish_code` and `deploy/hf/*` (Docker Space) are unused since hosting moved to Streamlit Cloud — keep or remove (owner decision).
- `deploy/AZURE.md`, `deploy/ORACLE.md` — unused server guides (useful for the always-on roadmap item).
- Two data paths in the UI (direct SQL in some pages, API in others).

---

## 10. Proposed implementation order

| Step | Priority | Work | Main files | Tests added |
|---|---|---|---|---|
| 0 | P0 | **Owner:** reboot the Streamlit app; rotate HF token | — | — |
| 1 | P0 | JSON-safe API encoder; cached API calls; background, locked snapshot sync with versioned swap and cache clear; loading/empty/error states | `src/api/main.py`, `app/api_client.py`, `app/common.py`, `scripts/hf_sync.py` | every endpoint serialises; sync swap under concurrent reads; each page renders with empty/stale/missing data |
| 2 | P0 | Evidence-based signal categories with base rate, edge, calibration band, sample size, model version, timestamp | `src/investor/signals.py`, Home, Stock Analyzer | category thresholds; no "high conviction" without gates |
| 3 | P1 | Health status levels with check details | `src/api/main.py`, `app/pages/9_System_Health.py` | status changes with warnings/failures/staleness |
| 4 | P1 | Market Mood per-instrument changes + timestamps + state | `app/pages/1_Market_Mood.py` | US-holiday / missing-day case |
| 5 | P1 | Déjà Vu: past-only scaling, enough neighbours, distance wording | `src/novel/deja_vu.py` | no future row affects the scaler |
| 6 | P1 | Leakage regression tests (feature selection period, T+1 entries, pending outcomes, TZ) — fix anything they catch | `src/research/*`, `src/backtest/*`, `src/investor/journal.py` | listed in §4 |
| 7 | P2 | Pinned runtime `requirements.txt` + `requirements-dev.txt`; one requirements file for Cloud | requirements | CI install |
| 8 | P2 | Formatters + design tokens + shared components (`app/components/`, `app/styles/`) | new modules, all pages | formatter unit tests |
| 9 | P2 | Page-by-page redesign (Home first), responsive and accessibility pass | `app/` | AppTest smoke for every page in CI |
| 10 | P3 | Docs: README refresh with real screenshots, data dictionary, model card, reproducibility guide, changelog, `UPGRADE_REPORT.md` | `docs/`, `README.md` | — |

Estimated affected files: about 25 existing, plus new `app/components/`, `app/styles/`, `app/utils/format.py` and new tests.
A full folder restructure (`services/`, `repositories/`, …) is **not** proposed: the current `src/` split already separates data, research, backtest and investor logic; the gain would not justify the risk before a viva.

## 11. Owner decisions needed

1. Approve this order (or reprioritise).
2. Reboot the live app now (fixes the Signal Journal crash if the diagnosis is right) and rotate the HF token.
3. Keep or delete the unused Hugging Face Docker Space code and the Azure/Oracle guides.
4. Work on one branch with one PR per step (recommended), each merged only with your approval.
