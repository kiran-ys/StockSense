# StockSense upgrade report: audit steps 1–9 (3 December 2026)

This report closes the audit in [AUDIT_REPORT.md](AUDIT_REPORT.md). Each step shipped as its own pull request. CI passed on every one before it was merged.

**In short:** the live app no longer crashes or blanks. Labels, health status and market moves now say what the evidence supports. One leak and one survivorship bias were found and are now stated openly. None of the project's research conclusions became more positive.

---

## 1. What changed

| Step | PR | Problem found | What was done |
|---|---|---|---|
| 1 · Reliability | [#15](https://github.com/kiran-ys/StockSense/pull/15) | Signal Journal crashed with a serialisation error, and pages went blank while the data snapshot downloaded | All API responses go through one JSON-safe encoder. The snapshot syncs in a background thread, and pages show a friendly message instead of a traceback |
| 2 · Signal labels | [#16](https://github.com/kiran-ys/StockSense/pull/16) | A stock at P(beat Nifty) = 51.25% was labelled **Strong** because it ranked in the top 10% | Labels now follow the evidence: No signal → Weak evidence → Qualified (needs a cost-beating backtest strategy) → High-conviction (also needs a GO paper review). Today the best possible label is **Weak evidence** |
| 3 · Health status | [#17](https://github.com/kiran-ys/StockSense/pull/17) | `/health` said "ok" while data-quality checks were failing | Five levels (Healthy, Healthy with warnings, Stale, Degraded, Failed), with reasons and a next action. Today it reports **Healthy with warnings** (zero-volume bars, an unexplained TRENT jump, one quarantine) |
| 4 · Market Mood | [#18](https://github.com/kiran-ys/StockSense/pull/18) | S&P 500 and NASDAQ showed **+0.00%** because missing US days were forward-filled | Each index uses its own last two closes, with the date of each close shown |
| 5 · Déjà Vu | [#19](https://github.com/kiran-ys/StockSense/pull/19) | The scaler was fit on all history, including dates after the query | The scaler and neighbour search use strictly earlier rows. The published evaluation is **unchanged**, because it only queried dates after all of its history |
| 6 · Leakage tests | [#20](https://github.com/kiran-ys/StockSense/pull/20) | Suspected leaks in feature selection, timing, timezones and calibration | 9 regression tests. **One leak confirmed** (see §2). Timing, timezones, pending outcomes and calibration are sound |
| 7 · Dependencies | [#21](https://github.com/kiran-ys/StockSense/pull/21) | Unpinned requirements, with test and notebook tools installed on the live server | Exact runtime pins in `requirements.txt`; tools moved to `requirements-dev.txt`. Clean installs pass on Python 3.12 and 3.13 |
| 8 · Formatting | [#22](https://github.com/kiran-ys/StockSense/pull/22) | Raw floats such as `585.4500122070312`, and rule confidence **57% shown as "1%"** | One formatter module (₹, %, signed %, IST dates, ×) applied to all 16 tables. Confidence bug fixed, and support added to the rule table |
| 9 · Page design | [#23](https://github.com/kiran-ys/StockSense/pull/23) | On a phone, headline numbers stacked one per row and the main table started two screens down | Shared KPI cards (2×2 on phones), a one-sentence verdict per page, a narrower Home table with pinned columns, and colour always paired with words |

## 2. Findings that make results weaker, not stronger

These are kept visible on purpose.

1. **Feature-selection leak (Phase 5 walk-forward).** Features and decision-tree settings were chosen on data up to 13 Jul 2026, but the month-by-month evaluation started in Sep 2025, so 11 of its 16 months had already been seen. `reports/tables/walk_forward.csv` now flags them.

   | Months | Decision tree macro-F1 | Random baseline |
   |---|---|---|
   | Seen by feature selection (11) | 0.333 | 0.318 |
   | Clean (Aug–Dec 2026, 5) | **0.275** | **0.326** |

   On clean data the tree is below random. That matches the project's existing conclusion ("no classifier beat a random guess"), so no claim had to be withdrawn. December 2026 contains only a few days. The live champion model has its own purged walk-forward and is not affected.

2. **Survivorship bias.** Nifty 50 membership has only been recorded since 23 Nov 2026, and backtests use today's 49 stocks for all history. The README and the case study had claimed "point-in-time" membership; they no longer do. A proper fix needs historical constituent lists.

3. **No edge after costs, unchanged.** No backtest strategy is alert-eligible. The best one returned +17.0% before costs and −13.3% after costs and tax over 8.9 months, while the Nifty returned +2.2%. Paper trading has 6 of the 60 live days needed for its go / no-go review, and its verdict is **NOT YET**.

## 3. Verification

| Check | Result |
|---|---|
| `pytest -q` (unit + integration on the real database) | **181 passed** (133 unit, 48 integration) on 3 Dec 2026 |
| `ruff check`, `ruff format --check` | clean |
| GitHub Actions on PRs #15–#23 | both CI test runs passed on each PR before merge |
| Clean dependency install | Python 3.12 and 3.13: 154 tests passed (suite at step 7) |
| Runtime-only install (what Streamlit Cloud gets) | all 10 pages render on real data |
| Visual checks in a local browser | Home at 375×812, 768×1024 and 1280×800. Market Mood, Backtest Lab, System Health, Portfolio, Déjà Vu and Signal Journal at 375×812 |

**Not verified:**
- Streamlit Cloud itself after these merges. The owner needs to reboot the app.
- Stock Analyzer, Mirror Mode and Academic Results in a browser; they are covered only by the render smoke test.
- Accessibility with a screen reader.

## 4. Still open

- **Owner:** reboot the Streamlit app, and rotate the Hugging Face read token that was exposed in chat.
- **Data:**
  - trace the zero-volume bars against the NSE bhavcopy
  - historical Nifty 50 constituents to remove survivorship bias
- **Display:** table cells can't use Indian digit grouping (₹12400.00), because Streamlit's number format has no option for it. KPI cards and text do use it.
- **Dependencies:** `requirements-nlp.txt` (optional FinBERT) is not pinned.
- **Test side effect:** the test suite rewrites `reports/paper_review.md`. Restore it before committing, or redirect that output in tests.
