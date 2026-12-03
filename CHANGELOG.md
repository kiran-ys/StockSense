# Changelog

## 2026-12-03 · Audit and upgrade (PRs #15–#23)

Details and evidence: [UPGRADE_REPORT.md](UPGRADE_REPORT.md).

### Fixed
- Signal Journal crash on the online copy (non-JSON NumPy values). Every API response is now JSON-safe (#15).
- Near-blank pages while the data snapshot downloaded: it now syncs in a background thread (#15).
- A 51% probability labelled "Strong": labels now need calibrated edge plus backtest and paper-trading gates (#16).
- `/health` said "ok" while data-quality checks failed: there are now five status levels, with reasons (#17).
- S&P 500 / NASDAQ shown as +0.00% because of forward-filling (#18).
- Déjà Vu scaler fit on future rows (#19).
- Rule confidence of 57% shown as "1%" on Stock Analyzer (#22).

### Changed
- Exact versions pinned in `requirements.txt`; dev tools moved to `requirements-dev.txt` (#21).
- One number formatter for all tables: ₹, %, signed %, dates and times in IST (#22).
- Responsive layout: KPI cards (2×2 on phones), a one-sentence verdict per page, pinned table columns (#23).
- Backtest figures in the docs updated to the 30 Nov 2026 run (+25.5% before costs, −37.0% after, Nifty +2.2%).

### Found and disclosed
- Feature-selection leak in the Phase 5 walk-forward table: the affected months are now flagged. On clean months the tree is below random (#20).
- Survivorship bias: Nifty 50 membership has only been tracked since 23 Nov 2026, and the docs no longer claim point-in-time (#20).

### Added
- Leakage regression tests (#20), health-level tests (#17), formatter tests (#22), and page smoke tests for every page (#15).

## 2026-12-03 · Open dashboard (#14)
- Login on the online copy became opt-in (`STOCKSENSE_REQUIRE_LOGIN=1`).

## 2026-12-02 · Fixes and docs (#13)
- `/paper` crash fixed, safe snapshot extraction, README and status refresh.

## Earlier (#1–#12)
- Academic build (Phases 0–8) and upgrade stages A–I. See [docs/CASE_STUDY.md](docs/CASE_STUDY.md) and the git history.
