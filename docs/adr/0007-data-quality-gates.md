# 0007 — Data-quality gates can stop the pipeline

**Status:** accepted (Stage B)

**Context.** Free data sources fail silently: Yahoo returned bars on NSE holidays, zero-volume days, partial
intraday bars, a mid-history rescaling (TRENT) and bars with empty prices but a valid volume.

**Decision.** Error-level checks (duplicates, empty or impossible prices, holiday bars, missing recent days,
stale data) stop all downstream jobs. Repairable problems are fixed from NSE's official bhavcopy, rescaled onto the
adjusted history. Unexplained jumps quarantine the stock from analysis. Every result is stored in `dq_results`.

**Consequences.** Some days need a repair step, and one stock (TRENT) is excluded until its data is consistent.
Models never train on silently broken prices.
