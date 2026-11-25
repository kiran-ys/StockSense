# 0002 — Only time-ordered, purged validation

**Status:** accepted

**Context.** Stock data is a time series. Random train/test splits let a model learn from the future and report
accuracy it can never achieve live. Multi-day targets overlap, so neighbouring rows share future prices.

**Decision.**
- Hold-out: oldest 80% of dates → train, newest 20% → test. Never shuffle.
- Walk-forward: retrain monthly on past data, test on the next month.
- Purge training rows whose label window reaches the test month, plus a 2-day embargo.
- Scalers, bin cut-offs and calibration are fitted on training data only.
- t-statistics use an overlap-adjusted sample size (≈ N / horizon).

**Consequences.** Results look worse than naive evaluation — e.g. a 20-day "t = 2.8" became ≤ 1.2 once overlap
was corrected. That is the point: the numbers that survive are believable.
