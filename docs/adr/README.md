# Architecture decision records

| # | Decision |
|---|---|
| [0001](0001-no-automatic-trading.md) | StockSense never places orders |
| [0002](0002-time-ordered-validation.md) | Only time-ordered, purged validation; no random splits |
| [0003](0003-excess-return-targets.md) | Predict excess return vs the Nifty, not raw direction |
| [0004](0004-cost-gate-before-alerts.md) | Trade alerts only after an after-cost backtest gate |
| [0005](0005-frozen-live-signal-journal.md) | Insert-only signal journal; only pre-open signals count |
| [0006](0006-sqlite-default-postgres-ready.md) | SQLite by default, PostgreSQL-ready through one DB layer |
| [0007](0007-data-quality-gates.md) | Data-quality gates can stop the pipeline |
