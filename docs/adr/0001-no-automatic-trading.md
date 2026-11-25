# 0001 — StockSense never places orders

**Status:** accepted

**Context.** The system produces daily signals, and broker APIs make automated ordering easy. Automated trading of
an unproven signal can lose real money quickly, and a student project has no risk desk.

**Decision.** StockSense is decision support only. Broker integration is read-only (tradebook import). Every page,
message and API response carries "not investment advice". Signals are phrased as evidence for and against, never
"buy" or "sell".

**Consequences.** No order-management code to secure. The value has to come from better information and
honest evaluation, not from execution speed.
