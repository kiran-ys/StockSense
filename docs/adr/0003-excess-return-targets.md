# 0003 — Predict excess return vs the Nifty

**Status:** accepted (Stage C)

**Context.** The V1 "next-day UP" model mostly learned market-wide conditions (VIX, US markets): on many days it
flagged all stocks at once. That is a market-timing call, not stock selection, and it was not stable.

**Decision.** The target is the stock's return minus the Nifty 50 return over 1, 5 or 20 trading days
(`y = 1` if the stock beat the index). Features add cross-sectional ranks and sector-relative returns. Models are
judged by the information coefficient (rank correlation with realised excess return), not accuracy.

**Consequences.** Targets are balanced (~50%), signals are stock-specific, and only the 1-day horizon passed the
champion gates. 5- and 20-day horizons show "no edge" instead of a fabricated signal.
