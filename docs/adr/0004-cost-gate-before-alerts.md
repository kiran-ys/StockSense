# 0004 — Trade alerts only after an after-cost backtest gate

**Status:** accepted (Stage D)

**Context.** Indian delivery trades pay STT on both sides (0.2% per round trip), exchange/SEBI fees, stamp duty,
GST, a DP charge per sell and slippage — about 0.37% per round trip on a ₹33,000 position — plus 20% STCG tax.
A signal can look excellent before costs and still lose money.

**Decision.** A strategy is alert-eligible only if, after costs and tax, it beats both the Nifty and an
equal-weight hold on return and Sharpe, and beats 95% of random-entry runs at the same frequency.

**Consequences.** Today no strategy passes: the champion earns ~0.15% per trade before costs (backtest of 30 Nov 2026). The daily brief says
"research only" and shows why. Any future strategy must clear the same bar.
