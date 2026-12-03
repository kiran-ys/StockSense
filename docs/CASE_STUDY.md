# Case study — StockSense

*From a data-mining mini project to a daily-running research system, and what honest testing showed.*

**Period covered:** Nov 2024 – Nov 2026 of market data · **Universe:** today's Nifty 50 (membership tracked only from Nov 2026, so older history has survivorship bias) · **Author:** B.E. CSE, Semester V

---

## 1. Goal

Build a tool I would actually use for my own investing: one that turns scattered prices and news into tested,
explainable evidence, and also tells me when *I* am the problem. It doubled as the course project for
*Data Mining and Wrangling*, so every component maps to a syllabus module.

The rule I set from the start: **no result counts unless it survives data the model has never seen, after real
Indian trading costs.**

## 2. What was built

| Part | Summary |
|---|---|
| Data | 50 stocks × 2 years of daily prices (24,700 bars), 6 global indicators, ~10,000 news headlines, fundamentals; NSE holiday calendar and Nifty 50 membership dates (tracked from 23 Nov 2026) |
| Wrangling & quality | incremental ingestion, NSE bhavcopy repair, corporate actions and symbol changes, data-quality gates that can stop the pipeline |
| Features | 45: price/trend/volatility, global markets, finance-tuned VADER sentiment, news coverage, cross-sectional ranks, sector-relative returns |
| Mining | Apriori (from scratch + library), FP-Growth, Partition algorithm, closed/maximal itemsets, rules validated out of sample, Rule Health over time |
| Models | Decision Tree, Naive Bayes, KNN vs momentum/reversal/random baselines; purged walk-forward; champion registry; isotonic calibration; drift monitor |
| Evidence | cost-aware backtester (STT, exchange, SEBI, stamp duty, GST, DP, slippage, 20% STCG); frozen signal journal; live-only paper trading with a go / no-go review |
| Product | FastAPI, Streamlit dashboard (9 pages), daily brief, Mirror Mode on real tradebooks, pre-trade check, alerts and watchdog; Docker deployment |
| Engineering | 181 tests incl. leakage regression tests, CI on SQLite and PostgreSQL, Alembic migrations, pinned dependencies |

## 3. Results

### 3.1 Next-day direction (UP / DOWN / FLAT): no edge

On the unseen test period no classifier beat a stratified random guess on macro-F1. Walk-forward testing gave the
same picture month by month. Next-day direction for large-cap Indian stocks is essentially unpredictable from
these features — consistent with market-efficiency research.

### 3.2 Which stock beats the Nifty tomorrow: a small, real edge

After switching to **excess return vs the Nifty** (see [ADR 0003](adr/0003-excess-return-targets.md)) and testing
with purged monthly walk-forward:

| Horizon | Best model | Mean IC | t-stat (overlap-adjusted) | Months with IC > 0 | Champion? |
|---|---|---|---|---|---|
| 1 day | Naive Bayes | 0.027 | **2.33** | **77%** (10 of 13) | ✅ |
| 5 days | — | ≤ 0.012 | < 1 | ≤ 69% | ❌ random baseline was on top |
| 20 days | Naive Bayes | 0.046 | 1.00 | 58% | ❌ |

Calibration on held-out months cut the probability error (ECE) from **13.8% to 4.1%**, so "55%" means about 55%.

### 3.3 Association rules: the clearest finding

Rules mined on 2025 data and re-checked on 2026 data: **375 of 618 held up** (lift > 1 on unseen data); 243 failed.
The strongest survivors share one theme — **mean reversion after fear**: on high-VIX days after a big drop, the
next day was UP about twice as often as normal. Rule Health later marked 51 rules as dead, which is why rules are
re-checked every month rather than trusted forever.

### 3.4 After costs: the edge cannot be traded daily

Out-of-sample backtest (run of 30 Nov 2026), Nov 2025 – Nov 2026, ₹1 lakh, buying at the next open:

| Strategy | Before costs | After costs & tax |
|---|---|---|
| Naive Bayes, top 3 daily | **+25.5%** | **−37.0%** |
| Mean-reversion rule, top 3 (from Mar 2026) | +17.0% | −13.3% |
| Decision Tree, top 3 | −6.4% | −58.6% |
| Nifty 50 hold | | +2.2% |
| Equal-weight hold of the universe | | +2.8% |

The champion earns **~0.15% per trade** before costs; a delivery round trip costs **~0.37%** (0.33% even at
₹10 lakh, because STT alone is 0.20%). **No strategy passed the promotion gate**, so StockSense sends no trade alerts.

### 3.5 Behaviour: Mirror Mode

On a simulated impulsive investor (real price outcomes), FP-Growth surfaced the costliest habit as
**panic selling after a big drop** (lost ~79% of the time) and the best as **buying during high fear** — the same
mean-reversion pattern the market rules found, seen from the investor's side. With a real tradebook imported, the
same analysis runs on your own trades.

### 3.6 Live record

Signals are frozen before the open and scored afterwards; only those count. Paper trading started on
**25 Nov 2026**; the go / no-go review needs 60 live trading days (around mid-February 2027). Until then the
verdict is **NOT YET**.

### 3.7 Further experiments (Stage I)

**Lower-turnover strategies.** Four variants were fixed in code before their results were seen; because several
were tested on one period, each had to beat 99% of random runs (not 95%).

| Variant | Before costs | After costs & tax | Cost drag | Verdict |
|---|---|---|---|---|
| Weekly: top 3 on the first trading day, hold 5 days | +6.3% | −0.3% | 5% | ❌ below benchmark; beats 96% of random |
| Conviction: only top-1% scores, 1 stock | +22.9% | −0.6% | 18% | ❌ below benchmark; beats 96% of random |
| Hold while still in the top 10 | +23.7% | −13.6% | 28% | ❌ |
| Mean-reversion rule + model top half | +14.5% | −11.7% | 23% | ❌ no better than random |

Trading less nearly removes the cost problem (the variants above lose about 0.5% instead of over 30%), and the weekly variant earns +0.66% per trade
before costs — but none beats simply holding the Nifty yet. Weekly and conviction are the ones to watch live.

**Ripple Effect (cross-stock rules).** Sector moves, the sector leader and market breadth carried little next-day
information: of the few rules that reached the threshold, 2 held up on unseen data — e.g. a healthcare stock that
beat its sector today lagged the Nifty tomorrow 73% of the time (81 test days, lift 1.36).

**FinBERT vs VADER.** FinBERT (ProsusAI/finbert) reads headlines better — its daily score correlates 0.289 with the
same day's return vs 0.241 for VADER — but swapping it into the champion did not help (IC 0.025, t = 2.17 vs
0.028, t = 2.40). The market has already priced the news by the close, so production keeps VADER.

## 4. What went wrong — and what it taught me

| Problem | How it was caught | Fix |
|---|---|---|
| Feature-selection scores 7× too high for global features | Ranking looked implausible | The k-NN mutual-information estimator was "recognising the date" (one global value repeated for 50 stocks); switched to binned MI |
| 20-day results looked significant (t ≈ 2.8) | Re-checked statistics | Overlapping labels; t-stat with overlap-adjusted sample size dropped to ≤ 1.2 |
| Bin cut-offs differed between train and test | A single-row signal crashed | Cut-offs now always come from the training period; validated rules fell from 386 to 357 — more honest |
| Test cleanup deleted real prices | Four stocks (ITC, LT, NTPC, ETERNAL) kept disappearing | `LIKE '_T%'` — `_` is an SQL wildcard; tests now use an isolated database |
| Database lost recent writes | Missing table after a branch switch | A SQLite WAL file had been committed to git; untracked it and checkpoint after every run |
| Bhavcopy repair created +924% jumps | The price-jump gate | NSE prices are raw; repairs are now rescaled onto the adjusted history |
| Yahoo bars with empty prices but real volume | 10 stocks silently missing from signals | NaN comparisons are always false; added an explicit empty-price gate |
| Yahoo bar on an NSE holiday, partial intraday bars | Holiday calendar, session-close check | Bars are accepted only for closed sessions on real trading days |

**Lessons**

1. *The baseline is the experiment.* Random and simple-factor baselines turned several "wins" into noise.
2. *Costs decide.* A strategy that makes +34% before costs can lose 31% after them.
3. *Free data needs gates.* Every data source failed silently at least once.
4. *Hypotheses can be wrong usefully.* "Novel news moves prices more" was rejected; the data showed *same-day
   coverage intensity* matters instead, which became a feature.
5. *Make the record tamper-proof first, then wait.* The only evidence that would justify real money is the live
   journal, and it needs time.

## 5. What's next

- Track the weekly and conviction variants in paper trading; re-run all variants against the same gate as data grows.
- Hindi/Kannada news; intraday data; more stocks (Nifty 100).
- Import a real tradebook so Mirror Mode and the pre-trade check work on actual habits.
- Revisit the go / no-go review after 60 live days.

---

*StockSense is a research and decision-support tool. It does not give investment advice and never places orders.*
