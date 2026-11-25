# Case study — StockSense

*From a data-mining mini project to a daily-running research system, and what honest testing showed.*

**Period covered:** Nov 2024 – Nov 2026 of market data · **Universe:** Nifty 50 (point-in-time) · **Author:** B.E. CSE, Semester V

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
| Data | 50 stocks × 2 years of daily prices (24,700 bars), 6 global indicators, ~10,000 news headlines, fundamentals; NSE holiday calendar and point-in-time Nifty 50 membership |
| Wrangling & quality | incremental ingestion, NSE bhavcopy repair, corporate actions and symbol changes, data-quality gates that can stop the pipeline |
| Features | 45: price/trend/volatility, global markets, finance-tuned VADER sentiment, news coverage, cross-sectional ranks, sector-relative returns |
| Mining | Apriori (from scratch + library), FP-Growth, Partition algorithm, closed/maximal itemsets, rules validated out of sample, Rule Health over time |
| Models | Decision Tree, Naive Bayes, KNN vs momentum/reversal/random baselines; purged walk-forward; champion registry; isotonic calibration; drift monitor |
| Evidence | cost-aware backtester (STT, exchange, SEBI, stamp duty, GST, DP, slippage, 20% STCG); frozen signal journal; live-only paper trading with a go / no-go review |
| Product | FastAPI, Streamlit dashboard (9 pages), daily brief, Mirror Mode on real tradebooks, pre-trade check, alerts and watchdog; Docker deployment |
| Engineering | 77 tests, CI on SQLite and PostgreSQL, Alembic migrations, 8 merged pull requests |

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
| 1 day | Naive Bayes | 0.029 | **2.48** | **85%** (11 of 13) | ✅ |
| 5 days | — | ≤ 0.012 | < 1 | ≤ 69% | ❌ random baseline was on top |
| 20 days | Naive Bayes | 0.046 | 1.00 | 58% | ❌ |

Calibration on held-out months cut the probability error (ECE) from **13.8% to 4.1%**, so "55%" means about 55%.

### 3.3 Association rules: the clearest finding

Rules mined on 2025 data and re-checked on 2026 data: **375 of 618 held up** (lift > 1 on unseen data); 243 failed.
The strongest survivors share one theme — **mean reversion after fear**: on high-VIX days after a big drop, the
next day was UP about twice as often as normal. Rule Health later marked 51 rules as dead, which is why rules are
re-checked every month rather than trusted forever.

### 3.4 After costs: the edge cannot be traded daily

Out-of-sample backtest, Nov 2025 – Nov 2026, ₹1 lakh, buying at the next open:

| Strategy | Before costs | After costs & tax |
|---|---|---|
| Naive Bayes, top 3 daily | **+33.8%** | **−31.5%** |
| Mean-reversion rule, top 3 | +13.2% | −14.8% |
| Decision Tree, top 3 | −16.5% | −62.1% |
| Nifty 50 hold | | +0.8% |
| Equal-weight hold of the universe | | +1.0% |

The champion earns **~0.19% per trade** before costs; a delivery round trip costs **~0.37%** (0.33% even at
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

- Strategies that trade less: hold while still ranked highly, trade only the strongest days — then re-test
  against the same gate (and treat any winner as a hypothesis until paper trading confirms it).
- FinBERT sentiment vs VADER, Hindi/Kannada news, Ripple Effect (cross-stock rules).
- Import a real tradebook so Mirror Mode and the pre-trade check work on actual habits.
- Revisit the go / no-go review after 60 live days.

---

*StockSense is a research and decision-support tool. It does not give investment advice and never places orders.*
