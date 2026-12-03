# StockSense — presentation & viva guide

## Before the presentation (10 minutes before)

```bash
cd ~/StockSense
.venv/bin/python -m scripts.watchdog                 # should log "all good" on a trading-day evening
.venv/bin/python -m src.investor.paper               # refreshes reports/paper_review.md
.venv/bin/streamlit run app/Home.py                  # opens the dashboard at http://localhost:8501
```

- Update the numbers on slide 12 ("Live evidence") from the Signal Journal page.
- Fill in names, SRNs and guide on slide 1.
- If there is no internet in the room, the dashboard still works (all data is local); only fresh prices/news need internet.
- Keep the deck and the dashboard open in two windows.

## Talk plan (≈ 12 minutes + demo)

| Slides | Time | Point to land |
|---|---|---|
| 1–3 Cover, problem, what it is | 1.5 min | evidence instead of emotion; never places orders |
| 4 Architecture | 1.5 min | the KDD process, automated every evening |
| 5–8 Modules 5/4, 1, 2, 3 | 4 min | every syllabus module in a working part |
| 9 New features | 1 min | Mirror Mode mines the investor |
| 10 The honest result | 1.5 min | +25.5% before costs → −37.0% after (Nifty +2.2%) |
| 11–13 Running for real, live record, lessons | 2 min | tested, monitored, honest about failures |
| 14–15 Conclusion, questions | 0.5 min | then the demo |

## Live demo (≈ 4 minutes)

1. **Home** — today's signals: "P(beats Nifty)" for 49 stocks, champion model and its test score. Say: *probabilities around 52–60% — a small edge, not a forecast.*
2. **Stock Analyzer** → pick SBIN — candlestick, sentiment bars, matched rules ("why"), similar past days.
3. **Backtest Lab** — red banner "No strategy is alert-eligible"; edge-vs-cost bar chart; lower-turnover variants.
4. **Signal Journal** — frozen signals, paper-trading verdict NOT YET, live vs backtest.
5. **Portfolio** → pre-trade check for SBIN BUY — evidence for and against, including "your habit" lines (sample investor — say so).
6. **System Health** — job runs and data-quality checks; mention the 27 Nov watchdog alert.
7. *(Optional)* **Academic Results** — Apriori vs FP-Growth table, confusion matrices.

If anything fails during the demo: show `reports/figures/` images and `docs/CASE_STUDY.md` instead.

## Likely questions and short answers

**Why not just use accuracy?**
Classes are imbalanced (FLAT ≈ 56%). Always guessing FLAT gives 56% accuracy and zero usefulness. Macro-F1 and, for stock selection, IC (rank correlation with realised excess return) are the honest measures.

**Why didn't you shuffle the train/test split?**
Stock data is a time series; shuffling trains on the future. We use time-ordered splits, monthly walk-forward, and purge training rows whose label window overlaps the test month.

**What is IC and why t = 2.33?**
Information coefficient = Spearman correlation between the model's ranking of stocks and their actual excess return, per day. Mean 0.027; t-stat uses an overlap-adjusted sample size; 2.33 > 2 and positive in 10 of 13 months.

**Why did FP-Growth lose to Apriori?**
Our data is small (50 items) and dense, and mlxtend's Apriori is vectorised. FP-Growth's advantage appears with many items, low support and long itemsets — at 1% support and length 5 it was 1.5× faster.

**What are support, confidence and lift?**
Support = how often the itemset occurs; confidence = P(outcome | conditions); lift = confidence ÷ base rate of the outcome (> 1 means the conditions make it more likely).

**If the model has an edge, why doesn't it make money?**
Edge ≈ 0.15% per trade; a delivery round trip costs ≈ 0.37% (STT 0.1% each side, fees, stamp duty, GST, DP charge, slippage) plus 20% STCG tax. Trading less helps (weekly: −0.3%) but still doesn't beat holding the Nifty.

**How do you know you didn't overfit?**
Out-of-sample testing for everything; baselines that must be beaten; rules re-checked on unseen data (243 failed and are reported); variants fixed before testing with a stricter 99% bar; a live record frozen before the market opens.

**What is new compared with existing apps?**
Mirror Mode (mining the investor's own trades), Market Déjà Vu (outcomes of similar past days), the pre-trade check with evidence on both sides, and an honest after-cost gate before any alert.

**Why VADER and not FinBERT?**
We tested both. FinBERT reads news better (0.289 vs 0.241 correlation with the same day's move) but didn't improve next-day predictions — the market has already priced the news by the close.

**What happens on a holiday or if data is bad?**
The NSE holiday calendar skips the run. Data-quality gates repair from NSE's official bhavcopy, quarantine a stock (TRENT) or stop the pipeline; the watchdog alerts if the update didn't happen.

**Is this investment advice?**
No. It is decision support and research; it never places orders.

**What would you do next?**
Finish the 60-day live review (≈ Feb 2027), watch the weekly and conviction variants live, add Hindi/Kannada news, extend to the Nifty 100.
