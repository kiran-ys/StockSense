"""StockSense dashboard — home.  Run:  streamlit run app/Home.py"""

import common as c
import components
import pandas as pd
import plotly.express as px
import streamlit as st

from src.investor.signals import CATEGORIES

c.page("StockSense", "📈")
components.css()
sig, meta, _ = c.signals()
ch = meta.get("champion")
_g = meta.get("gates", {})
SHORT = {"naive_bayes": "Naive Bayes", "decision_tree": "Decision tree", "knn": "KNN"}

st.markdown("**Mines the market and the investor.** Explainable research on Nifty 50 stocks.")
c.disclaimer()

counts = sig.signal.value_counts()
best = next((lab for lab in reversed(CATEGORIES) if counts.get(lab, 0)), "No signal")
if not ch:
    components.verdict("No model currently passes the walk-forward gates, so no probabilities are shown.", "warn")
elif best in ("No signal", "No model"):
    components.verdict(
        f"**No stock has a signal today.** All {meta['n']} are outside the champion's top 20% "
        "or have no edge over a coin flip.",
        "info",
    )
else:
    components.verdict(
        f"**{counts[best]} of {meta['n']} stocks** {'reaches' if counts[best] == 1 else 'reach'} **{best}** today; the rest show no signal. "
        + (
            "No backtest strategy beats trading costs yet, so nothing is rated higher than Weak evidence."
            if not _g.get("backtest_alert_eligible")
            else ""
        ),
        "warn" if best == "Weak evidence" else "good",
    )

components.kpis(
    [
        ("Data as of", f"{pd.Timestamp(meta['date']):%d %b %Y}", "NSE close, updated 18:45 IST"),
        ("Stocks tracked", meta["n"], "Nifty 50 watchlist"),
        ("In champion's top 20%", f"{meta['breadth']} / {meta['n']}", "ranked by score"),
        (
            "Champion model",
            SHORT.get(ch["name"], ch["name"]) if ch else "none",
            f"{ch['horizon']}-day horizon · v{ch['version'][:8]}" if ch else "no model passed the gates",
        ),
    ]
)

with st.expander("How signals are labelled and which model is used"):
    st.markdown(
        "**Labels follow the evidence, not the rank:** *No signal* → *Weak evidence* (top 20%, small edge) → "
        "*Qualified* (also needs a strategy that beats costs in the backtest) → *High-conviction* (also needs a "
        "GO from the paper-trading review).\n\n"
        f"Backtest gate: **{'passed' if _g.get('backtest_alert_eligible') else 'not passed'}** · "
        f"paper-trading review: **{'GO' if _g.get('paper_review_go') else 'not GO yet'}**."
    )
    if ch:
        st.markdown(
            f"**Champion:** {ch['name']} v{ch['version']}, predicting whether a stock beats the Nifty 50 over the "
            f"next {ch['horizon']} trading day(s). Chosen by purged walk-forward testing: mean IC {ch['ic']:.3f}, "
            f"t-stat {ch['ic_tstat']:.1f}, calibration error {ch['ece']:.1%}. No model passed the gates for "
            "5- or 20-day horizons."
        )

st.subheader("Today's signals")
more = st.toggle("Show rules, twin days and news columns", value=False)
core = ["rank_today", "symbol", "close", "signal", "p_up", "p_up_pct"]
extra = ["up_rules", "down_rules", "twin_up", "twin_down", "twin_median", "sentiment", "news_count"]
c.show_table(
    sig[core + (extra if more else [])],
    {
        "rank_today": st.column_config.NumberColumn("Rank", format="%d", pinned=True),
        "symbol": st.column_config.TextColumn("Stock", pinned=True),
        "close": st.column_config.NumberColumn("Close", format="₹%.2f"),
        "signal": st.column_config.TextColumn("Signal"),
        "p_up": st.column_config.NumberColumn("P(beats Nifty)", format="percent"),
        "p_up_pct": st.column_config.ProgressColumn("Score percentile", format="percent", min_value=0, max_value=1),
        "up_rules": st.column_config.NumberColumn("UP rules"),
        "down_rules": st.column_config.NumberColumn("DOWN rules"),
        "twin_up": st.column_config.NumberColumn("Twins ↑"),
        "twin_down": st.column_config.NumberColumn("Twins ↓"),
        "twin_median": st.column_config.NumberColumn("Twin median", format="%+.2f%%"),
        "sentiment": st.column_config.NumberColumn("Sentiment", format="%+.2f"),
        "news_count": st.column_config.NumberColumn("News"),
    },
)

bh = meta["breadth_history"].reset_index()
if not bh.empty:
    st.subheader("How did the champion's top picks do in the past?")
    st.caption("Past days grouped by how many stocks were in the champion's top 20%.")
    col1, col2 = st.columns([2, 1])
    col1.plotly_chart(
        px.bar(
            bh,
            x="bucket",
            y="beat_rate",
            text_auto=".0%",
            labels={"bucket": "stocks flagged that day", "beat_rate": "share that beat the Nifty"},
        )
        .add_hline(y=0.5, line_dash="dash", annotation_text="coin flip")
        .update_layout(yaxis_tickformat=".0%", margin=dict(l=10, r=10, t=30, b=10), height=320),
    )
    c.show_table(
        bh,
        {
            "bucket": st.column_config.TextColumn("Stocks flagged"),
            "days": st.column_config.NumberColumn("Days"),
            "beat_rate": st.column_config.NumberColumn("Beat the Nifty", format="percent"),
            "avg_excess_pct": st.column_config.NumberColumn("Avg excess", format="%+.2f%%"),
        },
        where=col2,
    )

st.divider()
st.markdown("""
**Pages:** Market Mood · Stock Analyzer · Déjà Vu · Mirror Mode · Backtest Lab · Portfolio · Signal Journal · Academic Results
**Pipeline:** Web APIs & scraping → pandas wrangling → preprocessing & sentiment → Apriori / FP-Growth → DT / NB / KNN → novel features
""")
