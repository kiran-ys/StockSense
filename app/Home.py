"""StockSense dashboard — home.  Run:  streamlit run app/Home.py"""

import common as c
import pandas as pd
import plotly.express as px
import streamlit as st

c.page("StockSense", "📈")
st.markdown("#### Mines the market **and** the investor.")
c.disclaimer()

sig, meta, _ = c.signals()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Data as of", pd.Timestamp(meta["date"]).strftime("%d %b"))
k2.metric("Stocks tracked", meta["n"])
ch = meta.get("champion")
k3.metric("Flagged (champion top 20%)", f"{meta['breadth']} / {meta['n']}")
SHORT = {"naive_bayes": "NB", "decision_tree": "Tree", "knn": "KNN"}
k4.metric(
    "Champion",
    f"{SHORT.get(ch['name'], ch['name'])} · {ch['horizon']}d" if ch else "none",
    help=f"{ch['name']} v{ch['version']}" if ch else None,
)

if ch:
    st.caption(
        f"Signals rank stocks by their calibrated chance of **beating the Nifty 50 over the next {ch['horizon']} "
        f"trading day(s)**. Champion chosen by purged walk-forward testing: mean IC {ch['ic']:.3f}, "
        f"t-stat {ch['ic_tstat']:.1f}, calibration error {ch['ece']:.1%}. A small, real edge — not a forecast. "
        "No model passed the gates for 5- or 20-day horizons, so none is shown."
    )
else:
    st.warning("No model currently passes the walk-forward gates, so no probabilities are shown.")

st.subheader("Today's signals")
_g = meta.get("gates", {})
st.caption(
    "**Signal** is labelled by evidence, not rank: *No signal* → *Weak evidence* (top 20%, small edge) → "
    "*Qualified* (needs a strategy that beats costs in the backtest) → *High-conviction* (also needs a GO "
    "paper-trading review). Right now: backtest gate "
    + ("passed" if _g.get("backtest_alert_eligible") else "**not passed**")
    + ", paper-trading review "
    + ("GO" if _g.get("paper_review_go") else "**not GO yet**")
    + ", so no signal can be labelled higher than "
    + (
        "High-conviction."
        if _g.get("paper_review_go") and _g.get("backtest_alert_eligible")
        else "Qualified."
        if _g.get("backtest_alert_eligible")
        else "Weak evidence."
    )
)
view = sig[
    [
        "rank_today",
        "symbol",
        "close",
        "signal",
        "p_up",
        "p_up_pct",
        "up_rules",
        "down_rules",
        "twin_up",
        "twin_down",
        "twin_median",
        "sentiment",
        "news_count",
    ]
].rename(
    columns={
        "rank_today": "Rank today",
        "p_up": "P(beats Nifty)",
        "p_up_pct": "Score percentile",
        "up_rules": "UP rules",
        "down_rules": "DOWN rules",
        "twin_up": "Twins ↑",
        "twin_down": "Twins ↓",
        "twin_median": "Twin median %",
        "news_count": "News",
    }
)
st.dataframe(
    view,
    hide_index=True,
    use_container_width=True,
    column_config={
        "P(beats Nifty)": st.column_config.NumberColumn(format="percent"),
        "Score percentile": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "close": st.column_config.NumberColumn("Close ₹", format="%.2f"),
        "sentiment": st.column_config.NumberColumn("Sentiment", format="%.2f"),
        "Twin median %": st.column_config.NumberColumn(format="%+.2f"),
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
        ).add_hline(y=0.5, line_dash="dash", annotation_text="coin flip"),
        use_container_width=True,
    )
    col2.dataframe(bh, hide_index=True)

st.divider()
st.markdown("""
**Pages:** Market Mood · Stock Analyzer · Déjà Vu · Mirror Mode · Backtest Lab · Portfolio · Signal Journal · Academic Results
**Pipeline:** Web APIs & scraping → pandas wrangling → preprocessing & sentiment → Apriori / FP-Growth → DT / NB / KNN → novel features
""")
