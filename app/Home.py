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
k3.metric("UP signals (top 20%)", f"{meta['breadth']} / {meta['n']}")
k4.metric("Historical UP base rate", f"{meta['base_up']:.0%}")

if meta["breadth"] >= 6:
    st.info(
        f"**Market-wide signal:** {meta['breadth']} of {meta['n']} stocks are flagged together. "
        "The model is driven mostly by market conditions (VIX, Nifty, US markets), so treat this as a "
        "market-level call, not a stock-specific one. Use *Rank today* to compare stocks."
    )

st.subheader("Today's signals")
view = sig[
    [
        "rank_today",
        "symbol",
        "close",
        "signal",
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
        "p_up_pct": "UP percentile",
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
        "UP percentile": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "close": st.column_config.NumberColumn("Close ₹", format="%.2f"),
        "sentiment": st.column_config.NumberColumn("Sentiment", format="%.2f"),
        "Twin median %": st.column_config.NumberColumn(format="%+.2f"),
    },
)

st.subheader("How did similar days turn out?")
st.caption("Past days grouped by how many of the 10 stocks were flagged at once.")
bh = meta["breadth_history"].reset_index()
col1, col2 = st.columns([2, 1])
col1.plotly_chart(
    px.bar(
        bh,
        x="bucket",
        y="up_rate",
        text_auto=".0%",
        labels={"bucket": "stocks flagged", "up_rate": "actual UP rate next day"},
    ).add_hline(y=meta["base_up"], line_dash="dash", annotation_text="base rate"),
    use_container_width=True,
)
col2.dataframe(bh, hide_index=True)

st.divider()
st.markdown("""
**Pages:** Market Mood · Stock Analyzer · Déjà Vu · Mirror Mode · Backtest Lab · Portfolio · Signal Journal · Academic Results
**Pipeline:** Web APIs & scraping → pandas wrangling → preprocessing & sentiment → Apriori / FP-Growth → DT / NB / KNN → novel features
""")
