import common as c
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.investor.market import latest_moves

c.page("Market Mood", "🌡️")
c.disclaimer()
g = c.global_ind()
wide = g.pivot_table(index="date", columns="name", values="close").sort_index()  # charts only, no ffill
moves = latest_moves(g)

cols = st.columns(6)
labels = {
    "nifty50": "Nifty 50",
    "india_vix": "India VIX",
    "sp500": "S&P 500",
    "nasdaq": "NASDAQ",
    "usd_inr": "USD/INR",
    "crude_oil": "Crude oil",
}
for col, (k, name) in zip(cols, labels.items()):
    if k not in moves.index:
        col.metric(name, "—")
        continue
    m = moves.loc[k]
    col.metric(
        name,
        f"{m.close:,.2f}",
        None if pd.isna(m.change_pct) else f"{m.change_pct:+.2f}%",
        delta_color="inverse" if k in ("india_vix", "usd_inr") else "normal",
    )
    note = f"close of {pd.Timestamp(m.as_of):%d %b}"
    col.caption(note + (" · no newer close yet" if m.behind else ""))

vix = wide["india_vix"].dropna()
pct = (vix < vix.iloc[-1]).mean()
mood = "😨 Fear" if pct > 0.67 else "😌 Calm" if pct < 0.33 else "😐 Normal"
st.subheader(f"Fear gauge: {mood}  (VIX higher than {pct:.0%} of the last 2 years)")
st.caption(
    "Phases 4–6 found that fear-driven drops tend to rebound: high-VIX days after a fall "
    "had UP rates well above normal, and panic selling was the costliest habit in Mirror Mode."
)

col1, col2 = st.columns(2)
fig = go.Figure()
fig.add_scatter(x=wide.index, y=wide.nifty50, name="Nifty 50", connectgaps=True)
fig.add_scatter(x=wide.index, y=wide.india_vix, name="India VIX", yaxis="y2", connectgaps=True)
fig.update_layout(title="Nifty 50 vs India VIX", yaxis2=dict(overlaying="y", side="right"), height=380)
col1.plotly_chart(fig, use_container_width=True)

n = c.news()
daily = (
    n.groupby(n.date.dt.to_period("W").dt.start_time)
    .agg(sentiment=("sentiment", "mean"), headlines=("headline", "size"))
    .reset_index()
)
fig2 = px.bar(
    daily,
    x="date",
    y="sentiment",
    color="sentiment",
    color_continuous_scale="RdYlGn",
    range_color=(-0.4, 0.4),
    title="Weekly news sentiment (all stocks)",
    height=380,
)
col2.plotly_chart(fig2, use_container_width=True)

st.subheader("Latest headlines")
latest = n.head(25).copy()
latest["mood"] = pd.cut(latest.sentiment, [-1.01, -0.05, 0.05, 1.01], labels=["🔴", "⚪", "🟢"])
st.dataframe(
    latest[["mood", "date", "symbol", "headline", "source", "sentiment"]],
    hide_index=True,
    use_container_width=True,
    column_config={"date": st.column_config.DateColumn()},
)
