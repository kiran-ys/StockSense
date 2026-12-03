import common as c
import pandas as pd
import plotly.express as px
import streamlit as st

from src.investor.signals import load_latest

c.page("Market Déjà Vu", "🔁")
c.disclaimer()
st.markdown(
    "Instead of a single prediction, see **what actually happened after the most similar past "
    "situations** (any stock, strictly earlier dates, similarity on standardised features)."
)
sig, meta, dv = c.signals()
sym = st.selectbox("Stock", c.watchlist())
k = st.slider("Number of twin days", 10, 50, 20, 5)
dv.k = k
row = load_latest().set_index("symbol").loc[sym]
row["symbol"] = sym
s = dv.summary(row)

a, b, cc, d = st.columns(4)
a.metric("Twins rose next day", s["up"], f"{s['up'] / s['n']:.0%}", delta_color="off")
b.metric("Flat", s["flat"])
cc.metric("Fell", s["down"], f"{s['down'] / s['n']:.0%}", delta_color="off")
d.metric("Median next-day return", f"{s['median_next_ret']:+.2f}%")
st.write(dv.explain(row))
st.caption(
    f"Middle half of twin outcomes: {s['next_ret_p25']:+.2f}% to {s['next_ret_p75']:+.2f}% next day. "
    "Similarity uses only data from before the day being compared; lower distance = more similar."
)

t = s["twins"].assign(date=lambda x: pd.to_datetime(x.date).dt.date)
fig = px.histogram(
    t,
    x="next_ret",
    color="label",
    nbins=20,
    color_discrete_map=c.COLORS,
    title="Next-day return of twin days",
    labels={"next_ret": "next-day return %"},
)
fig.add_vline(x=0, line_dash="dash")
st.plotly_chart(fig, use_container_width=True)
st.dataframe(
    t,
    hide_index=True,
    use_container_width=True,
    column_config={
        "distance": st.column_config.NumberColumn("distance (lower = more similar)", format="%.3f"),
        "next_ret": st.column_config.NumberColumn("next-day %", format="%+.2f"),
    },
)

ev = c.table("deja_vu_evaluation")
if ev is not None:
    r = ev.iloc[0]
    st.caption(
        f"Back-test on unseen data: the top 20% of Déjà Vu P(UP) days were UP {r.top20_up_precision:.0%} "
        f"of the time vs a {r.base_up:.0%} base rate (avg next-day {r.top20_avg_next_ret:+.2f}% vs "
        f"{r.all_avg_next_ret:+.2f}%). A modest edge — best used as an explanation, not a trigger."
    )
