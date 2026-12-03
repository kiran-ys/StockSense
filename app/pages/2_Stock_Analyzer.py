import common as c
import components
import pandas as pd
import streamlit as st
from plotly.subplots import make_subplots

from src.utils.format import inr, pct

c.page("Stock Analyzer", "🔍")
c.disclaimer()
sig, meta, dv = c.signals()
sym = st.selectbox("Stock", c.watchlist())
s = sig[sig.symbol == sym].iloc[0]

components.kpis(
    [
        ("Close", inr(s.close), f"{pd.Timestamp(s.date):%d %b %Y}"),
        ("Beat-Nifty signal", s.signal, f"score above {s.p_up_pct:.0%} of history"),
        ("Rank today", f"{s.rank_today} / {meta['n']}", f"P(beats Nifty) {pct(s.p_up)}"),
        ("RSI(14)", f"{s.rsi:.0f}", "over 70 overbought · under 30 oversold"),
        ("News today", s.news_count, f"sentiment {s.sentiment:+.2f}" if pd.notna(s.sentiment) else "no news"),
    ]
)

px_ = c.prices()
f = c.features()
p = px_[px_.symbol == sym].tail(180)
fs = f[f.symbol == sym].set_index("date")
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
fig.add_candlestick(x=p.date, open=p.open, high=p.high, low=p.low, close=p.close, name=sym, row=1, col=1)
fig.add_scatter(x=p.date, y=p.close.rolling(20).mean(), name="MA20", line=dict(width=1), row=1, col=1)
fig.add_bar(x=p.date, y=p.volume, name="Volume", marker_color="#9db4d0", row=2, col=1)
sm = fs.reindex(p.date)["sent_mean"].where(fs.reindex(p.date)["has_news"] == 1)
fig.add_bar(
    x=p.date,
    y=sm,
    name="Sentiment",
    marker_color=["#2e9e44" if v > 0 else "#d9534f" for v in sm.fillna(0)],
    row=3,
    col=1,
)
fig.update_layout(height=650, xaxis_rangeslider_visible=False, showlegend=False)
st.plotly_chart(fig)

left, right = st.columns(2)
with left:
    st.subheader("Why? Matched patterns")
    r = meta["rules"][sym]
    if r.empty:
        st.write("No validated rule matches today's conditions.")
    else:
        r = r.assign(rule=r.antecedent + " → " + r.consequent.str.replace("NEXT=", ""))
        c.show_table(
            r[["rule", "support", "confidence", "test_confidence", "test_lift", "n_days"]].head(10),
            hide_index=True,
            column_config={
                "support": st.column_config.NumberColumn("support", format="percent"),
                "confidence": st.column_config.NumberColumn("train conf", format="percent"),
                "test_confidence": st.column_config.NumberColumn("test conf", format="percent"),
                "test_lift": st.column_config.NumberColumn("test lift", format="%.2f×"),
            },
        )
        st.caption("Rules mined on 2024–mid-2026 and re-checked on unseen data; only validated ones are shown.")
with right:
    st.subheader("Market Déjà Vu")
    st.write(
        f"Today resembles **20 past situations**. The next day: **{s.twin_up} rose**, "
        f"{s.twin_flat} were flat, **{s.twin_down} fell** (median {s.twin_median:+.2f}%)."
    )
    st.page_link("pages/3_Deja_Vu.py", label="See the twin days →", icon="🔁")

st.subheader("Latest news")
n = c.news()
n = n[n.symbol == sym].head(15)
c.show_table(
    n[["date", "headline", "source", "sentiment", "surprise"]],
    hide_index=True,
    column_config={"date": st.column_config.DateColumn()},
)
