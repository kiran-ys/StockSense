import common as c
import plotly.express as px
import streamlit as st

from src.novel.mirror_mode import bias_report, generate_sample_investor, log_trade, mine_behaviour, trade_outcomes
from src.utils.db import execute, read_sql

c.page("Mirror Mode", "🪞")
c.disclaimer()
st.markdown(
    "Every tool analyses stocks. **Mirror Mode analyses you.** Each trade is stored with the market "
    "conditions at that moment; FP-Growth then finds the habits that cost you money."
)

trades = read_sql("SELECT * FROM trades")
is_sample = len(trades) and (trades.reason == "SAMPLE").all()
if is_sample:
    st.warning(
        "Showing a **SAMPLE investor** (simulated impulsive behaviour, real price outcomes). "
        "Log your own trades below and clear the sample to see your real habits."
    )

if c.READ_ONLY:
    st.caption("Logging trades and loading the sample investor are available in the local app on your Mac.")
else:
    with st.expander("➕ Log a trade"):
        px_ = c.prices()
        with st.form("trade"):
            col = st.columns(5)
            sym = col[0].selectbox("Stock", c.watchlist())
            date = col[1].date_input("Date", value=px_.date.max())
            side = col[2].selectbox("Side", ["BUY", "SELL"])
            qty = col[3].number_input("Qty", 1.0, step=1.0)
            price = col[4].number_input("Price ₹", 0.0, step=1.0)
            reason = st.text_input("Why? (optional)")
            paper = st.checkbox("Paper trade", value=True)
            if st.form_submit_button("Save trade"):
                log_trade(str(date), sym, side, qty, price, reason or "manual", paper)
                st.success("Saved — market context captured automatically.")
    b1, b2 = st.columns(2)
    if b1.button("Clear SAMPLE trades"):
        execute("DELETE FROM trades WHERE reason = 'SAMPLE'")
        st.rerun()
    if b2.button("Load SAMPLE investor (demo)"):
        generate_sample_investor()
        st.rerun()


@st.cache_data(ttl=600, show_spinner="Mining trading habits…")
def _analysis():
    """Read-only online copy: trades never change between snapshots, so mine once and reuse."""
    t = trade_outcomes()
    enough = not t.empty and (t.outcome != "Neutral").sum() >= 20
    return t, (mine_behaviour() if enough else (None, None))


if c.READ_ONLY:
    t, (rules, stats) = _analysis()
else:  # local app: trades can be added on this page, always recompute
    t = trade_outcomes()
    rules = stats = None
if t.empty or (t.outcome != "Neutral").sum() < 20:
    st.info("Log at least ~20 trades (with 5 trading days of history after them) to mine your habits.")
    st.stop()
if rules is None:
    rules, stats = mine_behaviour()

k = st.columns(3)
k[0].metric("Decisive trades", stats["trades"])
k[1].metric("Win rate (5-day)", f"{stats['win_rate']:.0%}")
k[2].metric("Avg result per trade", f"{stats['avg_signed_ret']:+.2f}%")

st.subheader("⚠️ Your costliest habits")
for m in bias_report(rules):
    st.error(m)
st.subheader("✅ Habits that worked")
for r in rules[rules.outcome == "Win"].head(4).itertuples():
    st.success(f"{r.habit} → won {r.confidence:.0%} of the time ({r.n_trades} trades)")

col1, col2 = st.columns(2)
col1.plotly_chart(
    px.histogram(t, x="signed_ret", color="side", nbins=30, title="5-day result per trade (%)"),
    use_container_width=True,
)
by_side = t.groupby(["side", "outcome"]).size().reset_index(name="trades")
col2.plotly_chart(
    px.bar(
        by_side,
        x="side",
        y="trades",
        color="outcome",
        barmode="group",
        color_discrete_map={"Win": "#2e9e44", "Loss": "#d9534f", "Neutral": "#999"},
        title="Outcomes by action",
    ),
    use_container_width=True,
)
with st.expander("All habit rules"):
    st.dataframe(
        rules[["habit", "outcome", "n_trades", "confidence", "lift"]], hide_index=True, use_container_width=True
    )
