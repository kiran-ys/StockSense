import common as c
import components
import pandas as pd
import plotly.express as px
import streamlit as st

from src.utils.db import read_sql
from src.utils.format import date_ist, signed_pct

c.page("Backtest Lab", "🧪")
c.disclaimer()
st.markdown(
    "Every strategy is tested on **out-of-sample** scores (each day scored by a model trained only on earlier "
    "data), bought at the **next day's open**, with Indian delivery costs (STT, exchange, SEBI, stamp duty, GST, "
    "DP charge, slippage) and short-term capital-gains tax."
)
try:
    t = read_sql("SELECT * FROM backtest_results")
    eq = read_sql("SELECT * FROM backtest_equity")
except Exception:
    st.info("Run `python -m src.backtest.lab` to create the first backtest.")
    st.stop()

eligible = t[t.alert_eligible == 1]
if eligible.empty:
    st.error(
        "**No strategy is alert-eligible.** None beat simply holding the Nifty after costs and tax, "
        "so StockSense sends no trade alerts. Signals stay research-only."
    )
else:
    st.success(f"Alert-eligible: {', '.join(eligible.strategy)}")

s = t[t.kind == "strategy"].sort_values("total_return_pct", ascending=False)
b = t[t.kind == "benchmark"]
best = s.iloc[0]
months = (pd.Timestamp(best.end) - pd.Timestamp(best.start)).days / 30.4
components.kpis(
    [
        ("Best strategy, after costs & tax", signed_pct(best.total_return_pct, 1), best.strategy),
        ("Same strategy, before costs", signed_pct(best.gross_total_return_pct, 1), "what costs took away"),
        (
            "Nifty 50 buy-and-hold",
            signed_pct(b.set_index("strategy").loc["nifty50_index", "total_return_pct"], 1),
            "the benchmark to beat",
        ),
        ("Out-of-sample period", f"{months:.1f} months", f"{date_ist(best.start)} → {date_ist(best.end)}"),
    ]
)

st.subheader("Why: the edge is smaller than the cost of trading it")
be = s[["strategy", "gross_avg_trade_pct", "round_trip_cost_pct"]].rename(
    columns={"gross_avg_trade_pct": "Edge per trade (before costs) %", "round_trip_cost_pct": "Round-trip cost %"}
)
st.plotly_chart(
    px.bar(
        be.melt(id_vars="strategy", var_name="", value_name="%"),
        x="strategy",
        y="%",
        color="",
        barmode="group",
        height=380,
    ),
)
st.caption(
    "A daily strategy profits only when its edge per trade exceeds the round-trip cost. "
    "STT alone is 0.2% per round trip, so more capital barely helps."
)

st.subheader("Equity curves (after costs and tax)")
eq["date"] = pd.to_datetime(eq["date"])
choice = st.multiselect("Show", list(eq.columns[1:]), default=[best.strategy, "nifty50_index", "equal_weight_hold"])
if choice:
    long = eq.melt(id_vars="date", value_vars=choice, var_name="strategy", value_name="value")
    st.plotly_chart(
        px.line(long, x="date", y="value", color="strategy", labels={"value": "₹"}, height=420),
    )

try:
    v = read_sql("SELECT * FROM backtest_variants")
except Exception:
    v = pd.DataFrame()
if len(v):
    st.subheader("Lower-turnover variants (pre-registered)")
    st.caption(
        "Four ideas fixed before their results were seen. Because several were tested on the same period, "
        "each must beat 99% of random-entry runs (not 95%) as well as the benchmarks."
    )
    c.show_table(
        v[
            [
                "strategy",
                "trade_days",
                "trades",
                "gross_total_return_pct",
                "total_return_pct",
                "gross_avg_trade_pct",
                "cost_drag_pct",
                "benchmark_return_pct",
                "random_percentile",
                "verdict",
            ]
        ],
        hide_index=True,
    )

st.subheader("All results")
cols = [
    "strategy",
    "kind",
    "total_return_pct",
    "gross_total_return_pct",
    "cagr_pct",
    "sharpe",
    "sortino",
    "max_drawdown_pct",
    "trades",
    "win_rate_pct",
    "cost_drag_pct",
    "tax_rs",
    "random_percentile",
    "verdict",
]
c.show_table(t[cols], hide_index=True)
c.figure("backtest_vs_random_h1.png")
