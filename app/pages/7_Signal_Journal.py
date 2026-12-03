import api_client as api
import common as c
import pandas as pd
import plotly.express as px
import streamlit as st

c.page("Signal Journal", "📓")
c.disclaimer()
st.markdown(
    "Every day's champion signals are **frozen** when they are generated and can never be edited. "
    "Once the horizon has passed, the real outcome is filled in. This is the live track record — "
    "the only evidence that counts before any real money is used."
)

pr = api.get("/paper")
if pr is None:
    api.unavailable("The paper-trading verdict")
else:
    colour = {"GO": st.success, "NO-GO": st.error, "NOT YET": st.info}[pr["decision"]]
    colour(
        f"**Paper-trading verdict: {pr['decision']}** — {pr['live_days']} live days "
        f"(needs 60); {pr['excluded_late_signals']} late signals excluded from the record."
    )
    with st.expander("Go / no-go checks and live vs backtest"):
        for k, v in pr["checks"].items():
            st.write(("✅ " if v else "❌ ") + k)
        st.write(
            f"Edge per trade before costs — live: {pr['live_edge_per_trade_pct']}, "
            f"backtest: {pr['backtest_edge_per_trade_pct']:.2f}%"
        )
    if pr["equity"]:
        eq = pd.DataFrame(pr["equity"])
        eq["date"] = pd.to_datetime(eq["date"])
        st.plotly_chart(
            px.line(
                eq.melt(id_vars="date", var_name="series", value_name="₹"),
                x="date",
                y="₹",
                color="series",
                height=320,
                title="Paper portfolio (₹1 lakh, top 3 daily)",
            ),
            use_container_width=True,
        )

j = api.get("/journal", limit=5000)
if j is None:
    api.unavailable("The signal journal")
    j = {"stats": {"evaluated": 0}, "evaluated": []}
s = j["stats"]
latest = api.get("/signals")

k = st.columns(4)
k[0].metric("Signals with outcomes", s.get("evaluated", 0))
k[1].metric("Days tracked", s.get("days", 0))
k[2].metric("Top-20% beat the Nifty", f"{s['beat_rate_top20']:.0%}" if s.get("beat_rate_top20") is not None else "–")
k[3].metric("All signals beat the Nifty", f"{s['beat_rate_all']:.0%}" if s.get("beat_rate_all") is not None else "–")

if not s.get("evaluated"):
    st.info(
        "No outcomes yet. Signals are scored the day after their horizon ends; "
        "the journal fills up automatically with each daily update."
    )
else:
    ev = pd.DataFrame(j["evaluated"])
    ev["top20"] = ev.score_pct >= 0.8
    daily = ev.groupby(["as_of_date", "top20"]).beat.mean().unstack().rename(columns={True: "top 20%", False: "rest"})
    roll = (
        daily.rolling(10, min_periods=3)
        .mean()
        .reset_index()
        .melt(id_vars="as_of_date", var_name="group", value_name="beat rate (10-day avg)")
    )
    st.plotly_chart(
        px.line(roll, x="as_of_date", y="beat rate (10-day avg)", color="group", height=380).add_hline(
            y=0.5, line_dash="dash", annotation_text="coin flip"
        ),
        use_container_width=True,
    )
    st.caption("If the top-20% line does not stay above 50% over weeks, the backtested edge is not showing up live.")
    st.dataframe(
        ev[["as_of_date", "target_date", "symbol", "rank", "p_beat", "strength", "actual_excess", "beat"]],
        hide_index=True,
        use_container_width=True,
    )

if latest:
    st.subheader(f"Latest frozen signals · {latest['as_of_date']} → {latest['target_date']}")
    st.caption(f"{latest['model']} · {latest['meaning']}")
    df = pd.DataFrame(latest["signals"])
    st.dataframe(
        df[["rank", "symbol", "p_beat", "score_pct", "strength", "up_rules", "down_rules", "sentiment"]],
        hide_index=True,
        use_container_width=True,
        column_config={
            "p_beat": st.column_config.NumberColumn(format="percent"),
            "score_pct": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        },
    )
