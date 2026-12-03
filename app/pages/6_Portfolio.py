import api_client as api
import common as c
import components
import pandas as pd
import plotly.express as px
import streamlit as st

from src.investor.importer import import_trades
from src.utils.format import signed_pct
from src.utils.helpers import PROJECT_ROOT

c.page("Portfolio", "💼")
c.disclaimer()

if c.READ_ONLY:
    st.caption("Tradebook import is available in the local app on your Mac (files never leave it).")
else:
    with st.expander("📥 Import trades from your broker (Zerodha tradebook, Groww order history, or generic CSV)"):
        st.caption(
            "The file stays on this computer (saved under imports/, which is never committed). "
            "Importing the same file again adds nothing new."
        )
        up = st.file_uploader("Tradebook (.csv or .xlsx)", type=["csv", "xlsx", "xls"])
        paper = st.checkbox("These are paper (simulated) trades")
        if up and st.button("Import"):
            dest = PROJECT_ROOT / "imports" / up.name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(up.getvalue())
            try:
                rep = import_trades(dest, paper=paper)
                st.success(
                    f"{rep['format']}: {rep['new']} new trades ({rep['duplicates_skipped']} already imported), "
                    f"{rep['date_range'][0]} → {rep['date_range'][1]}"
                )
                if rep["symbols_without_price_data"]:
                    st.warning("No price data for: " + ", ".join(rep["symbols_without_price_data"]))
                st.cache_data.clear()
            except ValueError as exc:
                st.error(str(exc))

p = api.get("/portfolio")
if p is None:
    api.unavailable("The portfolio")
    st.stop()
if not p["holdings"]:
    st.info("No holdings yet — import a tradebook above or log trades in Mirror Mode.")
    st.stop()
if p["sample_data"]:
    st.warning("Showing the SAMPLE investor's trades. Import your own tradebook to see your portfolio.")

h = pd.DataFrame(p["holdings"])


def rs(x: float) -> str:
    """Compact rupees: ₹1.62 L, −₹65,506, ₹8,400 (sign before the ₹)."""
    sign, x = ("−" if x < 0 else ""), abs(x)
    return f"{sign}₹{x / 1e5:.2f} L" if x >= 1e5 else f"{sign}₹{x:,.0f}"


invested, value = h.invested.sum(), h.market_value.sum()
real = p["realised_pnl_by_term"]
components.kpis(
    [
        ("Market value", rs(value), f"invested {rs(invested)}"),
        ("Unrealised P&L", rs(value - invested), signed_pct((value / invested - 1) * 100, 1)),
        ("Realised P&L", rs(sum(real.values())), " · ".join(f"{t} {rs(v)}" for t, v in real.items()) or "none yet"),
        (
            "Beta vs Nifty",
            f"{p['beta_vs_nifty']:.2f}" if p["beta_vs_nifty"] is not None else "—",
            "1.00 moves with the market",
        ),
        (
            "Max drawdown",
            f"{p['max_drawdown_pct']:.1f}%" if p["max_drawdown_pct"] is not None else "—",
            "worst fall from a peak",
        ),
        ("Holdings", len(h), "stocks held"),
    ]
)

for w in (p["concentration"] or {}).get("warnings", []):
    st.warning("Concentration: " + w)
for n in h.loc[h.note.fillna("") != "", ["symbol", "note"]].itertuples():
    st.info(f"{n.symbol}: {n.note}")

col1, col2 = st.columns([3, 2])
cols = [
    "symbol",
    "qty",
    "avg_price",
    "last_price",
    "unrealised_pnl",
    "unrealised_pct",
    "weight_pct",
    "industry",
    "beta",
    "news_mood_7d",
    "days_held_oldest",
]
c.show_table(
    h[[x for x in cols if x in h]],
    {"weight_pct": st.column_config.NumberColumn("weight", format="%.1f%%")},
    where=col1,
)
sec = pd.Series(p["sectors_pct"]).rename_axis("sector").reset_index(name="weight %")
col2.plotly_chart(px.pie(sec, names="sector", values="weight %", hole=0.5, height=360))

st.subheader("🧭 Pre-trade check")
st.caption("Before you place an order, see the evidence for and against — including your own past habits.")
a, b, cc = st.columns([2, 1, 2])
sym = a.selectbox("Stock", c.watchlist() + sorted(set(h.symbol) - set(c.watchlist())))
side = b.radio("Action", ["BUY", "SELL"], horizontal=True)
amt = cc.number_input("Amount ₹ (for a buy)", 0, step=5000, value=20000)
r = api.get("/pretrade", symbol=sym, side=side, amount_rs=amt or None)
if r is None:
    api.unavailable("The pre-trade check")
else:
    st.caption(f"Conditions on {r['as_of']}: " + ", ".join(f"{k}={v}" for k, v in r["conditions"].items()))
    f, ag = st.columns(2)
    f.markdown("**Evidence for**")
    if not r["for"]:
        f.write("—")
    for x in r["for"]:
        f.success(x)
    ag.markdown("**Evidence against**")
    if not r["against"]:
        ag.write("—")
    for x in r["against"]:
        ag.error(x)
    for n in r["notes"]:
        st.caption("• " + n)
