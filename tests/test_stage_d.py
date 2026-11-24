"""Stage D checks — known-answer cases for costs, tax and the backtest engine."""

import pandas as pd
import pytest

from src.backtest.costs import CostModel, financial_year, stcg_tax
from src.backtest.engine import buy_and_hold, run_backtest


def _prices(opens, sym="AAA", start="2026-01-05"):
    d = pd.bdate_range(start, periods=len(opens))
    return pd.DataFrame({"symbol": sym, "date": d, "open": opens, "close": opens}), d


def test_delivery_costs_known_values():
    c = CostModel()  # defaults = 2026 delivery charges
    buy = c.buy_cost(100_000)
    # STT 100 + exch 2.97 + SEBI 0.10 + stamp 15 + GST 0.18*(3.07) + slippage 50
    assert buy == pytest.approx(100 + 2.97 + 0.10 + 15 + 0.18 * 3.07 + 50, abs=0.01)
    sell = c.sell_cost(100_000)
    assert sell == pytest.approx(100 + 2.97 + 0.10 + 0.18 * 3.07 + 50 + 15.93, abs=0.01)
    assert c.round_trip_pct(10_000) > c.round_trip_pct(1_000_000)  # DP charge is fixed per sell


def test_brokerage_cap():
    c = CostModel(brokerage_pct=0.03, brokerage_max_rs=20)
    assert c._brokerage(10_000) == pytest.approx(3.0) and c._brokerage(1_000_000) == 20


def test_financial_year_and_tax_netting():
    assert financial_year(pd.Timestamp("2026-03-31")) == "FY2025-26"
    assert financial_year(pd.Timestamp("2026-04-01")) == "FY2026-27"
    trades = pd.DataFrame(
        {"exit_date": pd.to_datetime(["2025-06-01", "2025-07-01", "2026-05-01"]), "pnl": [1000.0, -400.0, -50.0]}
    )
    tax = stcg_tax(trades, 20)
    assert tax["FY2025-26"] == pytest.approx(120) and tax["FY2026-27"] == 0  # losses offset gains, no negative tax


def test_next_open_execution_and_no_lookahead():
    p, d = _prices([100, 100, 110, 121])
    r = run_backtest(pd.DataFrame({"date": [d[0]], "symbol": ["AAA"]}), p, hold=1, costs=CostModel.zero())
    t = r.trades.iloc[0]
    assert t.entry_date == d[1] and t.exit_date == d[2] and t.ret_pct == pytest.approx(10)
    # a signal on the LAST day cannot be traded (no next open)
    r2 = run_backtest(pd.DataFrame({"date": [d[-1]], "symbol": ["AAA"]}), p, hold=1, costs=CostModel.zero())
    assert r2.trades.empty


def test_reselected_position_is_kept_not_round_tripped():
    p, d = _prices([100, 100, 110, 121])
    r = run_backtest(pd.DataFrame({"date": d[:2], "symbol": "AAA"}), p, hold=1, costs=CostModel())
    assert len(r.trades) == 1  # one buy, one sell — no daily churn costs


def test_tranches_never_exceed_capital():
    p, d = _prices([100] * 8)
    sel = pd.DataFrame({"date": d[:6], "symbol": "AAA"})
    r = run_backtest(sel, p, hold=2, capital=100_000, costs=CostModel.zero())
    assert r.equity.max() == pytest.approx(100_000)  # flat prices: never more than the capital


def test_costs_reduce_return():
    p, d = _prices([100, 100, 101, 102, 103])
    sel = pd.DataFrame({"date": d[:3], "symbol": ["AAA"] * 3})
    gross = run_backtest(sel, p, hold=1, costs=CostModel.zero()).equity.iloc[-1]
    net = run_backtest(sel, p, hold=1, costs=CostModel()).equity.iloc[-1]
    assert net < gross


def test_buy_and_hold_single_round_trip():
    p, d = _prices([100, 105, 110])
    no_charges_but_tax = CostModel(0, 0, 0, 0, 0, 0, 0, 0, 0, stcg_tax_pct=20)
    r = buy_and_hold(p, ["AAA"], d[0], d[-1], 100_000, no_charges_but_tax)
    assert r.equity.iloc[-1] == pytest.approx(110_000 - 0.2 * 10_000)  # 20% STCG on the ₹10,000 gain
    assert len(r.trades) == 1
