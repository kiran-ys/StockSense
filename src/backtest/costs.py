"""Stage D.2 — Indian equity delivery (CNC) transaction costs and capital-gains tax.

All rates come from config/settings.yaml → costs (percent values). Verify them against
a real contract note from your broker; they change from time to time.

    buy  cost = brokerage + STT + exchange + SEBI + stamp + GST(brokerage+exchange+SEBI) + slippage
    sell cost = brokerage + STT + exchange + SEBI +         GST(…)                 + slippage + DP charge
Tax: short-term capital gains (holding < 1 year) at stcg_tax_pct on each financial
year's NET realised gain (losses offset gains within the year; no carry-forward modelled).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.utils.helpers import load_config


@dataclass(frozen=True)
class CostModel:
    brokerage_pct: float = 0.0
    brokerage_max_rs: float = 20.0
    stt_pct: float = 0.1
    exchange_txn_pct: float = 0.00297
    sebi_fee_pct: float = 0.0001
    stamp_duty_buy_pct: float = 0.015
    gst_pct: float = 18.0
    dp_charge_rs_per_sell: float = 15.93
    slippage_pct: float = 0.05
    stcg_tax_pct: float = 20.0

    @classmethod
    def from_config(cls) -> CostModel:
        return cls(**load_config()["costs"])

    @classmethod
    def zero(cls) -> CostModel:
        return cls(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    def _brokerage(self, value: float) -> float:
        return min(value * self.brokerage_pct / 100, self.brokerage_max_rs) if self.brokerage_pct else 0.0

    def buy_cost(self, value: float) -> float:
        """Rupee cost of buying `value` rupees of stock."""
        b = self._brokerage(value)
        exch, sebi = value * self.exchange_txn_pct / 100, value * self.sebi_fee_pct / 100
        return (
            b
            + value * self.stt_pct / 100
            + exch
            + sebi
            + value * self.stamp_duty_buy_pct / 100
            + (b + exch + sebi) * self.gst_pct / 100
            + value * self.slippage_pct / 100
        )

    def sell_cost(self, value: float) -> float:
        """Rupee cost of selling `value` rupees of one scrip (includes the per-scrip DP charge)."""
        b = self._brokerage(value)
        exch, sebi = value * self.exchange_txn_pct / 100, value * self.sebi_fee_pct / 100
        return (
            b
            + value * self.stt_pct / 100
            + exch
            + sebi
            + (b + exch + sebi) * self.gst_pct / 100
            + value * self.slippage_pct / 100
            + self.dp_charge_rs_per_sell
        )

    def round_trip_pct(self, value: float) -> float:
        return (self.buy_cost(value) + self.sell_cost(value)) / value * 100


def financial_year(d: pd.Timestamp) -> str:
    """Indian FY label, e.g. 2025-04-01 → 'FY2025-26'."""
    y = d.year if d.month >= 4 else d.year - 1
    return f"FY{y}-{str(y + 1)[2:]}"


def stcg_tax(trades: pd.DataFrame, rate_pct: float) -> pd.Series:
    """Tax per financial year on net realised P&L (after costs). Column `pnl`, `exit_date`."""
    if trades.empty:
        return pd.Series(dtype=float)
    net = trades.groupby(trades.exit_date.map(financial_year)).pnl.sum()
    return net.clip(lower=0) * rate_pct / 100
