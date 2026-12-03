"""One place for how numbers, money and dates are shown to people.

Pure functions, no Streamlit, so they are unit-tested. `column_kind` decides how a table
column is displayed from its name (and values); `app/common.py::show_table` turns that into
Streamlit column settings.
"""

from __future__ import annotations

import math

import pandas as pd

DASH = "—"
IST = "Asia/Kolkata"

# Stored as fractions 0–1, shown as percentages
FRACTION_COLS = {
    "p_up", "p_down", "p_beat", "p_up_pct", "score_pct", "score", "support", "confidence",
    "test_confidence", "beat_rate", "base_up", "top20_up_precision", "accuracy", "precision",
    "recall", "random_percentile", "live_top20_beat_rate",
}  # fmt: skip
# Already in percent units (e.g. 1.25 means +1.25%), shown with a sign
SIGNED_PCT_SUFFIXES = ("_ret", "_return_pct", "_avg_trade_pct", "_drawdown_pct", "_excess_pct", "_change_pct")
SIGNED_PCT_COLS = {
    "next_ret", "signed_ret", "actual_ret", "actual_excess", "twin_median", "cagr_pct", "cost_drag_pct",
    "avg_excess_pct", "change_pct", "next_ret_p25", "next_ret_p75", "top20_avg_next_ret", "all_avg_next_ret",
    "avg_next_ret", "win_rate_pct", "unrealised_pct", "realised_pct",
}  # fmt: skip
RUPEE_COLS = {
    "close",
    "open",
    "high",
    "low",
    "price",
    "avg_price",
    "last_price",
    "value",
    "amount",
    "prev_close",
    "tax_rs",
}
LIFT_COLS = {"lift", "test_lift"}
DATE_COLS = {"date", "as_of_date", "target_date", "as_of", "prev_date"}
TIMESTAMP_COLS = {"finished_at", "generated_at", "started_at", "run_at", "outcome_filled_at", "created_at"}


def _missing(x) -> bool:
    return (
        x is None
        or (isinstance(x, float) and math.isnan(x))
        or x is pd.NaT
        or (pd.api.types.is_scalar(x) and pd.isna(x))
    )


def inr(x, decimals: int = 2) -> str:
    """₹ with Indian digit grouping: 1234567.8 → ₹12,34,567.80."""
    if _missing(x):
        return DASH
    neg, x = x < 0, abs(float(x))
    whole, frac = f"{x:.{decimals}f}".split(".") if decimals else (f"{x:.0f}", "")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    body = ",".join([*groups, tail]) if groups else tail
    return f"{'-' if neg else ''}₹{body}{'.' + frac if decimals else ''}"


def pct(fraction, decimals: int = 1) -> str:
    """0.5125 → 51.3%."""
    return DASH if _missing(fraction) else f"{float(fraction) * 100:.{decimals}f}%"


def signed_pct(value, decimals: int = 2) -> str:
    """A value already in percent: 1.234 → +1.23%, -0.5 → −0.50%."""
    if _missing(value):
        return DASH
    return f"{float(value):+.{decimals}f}%".replace("-", "−")


def num(x, decimals: int = 2) -> str:
    return DASH if _missing(x) else f"{float(x):,.{decimals}f}"


def date_ist(x, with_time: bool | None = None) -> str:
    """Dates as '02 Dec 2026'; timestamps as '02 Dec 2026, 18:58 IST'.

    Naive timestamps are treated as UTC (how the database stores them). By default the time is
    shown when the value has one (non-midnight or timezone-aware).
    """
    if _missing(x):
        return DASH
    ts = pd.Timestamp(x)
    if with_time is None:
        with_time = ts.tzinfo is not None or ts != ts.normalize()
    if with_time:
        ts = (ts.tz_localize("UTC") if ts.tzinfo is None else ts).tz_convert(IST)
        return ts.strftime("%d %b %Y, %H:%M IST")
    return ts.strftime("%d %b %Y")


def column_kind(name: str, values: pd.Series | None = None) -> str | None:
    """fraction / signed_pct / rupee / lift / date / timestamp / int / float / None (leave as is)."""
    n = str(name).lower()
    if n in TIMESTAMP_COLS:
        return "timestamp"
    if n in DATE_COLS or (values is not None and pd.api.types.is_datetime64_any_dtype(values)):
        return "date"
    if values is not None and not pd.api.types.is_numeric_dtype(values):
        return None
    if values is not None and pd.api.types.is_bool_dtype(values):
        return None
    if n in FRACTION_COLS or n.startswith("precision_") or n.startswith("recall_"):
        return "fraction"
    if n in SIGNED_PCT_COLS or n.endswith(SIGNED_PCT_SUFFIXES):
        return "signed_pct"
    if n in RUPEE_COLS or n.endswith(("_rs", "_pnl")):
        return "rupee"
    if n in LIFT_COLS:
        return "lift"
    if values is not None and pd.api.types.is_integer_dtype(values):
        return "int"
    if values is not None and len(values.dropna()) and (values.dropna() % 1 == 0).all():
        return "int"  # whole numbers stored as floats because some are missing (e.g. job row counts)
    return "float"
