"""Latest move of each global indicator, from that instrument's own last two observations."""

from __future__ import annotations

import pandas as pd


def latest_moves(g: pd.DataFrame) -> pd.DataFrame:
    """One row per instrument: last close, previous close, % change and the date of the last close.

    Markets close on different days (US holidays, time zones), so instruments must never be
    forward-filled onto a shared calendar before comparing: that turns a missing day into +0.00%.
    `behind` is True when an instrument's latest date is older than the newest date in the data.
    """
    g = g.dropna(subset=["close"]).sort_values("date")
    newest = g.date.max()
    rows = []
    for name, s in g.groupby("name"):
        last = s.iloc[-1]
        prev = s.iloc[-2] if len(s) > 1 else None
        rows.append(
            {
                "name": name,
                "close": last.close,
                "prev_close": None if prev is None else prev.close,
                "change_pct": None if prev is None else (last.close / prev.close - 1) * 100,
                "as_of": last.date,
                "prev_date": None if prev is None else prev.date,
                "behind": last.date < newest,
            }
        )
    return pd.DataFrame(rows).set_index("name")
