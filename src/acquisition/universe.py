"""Stage B.4 — Point-in-time universe (reduces survivorship bias).

Each run compares NSE's current index list with the open memberships in
`universe_membership`: new symbols get a row from today, removed symbols get
`to_date` = today. Over time this builds a true membership history, so a backtest
on date D can use the stocks that were in the index ON D, not today's winners.

Limitation (stated in reports): membership before the first collection date is
unknown, so older history still carries some survivorship bias.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.acquisition.nse import fetch_index_members
from src.utils.db import execute, read_sql, write_df
from src.utils.helpers import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


def sync_index(index_name: str, members: pd.DataFrame, today: str | None = None) -> dict:
    today = today or date.today().isoformat()
    open_rows = read_sql(
        "SELECT symbol FROM universe_membership WHERE index_name = :i AND to_date IS NULL", {"i": index_name}
    )
    current, previous = set(members.symbol), set(open_rows.symbol)
    added, removed = sorted(current - previous), sorted(previous - current)
    if added:
        write_df(
            members[members.symbol.isin(added)].assign(index_name=index_name, from_date=today, to_date=None),
            "universe_membership",
        )
    for sym in removed:
        execute(
            "UPDATE universe_membership SET to_date = :d WHERE index_name = :i AND symbol = :s AND to_date IS NULL",
            {"d": today, "i": index_name, "s": sym},
        )
    log.info("%s: %d members, +%d added, -%d removed", index_name, len(current), len(added), len(removed))
    return {"index": index_name, "members": len(current), "added": added, "removed": removed}


def sync_watchlist(today: str | None = None) -> dict:
    wl = pd.DataFrame({"symbol": load_config()["market"]["watchlist"]})
    wl[["company", "industry", "isin"]] = None
    return sync_index("WATCHLIST", wl, today)


def update_universe() -> int:
    total = 0
    for idx in load_config()["market"].get("universe_indices", []):
        total += sync_index(idx, fetch_index_members(idx))["members"]
    sync_watchlist()
    return total


def members_on(d: str, indices: list[str] | None = None) -> list[str]:
    """Symbols that were members on date d (point-in-time)."""
    q = "SELECT DISTINCT symbol FROM universe_membership WHERE from_date <= :d AND (to_date IS NULL OR to_date > :d)"
    params: dict = {"d": d}
    if indices:
        q += " AND index_name IN (" + ",".join(f":i{k}" for k in range(len(indices))) + ")"
        params |= {f"i{k}": v for k, v in enumerate(indices)}
    return sorted(read_sql(q, params).symbol)


def active_symbols() -> list[str]:
    """Current analysis universe: open memberships of configured indices ∪ watchlist."""
    return sorted(read_sql("SELECT DISTINCT symbol FROM universe_membership WHERE to_date IS NULL").symbol)
