"""Stage I — Ripple Effect: do moves in a stock's SECTOR, its sector LEADER, or the wider market
today predict which stocks beat the Nifty tomorrow?  (Module 2: association rules)

Each (stock, day) is a basket of cross-stock items:
    Sector=Up/Flat/Down          sector's average return today (excluding the stock itself)
    VsSector=Lead/Inline/Lag     the stock's return relative to its sector today
    Leader=Up/Flat/Down          the sector's largest company today (if the stock is not the leader)
    Breadth=Wide/Mixed/Narrow    share of the 50 stocks that rose today
    Crude=… , USDINR=…           macro links (oil users, IT exporters)
plus the outcome item NEXT=Beat / NEXT=Lag (excess return vs Nifty tomorrow).

As with the Phase 4 rules: mined on the training period, re-measured on the unseen test
period; only rules that keep lift > 1 on new data are 'validated'.
Run: python -m src.novel.ripple_effect
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

from src.preprocessing.feature_selection import train_part
from src.utils.db import get_connection, read_sql
from src.utils.helpers import get_path
from src.utils.logger import get_logger

log = get_logger(__name__)


def _bin(x: pd.Series, lo: float, hi: float, names: tuple[str, str, str]) -> pd.Series:
    return pd.Series(np.select([x < lo, x > hi], [names[0], names[2]], names[1]), index=x.index)


def baskets() -> pd.DataFrame:
    from src.research.dataset import build_dataset

    df, _ = build_dataset()
    df = df.dropna(subset=["y_1"]).copy()
    caps = read_sql("SELECT symbol, market_cap FROM fundamentals").drop_duplicates("symbol")
    leaders = (
        df[["symbol", "industry"]]
        .drop_duplicates()
        .merge(caps, on="symbol", how="left")
        .sort_values("market_cap", ascending=False)
        .groupby("industry")
        .head(1)
        .set_index("industry")
        .symbol
    )
    g = df.groupby(["date", "industry"]).ret_1d
    n = g.transform("size")
    sector_ex_self = (g.transform("sum") - df.ret_1d) / (n - 1).replace(0, np.nan)
    lead_ret = df.merge(
        df[df.symbol.isin(leaders.values)][["date", "industry", "ret_1d"]].rename(columns={"ret_1d": "lead_ret"}),
        on=["date", "industry"],
        how="left",
    ).lead_ret.values
    breadth = df.groupby("date").ret_1d.transform(lambda r: (r > 0).mean())
    b = pd.DataFrame(
        {
            "Sector": _bin(sector_ex_self, -0.7, 0.7, ("Down", "Flat", "Up")).where(n > 1, "Solo"),
            "VsSector": _bin(df.ret_1d - sector_ex_self, -1.0, 1.0, ("Lag", "Inline", "Lead")).where(n > 1, "Solo"),
            "Leader": np.where(
                df.symbol.isin(leaders.values),
                "Self",
                _bin(pd.Series(lead_ret, index=df.index), -1.0, 1.0, ("Down", "Flat", "Up")),
            ),
            "Breadth": _bin(breadth, 0.35, 0.65, ("Narrow", "Mixed", "Wide")),
            "Crude": _bin(df.crude_ret_prev, -1.5, 1.5, ("Down", "Flat", "Up")),
            "USDINR": _bin(df.usdinr_ret, -0.2, 0.2, ("RupeeUp", "Flat", "RupeeDown")),
            "Industry": df.industry.str.replace(r"\s+", "", regex=True).str[:18],
            "NEXT": np.where(df.y_1 == 1, "Beat", "Lag"),
        },
        index=df.index,
    )
    b.insert(0, "date", df.date.values)
    b.insert(1, "symbol", df.symbol.values)
    return b


def mine(min_support: float = 0.01, min_lift: float = 1.15) -> pd.DataFrame:
    b = baskets()
    train = train_part(b)
    test = b.drop(train.index)
    to_items = lambda x: pd.get_dummies(x.drop(columns=["date", "symbol"]), prefix_sep="=").astype(bool)
    tr = to_items(train)
    te = to_items(test).reindex(columns=tr.columns, fill_value=False)
    freq = fpgrowth(tr, min_support=min_support, use_colnames=True, max_len=4)
    rules = association_rules(freq, metric="lift", min_threshold=min_lift)
    rules = rules[
        rules.consequents.map(lambda c: len(c) == 1 and next(iter(c)).startswith("NEXT="))
        & rules.antecedents.map(
            lambda a: (
                not any(i.startswith("NEXT=") for i in a)
                and any(i.split("=")[0] in ("Sector", "Leader", "VsSector", "Breadth") for i in a)
            )
        )
    ]
    base = {o: te[f"NEXT={o}"].mean() for o in ("Beat", "Lag")}
    out = []
    for r in rules.itertuples():
        mask = np.logical_and.reduce([te[a].to_numpy() for a in r.antecedents])
        outcome = next(iter(r.consequents)).split("=")[1]
        n = int(mask.sum())
        conf = te[f"NEXT={outcome}"].to_numpy()[mask].mean() if n else np.nan
        out.append(
            {
                "rule": ", ".join(sorted(r.antecedents)),
                "outcome": outcome,
                "train_days": int(round(r.support * len(tr))),
                "train_conf": r.confidence,
                "train_lift": r.lift,
                "test_days": n,
                "test_conf": conf,
                "test_lift": conf / base[outcome] if n else np.nan,
            }
        )
    res = pd.DataFrame(out)
    res["status"] = np.where(
        (res.test_days >= 20) & (res.test_lift > 1.0), "validated", np.where(res.test_days < 20, "untested", "failed")
    )
    res = res.sort_values(["status", "test_lift"], ascending=[False, False]).reset_index(drop=True)
    with get_connection() as conn:
        res.to_sql("ripple_rules", conn, if_exists="replace", index=False)
    res.round(4).to_csv(get_path("tables") / "ripple_rules.csv", index=False)
    log.info("Ripple Effect: %d cross-stock rules → %s", len(res), res.status.value_counts().to_dict())
    return res


if __name__ == "__main__":
    r = mine()
    v = r[r.status == "validated"].head(10)
    print(
        v[["rule", "outcome", "train_days", "train_lift", "test_days", "test_conf", "test_lift"]]
        .round(3)
        .to_string(index=False)
    )
    print(r.status.value_counts().to_dict())
