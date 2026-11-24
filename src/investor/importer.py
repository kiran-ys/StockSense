"""Stage F.1 — Import your real trades from a broker export (CSV or Excel).

Supported layouts (detected from the column names):
  • zerodha  — Console "Tradebook" export: symbol, trade_date, segment, series, trade_type,
               quantity, price, trade_id, order_execution_time …
  • groww    — "Order history" export: Symbol, Type (BUY/SELL), Quantity, Value,
               Execution date and time, Order status …  (price = Value / Quantity)
  • generic  — date, symbol, side, qty, price [, trade_id]
Only executed NSE/BSE cash-equity trades are kept (F&O, rejected/cancelled orders skipped).
Each trade gets the market context of its day (for Mirror Mode) and a broker trade id,
so importing the same file twice never duplicates anything.
Broker files carry personal data: they stay on this machine and are never committed.
Run: python -m src.investor.importer path/to/tradebook.csv [--paper]
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.utils.db import read_sql, write_df
from src.utils.logger import get_logger

log = get_logger(__name__)


def _norm(c: str) -> str:
    return "".join(ch for ch in c.lower() if ch.isalnum())


def read_file(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    df = pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p)
    # Some exports have title rows above the header: find the row that looks like a header
    if not {"symbol", "tradetype", "type", "side"} & {_norm(c) for c in df.columns}:
        for i in range(min(len(df), 30)):
            if {"symbol"} & {_norm(str(v)) for v in df.iloc[i].values}:
                df.columns = df.iloc[i].astype(str)
                df = df.iloc[i + 1 :].reset_index(drop=True)
                break
    return df


def detect(df: pd.DataFrame) -> str:
    cols = {_norm(c) for c in df.columns}
    if {"tradetype", "tradeid", "quantity", "price"} <= cols:
        return "zerodha"
    if {"type", "quantity", "value"} <= cols and ("executiondateandtime" in cols or "orderstatus" in cols):
        return "groww"
    if {"date", "symbol", "side", "qty", "price"} <= cols:
        return "generic"
    raise ValueError(f"Unrecognised file layout. Columns found: {sorted(df.columns)}")


def normalise(df: pd.DataFrame, fmt: str) -> pd.DataFrame:
    c = {_norm(k): k for k in df.columns}
    col = lambda name: df[c[name]]
    if fmt == "zerodha":
        keep = pd.Series(True, index=df.index)
        if "segment" in c:
            keep &= col("segment").astype(str).str.upper().isin(["EQ", "CASH", "NSE", "BSE"])
        if "series" in c:
            keep &= col("series").astype(str).str.upper().isin(["EQ", "BE", "BZ", "SM", "NAN", ""])
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(col("tradedate")),
                "symbol": col("symbol"),
                "side": col("tradetype"),
                "qty": col("quantity"),
                "price": col("price"),
                "external_id": col("tradeid").astype(str),
            }
        )[keep]
    elif fmt == "groww":
        keep = pd.Series(True, index=df.index)
        if "orderstatus" in c:
            keep &= col("orderstatus").astype(str).str.upper().str.contains("EXECUTED|COMPLETE")
        qty = pd.to_numeric(col("quantity"), errors="coerce")
        when = pd.to_datetime(col("executiondateandtime"), dayfirst=True, errors="coerce")
        oid = col("exchangeorderid").astype(str) if "exchangeorderid" in c else None
        out = pd.DataFrame(
            {
                "date": when,
                "symbol": col("symbol"),
                "side": col("type"),
                "qty": qty,
                "price": pd.to_numeric(col("value"), errors="coerce") / qty,
                "external_id": oid,
            }
        )[keep]
    else:
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(col("date")),
                "symbol": col("symbol"),
                "side": col("side"),
                "qty": col("qty"),
                "price": col("price"),
                "external_id": col("tradeid").astype(str) if "tradeid" in c else None,
            }
        )
    out["side"] = (
        out.side.astype(str)
        .str.upper()
        .str.strip()
        .map(lambda s: "BUY" if s.startswith("B") else "SELL" if s.startswith("S") else None)
    )
    out["symbol"] = out.symbol.astype(str).str.upper().str.strip().str.replace(r"-(EQ|BE)$", "", regex=True)
    out["qty"] = pd.to_numeric(out.qty, errors="coerce")
    out["price"] = pd.to_numeric(out.price, errors="coerce")
    out = out.dropna(subset=["date", "symbol", "side", "qty", "price"])
    out = out[(out.qty > 0) & (out.price > 0)].copy()
    # stable id when the export has none: hash of the trade's own fields + its position that day
    missing = out.external_id.isna() | out.external_id.isin(["", "nan", "None"])
    if missing.any():
        # n-th identical trade on the same day stays distinct, and stays stable across re-imports
        seq = out.groupby(["date", "symbol", "side", "qty", "price"]).cumcount()
        out.loc[missing, "external_id"] = [
            hashlib.sha1(f"{r.date}|{r.symbol}|{r.side}|{r.qty}|{r.price}|{n}".encode()).hexdigest()[:16]
            for r, n in zip(out[missing].itertuples(), seq[missing])
        ]
    return out.sort_values("date").reset_index(drop=True)


def _resolve(symbols: pd.Series) -> pd.Series:
    m = read_sql("SELECT old_symbol, new_symbol FROM symbol_map")
    return symbols.replace(dict(zip(m.old_symbol, m.new_symbol)))


def import_trades(path: str | Path, paper: bool = False) -> dict:
    from src.novel.mirror_mode import _context

    raw = read_file(path)
    fmt = detect(raw)
    t = normalise(raw, fmt)
    t["symbol"] = _resolve(t.symbol)
    before = int(read_sql("SELECT COUNT(*) n FROM trades WHERE source = :s", {"s": fmt}).n[0])
    rows = pd.DataFrame(
        {
            "date": t.date.dt.strftime("%Y-%m-%d"),
            "symbol": t.symbol,
            "side": t.side,
            "qty": t.qty,
            "price": t.price,
            "reason": f"import:{fmt}",
            "context_json": [json.dumps(_context(s, d.strftime("%Y-%m-%d"))) for s, d in zip(t.symbol, t.date)],
            "is_paper": int(paper),
            "source": fmt,
            "external_id": t.external_id.astype(str),
        }
    )
    write_df(rows, "trades")
    after = int(read_sql("SELECT COUNT(*) n FROM trades WHERE source = :s", {"s": fmt}).n[0])
    known = set(read_sql("SELECT DISTINCT symbol FROM prices").symbol)
    report = {
        "format": fmt,
        "rows_in_file": len(raw),
        "equity_trades": len(t),
        "new": after - before,
        "duplicates_skipped": len(t) - (after - before),
        "date_range": [str(t.date.min().date()), str(t.date.max().date())] if len(t) else None,
        "symbols": sorted(t.symbol.unique()),
        "symbols_without_price_data": sorted(set(t.symbol) - known),
    }
    log.info("Import %s: %s", Path(path).name, report)
    return report


if __name__ == "__main__":
    import sys

    print(json.dumps(import_trades(sys.argv[1], paper="--paper" in sys.argv), indent=1))
