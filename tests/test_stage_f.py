"""Stage F checks on an isolated database: broker import, FIFO P&L, tax terms, demerger flag,
real trades replace the SAMPLE investor."""

from pathlib import Path

import pandas as pd
import pytest

from src.investor.importer import detect, import_trades, normalise, read_file
from src.investor.portfolio import fifo, holdings
from src.utils.db import execute, read_sql, write_df

FIX = Path(__file__).parent / "fixtures"


def _clean():
    for t in ("trades", "prices", "corporate_actions", "symbol_map", "universe_membership"):
        execute(f"DELETE FROM {t}")


def test_formats_detected_and_non_equity_skipped():
    z = read_file(FIX / "zerodha_tradebook_sample.csv")
    assert detect(z) == "zerodha"
    zt = normalise(z, "zerodha")
    assert len(zt) == 5 and "NIFTY26MAYFUT" not in set(zt.symbol)  # F&O dropped
    g = read_file(FIX / "groww_orders_sample.csv")
    assert detect(g) == "groww"
    gt = normalise(g, "groww")
    assert len(gt) == 2 and gt.price.tolist() == [850.0, 900.0]  # cancelled dropped, price = value/qty
    with pytest.raises(ValueError):
        detect(pd.DataFrame({"foo": [1]}))


def test_import_is_idempotent_and_maps_symbols():
    _clean()
    write_df(
        pd.DataFrame([{"old_symbol": "TATAMOTORS", "new_symbol": "TMPV", "effective_date": "2025-10-14"}]), "symbol_map"
    )
    r1 = import_trades(FIX / "zerodha_tradebook_sample.csv")
    r2 = import_trades(FIX / "zerodha_tradebook_sample.csv")
    assert r1["new"] == 5 and r2["new"] == 0 and r2["duplicates_skipped"] == 5
    assert "TMPV" in r1["symbols"] and "TATAMOTORS" not in r1["symbols"]
    assert read_sql("SELECT COUNT(*) n FROM trades WHERE source = 'zerodha' AND is_paper = 0").n[0] == 5


def test_fifo_realised_and_open_lots():
    t = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "symbol": "AAA",
            "side": ["BUY", "BUY", "SELL"],
            "qty": [10, 5, 12],
            "price": [100.0, 110.0, 120.0],
            "date": pd.to_datetime(["2024-01-01", "2025-06-01", "2025-07-01"]),
        }
    )
    lots, realised = fifo(t)
    assert realised.pnl.sum() == pytest.approx(10 * 20 + 2 * 10)  # oldest lot first
    assert realised.term.tolist() == ["LTCG", "STCG"]  # 547 days vs 30 days
    assert sum(lot.qty for lot in lots["AAA"]) == 3 and lots["AAA"][0].price == 110


def test_holdings_values_and_demerger_flag():
    _clean()
    write_df(
        pd.DataFrame(
            [{"symbol": "AAA", "date": "2026-01-05", "open": 1, "high": 1, "low": 1, "close": 150.0, "volume": 1}]
        ),
        "prices",
    )
    write_df(pd.DataFrame([{"symbol": "AAA", "date": "2025-10-14", "action": "demerger"}]), "corporate_actions")
    t = pd.DataFrame(
        {
            "id": [1],
            "symbol": "AAA",
            "side": "BUY",
            "qty": [10],
            "price": [100.0],
            "date": pd.to_datetime(["2025-08-01"]),
        }
    )
    h = holdings(t).iloc[0]
    assert h.market_value == 1500 and h.unrealised_pnl == 500 and h.weight_pct == 100
    assert "demerger" in h.note


def test_real_trades_replace_sample_investor():
    _clean()
    from src.investor.portfolio import real_trades
    from src.novel.mirror_mode import generate_sample_investor

    write_df(
        pd.DataFrame(
            [{"date": "2026-01-05", "symbol": "AAA", "side": "BUY", "qty": 1, "price": 1, "reason": "SAMPLE"}]
        ),
        "trades",
    )
    assert real_trades()[1] is True  # only sample → sample used
    import_trades(FIX / "groww_orders_sample.csv")
    trades, is_sample = real_trades()
    assert is_sample is False and set(trades.reason) == {"import:groww"}
    assert generate_sample_investor() == 0  # never generated over real data
