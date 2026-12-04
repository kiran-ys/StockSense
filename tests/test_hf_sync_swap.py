"""The snapshot swap must not pair the new database with the old file's WAL (live 'malformed' crash)."""

import sqlite3

from scripts.hf_sync import _swap_db


def _db(path, rows):
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE features (x INTEGER)")
    con.executemany("INSERT INTO features VALUES (?)", [(i,) for i in range(rows)])
    con.commit()
    return con


def test_swap_drops_stale_wal(tmp_path):
    live = tmp_path / "stocksense.db"
    old = _db(live, 5000)  # held open: its -wal/-shm stay on disk, like the dashboard's pool
    assert (tmp_path / "stocksense.db-wal").exists()
    new = tmp_path / "staged.db"
    _db(new, 7).close()

    _swap_db(new, live)
    old.close()

    con = sqlite3.connect(live)
    assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert con.execute("SELECT count(*) FROM features").fetchone()[0] == 7
