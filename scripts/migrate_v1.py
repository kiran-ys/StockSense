"""Stage A.3 — one-time migration of the V1 SQLite database into the V2 schema.

  1. The V1 file is renamed to data/db/stocksense_v1.db (kept as a backup, never deleted).
  2. `init_db()` creates the V2 schema at DATABASE_URL (SQLite or PostgreSQL) via Alembic.
  3. CORE tables are copied with upserts; DERIVED tables are copied as-is (or rebuild
     them later with the pipeline).
  4. Row counts are compared table by table; any mismatch stops with an error.
Run: python -m scripts.migrate_v1 [--source path/to/v1.db]
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from src.db.models import CORE_TABLES, DERIVED_TABLES
from src.utils.db import get_connection, init_db, read_sql, write_df
from src.utils.helpers import PROJECT_ROOT
from src.utils.logger import get_logger
from src.utils.settings import get_settings

log = get_logger("migrate_v1")
V1_DEFAULT = PROJECT_ROOT / "data" / "db" / "stocksense.db"
V1_BACKUP = PROJECT_ROOT / "data" / "db" / "stocksense_v1.db"


def is_v1(path: Path) -> bool:
    if not path.exists():
        return False
    with sqlite3.connect(path) as c:
        names = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return "prices" in names and "alembic_version" not in names


def migrate(source: Path) -> dict[str, tuple[int, int]]:
    target_url = get_settings().database_url
    if target_url == f"sqlite:///{source}":
        if V1_BACKUP.exists():
            raise SystemExit(f"{V1_BACKUP.name} already exists — refusing to overwrite a backup.")
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(source) + suffix)
            if p.exists():
                p.rename(Path(str(V1_BACKUP) + suffix))
        source = V1_BACKUP
        log.info("V1 database kept as %s", V1_BACKUP.name)

    init_db()
    src = sqlite3.connect(source)
    have = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    report = {}
    for t in CORE_TABLES:
        if t not in have:
            continue
        df = pd.read_sql_query(f"SELECT * FROM {t}", src)
        target_cols = set(read_sql(f"SELECT * FROM {t} WHERE 1=0").columns)
        df = df[[c for c in df.columns if c in target_cols]]
        write_df(df, t)
        report[t] = (len(df), int(read_sql(f"SELECT COUNT(*) n FROM {t}").n[0]))
    for t in DERIVED_TABLES:
        if t in have:
            df = pd.read_sql_query(f"SELECT * FROM {t}", src)
            with get_connection() as conn:
                df.to_sql(t, conn, if_exists="replace", index=False)
            report[t] = (len(df), int(read_sql(f"SELECT COUNT(*) n FROM {t}").n[0]))
    src.close()
    bad = {t: v for t, v in report.items() if v[0] != v[1]}
    for t, (a, b) in report.items():
        log.info("%-18s V1 %6d → V2 %6d %s", t, a, b, "OK" if a == b else "MISMATCH")
    if bad:
        raise SystemExit(f"Row count mismatch: {bad}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=V1_DEFAULT)
    args = ap.parse_args()
    if not is_v1(args.source):
        raise SystemExit(f"{args.source} is not a V1 database (missing, or already migrated).")
    migrate(args.source)
