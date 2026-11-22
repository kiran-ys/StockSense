"""Stage A.5 — database backup & restore.

  python -m scripts.backup create              # timestamped backup + prune old ones
  python -m scripts.backup list
  python -m scripts.backup verify <file>       # restore into a scratch DB and count rows
  python -m scripts.backup restore <file>      # restore over the live DB (old one kept aside)

SQLite: uses SQLite's online backup API (safe while the dashboard is reading), gzip-compressed.
PostgreSQL: `pg_dump -Fc` / `pg_restore`, run inside the docker compose `db` service, so no
Postgres tools are needed on the host.
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import sqlite3
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from src.db.models import CORE_TABLES
from src.utils.helpers import PROJECT_ROOT
from src.utils.logger import get_logger
from src.utils.settings import get_settings

log = get_logger("backup")


def _dir() -> Path:
    d = Path(get_settings().backup_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sqlite_path() -> Path:
    return Path(get_settings().database_url.removeprefix("sqlite:///"))


def _compose(*args: str, stdin=None, stdout=None) -> None:
    subprocess.run(
        ["docker", "compose", "-f", str(PROJECT_ROOT / "docker-compose.yml"), "exec", "-T", "db", *args],
        check=True,
        stdin=stdin,
        stdout=stdout,
    )


def create() -> Path:
    s = get_settings()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if s.is_sqlite:
        out = _dir() / f"stocksense_{stamp}.db.gz"
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "snap.db"
            with sqlite3.connect(_sqlite_path()) as src, sqlite3.connect(snap) as dst:
                src.backup(dst)
            with open(snap, "rb") as f, gzip.open(out, "wb") as g:
                shutil.copyfileobj(f, g)
    else:
        out = _dir() / f"stocksense_{stamp}.pgdump"
        with open(out, "wb") as f:
            _compose("pg_dump", "-U", "stocksense", "-Fc", "stocksense", stdout=f)
    log.info("Backup written: %s (%.1f MB)", out.name, out.stat().st_size / 1e6)
    prune()
    return out


def prune() -> list[Path]:
    cutoff = datetime.now() - timedelta(days=get_settings().backup_retention_days)
    removed = []
    for p in _dir().glob("stocksense_*"):
        if datetime.fromtimestamp(p.stat().st_mtime) < cutoff:
            p.unlink()
            removed.append(p)
    if removed:
        log.info("Pruned %d backups older than %d days", len(removed), get_settings().backup_retention_days)
    return removed


def _counts_sqlite(db: Path) -> dict[str, int]:
    with sqlite3.connect(db) as c:
        have = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        return {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in CORE_TABLES if t in have}


def verify(backup: Path) -> dict[str, int]:
    """Restore into a scratch database and report row counts (proves the backup is usable)."""
    if backup.suffix == ".gz":
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "verify.db"
            with gzip.open(backup, "rb") as g, open(db, "wb") as f:
                shutil.copyfileobj(g, f)
            counts = _counts_sqlite(db)
    else:
        _compose("psql", "-U", "stocksense", "-c", "DROP DATABASE IF EXISTS stocksense_verify")
        _compose("psql", "-U", "stocksense", "-c", "CREATE DATABASE stocksense_verify")
        with open(backup, "rb") as f:
            _compose("pg_restore", "-U", "stocksense", "-d", "stocksense_verify", "--no-owner", stdin=f)
        counts = {}
        for t in CORE_TABLES:
            r = subprocess.run(
                [
                    "docker",
                    "compose",
                    "-f",
                    str(PROJECT_ROOT / "docker-compose.yml"),
                    "exec",
                    "-T",
                    "db",
                    "psql",
                    "-U",
                    "stocksense",
                    "-d",
                    "stocksense_verify",
                    "-tAc",
                    f"SELECT COUNT(*) FROM {t}",
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode == 0:
                counts[t] = int(r.stdout.strip())
        _compose("psql", "-U", "stocksense", "-c", "DROP DATABASE stocksense_verify")
    log.info("Verified %s: %s", backup.name, counts)
    return counts


def restore(backup: Path) -> None:
    """Restore over the live database. The current database is first kept aside."""
    if get_settings().is_sqlite:
        live = _sqlite_path()
        if live.exists():
            aside = live.with_name(f"{live.stem}.before_restore_{datetime.now():%Y%m%d_%H%M%S}.db")
            live.rename(aside)
            log.info("Current database kept as %s", aside.name)
        with gzip.open(backup, "rb") as g, open(live, "wb") as f:
            shutil.copyfileobj(g, f)
    else:
        create()  # safety copy of the current Postgres state first
        with open(backup, "rb") as f:
            _compose(
                "pg_restore", "-U", "stocksense", "-d", "stocksense", "--clean", "--if-exists", "--no-owner", stdin=f
            )
    log.info("Restored from %s", backup.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["create", "list", "verify", "restore"])
    ap.add_argument("file", nargs="?", type=Path)
    a = ap.parse_args()
    if a.action == "create":
        verify(create())
    elif a.action == "list":
        for p in sorted(_dir().glob("stocksense_*")):
            print(f"{p.name}  {p.stat().st_size / 1e6:.1f} MB")
    elif a.action in ("verify", "restore"):
        if not a.file or not a.file.exists():
            raise SystemExit("give an existing backup file")
        (verify if a.action == "verify" else restore)(a.file)
