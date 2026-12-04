"""Inside the Hugging Face Space: download the latest data snapshot from the private dataset repo.

The snapshot (snapshot.tgz: database, models, reports, processed data) is published by the Mac after each
daily update (scripts/hf_publish.py). Files are swapped in atomically, so the dashboard never reads a half-
written database.
  python -m scripts.hf_sync --once     # at container start
  python -m scripts.hf_sync --loop     # background: check every 30 minutes, download only if it changed
Needs Space settings: variable HF_DATASET_ID, secret HF_DATA_TOKEN (read access to that dataset).
"""

from __future__ import annotations

import os
import shutil
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

from src.utils.helpers import PROJECT_ROOT
from src.utils.logger import get_logger

log = get_logger("hf_sync")
STATE = PROJECT_ROOT / "data" / ".snapshot_sha"
TARGETS = ["data/db/stocksense.db", "models", "reports", "data/processed"]
SWAP_LOCK = threading.Lock()  # one sync at a time; readers check data_version() and drop stale caches


def data_version() -> str | None:
    """The snapshot id currently on disk (None before the first successful sync)."""
    try:
        return STATE.read_text().strip() or None
    except OSError:
        return None


def _safe_members(tar: tarfile.TarFile):
    for m in tar.getmembers():
        p = Path(m.name)
        if p.is_absolute() or ".." in p.parts or m.issym() or m.islnk():
            raise ValueError(f"unsafe path in snapshot: {m.name}")
        if not any(m.name == t or m.name.startswith(t + "/") for t in TARGETS):
            raise ValueError(f"unexpected path in snapshot: {m.name}")
        yield m


def _swap_db(src: Path, dst: Path) -> None:
    """Replace the live SQLite file without pairing it with the old file's WAL.

    The dashboard opens the DB in WAL mode, which leaves `-wal` / `-shm` files beside it. If those survive
    a swap, SQLite applies the old database's WAL to the new file and reports "malformed". So: fold any WAL
    into the staged copy, close pooled connections, swap, then delete the old sidecar files.
    """
    import sqlite3

    con = sqlite3.connect(src)
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.execute("PRAGMA journal_mode=DELETE")
    finally:
        con.close()
    try:
        from src.utils.db import get_engine

        get_engine().dispose()  # pooled connections hold the old file and its WAL
    except Exception as exc:  # the engine may not exist yet on a cold start
        log.debug("engine dispose skipped: %s", exc)
    tmp_db = dst.with_suffix(".db.new")
    shutil.move(str(src), str(tmp_db))
    os.replace(tmp_db, dst)  # atomic swap of the database file
    for side in ("-wal", "-shm", "-journal"):
        Path(str(dst) + side).unlink(missing_ok=True)


def sync_once() -> bool:
    with SWAP_LOCK:
        return _sync_locked()


def _sync_locked() -> bool:
    from huggingface_hub import HfApi, hf_hub_download

    repo, token = os.environ.get("HF_DATASET_ID"), os.environ.get("HF_DATA_TOKEN")
    if not repo or not token:
        log.error("HF_DATASET_ID / HF_DATA_TOKEN not set — cannot load data")
        return False
    sha = HfApi(token=token).dataset_info(repo).sha
    if STATE.exists() and STATE.read_text().strip() == sha:
        return False
    with tempfile.TemporaryDirectory() as tmp:
        f = hf_hub_download(repo, "snapshot.tgz", repo_type="dataset", token=token, revision=sha, cache_dir=tmp)
        stage = Path(tmp) / "x"
        with tarfile.open(f) as tar:
            tar.extractall(stage, members=list(_safe_members(tar)), filter="data")
        for t in TARGETS:
            src, dst = stage / t, PROJECT_ROOT / t
            if not src.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                old = dst.with_name(dst.name + ".old")
                shutil.rmtree(old, ignore_errors=True)
                if dst.exists():
                    dst.rename(old)
                shutil.move(str(src), str(dst))
                shutil.rmtree(old, ignore_errors=True)
            else:
                _swap_db(src, dst)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(sha)
    log.info("Snapshot %s loaded from %s", sha[:8], repo)
    return True


_worker: threading.Thread | None = None
_last_error: str | None = None  # short reason the latest sync failed; None after a success


def last_error() -> str | None:
    """Why the most recent sync attempt failed (secrets never included), or None."""
    return _last_error


def _describe(exc: Exception) -> str:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return (
            f"Hugging Face refused the token ({status}). Check the HF_DATA_TOKEN secret: "
            "it must be a valid token with read access to the dataset."
        )
    if status == 404:
        return "Dataset not found (404). Check HF_DATASET_ID, and that the token can see this private dataset."
    return f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"


def start_background(interval_s: int = 1800) -> None:
    """Sync now and every `interval_s` in a daemon thread, so no page ever waits on the network.

    Idempotent per process. Errors are logged and retried on the next tick; the previous snapshot keeps serving.
    """
    global _worker
    if _worker is not None and _worker.is_alive():
        return

    def run():
        global _last_error
        while True:
            try:
                sync_once()
                _last_error = None
            except Exception as exc:
                _last_error = _describe(exc)
                log.warning("snapshot sync failed (previous data keeps serving): %s", exc)
            # With no data at all yet, retry every minute instead of waiting a full interval.
            time.sleep(60 if data_version() is None else interval_s)

    _worker = threading.Thread(target=run, name="hf-snapshot-sync", daemon=True)
    _worker.start()


if __name__ == "__main__":
    if "--loop" in sys.argv:
        while True:
            time.sleep(1800)
            try:
                sync_once()
            except Exception as exc:
                log.warning("sync failed (will retry): %s", exc)
    else:
        sync_once()
