"""Hugging Face deployment checks (no network): snapshot safety and the sync swap."""

import io
import sqlite3
import tarfile
from pathlib import Path

import pytest

import scripts.hf_sync as hs


def _tgz(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def test_unsafe_snapshot_paths_rejected(tmp_path):
    for bad in ("../evil.sh", "/etc/passwd", "src/app.py"):
        f = _tgz(tmp_path / "s.tgz", {bad: b"x"})
        with tarfile.open(f) as tf, pytest.raises(ValueError):
            list(hs._safe_members(tf))


def test_sync_swaps_in_snapshot_and_skips_unchanged(tmp_path, monkeypatch):
    db = tmp_path / "src.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE t (x)")
        c.execute("INSERT INTO t VALUES (42)")
    snap = _tgz(
        tmp_path / "snapshot.tgz",
        {"data/db/stocksense.db": db.read_bytes(), "models/m/v1/model.joblib": b"model", "reports/r.md": b"ok"},
    )
    root = tmp_path / "app"
    monkeypatch.setattr(hs, "PROJECT_ROOT", root)
    monkeypatch.setattr(hs, "STATE", root / "data" / ".snapshot_sha")
    monkeypatch.setenv("HF_DATASET_ID", "u/d")
    monkeypatch.setenv("HF_DATA_TOKEN", "t")

    class FakeApi:
        def __init__(self, token=None):
            pass

        def dataset_info(self, repo):
            return type("I", (), {"sha": "abc123"})()

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(snap))
    assert hs.sync_once() is True
    with sqlite3.connect(root / "data/db/stocksense.db") as c:
        assert c.execute("SELECT x FROM t").fetchone()[0] == 42
    assert (root / "models/m/v1/model.joblib").read_bytes() == b"model"
    assert hs.sync_once() is False  # same revision → nothing downloaded


def test_paper_review_is_json_serialisable():
    import json

    from src.investor.paper import review

    r = review()
    json.dumps(r["checks"])  # numpy.bool used to break the /paper endpoint
    assert all(isinstance(v, bool) for v in r["checks"].values())
