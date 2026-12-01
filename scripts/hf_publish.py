"""Publish StockSense to Hugging Face from this Mac (online dashboard, no credit card).

  python -m scripts.hf_publish setup-dataset   # once: private dataset + password (Streamlit Community Cloud hosting)
  python -m scripts.hf_publish setup    # once: public Space + private dataset (Docker Spaces need HF PRO)
  python -m scripts.hf_publish code     # upload the committed code (git HEAD) → the Space rebuilds
  python -m scripts.hf_publish data     # upload tonight's snapshot (database, models, reports) → Space reloads
  python -m scripts.hf_publish all      # code + data

Needs a one-time `hf auth login` (your own Hugging Face write token, typed by you in your terminal).
The dataset is PRIVATE; the Space reads it with a read-only token you add as its secret HF_DATA_TOKEN.
The dashboard password is generated here and stored only in deploy/hf/.dashboard_password (git-ignored).
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path

from src.utils.helpers import PROJECT_ROOT
from src.utils.logger import get_logger

log = get_logger("hf_publish")
CFG = PROJECT_ROOT / "deploy" / "hf" / ".hf_target.json"
PASSWORD_FILE = PROJECT_ROOT / "deploy" / "hf" / ".dashboard_password"


def _api():
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception as exc:
        raise SystemExit("Not logged in to Hugging Face. Run:  .venv/bin/hf auth login") from exc
    return api, user


def _target() -> dict:
    if not CFG.exists():
        raise SystemExit("Run `python -m scripts.hf_publish setup` first.")
    return json.loads(CFG.read_text())


def setup(space_name: str = "stocksense", dataset_name: str = "stocksense-data") -> dict:
    api, user = _api()
    t = {"space": f"{user}/{space_name}", "dataset": f"{user}/{dataset_name}"}
    api.create_repo(t["dataset"], repo_type="dataset", private=True, exist_ok=True)
    api.create_repo(t["space"], repo_type="space", space_sdk="docker", private=False, exist_ok=True)
    if not PASSWORD_FILE.exists():
        PASSWORD_FILE.write_text(secrets.token_urlsafe(12))
        PASSWORD_FILE.chmod(0o600)
    api.add_space_secret(t["space"], "DASHBOARD_PASSWORD", PASSWORD_FILE.read_text().strip())
    api.add_space_variable(t["space"], "HF_DATASET_ID", t["dataset"])
    api.add_space_variable(t["space"], "STOCKSENSE_READ_ONLY", "1")
    CFG.write_text(json.dumps(t, indent=1))
    log.info("Space %s and private dataset %s ready", t["space"], t["dataset"])
    return t


def publish_code() -> str:
    api, _ = _api()
    t = _target()
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "space"
        stage.mkdir()
        tar = Path(tmp) / "code.tar"
        subprocess.run(["git", "archive", "--format=tar", "HEAD", "-o", str(tar)], cwd=PROJECT_ROOT, check=True)
        with tarfile.open(tar) as tf:
            tf.extractall(stage, filter="data")
        for name in ("Dockerfile", "README.md"):  # Space needs these at the repo root
            (stage / name).write_text((stage / "deploy" / "hf" / name).read_text())
        for heavy in ("report", "notebooks", "reports", "tests", ".github", "MASTER_PROMPT.md", "MASTER_PROMPT_V2.md"):
            p = stage / heavy
            if p.is_dir():
                subprocess.run(["rm", "-rf", str(p)], check=True)
            elif p.exists():
                p.unlink()
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True
        ).stdout.strip()
        api.upload_folder(
            repo_id=t["space"],
            repo_type="space",
            folder_path=str(stage),
            commit_message=f"Deploy StockSense {commit}",
            delete_patterns=["*"],
        )
    log.info("Code %s uploaded to Space %s (it rebuilds now)", commit, t["space"])
    return commit


def target_dataset_only(dataset_name: str = "stocksense-data") -> dict:
    """Streamlit Community Cloud hosting: only the private dataset is needed (Docker Spaces need PRO)."""
    api, user = _api()
    t = {"space": None, "dataset": f"{user}/{dataset_name}"}
    api.create_repo(t["dataset"], repo_type="dataset", private=True, exist_ok=True)
    if not PASSWORD_FILE.exists():
        PASSWORD_FILE.write_text(secrets.token_urlsafe(12))
        PASSWORD_FILE.chmod(0o600)
    CFG.write_text(json.dumps(t, indent=1))
    log.info("Private dataset %s ready (dashboard hosted on Streamlit Community Cloud)", t["dataset"])
    return t


def publish_data() -> dict:
    api, _ = _api()
    t = _target()
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "stocksense.db"
        with sqlite3.connect(PROJECT_ROOT / "data/db/stocksense.db") as src, sqlite3.connect(db) as dst:
            src.backup(dst)  # consistent copy even while in use
        snap = Path(tmp) / "snapshot.tgz"
        with tarfile.open(snap, "w:gz") as tf:
            tf.add(db, arcname="data/db/stocksense.db")
            for d in ("models", "reports", "data/processed"):
                if (PROJECT_ROOT / d).exists():
                    tf.add(PROJECT_ROOT / d, arcname=d)
        meta = {"published_at": datetime.now().isoformat(timespec="seconds"), "bytes": snap.stat().st_size}
        api.upload_file(
            path_or_fileobj=str(snap),
            path_in_repo="snapshot.tgz",
            repo_id=t["dataset"],
            repo_type="dataset",
            commit_message=f"Snapshot {meta['published_at']}",
        )
    log.info("Snapshot (%.1f MB) uploaded to private dataset %s", meta["bytes"] / 1e6, t["dataset"])
    return meta


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "setup-dataset":
        t = target_dataset_only()
        print(f"Dataset: {t['dataset']} (private)")
    elif cmd == "setup":
        t = setup()
        print(f"Space:   https://huggingface.co/spaces/{t['space']}\nDataset: {t['dataset']} (private)")
    elif cmd == "code":
        publish_code()
    elif cmd == "data":
        publish_data()
    elif cmd == "all":
        publish_code()
        publish_data()
    else:
        raise SystemExit(__doc__)
