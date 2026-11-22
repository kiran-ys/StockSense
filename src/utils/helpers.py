"""Shared helpers: project root, config loading, path resolution."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_PATH: Path = PROJECT_ROOT / "config" / "settings.yaml"


@lru_cache(maxsize=1)
def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Load settings.yaml once and cache it. All thresholds/paths come from here."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_path(key: str) -> Path:
    """Resolve a path from config['paths'] relative to the project root and ensure its folder exists."""
    p = PROJECT_ROOT / load_config()["paths"][key]
    (p.parent if p.suffix else p).mkdir(parents=True, exist_ok=True)
    return p


def ticker(symbol: str) -> str:
    """Convert a plain symbol (TCS) to a market ticker (TCS.NS) using the configured suffix."""
    return f"{symbol}{load_config()['market']['suffix']}"
