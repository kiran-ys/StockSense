"""Multi-format storage (Module 4 + Module 5).

Every raw dataset is saved as CSV, JSON and HDF5 (and Excel where useful) so the
project demonstrates writing/reading delimited text, JSON, binary HDF5 and Excel.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.helpers import get_path
from src.utils.logger import get_logger

log = get_logger(__name__)
FORMATS = ("csv", "json", "h5", "xlsx")


def save_raw(
    df: pd.DataFrame, category: str, name: str, formats: tuple[str, ...] = ("csv", "json", "h5")
) -> list[Path]:
    """Save df to data/raw/<category>/<name>.<fmt> for each requested format."""
    folder = get_path("raw") / category
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        path = folder / f"{name}.{fmt}"
        if fmt == "csv":
            df.to_csv(path, index=False)
        elif fmt == "json":
            df.to_json(path, orient="records", date_format="iso", indent=1)
        elif fmt == "h5":
            df.to_hdf(path, key="data", mode="w", format="table")
        elif fmt == "xlsx":
            df.to_excel(path, index=False, sheet_name=name[:31])
        written.append(path)
    log.info("Saved %s/%s (%d rows) as %s", category, name, len(df), ", ".join(formats))
    return written


def load_raw(category: str, name: str, fmt: str = "csv") -> pd.DataFrame:
    """Read a raw file back in any supported format."""
    path = get_path("raw") / category / f"{name}.{fmt}"
    readers = {
        "csv": pd.read_csv,
        "json": pd.read_json,
        "xlsx": pd.read_excel,
        "h5": lambda p: pd.read_hdf(p, key="data"),
    }
    return readers[fmt](path)
