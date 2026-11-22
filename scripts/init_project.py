"""Create folders and bring the database schema to the latest migration.
Run: python -m scripts.init_project   (V1 users: run python -m scripts.migrate_v1 once first)"""

from src.utils.db import init_db
from src.utils.helpers import get_path, load_config
from src.utils.logger import get_logger

log = get_logger("init")

if __name__ == "__main__":
    cfg = load_config()
    for key in cfg["paths"]:
        get_path(key)
    tables = init_db()
    log.info("StockSense initialised: %d tables, watchlist = %s", len(tables), ", ".join(cfg["market"]["watchlist"]))
