"""Full StockSense build. Stages are added phase by phase.
Run: python -m scripts.run_pipeline [--skip-news]
"""
import argparse

from src.acquisition.fundamentals_scraper import collect_fundamentals
from src.acquisition.global_indicators import collect_global
from src.acquisition.news_scraper import collect_news
from src.acquisition.prices_api import collect_prices
from src.utils.db import init_db
from src.utils.logger import get_logger
from src.wrangling.merger import build_master

log = get_logger("pipeline")


def phase1_acquisition(skip_news: bool = False) -> None:
    log.info("=== Phase 1: Data acquisition (Module 5) ===")
    collect_prices()
    collect_global()
    collect_fundamentals()
    if not skip_news:
        collect_news()


def phase2_wrangling() -> None:
    log.info("=== Phase 2: Data wrangling (Module 4) ===")
    build_master()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-news", action="store_true", help="skip the slow news scrape")
    args = ap.parse_args()
    init_db()
    phase1_acquisition(args.skip_news)
    phase2_wrangling()
    log.info("Pipeline finished.")
