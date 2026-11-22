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
from src.preprocessing.discretize import build_itemsets
from src.preprocessing.feature_selection import run_selection
from src.preprocessing.features import build_features
from src.mining.rules import run_mining
from src.classification.evaluate import run_classification
from src.novel.deja_vu import evaluate_deja_vu
from src.novel.mirror_mode import generate_sample_investor, mine_behaviour
from src.novel.news_surprise import evaluate_surprise
from src.utils.db import read_sql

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



def phase3_preprocessing() -> None:
    log.info("=== Phase 3: Preprocessing (Module 1) ===")
    features = build_features()
    build_itemsets(features)
    run_selection(features)



def phase4_mining() -> None:
    log.info("=== Phase 4: Association rule mining (Module 2) ===")
    run_mining()



def phase5_classification() -> None:
    log.info("=== Phase 5: Classification (Module 3) ===")
    run_classification()



def phase6_novel() -> None:
    log.info("=== Phase 6: Novel features (News Surprise, Deja Vu, Mirror Mode) ===")
    evaluate_surprise()
    evaluate_deja_vu()
    if read_sql("SELECT COUNT(*) n FROM trades").n[0] == 0:
        generate_sample_investor()      # demo investor; real trades replace it later
    mine_behaviour()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-news", action="store_true", help="skip the slow news scrape")
    args = ap.parse_args()
    init_db()
    phase1_acquisition(args.skip_news)
    phase2_wrangling()
    phase3_preprocessing()
    phase4_mining()
    phase5_classification()
    phase6_novel()
    log.info("Pipeline finished.")
