"""Full StockSense build. Stages are added phase by phase.
Run: python -m scripts.run_pipeline [--skip-news]
"""

import argparse

from src.acquisition.fundamentals_scraper import collect_fundamentals
from src.acquisition.global_indicators import collect_global
from src.acquisition.news_scraper import update_news
from src.acquisition.nse import update_calendar
from src.acquisition.prices_api import collect_prices
from src.acquisition.quality import run_gates
from src.acquisition.universe import update_universe
from src.backtest.lab import run_lab
from src.classification.evaluate import run_classification
from src.investor.brief import deliver
from src.investor.journal import fill_outcomes, record_signals
from src.investor.paper import review as paper_review
from src.mining.rules import run_mining
from src.novel.deja_vu import evaluate_deja_vu
from src.novel.mirror_mode import generate_sample_investor, mine_behaviour
from src.novel.news_surprise import evaluate_surprise
from src.preprocessing.discretize import build_itemsets
from src.preprocessing.feature_selection import run_selection
from src.preprocessing.features import build_features
from src.research.monitoring import drift_report, rule_health
from src.research.registry import run_research
from src.utils.db import checkpoint, init_db, read_sql
from src.utils.jobs import last_success, run_job
from src.utils.logger import get_logger
from src.wrangling.merger import build_master

log = get_logger("pipeline")


def phase1_acquisition(skip_news: bool = False) -> None:
    log.info("=== Phase 1: Data acquisition (Module 5) — incremental ===")
    run_job("global_indicators", collect_global, retries=2)
    run_job("trading_calendar", update_calendar, retries=2)
    run_job("universe", update_universe, retries=2)
    run_job("prices", collect_prices, retries=2)
    run_job("fundamentals", collect_fundamentals, retries=2)
    if not skip_news:
        run_job("news", update_news, retries=1)
    run_job("data_quality", run_gates)  # raises → later phases never run on bad data


def phase2_wrangling() -> None:
    log.info("=== Phase 2: Data wrangling (Module 4) ===")
    run_job("master", build_master)


def phase3_preprocessing() -> None:
    log.info("=== Phase 3: Preprocessing (Module 1) ===")
    features = run_job("features", build_features)
    run_job("itemsets", lambda: build_itemsets(features)[1])
    run_job("feature_selection", lambda: run_selection(features))


def phase4_mining() -> None:
    log.info("=== Phase 4: Association rule mining (Module 2) ===")
    run_job("rule_mining", lambda: {"rows": len(run_mining()["rules"])})


def phase5_classification() -> None:
    log.info("=== Phase 5: Classification (Module 3) ===")
    run_job("classification", lambda: run_classification()["results"])


def phase6_novel() -> None:
    log.info("=== Phase 6: Novel features (News Surprise, Deja Vu, Mirror Mode) ===")
    run_job("news_surprise_eval", evaluate_surprise)
    run_job("deja_vu_eval", evaluate_deja_vu)
    if read_sql("SELECT COUNT(*) n FROM trades").n[0] == 0:
        run_job("sample_investor", generate_sample_investor)  # demo only; real trades replace it
    run_job("mirror_mode", lambda: mine_behaviour()[0])


def phase7_research(force: bool = False) -> None:
    """Stage C: weekly retrain + champion selection; daily rule health and drift checks."""
    import pandas as pd

    log.info("=== Phase 7: Research core (walk-forward, champion, monitoring) ===")
    last = last_success("research")
    stale = last is None or (pd.Timestamp.now(tz="UTC") - pd.Timestamp(last, tz="UTC")).days >= 7
    no_champ = read_sql("SELECT COUNT(*) n FROM model_registry WHERE status = 'champion'").n[0] == 0
    if force or stale or no_champ:
        run_job("research", lambda: {"rows": sum(1 for r in run_research().values() if r["champion"])})
        run_job("backtest", lambda: run_lab()["table"])  # Stage D: after-cost evidence + promotion gate
    run_job("rule_health", rule_health)
    run_job("drift", drift_report)


def phase8_service(dry_run: bool = False) -> None:
    """Stage E: freeze today's signals, score past ones, send the daily brief."""
    log.info("=== Phase 8: Signals, journal and daily brief ===")
    run_job("record_signals", record_signals)
    run_job("fill_outcomes", fill_outcomes)
    run_job("paper_review", lambda: {"rows": paper_review()["live_days"]})  # Stage G
    run_job("daily_brief", lambda: deliver(dry_run=dry_run)["alerts"])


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
    phase7_research()
    phase8_service(dry_run=True)
    checkpoint()
    log.info("Pipeline finished.")
