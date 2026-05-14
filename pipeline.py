"""
IPO Predictor — Main Pipeline Runner
Orchestrates the full data collection → processing → training → prediction pipeline.
"""

import os
import sys
import logging
import argparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)


def run_scraper(start_year=2010, end_year=2026):
    """Phase 1a: Scrape IPO data from Chittorgarh."""
    logger.info("=" * 60)
    logger.info("PHASE 1a: Scraping Chittorgarh IPO Data")
    logger.info("=" * 60)
    from src.scrapers.chittorgarh_scraper import run_scraper as scrape
    output_dir = os.path.join(BASE_DIR, 'data', 'raw')
    perf_df, sub_df = scrape(start_year, end_year, output_dir)
    logger.info(f"Performance data: {len(perf_df)} rows, Subscription data: {len(sub_df)} rows")
    return perf_df, sub_df


def run_market_fetcher():
    """Phase 1b: Fetch market data from yfinance."""
    logger.info("=" * 60)
    logger.info("PHASE 1b: Fetching Market Data")
    logger.info("=" * 60)
    from src.scrapers.market_data_fetcher import run_fetcher
    output_dir = os.path.join(BASE_DIR, 'data', 'raw')
    market_data = run_fetcher(output_dir)
    logger.info(f"Market data: {len(market_data)} rows")
    return market_data


def run_gmp_scraper():
    """Phase 1c: Scrape GMP data."""
    logger.info("=" * 60)
    logger.info("PHASE 1c: Scraping GMP Data")
    logger.info("=" * 60)
    from src.scrapers.gmp_scraper import run_gmp_scraper as scrape_gmp
    output_dir = os.path.join(BASE_DIR, 'data', 'raw')
    gmp_df = scrape_gmp(output_dir)
    logger.info(f"GMP data: {len(gmp_df)} rows")
    return gmp_df


def run_cleaner():
    """Phase 2a: Clean and merge all data."""
    logger.info("=" * 60)
    logger.info("PHASE 2a: Cleaning & Merging Data")
    logger.info("=" * 60)
    from src.data.cleaner import run_cleaner as clean
    data_dir = os.path.join(BASE_DIR, 'data')
    master = clean(data_dir)
    logger.info(f"Master dataset: {master.shape if not master.empty else 'empty'}")
    return master


def run_market_enrichment():
    """Phase 2b: Enrich master dataset with market features."""
    logger.info("=" * 60)
    logger.info("PHASE 2b: Enriching with Market Data")
    logger.info("=" * 60)
    import pandas as pd
    from src.scrapers.market_data_fetcher import get_market_features_for_ipos

    master_path = os.path.join(BASE_DIR, 'data', 'processed', 'ipo_master_dataset.csv')
    market_path = os.path.join(BASE_DIR, 'data', 'raw', 'market_data.csv')

    if not os.path.exists(master_path):
        logger.error("Master dataset not found. Run cleaner first.")
        return

    if not os.path.exists(market_path):
        logger.warning("Market data not found. Running market fetcher...")
        run_market_fetcher()

    master = pd.read_csv(master_path)
    market_data = pd.read_csv(market_path, index_col=0, parse_dates=True)

    enriched = get_market_features_for_ipos(master, market_data)
    enriched.to_csv(master_path, index=False)
    logger.info(f"Enriched master dataset: {enriched.shape}")
    return enriched


def run_feature_engineering():
    """Phase 2c: Build feature matrix."""
    logger.info("=" * 60)
    logger.info("PHASE 2c: Feature Engineering")
    logger.info("=" * 60)
    from src.features.feature_engineer import run_feature_engineering as build_features
    data_dir = os.path.join(BASE_DIR, 'data')
    feature_df = build_features(data_dir)
    logger.info(f"Feature matrix: {feature_df.shape if not feature_df.empty else 'empty'}")
    return feature_df


def run_training(optimize=False):
    """Phase 3: Train ML models."""
    logger.info("=" * 60)
    logger.info("PHASE 3: Training ML Models")
    logger.info("=" * 60)
    import pandas as pd
    from src.models.trainer import train_all_models

    feature_path = os.path.join(BASE_DIR, 'data', 'features', 'feature_matrix.csv')
    models_dir = os.path.join(BASE_DIR, 'models')

    if not os.path.exists(feature_path):
        logger.error("Feature matrix not found. Run feature engineering first.")
        return

    feature_df = pd.read_csv(feature_path)
    results = train_all_models(feature_df, models_dir, optimize=optimize)
    return results


def run_shap_analysis():
    """Phase 3b: Generate SHAP explanations."""
    logger.info("=" * 60)
    logger.info("PHASE 3b: SHAP Analysis")
    logger.info("=" * 60)
    from src.models.explainer import run_explainer
    run_explainer(
        os.path.join(BASE_DIR, 'models'),
        os.path.join(BASE_DIR, 'data')
    )


def run_backtest():
    """Phase 4: Run backtester."""
    logger.info("=" * 60)
    logger.info("PHASE 4: Backtesting Strategies")
    logger.info("=" * 60)
    from src.auction.backtester import run_backtest as backtest
    results, comparison = backtest(
        os.path.join(BASE_DIR, 'data'),
        os.path.join(BASE_DIR, 'models')
    )
    return results, comparison


def run_full_pipeline(start_year=2010, end_year=2026, optimize=False):
    """Run the complete pipeline end to end."""
    logger.info("🚀 Starting Full IPO Predictor Pipeline")
    logger.info("=" * 60)

    # Phase 1: Data Collection
    run_scraper(start_year, end_year)
    run_market_fetcher()
    run_gmp_scraper()

    # Phase 2: Processing
    run_cleaner()
    run_market_enrichment()
    run_feature_engineering()

    # Phase 3: Training
    run_training(optimize=optimize)
    run_shap_analysis()

    # Phase 4: Backtesting
    run_backtest()

    logger.info("=" * 60)
    logger.info("✅ Pipeline Complete!")
    logger.info(f"   Start the web app with: python app.py")
    logger.info("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='IPO Predictor Pipeline')
    parser.add_argument('--phase', type=str, default='all',
                       choices=['all', 'scrape', 'market', 'gmp', 'clean', 'enrich',
                                'features', 'train', 'shap', 'backtest'],
                       help='Pipeline phase to run')
    parser.add_argument('--start-year', type=int, default=2010)
    parser.add_argument('--end-year', type=int, default=2026)
    parser.add_argument('--optimize', action='store_true',
                       help='Run hyperparameter optimization (slower but better)')

    args = parser.parse_args()

    if args.phase == 'all':
        run_full_pipeline(args.start_year, args.end_year, args.optimize)
    elif args.phase == 'scrape':
        run_scraper(args.start_year, args.end_year)
    elif args.phase == 'market':
        run_market_fetcher()
    elif args.phase == 'gmp':
        run_gmp_scraper()
    elif args.phase == 'clean':
        run_cleaner()
    elif args.phase == 'enrich':
        run_market_enrichment()
    elif args.phase == 'features':
        run_feature_engineering()
    elif args.phase == 'train':
        run_training(args.optimize)
    elif args.phase == 'shap':
        run_shap_analysis()
    elif args.phase == 'backtest':
        run_backtest()
