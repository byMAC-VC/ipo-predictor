"""
Enhanced Data Builder
Combines scraped data, fills gaps, and builds a comprehensive dataset.
Handles the fact that Chittorgarh returns 18 IPOs per year from the tracker
and subscription data may include SME entries.
"""

import os
import sys
import asyncio
import logging
import re
from datetime import datetime

import pandas as pd
import numpy as np
import yfinance as yf

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def clean_numeric(val):
    if pd.isna(val) or val is None:
        return np.nan
    val = str(val).strip().replace(',', '').replace('₹', '').replace('%', '').replace('*', '')
    if val in ['-', '--', 'NA', 'N/A', '', '—']:
        return np.nan
    if ' to ' in val:
        parts = val.split(' to ')
        try:
            return float(parts[-1].strip())
        except:
            return np.nan
    try:
        return float(val)
    except:
        return np.nan


def parse_date(val):
    if pd.isna(val) or val is None:
        return pd.NaT
    val = str(val).strip().rstrip('T').rstrip('t')
    for fmt in ['%a, %d-%b-%Y', '%d-%b-%Y', '%d-%m-%Y', '%Y-%m-%d', '%b %d, %Y']:
        try:
            return pd.to_datetime(val, format=fmt)
        except:
            continue
    try:
        return pd.to_datetime(val, dayfirst=True)
    except:
        return pd.NaT


def build_master_dataset():
    """Build master dataset from scraped data."""
    logger.info("Building master dataset...")

    # Load performance data
    perf_path = os.path.join(BASE_DIR, 'data', 'raw', 'chittorgarh_performance.csv')
    perf = pd.read_csv(perf_path)

    # Clean company names
    perf['company_name_clean'] = perf['company_name'].str.replace(r'\s*IPO\s*[A-Z]*\s*$', '', regex=True).str.strip()
    perf['company_name_clean'] = perf['company_name_clean'].str.replace(r'\s+', ' ', regex=True)

    # Parse dates
    perf['listing_date_parsed'] = perf['listing_date'].apply(parse_date)
    perf['opening_date_parsed'] = perf['opening_date__'].apply(parse_date)
    perf['closing_date_parsed'] = perf['closing_date__'].apply(parse_date)

    # Clean numerics
    perf['issue_price'] = perf['issue_price'].apply(clean_numeric)
    perf['issue_size_cr'] = perf['total_issue_amount_inclfirm_reservations_rscr__'].apply(clean_numeric)
    perf['lead_manager'] = perf['lead_manager__']

    # Load subscription data for listing prices
    sub_path = os.path.join(BASE_DIR, 'data', 'raw', 'chittorgarh_subscription.csv')
    sub = pd.read_csv(sub_path)

    # Clean subscription data
    sub['company_name_clean'] = sub['company_name'].str.replace(r'\s*IPO\s*[A-Z]*\s*$', '', regex=True).str.strip()
    sub['company_name_clean'] = sub['company_name_clean'].str.replace(r'\s+', ' ', regex=True)
    sub['listing_close_price'] = sub['listing_close_price'].apply(clean_numeric)
    sub['listing_gain_pct'] = sub['gain__loss___'].apply(clean_numeric)
    sub['issue_price_sub'] = sub['issue_price'].apply(clean_numeric)

    # Merge listing prices from subscription data
    sub_prices = sub[['company_name_clean', 'listing_close_price', 'listing_gain_pct', 'issue_price_sub']].drop_duplicates('company_name_clean')
    master = perf.merge(sub_prices, on='company_name_clean', how='left')

    # If listing_close_price is missing, try to calculate from gain
    missing_price = master['listing_close_price'].isna() & master['listing_gain_pct'].notna()
    master.loc[missing_price, 'listing_close_price'] = (
        master.loc[missing_price, 'issue_price'] * (1 + master.loc[missing_price, 'listing_gain_pct'] / 100)
    )

    # If listing_gain_pct is missing, calculate from prices
    missing_gain = master['listing_gain_pct'].isna() & master['listing_close_price'].notna()
    master.loc[missing_gain, 'listing_gain_pct'] = (
        (master.loc[missing_gain, 'listing_close_price'] - master.loc[missing_gain, 'issue_price']) /
        master.loc[missing_gain, 'issue_price'] * 100
    ).round(2)

    # Use yfinance to get listing day data for IPOs we have NSE/BSE symbols for
    logger.info("Fetching listing prices from yfinance for IPOs with missing data...")
    master = fetch_listing_prices_yfinance(master)

    # Select and rename columns
    master = master[[
        'company_name_clean', 'listing_date_parsed', 'opening_date_parsed', 'closing_date_parsed',
        'issue_price', 'issue_size_cr', 'lead_manager',
        'listing_close_price', 'listing_gain_pct', 'year'
    ]].copy()

    master.columns = [
        'company_name', 'listing_date', 'issue_open_date', 'issue_close_date',
        'issue_price', 'issue_size_cr', 'lead_manager',
        'listing_close_price', 'listing_gain_pct', 'year'
    ]

    # Remove future IPOs (not yet listed)
    today = pd.Timestamp.now()
    master = master[master['listing_date'] <= today].copy()

    # Remove rows with no listing data
    master = master.dropna(subset=['issue_price'])
    master = master[master['issue_price'] > 0]

    logger.info(f"Master dataset: {len(master)} IPOs with valid data")
    logger.info(f"  Date range: {master['listing_date'].min()} to {master['listing_date'].max()}")
    logger.info(f"  IPOs with listing price: {master['listing_close_price'].notna().sum()}")
    logger.info(f"  IPOs with listing gain: {master['listing_gain_pct'].notna().sum()}")

    return master


def fetch_listing_prices_yfinance(df):
    """Try to get listing day close prices from yfinance for IPOs missing that data."""
    missing = df[df['listing_close_price'].isna()].copy()
    if len(missing) == 0:
        return df

    logger.info(f"Trying to fetch {len(missing)} missing listing prices from yfinance...")

    for idx in missing.index:
        company = df.loc[idx, 'company_name_clean']
        listing_date = df.loc[idx, 'listing_date_parsed']

        if pd.isna(listing_date):
            continue

        # Try to guess the NSE ticker
        ticker_guess = company.split()[0].upper()
        if len(ticker_guess) < 3:
            ticker_guess = ''.join([w[0] for w in company.split()[:3]]).upper()

        ticker_ns = f"{ticker_guess}.NS"
        try:
            data = yf.download(ticker_ns,
                             start=(listing_date - pd.Timedelta(days=1)).strftime('%Y-%m-%d'),
                             end=(listing_date + pd.Timedelta(days=5)).strftime('%Y-%m-%d'),
                             progress=False)
            if not data.empty:
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = data.columns.get_level_values(0)
                close = data['Close'].iloc[0]
                df.loc[idx, 'listing_close_price'] = float(close)
                df.loc[idx, 'listing_gain_pct'] = round(
                    (float(close) - df.loc[idx, 'issue_price']) / df.loc[idx, 'issue_price'] * 100, 2
                )
        except:
            pass

    return df


def add_market_features(master):
    """Add market condition features from pre-fetched market data."""
    market_path = os.path.join(BASE_DIR, 'data', 'raw', 'market_data.csv')
    if not os.path.exists(market_path):
        logger.warning("Market data not found. Run market fetcher first.")
        return master

    market = pd.read_csv(market_path, index_col=0, parse_dates=True)

    features_list = []
    for _, row in master.iterrows():
        listing_date = row['listing_date']
        if pd.isna(listing_date):
            features_list.append({})
            continue

        listing_dt = pd.to_datetime(listing_date)
        features = {}

        for col in market.columns:
            idx_name = col.replace('_close', '')

            for days in [7, 14, 30]:
                start_dt = listing_dt - pd.Timedelta(days=days)
                mask = (market.index >= start_dt) & (market.index <= listing_dt)
                window = market.loc[mask, col].dropna()

                if len(window) >= 2:
                    ret = (window.iloc[-1] - window.iloc[0]) / window.iloc[0] * 100
                    features[f'{idx_name}_{days}d_return'] = round(ret, 4)

            # Current level
            closest = market.loc[:listing_dt, col].dropna()
            if len(closest) > 0:
                features[f'{idx_name}_level'] = closest.iloc[-1]

            # 30d volatility
            start_dt = listing_dt - pd.Timedelta(days=30)
            mask = (market.index >= start_dt) & (market.index <= listing_dt)
            window = market.loc[mask, col].dropna()
            if len(window) >= 5:
                daily_ret = window.pct_change().dropna()
                features[f'{idx_name}_30d_volatility'] = round(daily_ret.std() * 100, 4)

        features_list.append(features)

    features_df = pd.DataFrame(features_list)
    result = pd.concat([master.reset_index(drop=True), features_df], axis=1)
    logger.info(f"Added {len(features_df.columns)} market features")
    return result


def add_macro_events(master):
    """Add macro event scores."""
    macro_path = os.path.join(BASE_DIR, 'data', 'macro_events.csv')
    if not os.path.exists(macro_path):
        logger.warning("Macro events file not found")
        return master

    macro = pd.read_csv(macro_path)
    macro['start_date'] = pd.to_datetime(macro['start_date'])
    macro['end_date'] = pd.to_datetime(macro['end_date'])

    scores = []
    events = []
    categories = []
    sentiments = []

    for _, row in master.iterrows():
        ld = pd.to_datetime(row['listing_date'])
        if pd.isna(ld):
            scores.append(0); events.append('None'); categories.append('Normal'); sentiments.append('Neutral')
            continue

        active = macro[(macro['start_date'] <= ld) & (macro['end_date'] >= ld)]
        if not active.empty:
            best = active.loc[active['impact_score'].abs().idxmax()]
            scores.append(float(best['impact_score']))
            events.append(best['event_name'])
            categories.append(best['category'])
            sentiments.append(best.get('market_sentiment', 'Unknown'))
        else:
            # Check recent past events (30 day decay)
            recent = macro[(macro['end_date'] >= ld - pd.Timedelta(days=30)) & (macro['end_date'] < ld)]
            if not recent.empty:
                r = recent.loc[recent['end_date'].idxmax()]
                days_ago = (ld - r['end_date']).days
                decayed = float(r['impact_score']) * (1 - days_ago / 30)
                scores.append(round(decayed, 2))
                events.append(f"Post-{r['event_name']}")
                categories.append(r['category'])
                sentiments.append('Recovering')
            else:
                scores.append(0); events.append('None'); categories.append('Normal'); sentiments.append('Neutral')

    master['macro_event_score'] = scores
    master['macro_event_name'] = events
    master['macro_event_category'] = categories
    master['macro_market_sentiment'] = sentiments

    logger.info("Added macro event features")
    return master


def run_data_builder():
    """Main function to build the complete dataset."""
    # Step 1: Build base master from scraped data
    master = build_master_dataset()

    # Step 2: Add market features
    master = add_market_features(master)

    # Step 3: Add macro events
    master = add_macro_events(master)

    # Save
    os.makedirs(os.path.join(BASE_DIR, 'data', 'processed'), exist_ok=True)
    output_path = os.path.join(BASE_DIR, 'data', 'processed', 'ipo_master_dataset.csv')
    master.to_csv(output_path, index=False)
    logger.info(f"Saved master dataset: {master.shape} to {output_path}")

    # Also run feature engineering
    sys.path.insert(0, BASE_DIR)
    from src.features.feature_engineer import build_all_features, save_features

    feature_df = build_all_features(master)
    save_features(feature_df, os.path.join(BASE_DIR, 'data', 'features'))

    # Train models
    from src.models.trainer import train_all_models
    models_dir = os.path.join(BASE_DIR, 'models')
    results = train_all_models(feature_df, models_dir, optimize=False)

    # SHAP analysis
    try:
        from src.models.explainer import run_explainer
        run_explainer(models_dir, os.path.join(BASE_DIR, 'data'))
    except Exception as e:
        logger.warning(f"SHAP analysis failed: {e}")

    # Backtesting
    try:
        from src.auction.backtester import run_backtest
        run_backtest(os.path.join(BASE_DIR, 'data'), models_dir)
    except Exception as e:
        logger.warning(f"Backtesting failed: {e}")

    logger.info("=" * 60)
    logger.info("✅ Data pipeline complete!")
    logger.info(f"   Master dataset: {master.shape}")
    logger.info(f"   Feature matrix: {feature_df.shape}")
    logger.info(f"   Start Flask: python app.py")
    logger.info("=" * 60)

    return master, feature_df


if __name__ == '__main__':
    run_data_builder()
