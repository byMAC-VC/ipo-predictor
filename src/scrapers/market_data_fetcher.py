"""
Market Data Fetcher
Uses yfinance to fetch Nifty 50, India VIX, and sector index data.
Also computes momentum features around IPO listing dates.
"""

import os
import logging
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
import yfinance as yf

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Indian market tickers on yfinance
MARKET_TICKERS = {
    'nifty50': '^NSEI',
    'sensex': '^BSESN',
    'india_vix': '^INDIAVIX',
    'nifty_bank': '^NSEBANK',
    'nifty_it': '^CNXIT',
    'nifty_pharma': '^CNXPHARMA',
    'nifty_auto': '^CNXAUTO',
    'nifty_fmcg': '^CNXFMCG',
    'nifty_metal': '^CNXMETAL',
    'nifty_realty': '^CNXREALTY',
    'nifty_energy': '^CNXENERGY',
    'nifty_infra': '^CNXINFRA',
    'nifty_midcap': '^NSEMDCP50',
    'nifty_smallcap': '^CNXSC',
}

# Sector mapping for IPO sector → index
SECTOR_TO_INDEX = {
    'information technology': 'nifty_it',
    'it': 'nifty_it',
    'technology': 'nifty_it',
    'software': 'nifty_it',
    'banking': 'nifty_bank',
    'finance': 'nifty_bank',
    'financial services': 'nifty_bank',
    'nbfc': 'nifty_bank',
    'insurance': 'nifty_bank',
    'pharma': 'nifty_pharma',
    'pharmaceutical': 'nifty_pharma',
    'healthcare': 'nifty_pharma',
    'hospitals': 'nifty_pharma',
    'automobile': 'nifty_auto',
    'auto': 'nifty_auto',
    'auto components': 'nifty_auto',
    'fmcg': 'nifty_fmcg',
    'consumer goods': 'nifty_fmcg',
    'food': 'nifty_fmcg',
    'metal': 'nifty_metal',
    'mining': 'nifty_metal',
    'steel': 'nifty_metal',
    'real estate': 'nifty_realty',
    'realty': 'nifty_realty',
    'construction': 'nifty_realty',
    'oil': 'nifty_energy',
    'gas': 'nifty_energy',
    'energy': 'nifty_energy',
    'power': 'nifty_energy',
    'infrastructure': 'nifty_infra',
    'telecom': 'nifty_infra',
    'logistics': 'nifty_infra',
}


def fetch_index_data(start_date='2009-01-01', end_date=None):
    """Fetch historical data for all market indices."""
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')

    logger.info(f"Fetching market index data from {start_date} to {end_date}")
    all_data = {}

    for name, ticker in MARKET_TICKERS.items():
        try:
            data = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if not data.empty:
                # Flatten MultiIndex columns if present
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = data.columns.get_level_values(0)
                all_data[name] = data[['Close']].rename(columns={'Close': f'{name}_close'})
                logger.info(f"  ✓ {name}: {len(data)} days of data")
            else:
                logger.warning(f"  ✗ {name}: No data returned")
        except Exception as e:
            logger.warning(f"  ✗ {name}: Error - {e}")

    # Merge all indices on date
    if not all_data:
        return pd.DataFrame()

    combined = list(all_data.values())[0]
    for df in list(all_data.values())[1:]:
        combined = combined.join(df, how='outer')

    combined.index = pd.to_datetime(combined.index)
    combined = combined.sort_index()

    # Forward fill gaps (weekends, holidays)
    combined = combined.ffill()

    logger.info(f"Combined market data: {len(combined)} rows, {len(combined.columns)} columns")
    return combined


def compute_momentum_features(market_data, listing_date, lookback_days=[7, 14, 30, 60]):
    """Compute momentum features for a given listing date."""
    features = {}
    listing_dt = pd.to_datetime(listing_date)

    for col in market_data.columns:
        index_name = col.replace('_close', '')

        for days in lookback_days:
            start_dt = listing_dt - timedelta(days=days)

            # Get closest available dates
            mask = (market_data.index >= start_dt) & (market_data.index <= listing_dt)
            window = market_data.loc[mask, col].dropna()

            if len(window) >= 2:
                returns = (window.iloc[-1] - window.iloc[0]) / window.iloc[0] * 100
                features[f'{index_name}_{days}d_return'] = round(returns, 4)
            else:
                features[f'{index_name}_{days}d_return'] = None

        # Current level
        closest = market_data.loc[:listing_dt, col].dropna()
        if len(closest) > 0:
            features[f'{index_name}_level'] = closest.iloc[-1]

        # Volatility (std of daily returns over 30 days)
        start_dt = listing_dt - timedelta(days=30)
        mask = (market_data.index >= start_dt) & (market_data.index <= listing_dt)
        window = market_data.loc[mask, col].dropna()
        if len(window) >= 5:
            daily_returns = window.pct_change().dropna()
            features[f'{index_name}_30d_volatility'] = round(daily_returns.std() * 100, 4)

    return features


def get_market_features_for_ipos(ipo_df, market_data):
    """Compute market features for each IPO in the dataset."""
    logger.info("Computing market features for all IPOs...")

    # Ensure listing_date is datetime
    if 'listing_date' not in ipo_df.columns:
        logger.error("IPO dataframe must have 'listing_date' column")
        return ipo_df

    all_features = []
    for idx, row in ipo_df.iterrows():
        listing_date = pd.to_datetime(row['listing_date'], errors='coerce')
        if pd.isna(listing_date):
            all_features.append({})
            continue

        features = compute_momentum_features(market_data, listing_date)

        # Sector-specific features
        sector = str(row.get('sector', '')).lower().strip()
        sector_index = None
        for keyword, index_name in SECTOR_TO_INDEX.items():
            if keyword in sector:
                sector_index = index_name
                break

        if sector_index:
            features['matched_sector_index'] = sector_index
            sector_col = f'{sector_index}_close'
            if sector_col in market_data.columns:
                sector_features = compute_momentum_features(
                    market_data[[sector_col]], listing_date, [7, 14, 30]
                )
                for k, v in sector_features.items():
                    features[f'sector_{k}'] = v

        all_features.append(features)

    features_df = pd.DataFrame(all_features)
    result = pd.concat([ipo_df.reset_index(drop=True), features_df], axis=1)
    logger.info(f"Added {len(features_df.columns)} market feature columns")
    return result


def get_sector_pe_ratios():
    """
    Get approximate sector P/E ratios from Nifty sector indices.
    This provides a rough benchmark for peer comparison.
    """
    sector_pe = {}
    sector_tickers = {
        'Information Technology': '^CNXIT',
        'Banking': '^NSEBANK',
        'Pharma': '^CNXPHARMA',
        'Auto': '^CNXAUTO',
        'FMCG': '^CNXFMCG',
        'Metal': '^CNXMETAL',
        'Realty': '^CNXREALTY',
        'Energy': '^CNXENERGY',
    }

    for sector, ticker in sector_tickers.items():
        try:
            info = yf.Ticker(ticker).info
            pe = info.get('trailingPE') or info.get('forwardPE')
            if pe:
                sector_pe[sector.lower()] = pe
        except Exception:
            pass

    return sector_pe


def save_market_data(market_data, output_dir='data/raw'):
    """Save fetched market data."""
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'market_data.csv')
    market_data.to_csv(output_path)
    logger.info(f"Saved market data to {output_path}")


def run_fetcher(output_dir='data/raw'):
    """Main entry point."""
    market_data = fetch_index_data(start_date='2009-01-01')
    save_market_data(market_data, output_dir)
    return market_data


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    output_dir = os.path.join(base_dir, 'data', 'raw')
    run_fetcher(output_dir)
