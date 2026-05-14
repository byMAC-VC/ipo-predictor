"""
Data Cleaner
Cleans, standardizes, and merges scraped IPO data from multiple sources
into a unified master dataset.
"""

import os
import re
import logging
from datetime import datetime

import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def clean_numeric(val):
    """Clean numeric string: remove ₹, commas, %, whitespace."""
    if pd.isna(val) or val is None:
        return np.nan
    val = str(val).strip()
    if val in ['-', '--', 'NA', 'N/A', '', '—', 'N.A.', 'n/a']:
        return np.nan
    val = val.replace('₹', '').replace(',', '').replace('%', '').replace('*', '')
    val = val.replace('\n', '').replace('\r', '').strip()
    # Handle parentheses for negative
    if '(' in val and ')' in val:
        val = '-' + val.replace('(', '').replace(')', '')
    try:
        return float(val)
    except ValueError:
        return np.nan


def parse_date(val, formats=None):
    """Parse date string with multiple format support."""
    if pd.isna(val) or val is None:
        return pd.NaT
    val = str(val).strip()
    if not val or val in ['-', 'NA', 'N/A']:
        return pd.NaT

    if formats is None:
        formats = [
            '%b %d, %Y', '%d-%b-%Y', '%d/%m/%Y', '%Y-%m-%d',
            '%d %b %Y', '%d-%m-%Y', '%B %d, %Y', '%d %B %Y',
            '%m/%d/%Y', '%d-%b-%y', '%b %d,%Y'
        ]

    for fmt in formats:
        try:
            return pd.to_datetime(val, format=fmt)
        except (ValueError, TypeError):
            continue

    # Fallback to pandas parser
    try:
        return pd.to_datetime(val, dayfirst=True)
    except:
        return pd.NaT


def clean_company_name(name):
    """Standardize company names for matching across sources."""
    if pd.isna(name):
        return ''
    name = str(name).strip()
    # Remove common suffixes
    for suffix in [' IPO', ' Limited', ' Ltd.', ' Ltd', ' Pvt.', ' Pvt',
                   ' Inc.', ' Inc', ' Corp.', ' Corp', ' LLP']:
        name = name.replace(suffix, '')
    # Normalize whitespace
    name = re.sub(r'\s+', ' ', name).strip()
    return name


def clean_performance_data(perf_df):
    """Clean the performance (listing gains) dataset."""
    if perf_df.empty:
        return perf_df

    logger.info(f"Cleaning performance data: {len(perf_df)} rows")

    # Clean numeric columns
    numeric_cols = ['issue_price', 'listing_open_price', 'listing_close_price',
                    'listing_gain_pct', 'issue_size_cr', 'lot_size',
                    'current_price', 'current_return_pct']

    for col in numeric_cols:
        if col in perf_df.columns:
            perf_df[col] = perf_df[col].apply(clean_numeric)

    # Parse dates
    date_cols = ['listing_date', 'issue_open_date', 'issue_close_date']
    for col in date_cols:
        if col in perf_df.columns:
            perf_df[col] = perf_df[col].apply(parse_date)

    # Clean company names
    if 'company_name' in perf_df.columns:
        perf_df['company_name_clean'] = perf_df['company_name'].apply(clean_company_name)

    # Calculate listing return if not present
    if 'listing_gain_pct' not in perf_df.columns or perf_df['listing_gain_pct'].isna().all():
        if 'issue_price' in perf_df.columns and 'listing_close_price' in perf_df.columns:
            perf_df['listing_gain_pct'] = (
                (perf_df['listing_close_price'] - perf_df['issue_price']) /
                perf_df['issue_price'] * 100
            ).round(2)

    # Remove rows with no company name or listing data
    if 'company_name' in perf_df.columns:
        perf_df = perf_df.dropna(subset=['company_name'])
        perf_df = perf_df[perf_df['company_name'].str.strip() != '']

    logger.info(f"Cleaned performance data: {len(perf_df)} rows remaining")
    return perf_df


def clean_subscription_data(sub_df):
    """Clean subscription data."""
    if sub_df.empty:
        return sub_df

    logger.info(f"Cleaning subscription data: {len(sub_df)} rows")

    # Clean numeric columns
    sub_numeric = ['total_subscription_x', 'qib_subscription_x',
                   'hni_subscription_x', 'retail_subscription_x']

    for col in sub_numeric:
        if col in sub_df.columns:
            sub_df[col] = sub_df[col].apply(clean_numeric)

    # Clean company names
    if 'company_name' in sub_df.columns:
        sub_df['company_name_clean'] = sub_df['company_name'].apply(clean_company_name)

    return sub_df


def clean_gmp_data(gmp_df):
    """Clean GMP data."""
    if gmp_df.empty:
        return gmp_df

    logger.info(f"Cleaning GMP data: {len(gmp_df)} rows")

    gmp_numeric = ['gmp_rupees', 'gmp_pct', 'issue_price']
    for col in gmp_numeric:
        if col in gmp_df.columns:
            gmp_df[col] = gmp_df[col].apply(clean_numeric)

    if 'company_name' in gmp_df.columns:
        gmp_df['company_name_clean'] = gmp_df['company_name'].apply(clean_company_name)

    return gmp_df


def fuzzy_match_name(name, candidates, threshold=0.7):
    """Simple fuzzy matching for company names."""
    name_clean = clean_company_name(name).lower()
    if not name_clean:
        return None

    best_match = None
    best_score = 0

    for candidate in candidates:
        cand_clean = clean_company_name(candidate).lower()
        if not cand_clean:
            continue

        # Exact match
        if name_clean == cand_clean:
            return candidate

        # Check if one contains the other
        if name_clean in cand_clean or cand_clean in name_clean:
            # Score based on length ratio
            score = min(len(name_clean), len(cand_clean)) / max(len(name_clean), len(cand_clean))
            if score > best_score:
                best_score = score
                best_match = candidate

        # Token overlap
        name_tokens = set(name_clean.split())
        cand_tokens = set(cand_clean.split())
        if name_tokens and cand_tokens:
            overlap = len(name_tokens & cand_tokens) / max(len(name_tokens), len(cand_tokens))
            if overlap > best_score:
                best_score = overlap
                best_match = candidate

    return best_match if best_score >= threshold else None


def merge_datasets(perf_df, sub_df, gmp_df, macro_events_df=None):
    """Merge all datasets into a master dataset."""
    logger.info("Merging datasets...")

    # Start with performance data as base
    master = perf_df.copy()

    # Merge subscription data
    if not sub_df.empty and 'company_name_clean' in sub_df.columns:
        sub_cols_to_merge = ['company_name_clean', 'total_subscription_x',
                             'qib_subscription_x', 'hni_subscription_x',
                             'retail_subscription_x']
        sub_cols_available = [c for c in sub_cols_to_merge if c in sub_df.columns]

        if len(sub_cols_available) > 1:
            sub_merge = sub_df[sub_cols_available].drop_duplicates(subset='company_name_clean')
            master = master.merge(sub_merge, on='company_name_clean', how='left', suffixes=('', '_sub'))
            logger.info(f"Merged subscription data: {sub_merge.shape}")

    # Merge GMP data
    if not gmp_df.empty and 'company_name_clean' in gmp_df.columns:
        gmp_cols = ['company_name_clean', 'gmp_rupees', 'gmp_pct']
        gmp_cols_available = [c for c in gmp_cols if c in gmp_df.columns]

        if len(gmp_cols_available) > 1:
            gmp_merge = gmp_df[gmp_cols_available].drop_duplicates(subset='company_name_clean')
            master = master.merge(gmp_merge, on='company_name_clean', how='left', suffixes=('', '_gmp'))
            master['gmp_available'] = (~master.get('gmp_rupees', pd.Series(dtype=float)).isna()).astype(int)
            logger.info(f"Merged GMP data: {gmp_merge.shape}")

    # Merge macro events data
    if macro_events_df is not None and 'listing_date' in master.columns:
        master = merge_macro_events(master, macro_events_df)

    # Remove duplicate rows
    if 'company_name_clean' in master.columns and 'listing_date' in master.columns:
        master = master.drop_duplicates(subset=['company_name_clean', 'listing_date'], keep='first')

    logger.info(f"Master dataset: {master.shape}")
    return master


def merge_macro_events(master, macro_events_df):
    """Merge macro event scores into the master dataset based on listing dates."""
    logger.info("Merging macro events data...")

    macro_events_df['start_date'] = pd.to_datetime(macro_events_df['start_date'])
    macro_events_df['end_date'] = pd.to_datetime(macro_events_df['end_date'])
    macro_events_df['impact_score'] = macro_events_df['impact_score'].astype(float)

    macro_scores = []
    macro_names = []
    macro_categories = []
    macro_sentiments = []

    for _, row in master.iterrows():
        listing_date = pd.to_datetime(row.get('listing_date'), errors='coerce')
        if pd.isna(listing_date):
            macro_scores.append(0)
            macro_names.append('None')
            macro_categories.append('Normal')
            macro_sentiments.append('Neutral')
            continue

        # Find active events on this listing date
        active = macro_events_df[
            (macro_events_df['start_date'] <= listing_date) &
            (macro_events_df['end_date'] >= listing_date)
        ]

        if not active.empty:
            # Use the most impactful active event
            most_impactful = active.loc[active['impact_score'].abs().idxmax()]
            macro_scores.append(most_impactful['impact_score'])
            macro_names.append(most_impactful['event_name'])
            macro_categories.append(most_impactful['category'])
            macro_sentiments.append(most_impactful.get('market_sentiment', 'Unknown'))
        else:
            # Check for recent events (within last 30 days)
            recent = macro_events_df[
                (macro_events_df['end_date'] >= listing_date - pd.Timedelta(days=30)) &
                (macro_events_df['end_date'] < listing_date)
            ]
            if not recent.empty:
                most_recent = recent.loc[recent['end_date'].idxmax()]
                # Decay the score based on how many days ago
                days_ago = (listing_date - most_recent['end_date']).days
                decayed_score = most_recent['impact_score'] * (1 - days_ago / 30)
                macro_scores.append(round(decayed_score, 2))
                macro_names.append(f"Post-{most_recent['event_name']}")
                macro_categories.append(most_recent['category'])
                macro_sentiments.append('Recovering' if most_recent['impact_score'] < 0 else 'Cooling')
            else:
                macro_scores.append(0)
                macro_names.append('None')
                macro_categories.append('Normal')
                macro_sentiments.append('Neutral')

    master['macro_event_score'] = macro_scores
    master['macro_event_name'] = macro_names
    master['macro_event_category'] = macro_categories
    master['macro_market_sentiment'] = macro_sentiments

    return master


def run_cleaner(data_dir='data'):
    """Main entry point — load raw data, clean, merge, save."""
    raw_dir = os.path.join(data_dir, 'raw')
    processed_dir = os.path.join(data_dir, 'processed')
    os.makedirs(processed_dir, exist_ok=True)

    # Load raw datasets
    perf_df = pd.DataFrame()
    sub_df = pd.DataFrame()
    gmp_df = pd.DataFrame()
    macro_df = pd.DataFrame()

    perf_path = os.path.join(raw_dir, 'chittorgarh_performance.csv')
    if os.path.exists(perf_path):
        perf_df = pd.read_csv(perf_path)
        perf_df = clean_performance_data(perf_df)
        logger.info(f"Loaded performance data: {perf_df.shape}")

    sub_path = os.path.join(raw_dir, 'chittorgarh_subscription.csv')
    if os.path.exists(sub_path):
        sub_df = pd.read_csv(sub_path)
        sub_df = clean_subscription_data(sub_df)
        logger.info(f"Loaded subscription data: {sub_df.shape}")

    gmp_path = os.path.join(raw_dir, 'gmp_data.csv')
    if os.path.exists(gmp_path):
        gmp_df = pd.read_csv(gmp_path)
        gmp_df = clean_gmp_data(gmp_df)
        logger.info(f"Loaded GMP data: {gmp_df.shape}")

    macro_path = os.path.join(data_dir, 'macro_events.csv')
    if os.path.exists(macro_path):
        macro_df = pd.read_csv(macro_path)
        logger.info(f"Loaded macro events: {macro_df.shape}")

    # Merge everything
    if not perf_df.empty:
        master = merge_datasets(perf_df, sub_df, gmp_df, macro_df)
        master_path = os.path.join(processed_dir, 'ipo_master_dataset.csv')
        master.to_csv(master_path, index=False)
        logger.info(f"Saved master dataset: {master.shape} to {master_path}")
        return master
    else:
        logger.warning("No performance data found. Cannot build master dataset.")
        return pd.DataFrame()


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(base_dir, 'data')
    run_cleaner(data_dir)
