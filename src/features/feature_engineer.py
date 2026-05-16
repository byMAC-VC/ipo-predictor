"""
Feature Engineer
Builds the complete feature matrix for IPO listing day prediction.
25+ features across subscription, pricing, market conditions, macro events, and temporal patterns.
Uses peer comparison approach similar to coefficient analysis in aerospace engineering.
"""

import os
import logging

import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def build_subscription_features(df):
    """Build subscription-based features."""
    features = df.copy()

    sub_cols = ['total_subscription_x', 'qib_subscription_x',
                'hni_subscription_x', 'retail_subscription_x']

    for col in sub_cols:
        if col in features.columns:
            features[col] = pd.to_numeric(features[col], errors='coerce')
            # Log transform for highly skewed subscription data
            features[f'{col}_log'] = np.log1p(features[col].clip(lower=0))

    # Ratio features — institutional vs retail demand signals
    if 'qib_subscription_x' in features.columns and 'retail_subscription_x' in features.columns:
        features['qib_to_retail_ratio'] = (
            features['qib_subscription_x'] /
            features['retail_subscription_x'].replace(0, np.nan)
        ).round(4)

        features['hni_to_retail_ratio'] = (
            features.get('hni_subscription_x', 0) /
            features['retail_subscription_x'].replace(0, np.nan)
        ).round(4)

        # Institutional demand strength
        features['institutional_demand'] = (
            features['qib_subscription_x'].fillna(0) +
            features.get('hni_subscription_x', pd.Series(0, index=features.index)).fillna(0)
        )

    # Subscription imbalance — when QIB is much higher than retail, it's a strong signal
    if 'qib_subscription_x' in features.columns and 'total_subscription_x' in features.columns:
        features['qib_share_of_total'] = (
            features['qib_subscription_x'] /
            features['total_subscription_x'].replace(0, np.nan)
        ).round(4)

    return features


def build_pricing_features(df):
    """Build pricing and valuation features — peer comparison approach."""
    features = df.copy()

    # Issue price features
    if 'issue_price' in features.columns:
        features['issue_price'] = pd.to_numeric(features['issue_price'], errors='coerce')
        features['issue_price_log'] = np.log1p(features['issue_price'].clip(lower=0))

        # Price bucket (like categorizing lift coefficient ranges in aerospace)
        features['price_bucket'] = pd.cut(
            features['issue_price'],
            bins=[0, 100, 250, 500, 1000, 2000, float('inf')],
            labels=['micro', 'small', 'medium', 'large', 'premium', 'ultra_premium']
        )

    # Issue size features
    if 'issue_size_cr' in features.columns:
        features['issue_size_cr'] = pd.to_numeric(features['issue_size_cr'], errors='coerce')
        features['issue_size_log'] = np.log1p(features['issue_size_cr'].clip(lower=0))

        # Size category
        features['size_category'] = pd.cut(
            features['issue_size_cr'],
            bins=[0, 100, 500, 2000, 10000, float('inf')],
            labels=['tiny', 'small', 'medium', 'large', 'mega']
        )

    # Lot size
    if 'lot_size' in features.columns:
        features['lot_size'] = pd.to_numeric(features['lot_size'], errors='coerce')
        features['min_investment'] = features['issue_price'] * features['lot_size']

    # GMP features (strongest predictor)
    if 'gmp_rupees' in features.columns:
        features['gmp_rupees'] = pd.to_numeric(features['gmp_rupees'], errors='coerce')
        features['gmp_pct_calc'] = (
            features['gmp_rupees'] /
            features['issue_price'].replace(0, np.nan) * 100
        ).round(2)

        if 'gmp_available' not in features.columns:
            features['gmp_available'] = (~features['gmp_rupees'].isna()).astype(int)

    # Peer comparison — sector-based pricing coefficient
    # Similar to comparing Cd (drag coefficient) across aircraft types
    if 'sector' in features.columns and 'issue_price' in features.columns:
        sector_stats = features.groupby('sector')['issue_price'].agg(['mean', 'median', 'std'])
        sector_stats.columns = ['sector_avg_price', 'sector_median_price', 'sector_std_price']
        features = features.merge(sector_stats, left_on='sector', right_index=True, how='left')

        # Price deviation from sector average (peer comparison coefficient)
        features['price_vs_sector_avg'] = (
            (features['issue_price'] - features['sector_avg_price']) /
            features['sector_avg_price'].replace(0, np.nan) * 100
        ).round(2)

        features['price_vs_sector_median'] = (
            (features['issue_price'] - features['sector_median_price']) /
            features['sector_median_price'].replace(0, np.nan) * 100
        ).round(2)

    return features


def build_market_features(df):
    """Build market condition features."""
    features = df.copy()

    # Market momentum features (already computed by market_data_fetcher)
    momentum_cols = [c for c in features.columns if '_return' in c or '_volatility' in c]
    for col in momentum_cols:
        features[col] = pd.to_numeric(features[col], errors='coerce')

    # India VIX level (fear gauge)
    if 'india_vix_level' in features.columns:
        features['india_vix_level'] = pd.to_numeric(features['india_vix_level'], errors='coerce')
        features['high_vix'] = (features['india_vix_level'] > 20).astype(int)
        features['extreme_vix'] = (features['india_vix_level'] > 30).astype(int)

    # Market regime classification
    if 'nifty50_30d_return' in features.columns:
        conditions = [
            features['nifty50_30d_return'] > 5,
            features['nifty50_30d_return'] < -5,
        ]
        choices = ['bull', 'bear']
        features['market_regime'] = np.select(conditions, choices, default='neutral')

    return features


def build_temporal_features(df):
    """Build time-based features."""
    features = df.copy()

    if 'listing_date' in features.columns:
        features['listing_date'] = pd.to_datetime(features['listing_date'], errors='coerce')

        features['listing_month'] = features['listing_date'].dt.month
        features['listing_quarter'] = features['listing_date'].dt.quarter
        features['listing_year'] = features['listing_date'].dt.year
        features['listing_day_of_week'] = features['listing_date'].dt.dayofweek
        features['listing_week_of_year'] = features['listing_date'].dt.isocalendar().week.astype(int)

        # Is it Jan (new year euphoria) or March (year-end tax selling)?
        features['is_jan'] = (features['listing_month'] == 1).astype(int)
        features['is_march'] = (features['listing_month'] == 3).astype(int)

        # Sort by date for sequential features
        features = features.sort_values('listing_date').reset_index(drop=True)

        # Days since last IPO listing (clustering effect)
        features['days_since_last_ipo'] = features['listing_date'].diff().dt.days

        # Count of IPOs in rolling 30-day window
        features['ipo_volume_30d'] = features.rolling(
            window='30D', on='listing_date'
        ).count().iloc[:, 0].values if len(features) > 1 else 1

        # IPO wave detection — many IPOs in short period dampens returns
        features['ipo_volume_7d'] = features['listing_date'].apply(
            lambda x: ((features['listing_date'] >= x - pd.Timedelta(days=7)) &
                       (features['listing_date'] <= x)).sum()
        )

    return features


def build_macro_features(df):
    """Build macro event and geopolitical features."""
    features = df.copy()

    if 'macro_event_score' in features.columns:
        features['macro_event_score'] = pd.to_numeric(features['macro_event_score'], errors='coerce').fillna(0)

        # Binary flags
        features['negative_macro'] = (features['macro_event_score'] < -1).astype(int)
        features['positive_macro'] = (features['macro_event_score'] > 1).astype(int)
        features['crisis_period'] = (features['macro_event_score'] <= -2).astype(int)
        features['euphoria_period'] = (features['macro_event_score'] >= 2).astype(int)

    if 'macro_event_category' in features.columns:
        features['is_pandemic_related'] = features['macro_event_category'].str.contains(
            'Pandemic|COVID', case=False, na=False
        ).astype(int)
        features['is_geopolitical'] = features['macro_event_category'].str.contains(
            'Geopolitical|Political', case=False, na=False
        ).astype(int)
        features['is_financial_crisis'] = features['macro_event_category'].str.contains(
            'Financial|Crisis', case=False, na=False
        ).astype(int)

    return features


def build_lead_manager_features(df):
    """Build lead manager track record features."""
    features = df.copy()

    if 'lead_manager' not in features.columns:
        return features

    # Sort by date first
    if 'listing_date' in features.columns:
        features = features.sort_values('listing_date').reset_index(drop=True)

    # Calculate lead manager's historical track record (expanding window — no future leakage)
    lm_stats = []
    for idx in range(len(features)):
        lm = features.loc[idx, 'lead_manager']
        if pd.isna(lm):
            lm_stats.append({
                'lm_avg_return': np.nan,
                'lm_success_rate': np.nan,
                'lm_ipo_count': 0
            })
            continue

        # Only look at past IPOs by this lead manager
        past = features.loc[:idx-1]
        past_lm = past[past['lead_manager'] == lm]

        if len(past_lm) > 0 and 'listing_gain_pct' in past_lm.columns:
            lm_stats.append({
                'lm_avg_return': past_lm['listing_gain_pct'].mean(),
                'lm_success_rate': (past_lm['listing_gain_pct'] > 0).mean(),
                'lm_ipo_count': len(past_lm)
            })
        else:
            lm_stats.append({
                'lm_avg_return': np.nan,
                'lm_success_rate': np.nan,
                'lm_ipo_count': 0
            })

    lm_df = pd.DataFrame(lm_stats)
    for col in lm_df.columns:
        features[col] = lm_df[col].values

    return features


def build_peer_comparison_features(df):
    """
    Build peer comparison features — the "coefficient" approach.
    Like comparing aerodynamic coefficients across aircraft designs,
    we compare financial metrics across companies in the same sector.
    """
    features = df.copy()

    if 'sector' not in features.columns or 'listing_date' not in features.columns:
        return features

    features = features.sort_values('listing_date').reset_index(drop=True)

    # For each IPO, compute how it compares to recent IPOs in the same sector
    peer_features = []
    for idx in range(len(features)):
        sector = features.loc[idx, 'sector']
        listing_date = features.loc[idx, 'listing_date']

        if pd.isna(sector) or pd.isna(listing_date):
            peer_features.append({})
            continue

        # Look at past IPOs in same sector (last 2 years)
        past = features.loc[:idx-1]
        past_sector = past[
            (past['sector'] == sector) &
            (past['listing_date'] >= listing_date - pd.Timedelta(days=730))
        ]

        pf = {}
        if len(past_sector) > 0:
            if 'listing_gain_pct' in past_sector.columns:
                pf['sector_avg_listing_return'] = past_sector['listing_gain_pct'].mean()
                pf['sector_median_listing_return'] = past_sector['listing_gain_pct'].median()
                pf['sector_positive_listing_rate'] = (past_sector['listing_gain_pct'] > 0).mean()

            if 'issue_size_cr' in past_sector.columns:
                pf['sector_avg_issue_size'] = past_sector['issue_size_cr'].mean()

            if 'total_subscription_x' in past_sector.columns:
                pf['sector_avg_subscription'] = past_sector['total_subscription_x'].mean()

            pf['sector_recent_ipo_count'] = len(past_sector)
        else:
            pf['sector_avg_listing_return'] = np.nan
            pf['sector_median_listing_return'] = np.nan
            pf['sector_positive_listing_rate'] = np.nan
            pf['sector_avg_issue_size'] = np.nan
            pf['sector_avg_subscription'] = np.nan
            pf['sector_recent_ipo_count'] = 0

        peer_features.append(pf)

    peer_df = pd.DataFrame(peer_features)
    for col in peer_df.columns:
        features[col] = peer_df[col].values

    return features


def build_dimensionless_features(df):
    """
    Build non-dimensional / normalized features for scale-invariant prediction.
    These ratios make the model robust across different price ranges and market conditions.
    """
    features = df.copy()

    # 1. GMP-to-Price Ratio (price-normalized premium signal)
    if 'gmp_rupees' in features.columns and 'issue_price' in features.columns:
        features['gmp_to_price_ratio'] = (
            features['gmp_rupees'] / features['issue_price'].replace(0, np.nan)
        ).round(4)

    # 2. Subscription Imbalance (demand skew coefficient)
    if all(c in features.columns for c in ['qib_subscription_x', 'retail_subscription_x', 'total_subscription_x']):
        features['subscription_imbalance'] = (
            (features['qib_subscription_x'].fillna(0) - features['retail_subscription_x'].fillna(0)) /
            features['total_subscription_x'].replace(0, np.nan)
        ).round(4)

    # 3. Institutional Confidence Ratio (smart money signal)
    if 'qib_subscription_x' in features.columns and 'hni_subscription_x' in features.columns:
        features['institutional_confidence'] = (
            features['qib_subscription_x'].fillna(0) /
            (features['hni_subscription_x'].fillna(0) + features['retail_subscription_x'].fillna(0)).replace(0, np.nan)
        ).round(4)

    # 4. VIX-normalized Return (risk-adjusted momentum)
    if 'nifty50_30d_return' in features.columns and 'india_vix_level' in features.columns:
        features['vix_normalized_return'] = (
            features['nifty50_30d_return'] / features['india_vix_level'].replace(0, np.nan)
        ).round(4)

    # 5. Price Elasticity Proxy
    if 'total_subscription_x' in features.columns and 'issue_price' in features.columns:
        features['price_elasticity_proxy'] = (
            np.log1p(features['total_subscription_x'].clip(lower=0)) /
            np.log1p(features['issue_price'].clip(lower=0)).replace(0, np.nan)
        ).round(4)

    # 6. Temporal Momentum (wave intensity)
    if 'ipo_volume_7d' in features.columns and 'ipo_volume_30d' in features.columns:
        features['temporal_momentum'] = (
            features['ipo_volume_7d'] / features['ipo_volume_30d'].replace(0, np.nan)
        ).round(4)

    # 7. Macro-adjusted Sentiment
    if 'nifty50_30d_return' in features.columns and 'macro_event_score' in features.columns:
        features['macro_adjusted_sentiment'] = (
            features['nifty50_30d_return'] * (1 - features['macro_event_score'].abs() / 5)
        ).round(4)

    # 8. Demand Concentration Index (Herfindahl-like)
    if all(c in features.columns for c in ['qib_subscription_x', 'hni_subscription_x', 'retail_subscription_x']):
        total = (features['qib_subscription_x'].fillna(0) +
                 features['hni_subscription_x'].fillna(0) +
                 features['retail_subscription_x'].fillna(0)).replace(0, np.nan)
        features['demand_concentration'] = (
            (features['qib_subscription_x'].fillna(0) / total) ** 2 +
            (features['hni_subscription_x'].fillna(0) / total) ** 2 +
            (features['retail_subscription_x'].fillna(0) / total) ** 2
        ).round(4)

    # 9. Size-Price Coefficient (valuation density)
    if 'issue_size_cr' in features.columns and 'issue_price' in features.columns:
        features['size_price_coefficient'] = (
            np.log1p(features['issue_size_cr'].clip(lower=0)) /
            np.log1p(features['issue_price'].clip(lower=0)).replace(0, np.nan)
        ).round(4)

    # 10. Oversubscription Momentum (log-ratio of QIB to total)
    if 'qib_subscription_x' in features.columns and 'total_subscription_x' in features.columns:
        features['qib_dominance_ratio'] = (
            np.log1p(features['qib_subscription_x'].clip(lower=0)) /
            np.log1p(features['total_subscription_x'].clip(lower=0)).replace(0, np.nan)
        ).round(4)

    logger.info(f"Added dimensionless features")
    return features


def build_all_features(master_df):
    """Build the complete feature matrix."""
    logger.info(f"Building feature matrix from {len(master_df)} rows...")

    df = master_df.copy()

    # Build features in order
    df = build_subscription_features(df)
    logger.info("  ✓ Subscription features")

    df = build_pricing_features(df)
    logger.info("  ✓ Pricing features")

    df = build_market_features(df)
    logger.info("  ✓ Market features")

    df = build_temporal_features(df)
    logger.info("  ✓ Temporal features")

    df = build_macro_features(df)
    logger.info("  ✓ Macro features")

    df = build_lead_manager_features(df)
    logger.info("  ✓ Lead manager features")

    df = build_peer_comparison_features(df)
    logger.info("  ✓ Peer comparison features")

    df = build_dimensionless_features(df)
    logger.info("  ✓ Dimensionless/normalized features")

    # Define target variable
    if 'listing_gain_pct' in df.columns:
        df['target_return_pct'] = df['listing_gain_pct']

        # Classification target
        conditions = [
            df['target_return_pct'] > 20,
            df['target_return_pct'].between(5, 20),
            df['target_return_pct'].between(-5, 5),
            df['target_return_pct'] < -5,
        ]
        choices = ['strong_gain', 'moderate_gain', 'flat', 'loss']
        df['target_category'] = np.select(conditions, choices, default='flat')

        # Binary target
        df['target_positive'] = (df['target_return_pct'] > 0).astype(int)

    logger.info(f"Feature matrix built: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def get_feature_columns(include_gmp=True):
    """Get the list of feature columns for modeling."""
    features = [
        # Subscription
        'total_subscription_x', 'qib_subscription_x', 'hni_subscription_x',
        'retail_subscription_x', 'total_subscription_x_log', 'qib_to_retail_ratio',
        'hni_to_retail_ratio', 'institutional_demand', 'qib_share_of_total',

        # Pricing
        'issue_price', 'issue_price_log', 'issue_size_cr', 'issue_size_log',
        'lot_size', 'min_investment',
        'price_vs_sector_avg', 'price_vs_sector_median',

        # Market
        'nifty50_7d_return', 'nifty50_14d_return', 'nifty50_30d_return',
        'india_vix_level', 'india_vix_30d_volatility',
        'high_vix', 'extreme_vix',

        # Temporal
        'listing_month', 'listing_quarter', 'listing_day_of_week',
        'days_since_last_ipo', 'ipo_volume_30d', 'ipo_volume_7d',
        'is_jan', 'is_march',

        # Macro
        'macro_event_score', 'negative_macro', 'positive_macro',
        'crisis_period', 'euphoria_period',
        'is_pandemic_related', 'is_geopolitical', 'is_financial_crisis',

        # Lead Manager
        'lm_avg_return', 'lm_success_rate', 'lm_ipo_count',

        # Peer Comparison
        'sector_avg_listing_return', 'sector_median_listing_return',
        'sector_positive_listing_rate', 'sector_avg_issue_size',
        'sector_avg_subscription', 'sector_recent_ipo_count',
    ]

    if include_gmp:
        features.extend(['gmp_rupees', 'gmp_pct_calc', 'gmp_available'])

    return features


def save_features(feature_df, output_dir='data/features'):
    """Save feature matrix."""
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'feature_matrix.csv')
    feature_df.to_csv(output_path, index=False)
    logger.info(f"Saved feature matrix to {output_path}")


def run_feature_engineering(data_dir='data'):
    """Main entry point."""
    processed_dir = os.path.join(data_dir, 'processed')
    master_path = os.path.join(processed_dir, 'ipo_master_dataset.csv')

    if not os.path.exists(master_path):
        logger.error(f"Master dataset not found at {master_path}. Run cleaner first.")
        return pd.DataFrame()

    master_df = pd.read_csv(master_path)
    feature_df = build_all_features(master_df)
    save_features(feature_df, os.path.join(data_dir, 'features'))

    return feature_df


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(base_dir, 'data')
    run_feature_engineering(data_dir)
