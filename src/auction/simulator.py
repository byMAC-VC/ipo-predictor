"""
Auction Simulator
Compares Dutch Auction vs French Auction (Book Building) for Indian IPOs.
Answers: which mechanism would have raised more money? Which produces fairer listing prices?
"""

import os
import logging

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def simulate_demand_curve(issue_price, total_subscription_x, issue_size_cr,
                           qib_sub=None, hni_sub=None, retail_sub=None):
    """
    Generate a synthetic demand curve from subscription data.
    Assumes demand decreases as price increases above issue price.
    """
    # Total demand in ₹ crores
    total_demand = issue_size_cr * total_subscription_x

    # Price points (from 50% below to 100% above issue price)
    prices = np.linspace(issue_price * 0.5, issue_price * 2.0, 100)

    # Demand curve: exponential decay from max demand
    # At issue price, demand = total_subscription_x * issue_size
    # Elasticity varies by investor type
    qib_sub = qib_sub or total_subscription_x * 0.6
    hni_sub = hni_sub or total_subscription_x * 0.3
    retail_sub = retail_sub or total_subscription_x * 0.1

    # QIB demand curve (less price sensitive)
    qib_demand = qib_sub * issue_size_cr * 0.5 * np.exp(-0.5 * (prices - issue_price) / issue_price)

    # HNI demand curve (moderate sensitivity)
    hni_demand = hni_sub * issue_size_cr * 0.15 * np.exp(-1.0 * (prices - issue_price) / issue_price)

    # Retail demand curve (most price sensitive)
    retail_demand = retail_sub * issue_size_cr * 0.35 * np.exp(-2.0 * (prices - issue_price) / issue_price)

    total_demand_curve = qib_demand + hni_demand + retail_demand

    return pd.DataFrame({
        'price': prices,
        'qib_demand': qib_demand,
        'hni_demand': hni_demand,
        'retail_demand': retail_demand,
        'total_demand': total_demand_curve
    })


def dutch_auction(demand_curve, issue_size_cr):
    """
    Dutch (Uniform Price) Auction:
    All successful bidders pay the SAME price (clearing price).
    Price starts high and comes down until demand = supply.
    """
    # Find clearing price where cumulative demand = supply
    dc = demand_curve.sort_values('price', ascending=False).copy()
    dc['cumulative_demand_cr'] = dc['total_demand'].cumsum() * (dc['price'].diff().abs().fillna(0).mean() / dc['price'].mean())

    # Actually find where total demand at each price >= issue size
    for _, row in demand_curve.sort_values('price', ascending=False).iterrows():
        if row['total_demand'] >= issue_size_cr:
            clearing_price = row['price']
            break
    else:
        clearing_price = demand_curve['price'].min()

    # All bidders above clearing price get shares at clearing price
    winners = demand_curve[demand_curve['price'] >= clearing_price]
    total_raised = issue_size_cr * clearing_price  # Everyone pays same price

    return {
        'mechanism': 'Dutch Auction (Uniform Price)',
        'clearing_price': round(clearing_price, 2),
        'total_raised_cr': round(total_raised, 2),
        'num_price_levels': len(winners),
        'description': 'All investors pay the same clearing price'
    }


def french_auction(demand_curve, issue_size_cr, issue_price):
    """
    French (Book Building / Discriminatory) Auction:
    This is what India actually uses. Issue price is set by the issuer
    within a price band, and all investors pay that price.
    """
    total_raised = issue_size_cr * issue_price

    return {
        'mechanism': 'French Auction (Book Building)',
        'clearing_price': round(issue_price, 2),
        'total_raised_cr': round(total_raised, 2),
        'price_band_used': True,
        'description': 'Issuer sets price; all investors pay issue price'
    }


def compare_auctions(issue_price, total_subscription_x, issue_size_cr,
                      listing_close_price=None, qib_sub=None, hni_sub=None, retail_sub=None):
    """
    Compare Dutch vs French auction for a specific IPO.
    Returns analysis of which would have been better for issuer and investors.
    """
    # Generate demand curve
    demand_curve = simulate_demand_curve(
        issue_price, total_subscription_x, issue_size_cr,
        qib_sub, hni_sub, retail_sub
    )

    # Run both auctions
    dutch = dutch_auction(demand_curve, issue_size_cr)
    french = french_auction(demand_curve, issue_size_cr, issue_price)

    # Analysis
    price_diff = dutch['clearing_price'] - french['clearing_price']
    revenue_diff = dutch['total_raised_cr'] - french['total_raised_cr']

    issuer_advantage = 'Dutch' if revenue_diff > 0 else 'French'
    investor_advantage = 'French' if revenue_diff > 0 else 'Dutch'

    # Listing fairness (if listing price is available)
    fairness = {}
    if listing_close_price:
        dutch_listing_return = (listing_close_price - dutch['clearing_price']) / dutch['clearing_price'] * 100
        french_listing_return = (listing_close_price - french['clearing_price']) / french['clearing_price'] * 100

        fairness = {
            'dutch_listing_return_pct': round(dutch_listing_return, 2),
            'french_listing_return_pct': round(french_listing_return, 2),
            'fairer_mechanism': 'Dutch' if abs(dutch_listing_return) < abs(french_listing_return) else 'French',
            'explanation': (
                f"Dutch auction would have produced {abs(dutch_listing_return):.1f}% listing return "
                f"vs {abs(french_listing_return):.1f}% with book building. "
                f"{'Dutch' if abs(dutch_listing_return) < abs(french_listing_return) else 'French'} "
                f"is closer to fair value (0% return = perfectly priced)."
            )
        }

    return {
        'dutch_auction': dutch,
        'french_auction': french,
        'comparison': {
            'price_difference': round(price_diff, 2),
            'revenue_difference_cr': round(revenue_diff, 2),
            'issuer_advantage': issuer_advantage,
            'investor_advantage': investor_advantage,
        },
        'fairness': fairness,
        'demand_curve': demand_curve,
    }


def backtest_auctions(ipo_df):
    """
    Run auction comparison for all historical IPOs.
    Returns summary statistics.
    """
    logger.info(f"Running auction backtest on {len(ipo_df)} IPOs...")

    results = []
    for _, row in ipo_df.iterrows():
        issue_price = row.get('issue_price')
        total_sub = row.get('total_subscription_x')
        issue_size = row.get('issue_size_cr')
        listing_price = row.get('listing_close_price')

        if pd.isna(issue_price) or pd.isna(total_sub) or pd.isna(issue_size):
            continue

        comparison = compare_auctions(
            issue_price, total_sub, issue_size,
            listing_price,
            row.get('qib_subscription_x'),
            row.get('hni_subscription_x'),
            row.get('retail_subscription_x')
        )

        results.append({
            'company_name': row.get('company_name', 'Unknown'),
            'issue_price': issue_price,
            'listing_price': listing_price,
            'total_subscription_x': total_sub,
            'dutch_price': comparison['dutch_auction']['clearing_price'],
            'french_price': comparison['french_auction']['clearing_price'],
            'dutch_revenue_cr': comparison['dutch_auction']['total_raised_cr'],
            'french_revenue_cr': comparison['french_auction']['total_raised_cr'],
            'revenue_diff_cr': comparison['comparison']['revenue_difference_cr'],
            'issuer_advantage': comparison['comparison']['issuer_advantage'],
            'dutch_listing_return': comparison['fairness'].get('dutch_listing_return_pct'),
            'french_listing_return': comparison['fairness'].get('french_listing_return_pct'),
            'fairer_mechanism': comparison['fairness'].get('fairer_mechanism'),
        })

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        # Summary statistics
        summary = {
            'total_ipos_analyzed': len(results_df),
            'dutch_better_for_issuer_pct': round(
                (results_df['issuer_advantage'] == 'Dutch').mean() * 100, 1
            ),
            'french_better_for_issuer_pct': round(
                (results_df['issuer_advantage'] == 'French').mean() * 100, 1
            ),
            'avg_revenue_difference_cr': round(results_df['revenue_diff_cr'].mean(), 2),
            'dutch_fairer_pct': round(
                (results_df['fairer_mechanism'] == 'Dutch').mean() * 100, 1
            ),
            'avg_dutch_listing_return': round(results_df['dutch_listing_return'].mean(), 2),
            'avg_french_listing_return': round(results_df['french_listing_return'].mean(), 2),
        }
        logger.info(f"Auction Backtest Summary:")
        for k, v in summary.items():
            logger.info(f"  {k}: {v}")
    else:
        summary = {}

    return results_df, summary


if __name__ == '__main__':
    # Example usage
    result = compare_auctions(
        issue_price=500,
        total_subscription_x=15.0,
        issue_size_cr=1000,
        listing_close_price=650,
        qib_sub=25, hni_sub=30, retail_sub=5
    )
    print(f"Dutch clearing price: ₹{result['dutch_auction']['clearing_price']}")
    print(f"French price: ₹{result['french_auction']['clearing_price']}")
    print(f"Issuer advantage: {result['comparison']['issuer_advantage']}")
