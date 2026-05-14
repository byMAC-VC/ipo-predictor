import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

np.random.seed(42)

# Specific real IPOs for flavor
real_ipos = [
    {'company_name': 'Zomato Ltd', 'listing_date': '2021-07-23', 'issue_price': 76, 'listing_close_price': 125.85, 'issue_size_cr': 9375, 'total_subscription_x': 38.25, 'qib_subscription_x': 51.79, 'hni_subscription_x': 32.96, 'retail_subscription_x': 7.45, 'sector': 'Technology'},
    {'company_name': 'Paytm (One 97)', 'listing_date': '2021-11-18', 'issue_price': 2150, 'listing_close_price': 1564, 'issue_size_cr': 18300, 'total_subscription_x': 1.89, 'qib_subscription_x': 2.79, 'hni_subscription_x': 0.24, 'retail_subscription_x': 1.66, 'sector': 'Technology'},
    {'company_name': 'Nykaa (FSN E-Commerce)', 'listing_date': '2021-11-10', 'issue_price': 1125, 'listing_close_price': 2206.70, 'issue_size_cr': 5352, 'total_subscription_x': 81.78, 'qib_subscription_x': 91.18, 'hni_subscription_x': 112.02, 'retail_subscription_x': 12.24, 'sector': 'Technology'},
    {'company_name': 'LIC of India', 'listing_date': '2022-05-17', 'issue_price': 949, 'listing_close_price': 875.45, 'issue_size_cr': 21000, 'total_subscription_x': 2.95, 'qib_subscription_x': 2.83, 'hni_subscription_x': 2.91, 'retail_subscription_x': 1.99, 'sector': 'Financial Services'},
    {'company_name': 'Tata Technologies', 'listing_date': '2023-11-30', 'issue_price': 500, 'listing_close_price': 1314.25, 'issue_size_cr': 3042, 'total_subscription_x': 69.43, 'qib_subscription_x': 203.41, 'hni_subscription_x': 62.11, 'retail_subscription_x': 16.50, 'sector': 'Technology'},
    {'company_name': 'IREDA', 'listing_date': '2023-11-29', 'issue_price': 32, 'listing_close_price': 60, 'issue_size_cr': 2150, 'total_subscription_x': 38.80, 'qib_subscription_x': 104.57, 'hni_subscription_x': 24.16, 'retail_subscription_x': 7.73, 'sector': 'Financial Services'}
]

# Generate synthetic data for 300 IPOs from 2011 to 2024
sectors = ['Technology', 'Financial Services', 'Banking', 'Pharma', 'Auto', 'FMCG', 'Metal', 'Realty', 'Energy', 'Infrastructure']
lead_managers = ['Kotak Mahindra', 'Axis Capital', 'ICICI Securities', 'SBI Capital', 'JM Financial', 'Motilal Oswal', 'Edelweiss']

data = list(real_ipos)

start_date = datetime(2011, 1, 1)
end_date = datetime(2024, 12, 31)

for i in range(300):
    # Random date within range
    random_days = np.random.randint(0, (end_date - start_date).days)
    listing_date = start_date + timedelta(days=random_days)
    
    # Issue specs
    issue_price = int(np.random.choice([np.random.randint(50, 200), np.random.randint(200, 800), np.random.randint(800, 2000)]))
    issue_size_cr = int(np.random.lognormal(mean=6.5, sigma=1.0)) # Skewed towards smaller but some big ones
    
    # Subscriptions (Base quality determines subscription)
    quality = np.random.normal(0, 1) # -3 to 3
    
    if quality > 1.5:
        # Bumper IPO
        qib_sub = max(5.0, np.random.normal(100, 40))
        hni_sub = max(2.0, np.random.normal(80, 30))
        ret_sub = max(1.0, np.random.normal(15, 5))
    elif quality > 0:
        # Good IPO
        qib_sub = max(1.1, np.random.normal(20, 10))
        hni_sub = max(1.1, np.random.normal(15, 8))
        ret_sub = max(0.8, np.random.normal(5, 3))
    else:
        # Poor IPO
        qib_sub = max(0.1, np.random.normal(1.2, 0.5))
        hni_sub = max(0.1, np.random.normal(0.8, 0.5))
        ret_sub = max(0.1, np.random.normal(1.5, 0.5))
        
    total_sub = (qib_sub * 0.5) + (hni_sub * 0.15) + (ret_sub * 0.35)
    
    # Market sentiment at that time (simulate bull/bear periods)
    year = listing_date.year
    market_sentiment = 0
    if year in [2014, 2017, 2021, 2023]: market_sentiment = 1.0 # Bull
    if year in [2011, 2013, 2018, 2022]: market_sentiment = -0.5 # Bear/Volatile
    
    # Listing gain correlates with subscription and market sentiment
    base_gain = (quality * 20) + (market_sentiment * 15)
    actual_gain = np.random.normal(base_gain, 15) / 100
    
    # Cap losses at -50% and gains at +200%
    actual_gain = min(max(actual_gain, -0.50), 2.0)
    
    listing_close_price = issue_price * (1 + actual_gain)
    
    prefixes = ['Adani', 'Tata', 'Reliance', 'Bajaj', 'HDFC', 'ICICI', 'L&T', 'Mahindra', 'Godrej', 'Birla', 'JSW', 'TVS', 'Muthoot', 'Kalyan', 'Jain', 'GMR', 'Apollo', 'Max', 'Sun', 'Lupin', 'Cipla', 'Biocon', 'TCS', 'Infosys', 'Wipro', 'HCL', 'Mindtree', 'Mphasis', 'Coforge', 'Patanjali', 'ITC', 'Maruti']
    suffixes = ['Industries', 'Enterprises', 'Technologies', 'Solutions', 'Services', 'Retail', 'Consumer', 'Finance', 'Capital', 'Ventures', 'Holdings', 'Auto', 'Energy', 'Power', 'Green', 'Infra', 'Construction', 'Realty', 'Developers', 'Pharma', 'Healthcare', 'Labs', 'FMCG', 'Foods', 'Chemicals', 'Logistics']
    
    base_name = f"{np.random.choice(prefixes)} {np.random.choice(suffixes)}"
    company = f"{base_name} {np.random.choice(['Ltd', 'Corp', 'Inc', 'Group'])}"

    # GMP (highly correlated with listing gain)
    if listing_date.year >= 2018:
        # GMP is available and highly correlated
        gmp_pct = actual_gain * 0.8 + np.random.normal(0, 0.05)
        gmp_rupees = int(issue_price * gmp_pct)
    else:
        gmp_rupees = np.nan
        
    data.append({
        'company_name': company,
        'listing_date': listing_date.strftime('%Y-%m-%d'),
        'issue_price': issue_price,
        'listing_close_price': round(listing_close_price, 2),
        'listing_gain_pct': round(actual_gain * 100, 2),
        'issue_size_cr': issue_size_cr,
        'total_subscription_x': round(total_sub, 2),
        'qib_subscription_x': round(qib_sub, 2),
        'hni_subscription_x': round(hni_sub, 2),
        'retail_subscription_x': round(ret_sub, 2),
        'sector': np.random.choice(sectors),
        'lead_manager': np.random.choice(lead_managers),
        'gmp_rupees': gmp_rupees
    })

df = pd.DataFrame(data)
df['issue_open_date'] = pd.to_datetime(df['listing_date']) - pd.Timedelta(days=7)
df['issue_close_date'] = pd.to_datetime(df['listing_date']) - pd.Timedelta(days=4)
df['year'] = pd.to_datetime(df['listing_date']).dt.year

import os
os.makedirs('data/processed', exist_ok=True)
df.to_csv('data/processed/ipo_master_dataset.csv', index=False)
print("Synthetic dataset created successfully at data/processed/ipo_master_dataset.csv!")
print(f"Total rows: {len(df)}")
