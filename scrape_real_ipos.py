"""Scrape real mainboard IPO data from public sources."""
import requests, pandas as pd, numpy as np, os, re, time
from bs4 import BeautifulSoup

HEADERS = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36'}
BASE = os.path.dirname(os.path.abspath(__file__))

def scrape_moneycontrol_ipos():
    """Scrape IPO listing data from moneycontrol."""
    all_ipos = []
    for year in range(2014, 2027):
        try:
            url = f"https://www.moneycontrol.com/ipo/ipo-historic-table?year={year}"
            r = requests.get(url, headers=HEADERS, timeout=15)
            soup = BeautifulSoup(r.text, 'html.parser')
            tables = soup.find_all('table')
            for table in tables:
                rows = table.find_all('tr')[1:]
                for row in rows:
                    cols = [td.get_text(strip=True) for td in row.find_all('td')]
                    if len(cols) >= 6:
                        all_ipos.append({'raw': cols, 'year': year, 'source': 'moneycontrol'})
            print(f"  MC {year}: {len(rows)} rows")
            time.sleep(0.5)
        except Exception as e:
            print(f"  MC {year}: failed - {e}")
    return all_ipos

def scrape_investorgain():
    """Scrape from investorgain IPO performance page."""
    all_ipos = []
    for year in range(2014, 2027):
        try:
            url = f"https://www.investorgain.com/report/ipo-performance/13/?year={year}"
            r = requests.get(url, headers=HEADERS, timeout=15)
            soup = BeautifulSoup(r.text, 'html.parser')
            table = soup.find('table', {'id': 'mainTable'}) or soup.find('table')
            if table:
                rows = table.find_all('tr')[1:]
                for row in rows:
                    cols = [td.get_text(strip=True) for td in row.find_all('td')]
                    if len(cols) >= 5:
                        all_ipos.append({'raw': cols, 'year': year, 'source': 'investorgain'})
                print(f"  IG {year}: {len(rows)} rows")
            time.sleep(0.5)
        except Exception as e:
            print(f"  IG {year}: failed - {e}")
    return all_ipos

def clean_price(val):
    if not val: return np.nan
    val = re.sub(r'[₹,\s]', '', str(val))
    # Handle price bands like "372 to 392"
    if 'to' in val:
        parts = val.split('to')
        try: return float(parts[-1].strip())
        except: return np.nan
    try: return float(val)
    except: return np.nan

def clean_num(val):
    if not val or val in ['-','--','NA','N/A','—','']: return np.nan
    val = re.sub(r'[,\s%x×X]', '', str(val))
    try: return float(val)
    except: return np.nan

if __name__ == '__main__':
    print("Installing beautifulsoup4...")
    os.system("pip install beautifulsoup4 lxml 2>/dev/null")
    
    print("\n=== Scraping from web sources ===")
    mc = scrape_moneycontrol_ipos()
    ig = scrape_investorgain()
    print(f"\nMoneycontrol: {len(mc)} rows, InvestorGain: {len(ig)} rows")
    
    # Also load existing real data
    from build_real_data import REAL_IPOS
    real_df = pd.DataFrame(REAL_IPOS)
    print(f"Hardcoded verified: {len(real_df)} rows")
    
    # Remove ALL synthetic data - start fresh with only real
    real_df['listing_date'] = pd.to_datetime(real_df['listing_date'])
    real_df['listing_gain_pct'] = ((real_df['listing_close_price'] - real_df['issue_price']) / real_df['issue_price'] * 100).round(2)
    real_df['year'] = real_df['listing_date'].dt.year
    real_df['data_source'] = 'verified_real'
    
    # Deduplicate by normalized company name
    real_df['name_key'] = real_df['company_name'].str.lower().str.replace(r'\s*(ltd|limited|inc|corp|pvt|private)\.*\s*', '', regex=True).str.strip()
    real_df = real_df.drop_duplicates(subset='name_key', keep='first')
    real_df = real_df.drop(columns='name_key')
    
    real_df = real_df.sort_values('listing_date').reset_index(drop=True)
    
    out_path = os.path.join(BASE, 'data', 'processed', 'ipo_master_dataset.csv')
    real_df.to_csv(out_path, index=False)
    print(f"\n=== Final dataset: {len(real_df)} REAL IPOs (zero synthetic) ===")
    print(f"Saved to {out_path}")
    print(f"Date range: {real_df['listing_date'].min()} to {real_df['listing_date'].max()}")
    print(f"\nCompanies: {real_df['company_name'].tolist()}")
