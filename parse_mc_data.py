"""Parse MoneyControl scraped data and merge with verified IPOs."""
import requests, pandas as pd, numpy as np, os, re, time
from bs4 import BeautifulSoup
from datetime import datetime

HEADERS = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36'}
BASE = os.path.dirname(os.path.abspath(__file__))

def clean_num(val):
    if not val or val in ['-','--','NA','N/A','—','']: return np.nan
    val = re.sub(r'[,\s₹%xX×]', '', str(val))
    if 'to' in val:
        parts = val.split('to')
        try: return float(parts[-1].strip())
        except: return np.nan
    try: return float(val)
    except: return np.nan

def parse_date(date_str):
    if not date_str or date_str in ['-','--','NA','N/A','']: return None
    try:
        # e.g. "15 May 26" or "15 May 2024"
        if len(date_str.split()[-1]) == 2:
            return pd.to_datetime(date_str, format='%d %b %y', errors='coerce')
        else:
            return pd.to_datetime(date_str, errors='coerce')
    except:
        return None

def scrape_mc_year(year):
    """Scrape mainboard IPO data from MoneyControl for a given year."""
    url = f"https://www.moneycontrol.com/ipo/ipo-historic-table?year={year}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        soup = BeautifulSoup(r.text, 'html.parser')
        tables = soup.find_all('table')
        ipos = []
        for table in tables:
            headers = [th.get_text(strip=True).lower() for th in table.find_all('th')]
            if not any('company' in h for h in headers):
                continue
            for row in table.find_all('tr')[1:]:
                cols = [td.get_text(strip=True) for td in row.find_all('td')]
                if len(cols) >= 11:
                    name = cols[0].replace(' IPO', '').strip()
                    issue_type = cols[1].lower()
                    if 'sme' in issue_type: continue  # Skip SME
                    if not name or len(name) < 3: continue
                    
                    listing_date = parse_date(cols[2])
                    if listing_date is None or pd.isna(listing_date):
                        # fallback
                        listing_date = pd.to_datetime(f"{year}-06-15")

                    ipo = {
                        'company_name': name,
                        'listing_date': listing_date,
                        'issue_price': clean_num(cols[3]),
                        'total_subscription_x': clean_num(cols[4]),
                        'listing_open_price': clean_num(cols[5]),
                        'listing_close_price': clean_num(cols[6]),
                        'listing_gain_pct': clean_num(cols[7]),
                        'issue_size_cr': clean_num(cols[10]),
                        'year': year,
                        'data_source': 'moneycontrol'
                    }
                    if ipo['issue_price'] and ipo['issue_price'] > 0:
                        ipos.append(ipo)
        return ipos
    except Exception as e:
        print(f"  {year}: {e}")
        return []

if __name__ == '__main__':
    print("Scraping MoneyControl...")
    all_mc = []
    for year in range(2014, 2027):
        ipos = scrape_mc_year(year)
        all_mc.extend(ipos)
        print(f"  {year}: {len(ipos)} Mainboard IPOs parsed")
        time.sleep(0.5)
    
    mc_df = pd.DataFrame(all_mc) if all_mc else pd.DataFrame()
    print(f"\nMoneyControl parsed: {len(mc_df)} Mainboard IPOs")
    
    # Load verified real data
    master_path = os.path.join(BASE, 'data', 'processed', 'ipo_master_dataset.csv')
    verified = pd.read_csv(master_path)
    verified['listing_date'] = pd.to_datetime(verified['listing_date'], errors='coerce')
    print(f"Existing Verified: {len(verified)} IPOs")
    
    if len(mc_df) > 0:
        def norm(n):
            return re.sub(r'\s*(ltd|limited|inc|corp|pvt|private|technologies|tech)\.*\s*$', '', 
                         str(n).lower().strip(), flags=re.IGNORECASE).strip()
        
        verified['_key'] = verified['company_name'].apply(norm)
        mc_df['_key'] = mc_df['company_name'].apply(norm)
        
        existing_keys = set(verified['_key'].tolist())
        new_mc = mc_df[~mc_df['_key'].isin(existing_keys)].copy()
        new_mc = new_mc.drop(columns='_key')
        
        if len(new_mc) > 0:
            new_mc['sector'] = 'General'
            new_mc['qib_subscription_x'] = np.nan
            new_mc['hni_subscription_x'] = np.nan
            new_mc['retail_subscription_x'] = np.nan
            new_mc['gmp_rupees'] = None
            
            # Recalculate listing gain if missing but we have close and issue price
            mask = new_mc['listing_gain_pct'].isna() & new_mc['listing_close_price'].notna() & new_mc['issue_price'].notna()
            new_mc.loc[mask, 'listing_gain_pct'] = ((new_mc.loc[mask, 'listing_close_price'] - new_mc.loc[mask, 'issue_price']) / new_mc.loc[mask, 'issue_price'] * 100).round(2)
            
            verified = verified.drop(columns='_key')
            combined = pd.concat([verified, new_mc], ignore_index=True)
            combined['listing_date'] = pd.to_datetime(combined['listing_date'], errors='coerce')
            combined = combined.sort_values('listing_date').reset_index(drop=True)
            
            combined.to_csv(master_path, index=False)
            print(f"\n=== Combined dataset: {len(combined)} IPOs ({len(verified)} verified + {len(new_mc)} from MC) ===")
        else:
            print("\nNo new IPOs from MoneyControl (all already in verified set)")
    else:
        print("\nNo MC data parsed - keeping verified-only dataset")
