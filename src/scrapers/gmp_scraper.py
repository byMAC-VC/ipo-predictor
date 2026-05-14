"""
Grey Market Premium (GMP) Scraper
Scrapes GMP data from InvestorGain.com for IPO listing prediction.
GMP is the strongest single predictor of listing day returns.
"""

import asyncio
import os
import re
import logging

import pandas as pd
from playwright.async_api import async_playwright

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

GMP_URLS = {
    'mainboard_current': 'https://www.investorgain.com/report/live-ipo-gmp/331/ipo/',
    'mainboard_past': 'https://www.investorgain.com/report/ipo-grey-market-premium-latest-mainboard-ipo/331/all/',
}


def clean_gmp_value(val):
    """Clean GMP value string."""
    if pd.isna(val) or val is None:
        return None
    val = str(val).strip()
    if val in ['-', '--', 'NA', 'N/A', '', '—', '0']:
        return 0.0
    val = val.replace('₹', '').replace(',', '').replace('+', '').replace('*', '').strip()
    # Handle negative values with parentheses
    if '(' in val and ')' in val:
        val = '-' + val.replace('(', '').replace(')', '')
    try:
        return float(val)
    except ValueError:
        return None


async def scrape_gmp_data():
    """Scrape GMP data from InvestorGain.com."""
    all_data = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent='Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            viewport={'width': 1920, 'height': 1080}
        )
        page = await context.new_page()

        for source_name, url in GMP_URLS.items():
            try:
                logger.info(f"Scraping GMP data from {source_name}: {url}")
                await page.goto(url, wait_until='networkidle', timeout=30000)
                await page.wait_for_timeout(3000)

                # Find the main data table
                tables = await page.query_selector_all('table')
                best_table = None
                max_rows = 0

                for table in tables:
                    rows = await table.query_selector_all('tr')
                    if len(rows) > max_rows:
                        max_rows = len(rows)
                        best_table = table

                if not best_table or max_rows < 2:
                    logger.warning(f"No valid table found on {url}")
                    continue

                # Extract headers
                header_row = await best_table.query_selector('thead tr')
                if not header_row:
                    rows = await best_table.query_selector_all('tr')
                    header_row = rows[0] if rows else None

                headers = []
                if header_row:
                    cells = await header_row.query_selector_all('th, td')
                    for cell in cells:
                        text = await cell.inner_text()
                        headers.append(text.strip())

                # Extract data
                body = await best_table.query_selector('tbody')
                if body:
                    rows = await body.query_selector_all('tr')
                else:
                    rows = await best_table.query_selector_all('tr')
                    rows = rows[1:]

                for row in rows:
                    cells = await row.query_selector_all('td')
                    if cells and len(cells) >= 3:
                        row_data = {}
                        for i, cell in enumerate(cells):
                            text = await cell.inner_text()
                            col_name = headers[i] if i < len(headers) else f'col_{i}'
                            row_data[col_name] = text.strip()

                        # Try to get link for IPO name (for better matching)
                        first_cell_link = await cells[0].query_selector('a')
                        if first_cell_link:
                            href = await first_cell_link.get_attribute('href')
                            row_data['ipo_url'] = href or ''

                        row_data['gmp_source'] = source_name
                        all_data.append(row_data)

                logger.info(f"Extracted {len(all_data)} GMP records from {source_name}")
                await asyncio.sleep(2)

            except Exception as e:
                logger.error(f"Error scraping {source_name}: {e}")

        await browser.close()

    if not all_data:
        return pd.DataFrame()

    df = pd.DataFrame(all_data)
    df = normalize_gmp_columns(df)
    return df


def normalize_gmp_columns(df):
    """Standardize GMP data column names."""
    if df.empty:
        return df

    col_mapping = {}
    for col in df.columns:
        clean = col.lower().strip()
        clean = re.sub(r'\s+', '_', clean)

        if 'company' in clean or 'ipo' in clean and 'name' in clean:
            col_mapping[col] = 'company_name'
        elif 'gmp' in clean and ('rs' in clean or '₹' in clean or 'price' in clean or clean == 'gmp'):
            col_mapping[col] = 'gmp_rupees'
        elif 'gmp' in clean and '%' in clean:
            col_mapping[col] = 'gmp_pct'
        elif 'price' in clean and ('issue' in clean or 'ipo' in clean):
            col_mapping[col] = 'issue_price'
        elif 'listing' in clean and 'price' in clean:
            col_mapping[col] = 'est_listing_price'
        elif 'date' in clean:
            col_mapping[col] = 'gmp_date'
        elif 'sub' in clean and ('status' in clean or 'x' in clean):
            col_mapping[col] = 'subscription_status'
        else:
            col_mapping[col] = clean

    return df.rename(columns=col_mapping)


def save_gmp_data(gmp_df, output_dir='data/raw'):
    """Save GMP data to CSV."""
    os.makedirs(output_dir, exist_ok=True)

    if not gmp_df.empty:
        output_path = os.path.join(output_dir, 'gmp_data.csv')
        gmp_df.to_csv(output_path, index=False)
        logger.info(f"Saved GMP data: {len(gmp_df)} rows to {output_path}")


def run_gmp_scraper(output_dir='data/raw'):
    """Main entry point."""
    logger.info("Starting GMP scraper...")
    gmp_df = asyncio.run(scrape_gmp_data())
    save_gmp_data(gmp_df, output_dir)
    return gmp_df


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    output_dir = os.path.join(base_dir, 'data', 'raw')
    run_gmp_scraper(output_dir)
