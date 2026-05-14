"""
Chittorgarh.com IPO Data Scraper
Scrapes historical Indian IPO data from Chittorgarh.com using Playwright
for dynamic table rendering. Covers mainboard IPOs from 2010-2026.
"""

import asyncio
import os
import re
import time
import logging
from datetime import datetime

import pandas as pd
from playwright.async_api import async_playwright

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Chittorgarh report URL patterns (year-based pages)
PERF_URLS = {
    # IPO Performance (Issue Price vs Listing Price) — different report IDs per year
    2026: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2026&exchange=mainboard",
    2025: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2025&exchange=mainboard",
    2024: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2024&exchange=mainboard",
    2023: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2023&exchange=mainboard",
    2022: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2022&exchange=mainboard",
    2021: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2021&exchange=mainboard",
    2020: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2020&exchange=mainboard",
    2019: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2019&exchange=mainboard",
    2018: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2018&exchange=mainboard",
    2017: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2017&exchange=mainboard",
    2016: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2016&exchange=mainboard",
    2015: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2015&exchange=mainboard",
    2014: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2014&exchange=mainboard",
    2013: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2013&exchange=mainboard",
    2012: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2012&exchange=mainboard",
    2011: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2011&exchange=mainboard",
    2010: "https://www.chittorgarh.com/report/ipo-performance-tracker-in-india/83/?year=2010&exchange=mainboard",
}

# Subscription details URLs
SUB_URLS = {
    2026: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2026&exchange=mainboard",
    2025: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2025&exchange=mainboard",
    2024: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2024&exchange=mainboard",
    2023: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2023&exchange=mainboard",
    2022: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2022&exchange=mainboard",
    2021: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2021&exchange=mainboard",
    2020: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2020&exchange=mainboard",
    2019: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2019&exchange=mainboard",
    2018: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2018&exchange=mainboard",
    2017: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2017&exchange=mainboard",
    2016: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2016&exchange=mainboard",
    2015: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2015&exchange=mainboard",
    2014: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2014&exchange=mainboard",
    2013: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2013&exchange=mainboard",
    2012: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2012&exchange=mainboard",
    2011: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2011&exchange=mainboard",
    2010: "https://www.chittorgarh.com/report/ipo-subscription-status-mainboard-sme/26/?year=2010&exchange=mainboard",
}


def clean_numeric(val):
    """Clean numeric string: remove ₹, commas, %, whitespace, handle '-' and 'NA'."""
    if pd.isna(val) or val is None:
        return None
    val = str(val).strip()
    if val in ['-', '--', 'NA', 'N/A', '', '—']:
        return None
    val = val.replace('₹', '').replace(',', '').replace('%', '').replace('*', '').strip()
    try:
        return float(val)
    except ValueError:
        return None


async def scrape_table_from_page(page, url, year, table_type):
    """Navigate to URL and extract the main data table."""
    logger.info(f"Scraping {table_type} data for year {year}: {url}")

    try:
        await page.goto(url, wait_until='networkidle', timeout=30000)
        await page.wait_for_timeout(3000)  # Extra wait for dynamic content
    except Exception as e:
        logger.warning(f"Timeout/error loading {url}: {e}. Retrying...")
        try:
            await page.goto(url, wait_until='domcontentloaded', timeout=30000)
            await page.wait_for_timeout(5000)
        except Exception as e2:
            logger.error(f"Failed to load {url}: {e2}")
            return pd.DataFrame()

    # Try to find the main data table
    tables = await page.query_selector_all('table')
    if not tables:
        logger.warning(f"No tables found on {url}")
        return pd.DataFrame()

    # Find the largest table (the data table, not nav/header tables)
    best_table = None
    max_rows = 0

    for table in tables:
        rows = await table.query_selector_all('tr')
        if len(rows) > max_rows:
            max_rows = len(rows)
            best_table = table

    if not best_table or max_rows < 2:
        logger.warning(f"No valid data table found on {url}")
        return pd.DataFrame()

    # Extract headers
    header_row = await best_table.query_selector('thead tr')
    if not header_row:
        # Try first row as header
        rows = await best_table.query_selector_all('tr')
        header_row = rows[0] if rows else None

    if not header_row:
        return pd.DataFrame()

    headers = []
    header_cells = await header_row.query_selector_all('th, td')
    for cell in header_cells:
        text = await cell.inner_text()
        headers.append(text.strip())

    # Extract data rows
    data_rows = []
    body = await best_table.query_selector('tbody')
    if body:
        rows = await body.query_selector_all('tr')
    else:
        rows = await best_table.query_selector_all('tr')
        rows = rows[1:]  # Skip header

    for row in rows:
        cells = await row.query_selector_all('td')
        if cells:
            row_data = []
            for cell in cells:
                text = await cell.inner_text()
                row_data.append(text.strip())
            if len(row_data) >= 3:  # At least a few columns
                data_rows.append(row_data)

    if not data_rows:
        logger.warning(f"No data rows extracted from {url}")
        return pd.DataFrame()

    # Create DataFrame, handle column count mismatch
    max_cols = max(len(headers), max(len(r) for r in data_rows))
    while len(headers) < max_cols:
        headers.append(f'col_{len(headers)}')

    # Pad rows
    for i, row in enumerate(data_rows):
        while len(row) < max_cols:
            row.append(None)
        data_rows[i] = row[:max_cols]

    df = pd.DataFrame(data_rows, columns=headers[:max_cols])
    df['year'] = year
    df['source_type'] = table_type

    logger.info(f"Extracted {len(df)} rows for {table_type} {year}")
    return df


async def scrape_all_years(start_year=2010, end_year=2026):
    """Scrape performance and subscription data for all years."""
    all_perf_data = []
    all_sub_data = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent='Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            viewport={'width': 1920, 'height': 1080}
        )
        page = await context.new_page()

        for year in range(end_year, start_year - 1, -1):
            # Scrape performance data
            if year in PERF_URLS:
                perf_df = await scrape_table_from_page(page, PERF_URLS[year], year, 'performance')
                if not perf_df.empty:
                    all_perf_data.append(perf_df)
                await asyncio.sleep(2)  # Respectful delay

            # Scrape subscription data
            if year in SUB_URLS:
                sub_df = await scrape_table_from_page(page, SUB_URLS[year], year, 'subscription')
                if not sub_df.empty:
                    all_sub_data.append(sub_df)
                await asyncio.sleep(2)

        await browser.close()

    # Combine all years
    perf_combined = pd.concat(all_perf_data, ignore_index=True) if all_perf_data else pd.DataFrame()
    sub_combined = pd.concat(all_sub_data, ignore_index=True) if all_sub_data else pd.DataFrame()

    return perf_combined, sub_combined


def normalize_column_names(df):
    """Standardize column names from scraped data."""
    if df.empty:
        return df

    col_mapping = {}
    for col in df.columns:
        clean = col.lower().strip()
        clean = re.sub(r'\s+', '_', clean)
        clean = re.sub(r'[^a-z0-9_]', '', clean)

        # Standardize known column patterns
        if 'company' in clean or 'issuer' in clean or 'ipo_name' in clean:
            col_mapping[col] = 'company_name'
        elif 'issue_price' in clean or 'offer_price' in clean:
            col_mapping[col] = 'issue_price'
        elif 'listing' in clean and ('open' in clean or 'price' in clean) and 'close' not in clean and 'gain' not in clean:
            col_mapping[col] = 'listing_open_price'
        elif 'listing' in clean and 'close' in clean:
            col_mapping[col] = 'listing_close_price'
        elif 'listing' in clean and ('gain' in clean or 'loss' in clean or 'return' in clean):
            col_mapping[col] = 'listing_gain_pct'
        elif 'issue_size' in clean or ('size' in clean and 'cr' in clean):
            col_mapping[col] = 'issue_size_cr'
        elif 'lot' in clean and 'size' in clean:
            col_mapping[col] = 'lot_size'
        elif 'listing_date' in clean or ('list' in clean and 'date' in clean):
            col_mapping[col] = 'listing_date'
        elif 'open_date' in clean or 'issue_open' in clean:
            col_mapping[col] = 'issue_open_date'
        elif 'close_date' in clean or 'issue_close' in clean:
            col_mapping[col] = 'issue_close_date'
        elif 'qib' in clean:
            col_mapping[col] = 'qib_subscription_x'
        elif 'hni' in clean or 'nii' in clean:
            col_mapping[col] = 'hni_subscription_x'
        elif 'retail' in clean and ('sub' in clean or 'rii' in clean):
            col_mapping[col] = 'retail_subscription_x'
        elif 'total' in clean and 'sub' in clean:
            col_mapping[col] = 'total_subscription_x'
        elif 'current' in clean and 'price' in clean:
            col_mapping[col] = 'current_price'
        elif 'current' in clean and 'return' in clean:
            col_mapping[col] = 'current_return_pct'
        else:
            col_mapping[col] = clean

    return df.rename(columns=col_mapping)


def save_scraped_data(perf_df, sub_df, output_dir='data/raw'):
    """Save scraped data to CSV files."""
    os.makedirs(output_dir, exist_ok=True)

    if not perf_df.empty:
        perf_df = normalize_column_names(perf_df)
        perf_path = os.path.join(output_dir, 'chittorgarh_performance.csv')
        perf_df.to_csv(perf_path, index=False)
        logger.info(f"Saved performance data: {len(perf_df)} rows to {perf_path}")

    if not sub_df.empty:
        sub_df = normalize_column_names(sub_df)
        sub_path = os.path.join(output_dir, 'chittorgarh_subscription.csv')
        sub_df.to_csv(sub_path, index=False)
        logger.info(f"Saved subscription data: {len(sub_df)} rows to {sub_path}")


async def scrape_individual_ipo_details(page, ipo_url):
    """Scrape detailed info from individual IPO page (sector, lead manager, etc.)."""
    try:
        await page.goto(ipo_url, wait_until='networkidle', timeout=20000)
        await page.wait_for_timeout(2000)

        details = {}

        # Try to extract from the detail table/info boxes
        info_items = await page.query_selector_all('.ipo_detail_table tr, .company-info tr, table.table tr')
        for item in info_items:
            cells = await item.query_selector_all('td, th')
            if len(cells) >= 2:
                label = (await cells[0].inner_text()).strip().lower()
                value = (await cells[1].inner_text()).strip()

                if 'sector' in label or 'industry' in label:
                    details['sector'] = value
                elif 'lead manager' in label or 'book running' in label:
                    details['lead_manager'] = value
                elif 'registrar' in label:
                    details['registrar'] = value
                elif 'face value' in label:
                    details['face_value'] = clean_numeric(value)
                elif 'fresh issue' in label:
                    details['fresh_issue_size'] = value
                elif 'ofs' in label or 'offer for sale' in label:
                    details['ofs_size'] = value

        return details
    except Exception as e:
        logger.warning(f"Error scraping IPO details from {ipo_url}: {e}")
        return {}


def run_scraper(start_year=2010, end_year=2026, output_dir='data/raw'):
    """Main entry point to run the scraper."""
    logger.info(f"Starting Chittorgarh scraper for years {start_year}-{end_year}")

    perf_df, sub_df = asyncio.run(scrape_all_years(start_year, end_year))

    save_scraped_data(perf_df, sub_df, output_dir)

    return perf_df, sub_df


if __name__ == '__main__':
    import sys
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    output_dir = os.path.join(base_dir, 'data', 'raw')

    start = int(sys.argv[1]) if len(sys.argv) > 1 else 2010
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 2026

    run_scraper(start, end, output_dir)
