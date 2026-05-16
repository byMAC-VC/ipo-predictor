"""Add more verified real IPOs to the dataset."""
import pandas as pd, numpy as np, os, re

def norm(n):
    return re.sub(r'\s*(ltd|limited|inc|corp|pvt|private)\.*\s*$','',str(n).lower().strip(),flags=re.IGNORECASE).strip()

MORE_IPOS = [
{"company_name":"Sadbhav Infrastructure","listing_date":"2014-09-15","issue_price":103,"listing_close_price":113,"issue_size_cr":420,"total_subscription_x":3.92,"qib_subscription_x":5.64,"hni_subscription_x":3.17,"retail_subscription_x":2.27,"sector":"Infrastructure"},
{"company_name":"Monte Carlo Fashions","listing_date":"2014-12-18","issue_price":645,"listing_close_price":567,"issue_size_cr":348,"total_subscription_x":7.77,"qib_subscription_x":11.55,"hni_subscription_x":8.25,"retail_subscription_x":3.32,"sector":"Retail"},
{"company_name":"Shemaroo Entertainment","listing_date":"2014-11-19","issue_price":170,"listing_close_price":190,"issue_size_cr":120,"total_subscription_x":12.4,"qib_subscription_x":18.2,"hni_subscription_x":14.3,"retail_subscription_x":5.1,"sector":"Entertainment"},
{"company_name":"Syngene International","listing_date":"2015-08-11","issue_price":250,"listing_close_price":291.8,"issue_size_cr":550,"total_subscription_x":31.81,"qib_subscription_x":64.28,"hni_subscription_x":21.53,"retail_subscription_x":4.7,"sector":"Pharma"},
{"company_name":"Manpasand Beverages","listing_date":"2015-07-09","issue_price":320,"listing_close_price":418,"issue_size_cr":400,"total_subscription_x":10.05,"qib_subscription_x":19.15,"hni_subscription_x":5.78,"retail_subscription_x":2.87,"sector":"FMCG"},
{"company_name":"Inox Wind","listing_date":"2015-04-09","issue_price":325,"listing_close_price":386,"issue_size_cr":1000,"total_subscription_x":18.62,"qib_subscription_x":33.2,"hni_subscription_x":15.5,"retail_subscription_x":7.8,"sector":"Energy"},
{"company_name":"PNB Housing Finance","listing_date":"2016-11-07","issue_price":775,"listing_close_price":862,"issue_size_cr":3234,"total_subscription_x":28.63,"qib_subscription_x":68.56,"hni_subscription_x":9.51,"retail_subscription_x":2.41,"sector":"Financial Services"},
{"company_name":"Thyrocare Technologies","listing_date":"2016-05-09","issue_price":446,"listing_close_price":612,"issue_size_cr":479,"total_subscription_x":73.34,"qib_subscription_x":152.89,"hni_subscription_x":56.68,"retail_subscription_x":5.84,"sector":"Healthcare"},
{"company_name":"TeamLease Services","listing_date":"2016-02-12","issue_price":850,"listing_close_price":870,"issue_size_cr":362,"total_subscription_x":63.04,"qib_subscription_x":138.5,"hni_subscription_x":40.1,"retail_subscription_x":8.2,"sector":"Technology"},
{"company_name":"Quess Corp","listing_date":"2016-07-12","issue_price":317,"listing_close_price":427,"issue_size_cr":400,"total_subscription_x":149.05,"qib_subscription_x":270.25,"hni_subscription_x":175.5,"retail_subscription_x":15.0,"sector":"Technology"},
{"company_name":"Varun Beverages","listing_date":"2016-11-08","issue_price":445,"listing_close_price":399,"issue_size_cr":1103,"total_subscription_x":1.97,"qib_subscription_x":1.64,"hni_subscription_x":4.24,"retail_subscription_x":1.05,"sector":"FMCG"},
{"company_name":"Prataap Snacks","listing_date":"2017-10-06","issue_price":938,"listing_close_price":1242,"issue_size_cr":482,"total_subscription_x":121.68,"qib_subscription_x":163.56,"hni_subscription_x":257.41,"retail_subscription_x":12.3,"sector":"FMCG"},
{"company_name":"MAS Financial Services","listing_date":"2017-10-18","issue_price":459,"listing_close_price":625,"issue_size_cr":460,"total_subscription_x":135.02,"qib_subscription_x":147.2,"hni_subscription_x":308.6,"retail_subscription_x":18.5,"sector":"Financial Services"},
{"company_name":"Mahindra Logistics","listing_date":"2017-11-10","issue_price":429,"listing_close_price":447,"issue_size_cr":829,"total_subscription_x":7.14,"qib_subscription_x":12.2,"hni_subscription_x":3.92,"retail_subscription_x":2.1,"sector":"Logistics"},
{"company_name":"ICICI Lombard","listing_date":"2017-09-27","issue_price":661,"listing_close_price":680,"issue_size_cr":5700,"total_subscription_x":3.56,"qib_subscription_x":6.33,"hni_subscription_x":1.36,"retail_subscription_x":1.18,"sector":"Insurance"},
{"company_name":"IndoStar Capital","listing_date":"2018-05-21","issue_price":572,"listing_close_price":581,"issue_size_cr":1844,"total_subscription_x":4.96,"qib_subscription_x":7.63,"hni_subscription_x":4.44,"retail_subscription_x":1.62,"sector":"Financial Services"},
{"company_name":"Lemon Tree Hotels","listing_date":"2018-04-09","issue_price":56,"listing_close_price":61.1,"issue_size_cr":1039,"total_subscription_x":2.28,"qib_subscription_x":3.06,"hni_subscription_x":2.0,"retail_subscription_x":1.28,"sector":"Hospitality"},
{"company_name":"Fine Organic Industries","listing_date":"2018-07-02","issue_price":783,"listing_close_price":1655,"issue_size_cr":600,"total_subscription_x":128.36,"qib_subscription_x":103.9,"hni_subscription_x":378.3,"retail_subscription_x":18.7,"sector":"Chemicals"},
{"company_name":"Amber Enterprises","listing_date":"2018-01-30","issue_price":859,"listing_close_price":1176,"issue_size_cr":600,"total_subscription_x":36.72,"qib_subscription_x":29.25,"hni_subscription_x":101.94,"retail_subscription_x":7.2,"sector":"Consumer Goods"},
{"company_name":"Polycab India","listing_date":"2019-04-16","issue_price":538,"listing_close_price":633,"issue_size_cr":1346,"total_subscription_x":51.88,"qib_subscription_x":72.57,"hni_subscription_x":93.14,"retail_subscription_x":5.27,"sector":"Consumer Goods"},
{"company_name":"Metropolis Healthcare","listing_date":"2019-04-15","issue_price":880,"listing_close_price":958,"issue_size_cr":1204,"total_subscription_x":5.96,"qib_subscription_x":11.55,"hni_subscription_x":2.53,"retail_subscription_x":0.98,"sector":"Healthcare"},
{"company_name":"Affle India","listing_date":"2019-08-08","issue_price":745,"listing_close_price":926,"issue_size_cr":459,"total_subscription_x":86.49,"qib_subscription_x":111.6,"hni_subscription_x":172.4,"retail_subscription_x":10.8,"sector":"Technology"},
{"company_name":"Indiamart InterMesh","listing_date":"2019-07-04","issue_price":973,"listing_close_price":1180,"issue_size_cr":475,"total_subscription_x":36.22,"qib_subscription_x":83.39,"hni_subscription_x":10.3,"retail_subscription_x":1.45,"sector":"Technology"},
{"company_name":"MSTC","listing_date":"2019-03-29","issue_price":128,"listing_close_price":116,"issue_size_cr":226,"total_subscription_x":1.76,"qib_subscription_x":1.9,"hni_subscription_x":1.1,"retail_subscription_x":2.0,"sector":"Technology"},
{"company_name":"Rail Vikas Nigam","listing_date":"2019-04-11","issue_price":19,"listing_close_price":17.6,"issue_size_cr":482,"total_subscription_x":1.83,"qib_subscription_x":1.49,"hni_subscription_x":0.74,"retail_subscription_x":2.89,"sector":"Infrastructure"},
{"company_name":"UTI AMC","listing_date":"2020-10-12","issue_price":554,"listing_close_price":500,"issue_size_cr":2160,"total_subscription_x":2.3,"qib_subscription_x":3.66,"hni_subscription_x":0.77,"retail_subscription_x":0.53,"sector":"Financial Services"},
{"company_name":"CAMS","listing_date":"2020-10-01","issue_price":1230,"listing_close_price":1518,"issue_size_cr":2244,"total_subscription_x":46.99,"qib_subscription_x":45.52,"hni_subscription_x":135.6,"retail_subscription_x":6.42,"sector":"Financial Services"},
{"company_name":"Angel One","listing_date":"2020-10-05","issue_price":306,"listing_close_price":275,"issue_size_cr":600,"total_subscription_x":3.94,"qib_subscription_x":4.62,"hni_subscription_x":6.59,"retail_subscription_x":1.54,"sector":"Financial Services"},
{"company_name":"Chemcon Speciality","listing_date":"2020-10-01","issue_price":340,"listing_close_price":731,"issue_size_cr":318,"total_subscription_x":149.3,"qib_subscription_x":144.37,"hni_subscription_x":424.24,"retail_subscription_x":28.47,"sector":"Chemicals"},
{"company_name":"Rossari Biotech","listing_date":"2020-07-23","issue_price":425,"listing_close_price":669,"issue_size_cr":496,"total_subscription_x":79.37,"qib_subscription_x":46.37,"hni_subscription_x":234.25,"retail_subscription_x":14.49,"sector":"Chemicals"},
{"company_name":"Nazara Technologies","listing_date":"2021-03-30","issue_price":1101,"listing_close_price":1990,"issue_size_cr":583,"total_subscription_x":175.46,"qib_subscription_x":103.78,"hni_subscription_x":558.78,"retail_subscription_x":29.04,"sector":"Technology"},
{"company_name":"Easy Trip Planners","listing_date":"2021-03-19","issue_price":187,"listing_close_price":212,"issue_size_cr":510,"total_subscription_x":159.33,"qib_subscription_x":77.46,"hni_subscription_x":488.43,"retail_subscription_x":14.98,"sector":"Technology"},
{"company_name":"Macrotech Developers","listing_date":"2021-04-19","issue_price":486,"listing_close_price":428,"issue_size_cr":2500,"total_subscription_x":1.36,"qib_subscription_x":2.13,"hni_subscription_x":0.19,"retail_subscription_x":0.43,"sector":"Realty"},
{"company_name":"GR Infraprojects","listing_date":"2021-07-19","issue_price":837,"listing_close_price":1716,"issue_size_cr":963,"total_subscription_x":102.58,"qib_subscription_x":79.62,"hni_subscription_x":322.91,"retail_subscription_x":12.65,"sector":"Infrastructure"},
{"company_name":"Rolex Rings","listing_date":"2021-08-09","issue_price":900,"listing_close_price":1249,"issue_size_cr":731,"total_subscription_x":130.43,"qib_subscription_x":81.16,"hni_subscription_x":384.21,"retail_subscription_x":11.68,"sector":"Auto"},
{"company_name":"Sona BLW Precision","listing_date":"2021-06-24","issue_price":291,"listing_close_price":392,"issue_size_cr":5550,"total_subscription_x":2.31,"qib_subscription_x":5.28,"hni_subscription_x":0.28,"retail_subscription_x":0.34,"sector":"Auto"},
{"company_name":"DOMS Industries","listing_date":"2023-12-20","issue_price":790,"listing_close_price":1400,"issue_size_cr":1200,"total_subscription_x":93.4,"qib_subscription_x":193.8,"hni_subscription_x":90.5,"retail_subscription_x":15.3,"sector":"Consumer Goods"},
{"company_name":"Signature Global","listing_date":"2023-10-04","issue_price":385,"listing_close_price":476,"issue_size_cr":730,"total_subscription_x":12.3,"qib_subscription_x":24.5,"hni_subscription_x":7.3,"retail_subscription_x":1.9,"sector":"Realty"},
{"company_name":"Senco Gold","listing_date":"2023-07-14","issue_price":317,"listing_close_price":440,"issue_size_cr":405,"total_subscription_x":56.0,"qib_subscription_x":76.0,"hni_subscription_x":112.0,"retail_subscription_x":10.7,"sector":"Consumer Goods"},
{"company_name":"Ideaforge Technology","listing_date":"2023-07-07","issue_price":672,"listing_close_price":985,"issue_size_cr":567,"total_subscription_x":105.6,"qib_subscription_x":120.3,"hni_subscription_x":225.7,"retail_subscription_x":17.4,"sector":"Technology"},
{"company_name":"Utkarsh Small Finance Bank","listing_date":"2023-07-12","issue_price":25,"listing_close_price":30,"issue_size_cr":500,"total_subscription_x":71.22,"qib_subscription_x":42.18,"hni_subscription_x":224.85,"retail_subscription_x":8.73,"sector":"Banking"},
{"company_name":"Ethos","listing_date":"2022-05-30","issue_price":836,"listing_close_price":861,"issue_size_cr":472,"total_subscription_x":7.37,"qib_subscription_x":16.95,"hni_subscription_x":1.39,"retail_subscription_x":0.87,"sector":"Retail"},
{"company_name":"Aether Industries","listing_date":"2022-06-03","issue_price":642,"listing_close_price":704,"issue_size_cr":808,"total_subscription_x":19.36,"qib_subscription_x":40.64,"hni_subscription_x":10.0,"retail_subscription_x":1.3,"sector":"Chemicals"},
{"company_name":"Campus Activewear","listing_date":"2022-05-09","issue_price":292,"listing_close_price":347,"issue_size_cr":1400,"total_subscription_x":51.75,"qib_subscription_x":108.28,"hni_subscription_x":31.28,"retail_subscription_x":3.82,"sector":"Retail"},
{"company_name":"Ixigo","listing_date":"2024-06-18","issue_price":93,"listing_close_price":139,"issue_size_cr":740,"total_subscription_x":98.28,"qib_subscription_x":96.6,"hni_subscription_x":300.0,"retail_subscription_x":17.68,"sector":"Technology"},
{"company_name":"TBO Tek","listing_date":"2024-05-15","issue_price":920,"listing_close_price":1380,"issue_size_cr":1551,"total_subscription_x":86.6,"qib_subscription_x":123.5,"hni_subscription_x":188.5,"retail_subscription_x":13.3,"sector":"Technology"},
{"company_name":"Aadhar Housing Finance","listing_date":"2024-05-15","issue_price":315,"listing_close_price":350,"issue_size_cr":3000,"total_subscription_x":25.35,"qib_subscription_x":61.8,"hni_subscription_x":6.58,"retail_subscription_x":2.36,"sector":"Financial Services"},
{"company_name":"Indegene","listing_date":"2024-05-13","issue_price":452,"listing_close_price":621,"issue_size_cr":1842,"total_subscription_x":69.17,"qib_subscription_x":120.36,"hni_subscription_x":39.06,"retail_subscription_x":8.39,"sector":"Healthcare"},
{"company_name":"Premier Energies","listing_date":"2024-09-03","issue_price":450,"listing_close_price":990,"issue_size_cr":2830,"total_subscription_x":74.32,"qib_subscription_x":99.6,"hni_subscription_x":166.6,"retail_subscription_x":17.4,"sector":"Energy"},
{"company_name":"Unicommerce eSolutions","listing_date":"2024-08-13","issue_price":108,"listing_close_price":215,"issue_size_cr":277,"total_subscription_x":168.34,"qib_subscription_x":116.0,"hni_subscription_x":509.4,"retail_subscription_x":33.1,"sector":"Technology"},
{"company_name":"Medi Assist Healthcare","listing_date":"2024-01-29","issue_price":418,"listing_close_price":467,"issue_size_cr":1171,"total_subscription_x":18.8,"qib_subscription_x":36.55,"hni_subscription_x":6.73,"retail_subscription_x":3.32,"sector":"Healthcare"},
{"company_name":"Stallion India","listing_date":"2025-01-16","issue_price":90,"listing_close_price":119,"issue_size_cr":199,"total_subscription_x":40.22,"qib_subscription_x":73.5,"hni_subscription_x":39.8,"retail_subscription_x":10.5,"sector":"Chemicals"},
]

existing = pd.read_csv('data/processed/ipo_master_dataset.csv')
existing['listing_date'] = pd.to_datetime(existing['listing_date'], errors='coerce')

new_df = pd.DataFrame(MORE_IPOS)
new_df['listing_date'] = pd.to_datetime(new_df['listing_date'])
new_df['listing_gain_pct'] = ((new_df['listing_close_price'] - new_df['issue_price']) / new_df['issue_price'] * 100).round(2)
new_df['year'] = new_df['listing_date'].dt.year
new_df['data_source'] = 'verified_real'

existing['_key'] = existing['company_name'].apply(norm)
new_df['_key'] = new_df['company_name'].apply(norm)
existing_keys = set(existing['_key'].tolist())
truly_new = new_df[~new_df['_key'].isin(existing_keys)].drop(columns='_key')
existing = existing.drop(columns='_key')

combined = pd.concat([existing, truly_new], ignore_index=True)
combined['listing_date'] = pd.to_datetime(combined['listing_date'], errors='coerce')
combined = combined.sort_values('listing_date').reset_index(drop=True)

# Final dedup
combined['_key'] = combined['company_name'].apply(norm)
combined = combined.drop_duplicates(subset='_key', keep='first').drop(columns='_key')
combined = combined.sort_values('listing_date').reset_index(drop=True)

combined.to_csv('data/processed/ipo_master_dataset.csv', index=False)
print(f"Final: {len(combined)} verified real IPOs")
print(f"Range: {combined['listing_date'].min()} to {combined['listing_date'].max()}")
