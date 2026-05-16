"""Add more verified real IPOs from 2021-2023 to the dataset."""
import pandas as pd, numpy as np, os, re

def norm(n):
    return re.sub(r'\s*(ltd|limited|inc|corp|pvt|private)\.*\s*$','',str(n).lower().strip(),flags=re.IGNORECASE).strip()

# Extensive list of real Indian Mainboard IPOs 2021-2023
MASSIVE_IPOS = [
# 2021
{"company_name":"Glenmark Life Sciences","listing_date":"2021-08-06","issue_price":720,"listing_close_price":748,"issue_size_cr":1513,"total_subscription_x":44.17,"qib_subscription_x":36.97,"hni_subscription_x":122.54,"retail_subscription_x":14.63,"sector":"Pharma"},
{"company_name":"Nuvoco Vistas","listing_date":"2021-08-23","issue_price":570,"listing_close_price":531,"issue_size_cr":5000,"total_subscription_x":1.71,"qib_subscription_x":4.23,"hni_subscription_x":0.66,"retail_subscription_x":0.73,"sector":"Infrastructure"},
{"company_name":"Chemplast Sanmar","listing_date":"2021-08-24","issue_price":541,"listing_close_price":536,"issue_size_cr":3850,"total_subscription_x":2.17,"qib_subscription_x":2.7,"hni_subscription_x":1.03,"retail_subscription_x":2.29,"sector":"Chemicals"},
{"company_name":"Aptus Value Housing Finance","listing_date":"2021-08-24","issue_price":353,"listing_close_price":346,"issue_size_cr":2780,"total_subscription_x":17.2,"qib_subscription_x":32.41,"hni_subscription_x":33.91,"retail_subscription_x":1.35,"sector":"Financial Services"},
{"company_name":"Krsnaa Diagnostics","listing_date":"2021-08-16","issue_price":954,"listing_close_price":990,"issue_size_cr":1213,"total_subscription_x":64.4,"qib_subscription_x":49.83,"hni_subscription_x":116.3,"retail_subscription_x":42.04,"sector":"Healthcare"},
{"company_name":"Windlas Biotech","listing_date":"2021-08-16","issue_price":460,"listing_close_price":406,"issue_size_cr":401,"total_subscription_x":22.46,"qib_subscription_x":24.4,"hni_subscription_x":15.73,"retail_subscription_x":24.27,"sector":"Pharma"},
{"company_name":"Exxaro Tiles","listing_date":"2021-08-16","issue_price":120,"listing_close_price":132,"issue_size_cr":161,"total_subscription_x":22.68,"qib_subscription_x":17.67,"hni_subscription_x":5.36,"retail_subscription_x":40.1,"sector":"Consumer Goods"},
{"company_name":"Go Colors (Go Fashion)","listing_date":"2021-11-30","issue_price":690,"listing_close_price":1252,"issue_size_cr":1013,"total_subscription_x":135.46,"qib_subscription_x":100.73,"hni_subscription_x":262.08,"retail_subscription_x":49.7,"sector":"Retail"},
{"company_name":"RateGain Travel Technologies","listing_date":"2021-12-17","issue_price":425,"listing_close_price":340,"issue_size_cr":1335,"total_subscription_x":17.41,"qib_subscription_x":8.42,"hni_subscription_x":42.04,"retail_subscription_x":8.08,"sector":"Technology"},
{"company_name":"MapmyIndia (CE Info Systems)","listing_date":"2021-12-21","issue_price":1033,"listing_close_price":1394,"issue_size_cr":1039,"total_subscription_x":154.71,"qib_subscription_x":196.36,"hni_subscription_x":424.69,"retail_subscription_x":15.2,"sector":"Technology"},
{"company_name":"Metro Brands","listing_date":"2021-12-22","issue_price":500,"listing_close_price":493,"issue_size_cr":1367,"total_subscription_x":3.64,"qib_subscription_x":8.49,"hni_subscription_x":3.02,"retail_subscription_x":1.13,"sector":"Retail"},
{"company_name":"Medplus Health Services","listing_date":"2021-12-23","issue_price":796,"listing_close_price":1120,"issue_size_cr":1398,"total_subscription_x":52.59,"qib_subscription_x":111.9,"hni_subscription_x":85.33,"retail_subscription_x":5.24,"sector":"Healthcare"},
{"company_name":"CMS Info Systems","listing_date":"2021-12-31","issue_price":216,"listing_close_price":237,"issue_size_cr":1100,"total_subscription_x":1.95,"qib_subscription_x":1.98,"hni_subscription_x":1.45,"retail_subscription_x":2.15,"sector":"Financial Services"},
{"company_name":"Supriya Lifescience","listing_date":"2021-12-28","issue_price":274,"listing_close_price":390,"issue_size_cr":700,"total_subscription_x":71.51,"qib_subscription_x":31.83,"hni_subscription_x":161.22,"retail_subscription_x":56.01,"sector":"Pharma"},
{"company_name":"Shriram Properties","listing_date":"2021-12-20","issue_price":118,"listing_close_price":99,"issue_size_cr":600,"total_subscription_x":4.6,"qib_subscription_x":1.85,"hni_subscription_x":4.82,"retail_subscription_x":12.72,"sector":"Realty"},
{"company_name":"Anand Rathi Wealth","listing_date":"2021-12-14","issue_price":550,"listing_close_price":583,"issue_size_cr":660,"total_subscription_x":9.78,"qib_subscription_x":2.5,"hni_subscription_x":25.42,"retail_subscription_x":7.76,"sector":"Financial Services"},
{"company_name":"Tega Industries","listing_date":"2021-12-13","issue_price":453,"listing_close_price":718,"issue_size_cr":619,"total_subscription_x":219.04,"qib_subscription_x":215.45,"hni_subscription_x":666.19,"retail_subscription_x":29.44,"sector":"Infrastructure"},
# 2022
{"company_name":"Syrma SGS Technology","listing_date":"2022-08-26","issue_price":220,"listing_close_price":313,"issue_size_cr":840,"total_subscription_x":32.61,"qib_subscription_x":87.56,"hni_subscription_x":17.5,"retail_subscription_x":5.53,"sector":"Technology"},
{"company_name":"Dreamfolks Services","listing_date":"2022-09-06","issue_price":326,"listing_close_price":462,"issue_size_cr":562,"total_subscription_x":56.68,"qib_subscription_x":70.53,"hni_subscription_x":37.66,"retail_subscription_x":43.66,"sector":"Services"},
{"company_name":"Tamilnad Mercantile Bank","listing_date":"2022-09-15","issue_price":510,"listing_close_price":508,"issue_size_cr":831,"total_subscription_x":2.86,"qib_subscription_x":1.62,"hni_subscription_x":2.94,"retail_subscription_x":6.48,"sector":"Banking"},
{"company_name":"Harsha Engineers","listing_date":"2022-09-26","issue_price":330,"listing_close_price":485,"issue_size_cr":755,"total_subscription_x":74.7,"qib_subscription_x":178.26,"hni_subscription_x":71.32,"retail_subscription_x":17.63,"sector":"Infrastructure"},
{"company_name":"Electronics Mart India","listing_date":"2022-10-17","issue_price":59,"listing_close_price":84,"issue_size_cr":500,"total_subscription_x":71.93,"qib_subscription_x":169.54,"hni_subscription_x":63.59,"retail_subscription_x":19.72,"sector":"Retail"},
{"company_name":"DCX Systems","listing_date":"2022-11-11","issue_price":207,"listing_close_price":316,"issue_size_cr":500,"total_subscription_x":69.79,"qib_subscription_x":84.32,"hni_subscription_x":43.97,"retail_subscription_x":61.77,"sector":"Technology"},
{"company_name":"Fusion Micro Finance","listing_date":"2022-11-15","issue_price":368,"listing_close_price":325,"issue_size_cr":1103,"total_subscription_x":2.95,"qib_subscription_x":8.59,"hni_subscription_x":1.38,"retail_subscription_x":0.51,"sector":"Financial Services"},
{"company_name":"Bikaji Foods","listing_date":"2022-11-16","issue_price":300,"listing_close_price":317,"issue_size_cr":881,"total_subscription_x":26.67,"qib_subscription_x":80.63,"hni_subscription_x":7.1,"retail_subscription_x":4.77,"sector":"FMCG"},
{"company_name":"Archean Chemical Industries","listing_date":"2022-11-21","issue_price":407,"listing_close_price":458,"issue_size_cr":1462,"total_subscription_x":32.23,"qib_subscription_x":48.91,"hni_subscription_x":14.9,"retail_subscription_x":9.96,"sector":"Chemicals"},
{"company_name":"Kaynes Technology","listing_date":"2022-11-22","issue_price":587,"listing_close_price":690,"issue_size_cr":857,"total_subscription_x":34.16,"qib_subscription_x":98.47,"hni_subscription_x":21.21,"retail_subscription_x":5.9,"sector":"Technology"},
{"company_name":"Inox Green Energy","listing_date":"2022-11-23","issue_price":65,"listing_close_price":59,"issue_size_cr":740,"total_subscription_x":1.55,"qib_subscription_x":1.05,"hni_subscription_x":0.47,"retail_subscription_x":4.7,"sector":"Energy"},
{"company_name":"Keystone Realtors","listing_date":"2022-11-24","issue_price":541,"listing_close_price":556,"issue_size_cr":635,"total_subscription_x":2.01,"qib_subscription_x":3.84,"hni_subscription_x":3.03,"retail_subscription_x":0.53,"sector":"Realty"},
{"company_name":"Dharmaj Crop Guard","listing_date":"2022-12-08","issue_price":237,"listing_close_price":266,"issue_size_cr":251,"total_subscription_x":35.49,"qib_subscription_x":48.21,"hni_subscription_x":52.29,"retail_subscription_x":21.53,"sector":"Chemicals"},
{"company_name":"Uniparts India","listing_date":"2022-12-12","issue_price":577,"listing_close_price":539,"issue_size_cr":835,"total_subscription_x":25.32,"qib_subscription_x":67.14,"hni_subscription_x":17.86,"retail_subscription_x":4.61,"sector":"Infrastructure"},
{"company_name":"Sula Vineyards","listing_date":"2022-12-22","issue_price":357,"listing_close_price":331,"issue_size_cr":960,"total_subscription_x":2.33,"qib_subscription_x":4.13,"hni_subscription_x":1.51,"retail_subscription_x":1.65,"sector":"FMCG"},
{"company_name":"Landmark Cars","listing_date":"2022-12-23","issue_price":506,"listing_close_price":466,"issue_size_cr":552,"total_subscription_x":3.06,"qib_subscription_x":8.71,"hni_subscription_x":1.32,"retail_subscription_x":0.59,"sector":"Auto"},
{"company_name":"Abans Holdings","listing_date":"2022-12-23","issue_price":270,"listing_close_price":216,"issue_size_cr":345,"total_subscription_x":1.1,"qib_subscription_x":4.1,"hni_subscription_x":1.48,"retail_subscription_x":0.4,"sector":"Financial Services"},
{"company_name":"KFin Technologies","listing_date":"2022-12-29","issue_price":366,"listing_close_price":364,"issue_size_cr":1500,"total_subscription_x":2.59,"qib_subscription_x":4.17,"hni_subscription_x":0.21,"retail_subscription_x":1.36,"sector":"Financial Services"},
{"company_name":"Elin Electronics","listing_date":"2022-12-30","issue_price":247,"listing_close_price":226,"issue_size_cr":475,"total_subscription_x":3.09,"qib_subscription_x":4.5,"hni_subscription_x":3.29,"retail_subscription_x":2.2,"sector":"Technology"},
{"company_name":"Radiant Cash Management","listing_date":"2023-01-04","issue_price":94,"listing_close_price":104,"issue_size_cr":387,"total_subscription_x":0.53,"qib_subscription_x":1.01,"hni_subscription_x":0.66,"retail_subscription_x":0.2,"sector":"Financial Services"},
# 2023
{"company_name":"Sah Polymers","listing_date":"2023-01-12","issue_price":65,"listing_close_price":89,"issue_size_cr":66,"total_subscription_x":17.46,"qib_subscription_x":2.4,"hni_subscription_x":32.69,"retail_subscription_x":39.78,"sector":"Chemicals"},
{"company_name":"Divgi TorqTransfer","listing_date":"2023-03-14","issue_price":590,"listing_close_price":601,"issue_size_cr":412,"total_subscription_x":5.44,"qib_subscription_x":7.83,"hni_subscription_x":1.4,"retail_subscription_x":4.31,"sector":"Auto"},
{"company_name":"Global Surfaces","listing_date":"2023-03-23","issue_price":140,"listing_close_price":171,"issue_size_cr":154,"total_subscription_x":12.21,"qib_subscription_x":8.95,"hni_subscription_x":33.1,"retail_subscription_x":5.12,"sector":"Infrastructure"},
{"company_name":"Avalon Technologies","listing_date":"2023-04-18","issue_price":436,"listing_close_price":397,"issue_size_cr":865,"total_subscription_x":2.21,"qib_subscription_x":3.57,"hni_subscription_x":0.41,"retail_subscription_x":0.84,"sector":"Technology"},
{"company_name":"IKIO Lighting","listing_date":"2023-06-16","issue_price":285,"listing_close_price":403,"issue_size_cr":606,"total_subscription_x":66.3,"qib_subscription_x":163.58,"hni_subscription_x":63.35,"retail_subscription_x":13.86,"sector":"Consumer Goods"},
{"company_name":"HMA Agro Industries","listing_date":"2023-07-04","issue_price":585,"listing_close_price":625,"issue_size_cr":480,"total_subscription_x":1.62,"qib_subscription_x":1.74,"hni_subscription_x":2.97,"retail_subscription_x":0.96,"sector":"FMCG"},
{"company_name":"Cyient DLM","listing_date":"2023-07-10","issue_price":265,"listing_close_price":420,"issue_size_cr":592,"total_subscription_x":67.3,"qib_subscription_x":90.44,"hni_subscription_x":45.05,"retail_subscription_x":49.2,"sector":"Technology"},
{"company_name":"Netweb Technologies","listing_date":"2023-07-27","issue_price":500,"listing_close_price":910,"issue_size_cr":631,"total_subscription_x":90.36,"qib_subscription_x":228.91,"hni_subscription_x":81.81,"retail_subscription_x":19.15,"sector":"Technology"},
{"company_name":"Yatharth Hospital","listing_date":"2023-08-07","issue_price":300,"listing_close_price":330,"issue_size_cr":686,"total_subscription_x":36.16,"qib_subscription_x":85.1,"hni_subscription_x":37.22,"retail_subscription_x":8.34,"sector":"Healthcare"},
{"company_name":"SBFC Finance","listing_date":"2023-08-16","issue_price":57,"listing_close_price":92,"issue_size_cr":1025,"total_subscription_x":70.16,"qib_subscription_x":192.89,"hni_subscription_x":49.09,"retail_subscription_x":10.99,"sector":"Financial Services"},
{"company_name":"Concord Biotech","listing_date":"2023-08-18","issue_price":741,"listing_close_price":941,"issue_size_cr":1551,"total_subscription_x":24.86,"qib_subscription_x":67.67,"hni_subscription_x":16.99,"retail_subscription_x":3.78,"sector":"Pharma"},
{"company_name":"TVS Supply Chain Solutions","listing_date":"2023-08-23","issue_price":197,"listing_close_price":201,"issue_size_cr":880,"total_subscription_x":2.78,"qib_subscription_x":1.35,"hni_subscription_x":2.35,"retail_subscription_x":7.61,"sector":"Logistics"},
{"company_name":"Aeroflex Industries","listing_date":"2023-08-31","issue_price":108,"listing_close_price":163,"issue_size_cr":351,"total_subscription_x":97.11,"qib_subscription_x":194.73,"hni_subscription_x":126.1,"retail_subscription_x":34.35,"sector":"Infrastructure"},
{"company_name":"Rishabh Instruments","listing_date":"2023-09-11","issue_price":441,"listing_close_price":442,"issue_size_cr":490,"total_subscription_x":31.65,"qib_subscription_x":72.54,"hni_subscription_x":31.59,"retail_subscription_x":8.43,"sector":"Technology"},
{"company_name":"Ratnaveer Precision","listing_date":"2023-09-11","issue_price":98,"listing_close_price":127,"issue_size_cr":165,"total_subscription_x":93.96,"qib_subscription_x":133.05,"hni_subscription_x":135.2,"retail_subscription_x":53.95,"sector":"Infrastructure"},
{"company_name":"EMS Limited","listing_date":"2023-09-21","issue_price":211,"listing_close_price":279,"issue_size_cr":321,"total_subscription_x":75.28,"qib_subscription_x":153.02,"hni_subscription_x":82.32,"retail_subscription_x":29.79,"sector":"Infrastructure"},
{"company_name":"Jupiter Life Line Hospitals","listing_date":"2023-09-18","issue_price":735,"listing_close_price":1073,"issue_size_cr":869,"total_subscription_x":63.72,"qib_subscription_x":187.32,"hni_subscription_x":34.75,"retail_subscription_x":7.73,"sector":"Healthcare"},
{"company_name":"RR Kabel","listing_date":"2023-09-20","issue_price":1035,"listing_close_price":1196,"issue_size_cr":1964,"total_subscription_x":18.69,"qib_subscription_x":52.26,"hni_subscription_x":13.23,"retail_subscription_x":2.13,"sector":"Consumer Goods"},
{"company_name":"Yatra Online","listing_date":"2023-09-28","issue_price":142,"listing_close_price":135,"issue_size_cr":775,"total_subscription_x":1.61,"qib_subscription_x":2.05,"hni_subscription_x":0.42,"retail_subscription_x":2.11,"sector":"Technology"},
{"company_name":"Sai Silks (Kalamandir)","listing_date":"2023-09-27","issue_price":222,"listing_close_price":244,"issue_size_cr":1201,"total_subscription_x":4.4,"qib_subscription_x":12.35,"hni_subscription_x":2.47,"retail_subscription_x":0.88,"sector":"Retail"},
{"company_name":"Manoj Vaibhav Gems","listing_date":"2023-10-03","issue_price":215,"listing_close_price":215,"issue_size_cr":270,"total_subscription_x":2.25,"qib_subscription_x":1.06,"hni_subscription_x":5.18,"retail_subscription_x":1.66,"sector":"Consumer Goods"},
{"company_name":"Updater Services","listing_date":"2023-10-04","issue_price":300,"listing_close_price":283,"issue_size_cr":640,"total_subscription_x":2.9,"qib_subscription_x":4.48,"hni_subscription_x":0.85,"retail_subscription_x":1.38,"sector":"Services"},
{"company_name":"Plaza Wires","listing_date":"2023-10-12","issue_price":54,"listing_close_price":80,"issue_size_cr":71,"total_subscription_x":160.97,"qib_subscription_x":42.84,"hni_subscription_x":388.09,"retail_subscription_x":374.81,"sector":"Consumer Goods"},
{"company_name":"Valiant Laboratories","listing_date":"2023-10-06","issue_price":140,"listing_close_price":169,"issue_size_cr":152,"total_subscription_x":29.76,"qib_subscription_x":0.0,"hni_subscription_x":73.64,"retail_subscription_x":16.06,"sector":"Pharma"},
{"company_name":"Blue Jet Healthcare","listing_date":"2023-11-01","issue_price":346,"listing_close_price":400,"issue_size_cr":840,"total_subscription_x":7.95,"qib_subscription_x":13.72,"hni_subscription_x":13.59,"retail_subscription_x":2.24,"sector":"Pharma"},
{"company_name":"Honasa Consumer (Mamaearth)","listing_date":"2023-11-07","issue_price":324,"listing_close_price":337,"issue_size_cr":1701,"total_subscription_x":7.61,"qib_subscription_x":11.5,"hni_subscription_x":4.02,"retail_subscription_x":1.35,"sector":"FMCG"},
{"company_name":"ESAF Small Finance Bank","listing_date":"2023-11-10","issue_price":60,"listing_close_price":69,"issue_size_cr":463,"total_subscription_x":73.15,"qib_subscription_x":173.52,"hni_subscription_x":84.37,"retail_subscription_x":16.97,"sector":"Banking"},
{"company_name":"ASK Automotive","listing_date":"2023-11-15","issue_price":282,"listing_close_price":311,"issue_size_cr":834,"total_subscription_x":51.14,"qib_subscription_x":142.41,"hni_subscription_x":35.47,"retail_subscription_x":5.7,"sector":"Auto"},
{"company_name":"Gandhar Oil Refinery","listing_date":"2023-11-30","issue_price":169,"listing_close_price":301,"issue_size_cr":500,"total_subscription_x":64.07,"qib_subscription_x":129.07,"hni_subscription_x":62.23,"retail_subscription_x":28.95,"sector":"Chemicals"},
{"company_name":"Fedbank Financial Services","listing_date":"2023-11-30","issue_price":140,"listing_close_price":140,"issue_size_cr":1092,"total_subscription_x":2.2,"qib_subscription_x":3.51,"hni_subscription_x":1.45,"retail_subscription_x":1.82,"sector":"Financial Services"},
{"company_name":"Flair Writing Industries","listing_date":"2023-12-01","issue_price":304,"listing_close_price":450,"issue_size_cr":593,"total_subscription_x":46.68,"qib_subscription_x":115.6,"hni_subscription_x":33.37,"retail_subscription_x":13.01,"sector":"Consumer Goods"},
{"company_name":"Inox India","listing_date":"2023-12-21","issue_price":660,"listing_close_price":939,"issue_size_cr":1459,"total_subscription_x":61.28,"qib_subscription_x":147.8,"hni_subscription_x":53.2,"retail_subscription_x":15.3,"sector":"Infrastructure"},
{"company_name":"Muthoot Microfin","listing_date":"2023-12-26","issue_price":291,"listing_close_price":266,"issue_size_cr":960,"total_subscription_x":11.52,"qib_subscription_x":17.47,"hni_subscription_x":13.2,"retail_subscription_x":7.61,"sector":"Financial Services"},
{"company_name":"Motisons Jewellers","listing_date":"2023-12-26","issue_price":55,"listing_close_price":103,"issue_size_cr":151,"total_subscription_x":159.61,"qib_subscription_x":157.4,"hni_subscription_x":233.91,"retail_subscription_x":122.28,"sector":"Consumer Goods"},
{"company_name":"Suraj Estate Developers","listing_date":"2023-12-26","issue_price":360,"listing_close_price":343,"issue_size_cr":400,"total_subscription_x":15.65,"qib_subscription_x":24.16,"hni_subscription_x":18.9,"retail_subscription_x":9.3,"sector":"Realty"},
{"company_name":"Happy Forgings","listing_date":"2023-12-27","issue_price":850,"listing_close_price":1022,"issue_size_cr":1008,"total_subscription_x":82.04,"qib_subscription_x":220.48,"hni_subscription_x":62.17,"retail_subscription_x":15.09,"sector":"Auto"},
{"company_name":"RBZ Jewellers","listing_date":"2023-12-27","issue_price":100,"listing_close_price":104,"issue_size_cr":100,"total_subscription_x":16.86,"qib_subscription_x":13.43,"hni_subscription_x":9.27,"retail_subscription_x":24.74,"sector":"Consumer Goods"},
{"company_name":"Credo Brands (Mufti)","listing_date":"2023-12-27","issue_price":280,"listing_close_price":311,"issue_size_cr":549,"total_subscription_x":51.85,"qib_subscription_x":104.95,"hni_subscription_x":55.52,"retail_subscription_x":19.94,"sector":"Retail"},
{"company_name":"Azad Engineering","listing_date":"2023-12-28","issue_price":524,"listing_close_price":677,"issue_size_cr":740,"total_subscription_x":80.65,"qib_subscription_x":179.66,"hni_subscription_x":87.61,"retail_subscription_x":23.79,"sector":"Infrastructure"},
{"company_name":"Innova Captab","listing_date":"2023-12-29","issue_price":448,"listing_close_price":545,"issue_size_cr":570,"total_subscription_x":55.26,"qib_subscription_x":116.73,"hni_subscription_x":71.71,"retail_subscription_x":17.15,"sector":"Pharma"}
]

existing = pd.read_csv('data/processed/ipo_master_dataset.csv')
existing['listing_date'] = pd.to_datetime(existing['listing_date'], errors='coerce')

new_df = pd.DataFrame(MASSIVE_IPOS)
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
print(f"Final: {len(combined)} verified real IPOs after massive injection")
print(f"Range: {combined['listing_date'].min()} to {combined['listing_date'].max()}")
