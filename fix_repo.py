import os, sys
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# 1. Generate Synthetic Data
import generate_synthetic_data
master = pd.read_csv('data/processed/ipo_master_dataset.csv')

# 2. Add market and macro features
from build_data import add_market_features, add_macro_events
master = add_market_features(master)
master = add_macro_events(master)
master.to_csv('data/processed/ipo_master_dataset.csv', index=False)

# 3. Features
from src.features.feature_engineer import build_all_features, save_features
feature_df = build_all_features(master)
save_features(feature_df, os.path.join(BASE_DIR, 'data', 'features'))

# 4. Train
from src.models.trainer import train_all_models
models_dir = os.path.join(BASE_DIR, 'models')
train_all_models(feature_df, models_dir, optimize=False)

# 5. SHAP 
try:
    from src.models.explainer import run_explainer
    run_explainer(models_dir, os.path.join(BASE_DIR, 'data'))
except Exception as e:
    print('Shap failed:', e)

