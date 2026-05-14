"""
XGBoost Model Trainer
Trains two model variants:
1. Full Model (2018+ with GMP) — higher accuracy, limited history
2. Basic Model (2010+ without GMP) — more data, slightly lower accuracy

Both regression (exact return %) and classification (gain category) models.
Uses time-based train/test split to prevent data leakage.
"""

import os
import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, classification_report,
    confusion_matrix
)
from sklearn.preprocessing import LabelEncoder

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Feature lists
BASIC_FEATURES = [
    'total_subscription_x', 'qib_subscription_x', 'hni_subscription_x',
    'retail_subscription_x', 'total_subscription_x_log', 'qib_to_retail_ratio',
    'hni_to_retail_ratio', 'institutional_demand', 'qib_share_of_total',
    'issue_price', 'issue_price_log', 'issue_size_cr', 'issue_size_log',
    'lot_size', 'min_investment',
    'price_vs_sector_avg', 'price_vs_sector_median',
    'nifty50_7d_return', 'nifty50_14d_return', 'nifty50_30d_return',
    'india_vix_level', 'high_vix', 'extreme_vix',
    'listing_month', 'listing_quarter', 'listing_day_of_week',
    'days_since_last_ipo', 'ipo_volume_30d', 'ipo_volume_7d',
    'macro_event_score', 'negative_macro', 'positive_macro',
    'crisis_period', 'euphoria_period',
    'lm_avg_return', 'lm_success_rate', 'lm_ipo_count',
    'sector_avg_listing_return', 'sector_median_listing_return',
    'sector_positive_listing_rate', 'sector_recent_ipo_count',
]

FULL_FEATURES = BASIC_FEATURES + ['gmp_rupees', 'gmp_pct_calc', 'gmp_available']


def prepare_data(df, features, target_col='target_return_pct',
                 train_end_year=2020, test_start_year=2021):
    """
    Prepare train/test split using time-based approach.
    CRITICAL: Never let the model see future data during training.
    """
    df = df.copy()
    df['listing_date'] = pd.to_datetime(df.get('listing_date', pd.NaT), errors='coerce')
    df = df.dropna(subset=['listing_date', target_col])

    # Available features only
    available_features = [f for f in features if f in df.columns]
    logger.info(f"Using {len(available_features)}/{len(features)} features")

    # Time-based split
    train_mask = df['listing_date'].dt.year <= train_end_year
    test_mask = df['listing_date'].dt.year >= test_start_year

    train_df = df[train_mask].copy()
    test_df = df[test_mask].copy()

    logger.info(f"Train set: {len(train_df)} IPOs (≤{train_end_year})")
    logger.info(f"Test set: {len(test_df)} IPOs (≥{test_start_year})")

    X_train = train_df[available_features].copy()
    X_test = test_df[available_features].copy()
    y_train = train_df[target_col].copy()
    y_test = test_df[target_col].copy()

    # Handle NaN in features (XGBoost can handle, but cap extreme values)
    for col in available_features:
        X_train[col] = pd.to_numeric(X_train[col], errors='coerce')
        X_test[col] = pd.to_numeric(X_test[col], errors='coerce')

    return X_train, X_test, y_train, y_test, train_df, test_df, available_features


def optimize_hyperparameters(X_train, y_train, task='regression', n_trials=50):
    """Use Optuna for Bayesian hyperparameter optimization."""
    if not OPTUNA_AVAILABLE:
        logger.warning("Optuna not available. Using default hyperparameters.")
        return get_default_params(task)

    def objective(trial):
        params = {
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
            'random_state': 42,
        }

        if task == 'regression':
            params['objective'] = 'reg:squarederror'
            model = xgb.XGBRegressor(**params)
        else:
            params['objective'] = 'multi:softprob'
            model = xgb.XGBClassifier(**params)

        # Walk-forward cross validation
        tscv = TimeSeriesSplit(n_splits=3)
        scores = []

        for train_idx, val_idx in tscv.split(X_train):
            X_t, X_v = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_t, y_v = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model.fit(X_t, y_t, eval_set=[(X_v, y_v)], verbose=False)

            if task == 'regression':
                pred = model.predict(X_v)
                score = -mean_absolute_error(y_v, pred)  # Negative because Optuna maximizes
            else:
                pred = model.predict(X_v)
                score = accuracy_score(y_v, pred)

            scores.append(score)

        return np.mean(scores)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    logger.info(f"Best parameters: {study.best_params}")
    logger.info(f"Best score: {study.best_value:.4f}")

    return study.best_params


def get_default_params(task='regression'):
    """Default XGBoost parameters."""
    params = {
        'max_depth': 6,
        'learning_rate': 0.05,
        'n_estimators': 500,
        'min_child_weight': 3,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 1,
        'reg_alpha': 1,
        'reg_lambda': 1,
        'random_state': 42,
    }

    if task == 'regression':
        params['objective'] = 'reg:squarederror'
    else:
        params['objective'] = 'multi:softprob'

    return params


def train_regression_model(X_train, X_test, y_train, y_test, params=None, optimize=True):
    """Train XGBoost regression model to predict exact listing return %."""
    logger.info("Training Regression Model (Exact Return % Prediction)...")

    if params is None:
        if optimize and len(X_train) > 50:
            params = optimize_hyperparameters(X_train, y_train, 'regression', n_trials=30)
        else:
            params = get_default_params('regression')

    params['objective'] = 'reg:squarederror'
    model = xgb.XGBRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    # Evaluate
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    metrics = {
        'train_mae': round(mean_absolute_error(y_train, train_pred), 2),
        'test_mae': round(mean_absolute_error(y_test, test_pred), 2),
        'train_rmse': round(np.sqrt(mean_squared_error(y_train, train_pred)), 2),
        'test_rmse': round(np.sqrt(mean_squared_error(y_test, test_pred)), 2),
        'train_r2': round(r2_score(y_train, train_pred), 4),
        'test_r2': round(r2_score(y_test, test_pred), 4),
    }

    logger.info(f"  Regression Results:")
    logger.info(f"    Train MAE: {metrics['train_mae']}% | Test MAE: {metrics['test_mae']}%")
    logger.info(f"    Train R²: {metrics['train_r2']} | Test R²: {metrics['test_r2']}")

    return model, metrics, test_pred


def train_classification_model(X_train, X_test, y_train_raw, y_test_raw, params=None, optimize=True):
    """Train XGBoost classification model for gain categories."""
    logger.info("Training Classification Model (Gain Category Prediction)...")

    # Encode categories
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_test = le.transform(y_test_raw)

    if params is None:
        if optimize and len(X_train) > 50:
            params = optimize_hyperparameters(X_train, pd.Series(y_train), 'classification', n_trials=30)
        else:
            params = get_default_params('classification')

    params['objective'] = 'multi:softprob'
    params['num_class'] = len(le.classes_)

    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    # Evaluate
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)

    metrics = {
        'train_accuracy': round(accuracy_score(y_train, train_pred), 4),
        'test_accuracy': round(accuracy_score(y_test, test_pred), 4),
        'train_f1_weighted': round(f1_score(y_train, train_pred, average='weighted'), 4),
        'test_f1_weighted': round(f1_score(y_test, test_pred, average='weighted'), 4),
        'classification_report': classification_report(
            y_test, test_pred, target_names=le.classes_, output_dict=True
        ),
        'classes': list(le.classes_),
    }

    logger.info(f"  Classification Results:")
    logger.info(f"    Train Accuracy: {metrics['train_accuracy']} | Test Accuracy: {metrics['test_accuracy']}")
    logger.info(f"\n{classification_report(y_test, test_pred, target_names=le.classes_)}")

    return model, le, metrics, test_pred, test_proba


def compute_confidence_bands(model, X, y_actual=None, n_bootstrap=100):
    """
    Compute confidence bands for predictions using bootstrap.
    Returns prediction with low, mid, high estimates.
    """
    predictions = model.predict(X)

    # Bootstrap confidence intervals
    n_samples = len(X)
    bootstrap_preds = np.zeros((n_bootstrap, n_samples))

    for i in range(n_bootstrap):
        # Sample with replacement from training predictions
        noise = np.random.normal(0, 1, n_samples)
        if y_actual is not None:
            residuals = y_actual.values - predictions
            residual_std = np.std(residuals)
            bootstrap_preds[i] = predictions + noise * residual_std
        else:
            bootstrap_preds[i] = predictions + noise * np.std(predictions) * 0.2

    low = np.percentile(bootstrap_preds, 10, axis=0)
    high = np.percentile(bootstrap_preds, 90, axis=0)

    return {
        'prediction': predictions,
        'low_band': low,
        'high_band': high,
        'confidence': 'high' if np.mean(high - low) < 20 else ('medium' if np.mean(high - low) < 40 else 'low')
    }


def train_all_models(feature_df, models_dir='models', optimize=True):
    """Train all model variants and save them."""
    os.makedirs(models_dir, exist_ok=True)
    results = {}

    # ===== BASIC MODEL (2010+, no GMP) =====
    logger.info("=" * 60)
    logger.info("TRAINING BASIC MODEL (2010+, without GMP)")
    logger.info("=" * 60)

    X_train_b, X_test_b, y_train_b, y_test_b, train_df_b, test_df_b, feats_b = prepare_data(
        feature_df, BASIC_FEATURES, 'target_return_pct', 2020, 2021
    )

    if len(X_train_b) > 10:
        # Regression
        reg_model_b, reg_metrics_b, reg_preds_b = train_regression_model(
            X_train_b, X_test_b, y_train_b, y_test_b, optimize=optimize
        )
        joblib.dump(reg_model_b, os.path.join(models_dir, 'xgb_regressor_basic.pkl'))
        results['basic_regression'] = reg_metrics_b

        # Classification
        if 'target_category' in feature_df.columns:
            y_train_cat = train_df_b['target_category']
            y_test_cat = test_df_b['target_category']
            cls_model_b, le_b, cls_metrics_b, cls_preds_b, cls_proba_b = train_classification_model(
                X_train_b, X_test_b, y_train_cat, y_test_cat, optimize=optimize
            )
            joblib.dump(cls_model_b, os.path.join(models_dir, 'xgb_classifier_basic.pkl'))
            joblib.dump(le_b, os.path.join(models_dir, 'label_encoder_basic.pkl'))
            results['basic_classification'] = cls_metrics_b

        # Confidence bands
        bands_b = compute_confidence_bands(reg_model_b, X_test_b, y_test_b)
        results['basic_confidence'] = bands_b['confidence']

        # Save feature list
        joblib.dump(feats_b, os.path.join(models_dir, 'features_basic.pkl'))

    # ===== FULL MODEL (2018+, with GMP) =====
    logger.info("=" * 60)
    logger.info("TRAINING FULL MODEL (2018+, with GMP)")
    logger.info("=" * 60)

    # Filter to 2018+ for GMP model
    gmp_df = feature_df[
        (feature_df['listing_date'] >= '2018-01-01') |
        (feature_df.get('gmp_available', 0) == 1)
    ].copy()

    if len(gmp_df) > 20:
        X_train_f, X_test_f, y_train_f, y_test_f, train_df_f, test_df_f, feats_f = prepare_data(
            gmp_df, FULL_FEATURES, 'target_return_pct', 2021, 2022
        )

        if len(X_train_f) > 10:
            # Regression
            reg_model_f, reg_metrics_f, reg_preds_f = train_regression_model(
                X_train_f, X_test_f, y_train_f, y_test_f, optimize=optimize
            )
            joblib.dump(reg_model_f, os.path.join(models_dir, 'xgb_regressor_full.pkl'))
            results['full_regression'] = reg_metrics_f

            # Classification
            if 'target_category' in gmp_df.columns:
                y_train_cat_f = train_df_f['target_category']
                y_test_cat_f = test_df_f['target_category']
                cls_model_f, le_f, cls_metrics_f, cls_preds_f, cls_proba_f = train_classification_model(
                    X_train_f, X_test_f, y_train_cat_f, y_test_cat_f, optimize=optimize
                )
                joblib.dump(cls_model_f, os.path.join(models_dir, 'xgb_classifier_full.pkl'))
                joblib.dump(le_f, os.path.join(models_dir, 'label_encoder_full.pkl'))
                results['full_classification'] = cls_metrics_f

            # Confidence bands
            bands_f = compute_confidence_bands(reg_model_f, X_test_f, y_test_f)
            results['full_confidence'] = bands_f['confidence']

            joblib.dump(feats_f, os.path.join(models_dir, 'features_full.pkl'))

    # Save results summary
    # Convert numpy types to native Python for JSON serialization
    def convert_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(i) for i in obj]
        return obj

    results_clean = convert_types(results)
    results_path = os.path.join(models_dir, 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump(results_clean, f, indent=2, default=str)

    logger.info(f"All models saved to {models_dir}")
    logger.info(f"Results saved to {results_path}")

    return results


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    feature_path = os.path.join(base_dir, 'data', 'features', 'feature_matrix.csv')
    models_dir = os.path.join(base_dir, 'models')

    if os.path.exists(feature_path):
        feature_df = pd.read_csv(feature_path)
        train_all_models(feature_df, models_dir, optimize=True)
    else:
        logger.error(f"Feature matrix not found at {feature_path}")
