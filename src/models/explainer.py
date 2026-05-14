"""
SHAP Explainer
Generates model explanations using SHAP (SHapley Additive exPlanations).
Provides both global feature importance and per-prediction waterfall charts.
"""

import os
import logging
import json

import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_explainer(model, X_train):
    """Create SHAP TreeExplainer for XGBoost model."""
    explainer = shap.TreeExplainer(model)
    return explainer


def compute_shap_values(explainer, X):
    """Compute SHAP values for a dataset."""
    shap_values = explainer.shap_values(X)
    return shap_values


def generate_global_importance(explainer, X, feature_names, output_dir='models', prefix='basic'):
    """Generate and save global feature importance plots."""
    os.makedirs(output_dir, exist_ok=True)

    shap_values = explainer.shap_values(X)

    # Handle multi-output (classification) vs single output (regression)
    if isinstance(shap_values, list):
        # For classification, use mean absolute across classes
        sv = np.mean([np.abs(s) for s in shap_values], axis=0)
    else:
        sv = shap_values

    # Mean absolute SHAP value per feature
    mean_abs_shap = np.mean(np.abs(sv), axis=0)
    importance_df = pd.DataFrame({
        'feature': feature_names[:len(mean_abs_shap)],
        'mean_abs_shap': mean_abs_shap,
        'rank': range(1, len(mean_abs_shap) + 1)
    }).sort_values('mean_abs_shap', ascending=False)
    importance_df['rank'] = range(1, len(importance_df) + 1)

    # Save importance data
    importance_df.to_csv(os.path.join(output_dir, f'feature_importance_{prefix}.csv'), index=False)
    logger.info(f"Top 10 features ({prefix}):")
    for _, row in importance_df.head(10).iterrows():
        logger.info(f"  #{int(row['rank'])} {row['feature']}: {row['mean_abs_shap']:.4f}")

    # Generate beeswarm plot
    try:
        plt.figure(figsize=(12, 8))
        if isinstance(shap_values, list):
            shap.summary_plot(shap_values[1] if len(shap_values) > 1 else shap_values[0],
                            X, feature_names=feature_names, show=False, max_display=15)
        else:
            shap.summary_plot(shap_values, X, feature_names=feature_names, show=False, max_display=15)
        plt.title(f'SHAP Feature Importance — {prefix.upper()} Model', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'shap_beeswarm_{prefix}.png'), dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved beeswarm plot: shap_beeswarm_{prefix}.png")
    except Exception as e:
        logger.warning(f"Could not generate beeswarm plot: {e}")

    # Generate bar plot
    try:
        plt.figure(figsize=(10, 6))
        plt.barh(importance_df.head(15)['feature'][::-1],
                importance_df.head(15)['mean_abs_shap'][::-1],
                color='#2196F3')
        plt.xlabel('Mean |SHAP value|', fontsize=12)
        plt.title(f'Top 15 Features — {prefix.upper()} Model', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'shap_bar_{prefix}.png'), dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved bar plot: shap_bar_{prefix}.png")
    except Exception as e:
        logger.warning(f"Could not generate bar plot: {e}")

    return importance_df


def generate_waterfall_chart(explainer, X_single, feature_names, ipo_name='',
                              output_dir='models', prefix='basic'):
    """Generate waterfall chart for a single prediction."""
    os.makedirs(output_dir, exist_ok=True)

    shap_values = explainer.shap_values(X_single)

    if isinstance(shap_values, list):
        sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        sv = shap_values

    if len(sv.shape) > 1:
        sv = sv[0]

    try:
        explanation = shap.Explanation(
            values=sv,
            base_values=explainer.expected_value if not isinstance(explainer.expected_value, list)
                        else explainer.expected_value[1] if len(explainer.expected_value) > 1
                        else explainer.expected_value[0],
            data=X_single.values[0] if hasattr(X_single, 'values') else X_single[0],
            feature_names=feature_names[:len(sv)]
        )

        plt.figure(figsize=(12, 8))
        shap.plots.waterfall(explanation, show=False, max_display=15)
        title = f'Prediction Breakdown — {ipo_name}' if ipo_name else 'Prediction Breakdown'
        plt.title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()

        safe_name = ipo_name.replace(' ', '_').replace('/', '_')[:50] if ipo_name else 'prediction'
        filepath = os.path.join(output_dir, f'shap_waterfall_{prefix}_{safe_name}.png')
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved waterfall chart: {filepath}")
        return filepath
    except Exception as e:
        logger.warning(f"Could not generate waterfall chart: {e}")
        return None


def get_prediction_explanation(explainer, model, X_single, feature_names):
    """Get a text-based explanation for a single prediction."""
    prediction = model.predict(X_single)[0]
    shap_values = explainer.shap_values(X_single)

    if isinstance(shap_values, list):
        sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        sv = shap_values

    if len(sv.shape) > 1:
        sv = sv[0]

    # Get top positive and negative contributors
    feature_impacts = list(zip(feature_names[:len(sv)], sv))
    feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)

    top_positive = [(f, v) for f, v in feature_impacts if v > 0][:5]
    top_negative = [(f, v) for f, v in feature_impacts if v < 0][:5]

    explanation = {
        'prediction': round(float(prediction), 2),
        'top_positive_factors': [
            {'feature': f, 'impact': round(float(v), 2)} for f, v in top_positive
        ],
        'top_negative_factors': [
            {'feature': f, 'impact': round(float(v), 2)} for f, v in top_negative
        ],
        'base_value': float(explainer.expected_value) if not isinstance(explainer.expected_value, list)
                      else float(explainer.expected_value[0]),
    }

    return explanation


def run_explainer(models_dir='models', data_dir='data'):
    """Generate SHAP analysis for all trained models."""
    feature_path = os.path.join(data_dir, 'features', 'feature_matrix.csv')
    if not os.path.exists(feature_path):
        logger.error("Feature matrix not found")
        return

    feature_df = pd.read_csv(feature_path)

    for prefix in ['basic', 'full']:
        model_path = os.path.join(models_dir, f'xgb_regressor_{prefix}.pkl')
        feats_path = os.path.join(models_dir, f'features_{prefix}.pkl')

        if not os.path.exists(model_path) or not os.path.exists(feats_path):
            logger.info(f"Skipping {prefix} model — not found")
            continue

        model = joblib.load(model_path)
        feature_names = joblib.load(feats_path)

        available = [f for f in feature_names if f in feature_df.columns]
        X = feature_df[available].apply(pd.to_numeric, errors='coerce')

        logger.info(f"Generating SHAP analysis for {prefix} model...")
        explainer = create_explainer(model, X)

        # Save explainer
        joblib.dump(explainer, os.path.join(models_dir, f'shap_explainer_{prefix}.pkl'))

        # Global importance
        generate_global_importance(explainer, X.head(200), available, models_dir, prefix)

        # Sample waterfall charts
        if len(X) > 0:
            sample_idx = min(5, len(X))
            for i in range(sample_idx):
                ipo_name = feature_df.iloc[-(i+1)].get('company_name', f'IPO_{i}')
                generate_waterfall_chart(
                    explainer, X.iloc[-(i+1):-(i) or None], available,
                    str(ipo_name), models_dir, prefix
                )

    logger.info("SHAP analysis complete")


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    run_explainer(
        os.path.join(base_dir, 'models'),
        os.path.join(base_dir, 'data')
    )
