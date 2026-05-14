"""
IPO Predictor
Takes new IPO parameters and outputs predicted listing return with confidence bands.
Generates SHAP explanation for each prediction.
"""

import os
import logging

import numpy as np
import pandas as pd
import joblib

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class IPOPredictor:
    """Predict IPO listing day returns using trained models."""

    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        self.models = {}
        self.explainers = {}
        self.label_encoders = {}
        self.feature_lists = {}
        self._load_models()

    def _load_models(self):
        """Load all trained models."""
        for variant in ['basic', 'full']:
            # Regression model
            reg_path = os.path.join(self.models_dir, f'xgb_regressor_{variant}.pkl')
            if os.path.exists(reg_path):
                self.models[f'{variant}_reg'] = joblib.load(reg_path)
                logger.info(f"Loaded {variant} regression model")

            # Classification model
            cls_path = os.path.join(self.models_dir, f'xgb_classifier_{variant}.pkl')
            if os.path.exists(cls_path):
                self.models[f'{variant}_cls'] = joblib.load(cls_path)
                logger.info(f"Loaded {variant} classification model")

            # Label encoder
            le_path = os.path.join(self.models_dir, f'label_encoder_{variant}.pkl')
            if os.path.exists(le_path):
                self.label_encoders[variant] = joblib.load(le_path)

            # Features
            feats_path = os.path.join(self.models_dir, f'features_{variant}.pkl')
            if os.path.exists(feats_path):
                self.feature_lists[variant] = joblib.load(feats_path)

            # SHAP explainer
            shap_path = os.path.join(self.models_dir, f'shap_explainer_{variant}.pkl')
            if os.path.exists(shap_path):
                self.explainers[variant] = joblib.load(shap_path)

    def predict(self, ipo_data, model_variant='auto'):
        """
        Predict listing day return for a new IPO.

        Args:
            ipo_data: dict with IPO parameters like:
                {
                    'issue_price': 500,
                    'issue_size_cr': 1000,
                    'lot_size': 30,
                    'total_subscription_x': 15.0,
                    'qib_subscription_x': 25.0,
                    'hni_subscription_x': 30.0,
                    'retail_subscription_x': 5.0,
                    'gmp_rupees': 50,  # Optional, triggers full model
                    'sector': 'Technology',
                    'nifty50_30d_return': 2.5,
                    'india_vix_level': 15.0,
                    ...
                }
            model_variant: 'basic', 'full', or 'auto' (auto selects based on GMP availability)

        Returns:
            dict with prediction, confidence bands, category, and explanation
        """
        # Auto-select model variant
        if model_variant == 'auto':
            if ipo_data.get('gmp_rupees') is not None and 'full_reg' in self.models:
                model_variant = 'full'
            else:
                model_variant = 'basic'

        logger.info(f"Using {model_variant} model for prediction")

        # Prepare feature vector
        feature_names = self.feature_lists.get(model_variant, [])
        X = pd.DataFrame([{f: ipo_data.get(f, np.nan) for f in feature_names}])

        # Compute derived features
        X = self._compute_derived_features(X, ipo_data)

        results = {
            'model_used': model_variant,
            'model_description': 'Full Model (with GMP, 2018+ data)' if model_variant == 'full'
                                 else 'Basic Model (without GMP, 2010+ data)',
        }

        # Regression prediction
        reg_key = f'{model_variant}_reg'
        if reg_key in self.models:
            prediction = self.models[reg_key].predict(X[feature_names])[0]
            results['predicted_return_pct'] = round(float(prediction), 2)
            results['predicted_listing_price'] = round(
                ipo_data.get('issue_price', 0) * (1 + prediction / 100), 2
            )

            # Confidence bands
            bands = self._compute_confidence(prediction, X, model_variant)
            results['confidence_band_low'] = bands['low']
            results['confidence_band_high'] = bands['high']
            results['confidence_level'] = bands['level']
            results['listing_price_low'] = round(
                ipo_data.get('issue_price', 0) * (1 + bands['low'] / 100), 2
            )
            results['listing_price_high'] = round(
                ipo_data.get('issue_price', 0) * (1 + bands['high'] / 100), 2
            )

        # Classification prediction
        cls_key = f'{model_variant}_cls'
        if cls_key in self.models:
            cls_pred = self.models[cls_key].predict(X[feature_names])[0]
            cls_proba = self.models[cls_key].predict_proba(X[feature_names])[0]

            le = self.label_encoders.get(model_variant)
            if le:
                predicted_category = le.inverse_transform([cls_pred])[0]
                category_probabilities = {
                    le.inverse_transform([i])[0]: round(float(p), 4)
                    for i, p in enumerate(cls_proba)
                }
            else:
                predicted_category = str(cls_pred)
                category_probabilities = {str(i): round(float(p), 4)
                                         for i, p in enumerate(cls_proba)}

            results['predicted_category'] = predicted_category
            results['category_probabilities'] = category_probabilities

        # SHAP explanation
        if model_variant in self.explainers:
            explanation = self._get_explanation(
                self.explainers[model_variant],
                self.models[reg_key],
                X[feature_names],
                feature_names
            )
            results['explanation'] = explanation

        # Recommendation
        results['recommendation'] = self._generate_recommendation(results)

        return results

    def _compute_derived_features(self, X, ipo_data):
        """Compute derived features from raw input."""
        if 'issue_price' in X.columns and 'lot_size' in X.columns:
            X['min_investment'] = X['issue_price'] * X['lot_size']

        if 'issue_price' in X.columns:
            X['issue_price_log'] = np.log1p(X['issue_price'].clip(lower=0))

        if 'issue_size_cr' in X.columns:
            X['issue_size_log'] = np.log1p(X['issue_size_cr'].clip(lower=0))

        if 'total_subscription_x' in X.columns:
            X['total_subscription_x_log'] = np.log1p(X['total_subscription_x'].clip(lower=0))

        if 'qib_subscription_x' in X.columns and 'retail_subscription_x' in X.columns:
            X['qib_to_retail_ratio'] = (
                X['qib_subscription_x'] / X['retail_subscription_x'].replace(0, np.nan)
            )
            X['hni_to_retail_ratio'] = (
                X.get('hni_subscription_x', 0) / X['retail_subscription_x'].replace(0, np.nan)
            )
            X['institutional_demand'] = X['qib_subscription_x'] + X.get('hni_subscription_x', 0)
            X['qib_share_of_total'] = (
                X['qib_subscription_x'] / X.get('total_subscription_x', X['qib_subscription_x']).replace(0, np.nan)
            )

        if 'gmp_rupees' in X.columns and 'issue_price' in X.columns:
            X['gmp_pct_calc'] = X['gmp_rupees'] / X['issue_price'].replace(0, np.nan) * 100
            X['gmp_available'] = (~X['gmp_rupees'].isna()).astype(int)

        # Macro factors
        macro_score = X.get('macro_event_score', pd.Series([0]*len(X), index=X.index))
        vix_level = X.get('india_vix_level', pd.Series([15]*len(X), index=X.index))
        
        X['negative_macro'] = (macro_score < -1).astype(int)
        X['positive_macro'] = (macro_score > 1).astype(int)
        X['crisis_period'] = (macro_score <= -2).astype(int)
        X['euphoria_period'] = (macro_score >= 2).astype(int)
        X['high_vix'] = (vix_level > 20).astype(int)
        X['extreme_vix'] = (vix_level > 30).astype(int)

        return X

    def _compute_confidence(self, prediction, X, variant):
        """Compute confidence bands for prediction."""
        # Load training results for error estimation
        results_path = os.path.join(self.models_dir, 'training_results.json')
        test_mae = 10.0  # Default

        if os.path.exists(results_path):
            import json
            with open(results_path) as f:
                results = json.load(f)
            key = f'{variant}_regression'
            if key in results:
                test_mae = results[key].get('test_mae', 10.0)

        # Confidence bands based on model error
        low = round(float(prediction - 1.5 * test_mae), 2)
        high = round(float(prediction + 1.5 * test_mae), 2)

        # Determine confidence level
        band_width = high - low
        if band_width < 15:
            level = 'HIGH'
        elif band_width < 30:
            level = 'MEDIUM'
        else:
            level = 'LOW'

        return {'low': low, 'high': high, 'level': level}

    def _get_explanation(self, explainer, model, X, feature_names):
        """Generate text explanation."""
        try:
            shap_values = explainer.shap_values(X)
            if isinstance(shap_values, list):
                sv = shap_values[0]
            else:
                sv = shap_values

            if len(sv.shape) > 1:
                sv = sv[0]

            feature_impacts = sorted(
                zip(feature_names[:len(sv)], sv),
                key=lambda x: abs(x[1]), reverse=True
            )

            positive_factors = [
                {'feature': f, 'impact': round(float(v), 2),
                 'description': self._describe_feature(f, X[f].values[0], v)}
                for f, v in feature_impacts if v > 0
            ][:5]

            negative_factors = [
                {'feature': f, 'impact': round(float(v), 2),
                 'description': self._describe_feature(f, X[f].values[0], v)}
                for f, v in feature_impacts if v < 0
            ][:5]

            return {
                'positive_factors': positive_factors,
                'negative_factors': negative_factors,
            }
        except Exception as e:
            logger.warning(f"Could not generate explanation: {e}")
            return {}

    def _describe_feature(self, feature_name, value, shap_value):
        """Human-readable description of a feature's impact."""
        direction = "pushing price UP" if shap_value > 0 else "pushing price DOWN"
        descriptions = {
            'total_subscription_x': f"Total subscription of {value:.1f}x is {direction}",
            'qib_subscription_x': f"QIB subscription of {value:.1f}x is {direction}",
            'gmp_rupees': f"Grey Market Premium of ₹{value:.0f} is {direction}",
            'nifty50_30d_return': f"Nifty 30-day return of {value:.1f}% is {direction}",
            'india_vix_level': f"India VIX at {value:.1f} is {direction}",
            'macro_event_score': f"Macro event score of {value:.1f} is {direction}",
            'issue_size_cr': f"Issue size of ₹{value:.0f} Cr is {direction}",
            'issue_price': f"Issue price of ₹{value:.0f} is {direction}",
        }
        return descriptions.get(feature_name, f"{feature_name} = {value:.2f} is {direction}")

    def _generate_recommendation(self, results):
        """Generate investment recommendation."""
        ret = results.get('predicted_return_pct', 0)
        confidence = results.get('confidence_level', 'LOW')
        category = results.get('predicted_category', 'flat')

        if ret > 15 and confidence in ['HIGH', 'MEDIUM']:
            return {
                'action': '🟢 STRONG APPLY',
                'reasoning': f'Model predicts {ret:.1f}% listing gain with {confidence} confidence. Strong positive signals detected.',
                'risk': 'LOW to MODERATE'
            }
        elif ret > 5:
            return {
                'action': '🟡 APPLY WITH CAUTION',
                'reasoning': f'Model predicts {ret:.1f}% listing gain. Moderate positive signals but some uncertainty.',
                'risk': 'MODERATE'
            }
        elif ret > -5:
            return {
                'action': '🟠 NEUTRAL / AVOID',
                'reasoning': f'Model predicts flat listing around {ret:.1f}%. Risk-reward ratio is not favorable.',
                'risk': 'MODERATE to HIGH'
            }
        else:
            return {
                'action': '🔴 AVOID',
                'reasoning': f'Model predicts {ret:.1f}% listing loss. Negative signals dominate.',
                'risk': 'HIGH'
            }

    def get_available_models(self):
        """List available models."""
        return {
            'basic': 'basic_reg' in self.models,
            'full': 'full_reg' in self.models,
        }
