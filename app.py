"""
Flask API Backend
REST API for IPO Predictor serving predictions, historical data,
auction simulations, and backtest results.
"""

import os
import sys
import json
import logging
from datetime import datetime

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.predictor import IPOPredictor
from src.auction.simulator import compare_auctions, backtest_auctions

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder='frontend/dist', static_url_path='/')
CORS(app)

# Initialize predictor
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')

predictor = None
try:
    predictor = IPOPredictor(MODELS_DIR)
except Exception as e:
    logger.warning(f"Could not load predictor: {e}")


def numpy_to_python(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    elif isinstance(obj, pd.Series):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: numpy_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [numpy_to_python(i) for i in obj]
    return obj


# ===== API ROUTES =====

@app.route('/')
def serve_frontend():
    """Serve React frontend."""
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/api/health')
def health_check():
    """API health check."""
    models_available = predictor.get_available_models() if predictor else {}
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'models_available': models_available,
        'data_available': os.path.exists(os.path.join(DATA_DIR, 'features', 'feature_matrix.csv')),
    })


@app.route('/api/predict', methods=['POST'])
def predict_ipo():
    """
    Predict listing day return for a new IPO.
    
    POST body:
    {
        "issue_price": 500,
        "issue_size_cr": 1000,
        "lot_size": 30,
        "total_subscription_x": 15.0,
        "qib_subscription_x": 25.0,
        "hni_subscription_x": 30.0,
        "retail_subscription_x": 5.0,
        "gmp_rupees": 50,
        "sector": "Technology",
        "nifty50_30d_return": 2.5,
        "india_vix_level": 15.0,
        "macro_event_score": 0,
        "model_variant": "auto"
    }
    """
    if not predictor:
        return jsonify({'error': 'Models not loaded. Train models first.'}), 503

    data = request.json
    if not data:
        return jsonify({'error': 'No data provided'}), 400

    model_variant = data.pop('model_variant', 'auto')

    try:
        result = predictor.predict(data, model_variant)
        return jsonify(numpy_to_python(result))
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/historical')
def get_historical_data():
    """Get historical IPO data for charts and analysis."""
    feature_path = os.path.join(DATA_DIR, 'features', 'feature_matrix.csv')
    if not os.path.exists(feature_path):
        return jsonify({'error': 'Feature data not available. Run data pipeline first.'}), 404

    df = pd.read_csv(feature_path)

    # Pagination
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 50, type=int)
    start = (page - 1) * per_page
    end = start + per_page

    # Sorting
    sort_by = request.args.get('sort_by', 'listing_date')
    sort_order = request.args.get('sort_order', 'desc')
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=(sort_order == 'asc'))

    # Filtering
    year = request.args.get('year', type=int)
    if year:
        df['listing_date'] = pd.to_datetime(df['listing_date'], errors='coerce')
        df = df[df['listing_date'].dt.year == year]

    sector = request.args.get('sector')
    if sector and 'sector' in df.columns:
        df = df[df['sector'].str.contains(sector, case=False, na=False)]

    # Full-text search across company name and sector
    search = request.args.get('search', '').strip()
    if search and len(search) > 0:
        mask = df['company_name'].str.contains(search, case=False, na=False)
        if 'sector' in df.columns:
            mask = mask | df['sector'].str.contains(search, case=False, na=False)
        df = df[mask]

    total = len(df)
    data_page = df.iloc[start:end]

    # Select key columns for frontend
    display_cols = [
        'company_name', 'listing_date', 'issue_price', 'listing_open_price',
        'listing_close_price', 'listing_gain_pct', 'issue_size_cr',
        'total_subscription_x', 'qib_subscription_x', 'hni_subscription_x',
        'retail_subscription_x', 'sector', 'gmp_rupees', 'macro_event_name',
        'target_category'
    ]
    available_cols = [c for c in display_cols if c in data_page.columns]

    records = data_page[available_cols].replace({np.nan: None}).to_dict('records')

    return jsonify({
        'data': numpy_to_python(records),
        'total': total,
        'page': page,
        'per_page': per_page,
        'total_pages': (total + per_page - 1) // per_page
    })


@app.route('/api/stats')
def get_stats():
    """Get summary statistics for dashboard."""
    feature_path = os.path.join(DATA_DIR, 'features', 'feature_matrix.csv')
    if not os.path.exists(feature_path):
        return jsonify({'error': 'Data not available'}), 404

    df = pd.read_csv(feature_path)
    df['listing_date'] = pd.to_datetime(df['listing_date'], errors='coerce')

    stats = {
        'total_ipos': len(df),
        'date_range': {
            'start': df['listing_date'].min().isoformat() if not df['listing_date'].isna().all() else None,
            'end': df['listing_date'].max().isoformat() if not df['listing_date'].isna().all() else None,
        },
        'avg_listing_return': round(df['listing_gain_pct'].mean(), 2) if 'listing_gain_pct' in df.columns else None,
        'median_listing_return': round(df['listing_gain_pct'].median(), 2) if 'listing_gain_pct' in df.columns else None,
        'positive_listing_rate': round((df['listing_gain_pct'] > 0).mean() * 100, 1) if 'listing_gain_pct' in df.columns else None,
        'avg_subscription': round(df['total_subscription_x'].mean(), 2) if 'total_subscription_x' in df.columns else None,
        'sectors': df['sector'].dropna().unique().tolist() if 'sector' in df.columns else [],
        'yearly_stats': [],
    }

    # Year-wise breakdown
    if 'listing_gain_pct' in df.columns:
        for year in sorted(df['listing_date'].dt.year.dropna().unique()):
            year_df = df[df['listing_date'].dt.year == year]
            stats['yearly_stats'].append({
                'year': int(year),
                'count': len(year_df),
                'avg_return': round(year_df['listing_gain_pct'].mean(), 2),
                'positive_rate': round((year_df['listing_gain_pct'] > 0).mean() * 100, 1),
            })

    # Model performance
    results_path = os.path.join(MODELS_DIR, 'training_results.json')
    if os.path.exists(results_path):
        with open(results_path) as f:
            raw = json.load(f)
            stats['model_performance'] = {
                'basic': {
                    'classification': {'accuracy': raw.get('basic_classification', {}).get('test_accuracy', 0), 'test_size': raw.get('basic_classification', {}).get('classification_report', {}).get('macro avg', {}).get('support', 0)},
                    'regression': {'mae': raw.get('basic_regression', {}).get('test_mae', 0)}
                },
                'full': {
                    'classification': {'accuracy': raw.get('full_classification', {}).get('test_accuracy', 0), 'test_size': raw.get('full_classification', {}).get('classification_report', {}).get('macro avg', {}).get('support', 0)},
                    'regression': {'mae': raw.get('full_regression', {}).get('test_mae', 0)}
                }
            }

    return jsonify(numpy_to_python(stats))


@app.route('/api/charts/distribution')
def get_distribution_data():
    """Get data for distribution charts."""
    feature_path = os.path.join(DATA_DIR, 'features', 'feature_matrix.csv')
    if not os.path.exists(feature_path):
        return jsonify({'error': 'Data not available'}), 404

    df = pd.read_csv(feature_path)

    chart_type = request.args.get('type', 'listing_returns')

    if chart_type == 'listing_returns':
        data = df['listing_gain_pct'].dropna().tolist() if 'listing_gain_pct' in df.columns else []
        return jsonify({'type': 'histogram', 'data': data, 'label': 'Listing Day Return %'})

    elif chart_type == 'subscription_vs_returns':
        if 'total_subscription_x' in df.columns and 'listing_gain_pct' in df.columns:
            valid = df.dropna(subset=['total_subscription_x', 'listing_gain_pct'])
            return jsonify({
                'type': 'scatter',
                'x': valid['total_subscription_x'].tolist(),
                'y': valid['listing_gain_pct'].tolist(),
                'labels': valid.get('company_name', pd.Series([''] * len(valid))).tolist(),
            })

    elif chart_type == 'sector_performance':
        if 'sector' in df.columns and 'listing_gain_pct' in df.columns:
            sector_stats = df.groupby('sector')['listing_gain_pct'].agg(['mean', 'count']).reset_index()
            sector_stats = sector_stats[sector_stats['count'] >= 3].sort_values('mean', ascending=False)
            return jsonify({
                'type': 'bar',
                'categories': sector_stats['sector'].tolist(),
                'values': sector_stats['mean'].round(2).tolist(),
                'counts': sector_stats['count'].tolist(),
            })

    elif chart_type == 'yearly_trend':
        df['listing_date'] = pd.to_datetime(df['listing_date'], errors='coerce')
        if 'listing_gain_pct' in df.columns:
            yearly = df.groupby(df['listing_date'].dt.year)['listing_gain_pct'].agg(['mean', 'count']).reset_index()
            return jsonify({
                'type': 'line',
                'years': yearly['listing_date'].tolist(),
                'avg_returns': yearly['mean'].round(2).tolist(),
                'ipo_counts': yearly['count'].tolist(),
            })

    return jsonify({'error': 'Unknown chart type'}), 400


@app.route('/api/auction/simulate', methods=['POST'])
def simulate_auction():
    """Run auction simulation for custom parameters."""
    data = request.json
    if not data:
        return jsonify({'error': 'No data provided'}), 400

    try:
        result = compare_auctions(
            issue_price=data.get('issue_price', 500),
            total_subscription_x=data.get('total_subscription_x', 10),
            issue_size_cr=data.get('issue_size_cr', 500),
            listing_close_price=data.get('listing_close_price'),
            qib_sub=data.get('qib_subscription_x'),
            hni_sub=data.get('hni_subscription_x'),
            retail_sub=data.get('retail_subscription_x'),
        )

        # Remove DataFrame from response (not JSON serializable)
        result.pop('demand_curve', None)

        return jsonify(numpy_to_python(result))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/auction/backtest')
def get_auction_backtest():
    """Get pre-computed auction backtest results."""
    feature_path = os.path.join(DATA_DIR, 'features', 'feature_matrix.csv')
    if not os.path.exists(feature_path):
        return jsonify({'error': 'Data not available'}), 404

    df = pd.read_csv(feature_path)
    results_df, summary = backtest_auctions(df)

    return jsonify({
        'summary': numpy_to_python(summary),
        'results': numpy_to_python(results_df.head(100).to_dict('records')) if not results_df.empty else [],
    })


@app.route('/api/backtest')
def get_backtest_results():
    """Get strategy backtest results."""
    comparison_path = os.path.join(DATA_DIR, 'backtest', 'strategy_comparison.csv')
    if os.path.exists(comparison_path):
        comparison = pd.read_csv(comparison_path)
        return jsonify({
            'comparison': numpy_to_python(comparison.to_dict('records'))
        })

    return jsonify({'error': 'Backtest results not available. Run backtester first.'}), 404


@app.route('/api/feature-importance')
def get_feature_importance():
    """Get SHAP feature importance data."""
    for variant in ['full', 'basic']:
        imp_path = os.path.join(MODELS_DIR, f'feature_importance_{variant}.csv')
        if os.path.exists(imp_path):
            imp_df = pd.read_csv(imp_path)
            return jsonify({
                'model': variant,
                'features': numpy_to_python(imp_df.to_dict('records'))
            })

    return jsonify({'error': 'Feature importance not available'}), 404


@app.route('/api/macro-events')
def get_macro_events():
    """Get macro events data."""
    macro_path = os.path.join(DATA_DIR, 'macro_events.csv')
    if os.path.exists(macro_path):
        df = pd.read_csv(macro_path)
        return jsonify(numpy_to_python(df.to_dict('records')))

    return jsonify({'error': 'Macro events not found'}), 404


# Serve React static files
@app.route('/<path:path>')
def serve_static(path):
    """Serve static files from React build."""
    if os.path.exists(os.path.join(app.static_folder, path)):
        return send_from_directory(app.static_folder, path)
    return send_from_directory(app.static_folder, 'index.html')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
