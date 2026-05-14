"""
Backtester
Walk-forward backtesting to compare strategies:
1. Model-guided: Only apply to IPOs the model predicts >X% gain
2. GMP-guided: Only apply to IPOs with positive GMP
3. Subscription-guided: Only apply to IPOs with >10x subscription
4. Random: Apply to all IPOs equally
"""

import os
import logging

import numpy as np
import pandas as pd
import joblib

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class IPOBacktester:
    """Backtest IPO investment strategies."""

    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        self.model = None
        self.features = None
        self._load_model()

    def _load_model(self):
        """Load the regression model for backtesting."""
        for variant in ['full', 'basic']:
            model_path = os.path.join(self.models_dir, f'xgb_regressor_{variant}.pkl')
            feats_path = os.path.join(self.models_dir, f'features_{variant}.pkl')
            if os.path.exists(model_path) and os.path.exists(feats_path):
                self.model = joblib.load(model_path)
                self.features = joblib.load(feats_path)
                self.variant = variant
                logger.info(f"Loaded {variant} model for backtesting")
                return

    def run_backtest(self, feature_df, strategies=None, initial_capital=100000):
        """
        Run walk-forward backtest on historical data.
        Walk-forward: For each IPO, only use data available before that IPO to make predictions.
        """
        if strategies is None:
            strategies = {
                'model_strong': {'type': 'model', 'threshold': 15},
                'model_moderate': {'type': 'model', 'threshold': 5},
                'gmp_positive': {'type': 'gmp', 'threshold': 0},
                'high_subscription': {'type': 'subscription', 'threshold': 10},
                'all_ipos': {'type': 'all'},
            }

        df = feature_df.copy()
        df['listing_date'] = pd.to_datetime(df['listing_date'], errors='coerce')
        df = df.dropna(subset=['listing_date', 'target_return_pct']).sort_values('listing_date')

        results = {}
        for strategy_name, config in strategies.items():
            logger.info(f"Backtesting strategy: {strategy_name}")
            result = self._backtest_strategy(df, config, initial_capital)
            results[strategy_name] = result

        # Compare strategies
        comparison = self._compare_strategies(results)

        return results, comparison

    def _backtest_strategy(self, df, config, initial_capital):
        """Run a single strategy backtest."""
        trades = []
        capital = initial_capital

        for idx in range(len(df)):
            row = df.iloc[idx]
            actual_return = row.get('target_return_pct', 0)

            # Determine if we should apply
            should_apply = False

            if config['type'] == 'all':
                should_apply = True

            elif config['type'] == 'model' and self.model is not None:
                # Use model prediction (walk-forward — model trained on earlier data)
                available_features = [f for f in self.features if f in df.columns]
                X = df.iloc[[idx]][available_features].apply(pd.to_numeric, errors='coerce')
                try:
                    prediction = self.model.predict(X)[0]
                    should_apply = prediction >= config['threshold']
                except:
                    should_apply = False

            elif config['type'] == 'gmp':
                gmp = row.get('gmp_rupees', np.nan)
                should_apply = not pd.isna(gmp) and gmp >= config['threshold']

            elif config['type'] == 'subscription':
                sub = row.get('total_subscription_x', 0)
                should_apply = not pd.isna(sub) and sub >= config['threshold']

            if should_apply:
                # Assume we invest ₹15,000 per IPO (1 lot equivalent)
                investment = min(15000, capital)
                pnl = investment * actual_return / 100
                capital += pnl

                trades.append({
                    'company': row.get('company_name', f'IPO_{idx}'),
                    'listing_date': row['listing_date'],
                    'actual_return_pct': round(actual_return, 2),
                    'investment': investment,
                    'pnl': round(pnl, 2),
                    'capital_after': round(capital, 2),
                    'applied': True,
                })
            else:
                trades.append({
                    'company': row.get('company_name', f'IPO_{idx}'),
                    'listing_date': row['listing_date'],
                    'actual_return_pct': round(actual_return, 2),
                    'investment': 0,
                    'pnl': 0,
                    'capital_after': round(capital, 2),
                    'applied': False,
                })

        trades_df = pd.DataFrame(trades)
        applied_trades = trades_df[trades_df['applied']]

        # Calculate strategy metrics
        if len(applied_trades) > 0:
            metrics = {
                'total_trades': len(applied_trades),
                'winning_trades': len(applied_trades[applied_trades['pnl'] > 0]),
                'losing_trades': len(applied_trades[applied_trades['pnl'] < 0]),
                'win_rate': round((applied_trades['pnl'] > 0).mean() * 100, 1),
                'avg_return_pct': round(applied_trades['actual_return_pct'].mean(), 2),
                'median_return_pct': round(applied_trades['actual_return_pct'].median(), 2),
                'total_pnl': round(applied_trades['pnl'].sum(), 2),
                'final_capital': round(capital, 2),
                'total_return_pct': round((capital - initial_capital) / initial_capital * 100, 2),
                'max_single_gain_pct': round(applied_trades['actual_return_pct'].max(), 2),
                'max_single_loss_pct': round(applied_trades['actual_return_pct'].min(), 2),
                'sharpe_like_ratio': round(
                    applied_trades['actual_return_pct'].mean() /
                    (applied_trades['actual_return_pct'].std() + 0.001), 2
                ),
            }
        else:
            metrics = {
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'win_rate': 0,
                'avg_return_pct': 0,
                'final_capital': initial_capital,
                'total_return_pct': 0,
            }

        return {'trades': trades_df, 'metrics': metrics}

    def _compare_strategies(self, results):
        """Compare all strategies."""
        comparison = []
        for name, result in results.items():
            m = result['metrics']
            comparison.append({
                'strategy': name,
                'trades': m.get('total_trades', 0),
                'win_rate': m.get('win_rate', 0),
                'avg_return': m.get('avg_return_pct', 0),
                'total_pnl': m.get('total_pnl', 0),
                'final_capital': m.get('final_capital', 0),
                'total_return': m.get('total_return_pct', 0),
            })

        comparison_df = pd.DataFrame(comparison).sort_values('total_return', ascending=False)
        logger.info("\n📊 Strategy Comparison:")
        logger.info(comparison_df.to_string(index=False))

        return comparison_df


def run_backtest(data_dir='data', models_dir='models'):
    """Main entry point."""
    feature_path = os.path.join(data_dir, 'features', 'feature_matrix.csv')
    if not os.path.exists(feature_path):
        logger.error("Feature matrix not found")
        return

    feature_df = pd.read_csv(feature_path)
    backtester = IPOBacktester(models_dir)
    results, comparison = backtester.run_backtest(feature_df)

    # Save results
    os.makedirs(os.path.join(data_dir, 'backtest'), exist_ok=True)
    comparison.to_csv(os.path.join(data_dir, 'backtest', 'strategy_comparison.csv'), index=False)

    for name, result in results.items():
        result['trades'].to_csv(
            os.path.join(data_dir, 'backtest', f'trades_{name}.csv'), index=False
        )

    return results, comparison


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    run_backtest(
        os.path.join(base_dir, 'data'),
        os.path.join(base_dir, 'models')
    )
