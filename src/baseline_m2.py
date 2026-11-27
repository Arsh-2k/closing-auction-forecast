import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .config import FEATURE_SETS, FEATURES, N_JOBS, RES_M2, SPLITS, XGB_M2, split_tag
from .metrics import direction_accuracy, improvement, mae
from .splits import clip_bounds, clip_X, clip_y, cut_day, split_by_day


def make_splits(df):
    """Chronological splits by trading day. Clipping limits come from training days only."""
    splits = {}
    for name in SPLITS:
        train, test = split_by_day(df, name)
        bounds = clip_bounds(train)
        splits[name] = {
            'train': train,
            'test': test,
            'X_train': clip_X(train, FEATURES, bounds),
            'y_train': train['target'],
            'y_fit': clip_y(train['target'], bounds),
            'X_test': clip_X(test, FEATURES, bounds),
            'y_test': test['target'],
            'cut': cut_day(df, name),
        }
    return splits


def build_models():
    return {
        'Linear': LinearRegression(),
        'Polynomial (deg 2)': make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2, include_bias=False),
            LinearRegression(),
        ),
        'XGBoost': xgb.XGBRegressor(**XGB_M2, n_jobs=N_JOBS),
    }


def run_experiments(splits, verbose=True):
    """Mean baseline plus 3 models x 3 feature sets on each split (18 experiments)."""
    rows, predictions = [], {}
    for split_name, s in splits.items():
        base_pred = np.full(len(s['y_test']), s['y_train'].mean())
        base_mae = mae(s['y_test'], base_pred)
        rows.append({'Split': split_name, 'Features': '-', 'Model': 'Naive baseline', 'MAE': base_mae,
                     'Direction %': direction_accuracy(s['y_test'], base_pred), 'Improvement %': 0.0})
        keep = s['test'][['stock_id', 'liquidity_tier', 'date_id', 'seconds_in_bucket', 'target']].copy()
        keep['mean_baseline'] = base_pred

        for set_name, cols in FEATURE_SETS.items():
            for model_name, model in build_models().items():
                model.fit(s['X_train'][cols], s['y_fit'])
                pred = model.predict(s['X_test'][cols])
                score = mae(s['y_test'], pred)
                rows.append({'Split': split_name, 'Features': set_name, 'Model': model_name, 'MAE': score,
                             'Direction %': direction_accuracy(s['y_test'], pred),
                             'Improvement %': improvement(base_mae, score)})
                if set_name == 'C: + Market':
                    keep[model_name] = pred
                if verbose:
                    print(f'{split_name} | {set_name:<14} | {model_name:<18} | MAE {score:.4f}')
        predictions[split_name] = keep
    return pd.DataFrame(rows), predictions


def per_stock_results(predictions):
    rows = []
    for split_name, p in predictions.items():
        for sid, part in p.groupby('stock_id'):
            base = mae(part['target'], part['mean_baseline'])
            score = mae(part['target'], part['XGBoost'])
            rows.append({'Split': split_name, 'Stock': sid, 'Tier': part['liquidity_tier'].iloc[0],
                         'Test rows': len(part), 'XGBoost MAE': score, 'Baseline MAE': base,
                         'Improvement %': improvement(base, score),
                         'Direction %': direction_accuracy(part['target'], part['XGBoost'])})
    return pd.DataFrame(rows)


def run(df):
    splits = make_splits(df)
    results, predictions = run_experiments(splits)
    per_stock = per_stock_results(predictions)
    results.to_csv(RES_M2 / 'experiments.csv', index=False)
    per_stock.to_csv(RES_M2 / 'per_stock.csv', index=False)
    for split_name, p in predictions.items():
        p.to_csv(RES_M2 / f'predictions_{split_tag(split_name)}.csv', index=False)
    return results, per_stock, splits
