import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import ParameterSampler

from .config import (EARLY_STOP, FEATURES, MAX_TREES, MODELS_DIR, N_JOBS, N_SEARCH, RES_M3, SEED, XGB_M2,
                     split_tag)
from .cv import check_no_test_days, describe_folds, fold_data, time_folds
from .metrics import mae

PARAM_GRID = {
    'max_depth': [3, 4, 5, 6, 8],
    'learning_rate': [0.02, 0.03, 0.05, 0.1],
    'min_child_weight': [1, 5, 10, 25, 50],
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.5, 0.7, 0.8, 1.0],
    'reg_lambda': [0, 1, 5, 10, 20],
    'reg_alpha': [0, 0.1, 1],
    'gamma': [0, 0.1, 0.5],
}
FIXED = {'objective': 'reg:absoluteerror', 'tree_method': 'hist', 'eval_metric': 'mae',
         'random_state': SEED, 'n_jobs': N_JOBS}
M2_CONFIG = {'max_depth': XGB_M2['max_depth'], 'learning_rate': XGB_M2['learning_rate'], 'min_child_weight': 1,
             'subsample': XGB_M2['subsample'], 'colsample_bytree': XGB_M2['colsample_bytree'],
             'reg_lambda': 1, 'reg_alpha': 0, 'gamma': 0}


def sample_configs(n=N_SEARCH, seed=SEED):
    """Config 0 is the Milestone 2 setting; the rest are random draws, fixed by the seed."""
    path = RES_M3 / 'search_configs.json'
    meta = {'n': n, 'seed': seed, 'grid': PARAM_GRID}
    if path.exists():
        saved = json.loads(path.read_text())
        if isinstance(saved, dict) and saved.get('meta') == meta:
            return saved['configs']
    sampled = list(ParameterSampler(PARAM_GRID, n_iter=n - 1, random_state=seed))
    configs = [M2_CONFIG] + [{k: float(v) if isinstance(v, float) else int(v) for k, v in c.items()} for c in sampled]
    path.write_text(json.dumps({'meta': meta, 'configs': configs}, indent=1))
    return configs


def xgb_model(params, n_estimators=MAX_TREES, early_stop=True):
    extra = {'early_stopping_rounds': EARLY_STOP} if early_stop else {}
    return xgb.XGBRegressor(**FIXED, **params, n_estimators=n_estimators, **extra)


def cv_score(df_train, features, params, folds, n_estimators=None):
    """Early stopping on each fold's validation days, or a fixed tree count when n_estimators is given."""
    scores, best = [], []
    for tr_days, va_days in folds:
        X_tr, y_tr, X_va, y_va, _ = fold_data(df_train, tr_days, va_days, features)
        if n_estimators is None:
            model = xgb_model(params)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            best.append(model.best_iteration + 1)
        else:
            model = xgb_model(params, n_estimators, early_stop=False)
            model.fit(X_tr, y_tr)
            best.append(n_estimators)
        scores.append(mae(y_va, model.predict(X_va)))
    return {'folds': scores, 'mean': float(np.mean(scores)), 'std': float(np.std(scores)), 'trees': best}


def run_search(df_train, split_name, configs, folds):
    rows = []
    path = RES_M3 / f'tuning_log_{split_tag(split_name)}.csv'
    for i, params in enumerate(configs):
        start = time.time()
        result = cv_score(df_train, FEATURES, params, folds)
        row = {'config': i, **params, **{f'fold_{k + 1}': s for k, s in enumerate(result['folds'])},
               'cv_mae': result['mean'], 'cv_std': result['std'], 'trees': int(np.median(result['trees']))}
        rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f'  {split_name} config {i:>2}: CV MAE {result["mean"]:.4f}  trees {row["trees"]:>4}  '
              f'({time.time() - start:.0f}s)', flush=True)
    return pd.DataFrame(rows)


def pick_best(log):
    """Lowest mean CV MAE; ties go to the simpler model."""
    best = log.sort_values(['cv_mae', 'max_depth', 'trees']).iloc[0]
    params = {k: best[k] for k in PARAM_GRID}
    params = {k: int(v) if k == 'max_depth' else float(v) for k, v in params.items()}
    return params, int(best['trees']), int(best['config'])


def feature_check(df_train, params, n_estimators, folds):
    """Drop one of the two 0.99-correlated imbalance features only if mean CV MAE on the same folds is no higher."""
    variants = {
        'all 10 features': FEATURES,
        'without rel_imbalance': [f for f in FEATURES if f != 'rel_imbalance'],
        'without imbalance_ratio': [f for f in FEATURES if f != 'imbalance_ratio'],
    }
    rows, full_folds = [], None
    for name, cols in variants.items():
        r = cv_score(df_train, cols, params, folds, n_estimators=n_estimators)
        full_folds = r['folds'] if full_folds is None else full_folds
        diff = np.array(r['folds']) - np.array(full_folds)
        rows.append({'variant': name, 'n_features': len(cols), 'cv_mae': r['mean'], 'cv_std': r['std'],
                     'diff_vs_all': float(diff.mean()), 'folds_better': int((diff < 0).sum())})
    table = pd.DataFrame(rows)
    reduced = table.iloc[1:]
    candidates = reduced[reduced['diff_vs_all'] <= 0]
    choice = candidates.sort_values('cv_mae').iloc[0]['variant'] if len(candidates) else 'all 10 features'
    table['chosen'] = table['variant'] == choice
    return table, variants[choice]


def tune_split(split_name, train_df):
    """Everything here sees training days only. The test frame is never passed in."""
    last_train_day = int(train_df['date_id'].max())
    folds = time_folds(train_df['date_id'].unique())
    check_no_test_days(folds, last_train_day)
    pd.DataFrame(describe_folds(folds)).to_csv(RES_M3 / f'cv_folds_{split_tag(split_name)}.csv', index=False)

    configs = sample_configs()
    log = run_search(train_df, split_name, configs, folds)
    params, trees, config_id = pick_best(log)
    checks, features = feature_check(train_df, params, trees, folds)
    checks.to_csv(RES_M3 / f'feature_check_{split_tag(split_name)}.csv', index=False)
    cv_mae = float(log.loc[log['config'] == config_id, 'cv_mae'].iloc[0])
    cv_std = float(log.loc[log['config'] == config_id, 'cv_std'].iloc[0])
    if features != FEATURES:
        rescored = cv_score(train_df, features, params, folds)
        cv_mae, cv_std, trees = rescored['mean'], rescored['std'], int(np.median(rescored['trees']))
    return {
        'params': params, 'n_estimators': trees, 'features': features, 'config': config_id,
        'cv_mae': cv_mae, 'cv_std': cv_std,
        'm2_cv_mae': float(log.loc[log['config'] == 0, 'cv_mae'].iloc[0]),
        'last_train_day': last_train_day,
    }


def save_best(best):
    path = MODELS_DIR / 'best_params.json'
    current = json.loads(path.read_text()) if path.exists() else {}
    current.update(best)
    path.write_text(json.dumps(current, indent=2))


def load_best():
    return json.loads((MODELS_DIR / 'best_params.json').read_text())
