import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler

from .config import EARLY_STOP, MAX_TREES, MODELS_DIR, N_JOBS, N_SEARCH_LGBM, RES_M3, SEED, split_tag
from .cv import check_no_test_days, fold_data, time_folds
from .metrics import mae

LGBM_GRID = {
    'num_leaves': [15, 31, 63],
    'learning_rate': [0.02, 0.05, 0.1],
    'min_child_samples': [20, 50, 100, 200],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'subsample': [0.7, 0.8, 1.0],
    'reg_lambda': [0, 1, 10],
}
FIXED = {'objective': 'l1', 'random_state': SEED, 'n_jobs': N_JOBS, 'deterministic': True,
         'force_row_wise': True, 'subsample_freq': 1, 'verbose': -1}


def sample_configs(n=N_SEARCH_LGBM, seed=SEED):
    sampled = ParameterSampler(LGBM_GRID, n_iter=n, random_state=seed)
    return [{k: float(v) if isinstance(v, float) else int(v) for k, v in c.items()} for c in sampled]


def lgbm_model(params, n_estimators=MAX_TREES):
    return lgb.LGBMRegressor(**FIXED, **params, n_estimators=n_estimators)


def cv_score(df_train, features, params, folds):
    scores, best = [], []
    for tr_days, va_days in folds:
        X_tr, y_tr, X_va, y_va, _ = fold_data(df_train, tr_days, va_days, features)
        model = lgbm_model(params)
        model.fit(X_tr, y_tr, eval_X=X_va, eval_y=y_va, eval_metric='l1',
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        best.append(model.best_iteration_)
        scores.append(mae(y_va, model.predict(X_va, num_iteration=model.best_iteration_)))
    return {'folds': scores, 'mean': float(np.mean(scores)), 'std': float(np.std(scores)), 'trees': best}


def tune_split(split_name, train_df, features):
    """Same folds, same clipping, same training days as the XGBoost search."""
    folds = time_folds(train_df['date_id'].unique())
    check_no_test_days(folds, int(train_df['date_id'].max()))
    rows = []
    for i, params in enumerate(sample_configs()):
        start = time.time()
        r = cv_score(train_df, features, params, folds)
        rows.append({'config': i, **params, **{f'fold_{k + 1}': s for k, s in enumerate(r['folds'])},
                     'cv_mae': r['mean'], 'cv_std': r['std'], 'trees': int(np.median(r['trees']))})
        print(f'  {split_name} LightGBM config {i:>2}: CV MAE {r["mean"]:.4f}  trees {rows[-1]["trees"]:>4}  '
              f'({time.time() - start:.0f}s)', flush=True)
    log = pd.DataFrame(rows)
    log.to_csv(RES_M3 / f'tuning_log_lgbm_{split_tag(split_name)}.csv', index=False)
    best = log.sort_values(['cv_mae', 'num_leaves', 'trees']).iloc[0]
    params = {k: int(best[k]) if k in ('num_leaves', 'min_child_samples') else float(best[k]) for k in LGBM_GRID}
    return {'params': params, 'n_estimators': int(best['trees']), 'features': features,
            'cv_mae': float(best['cv_mae']), 'cv_std': float(best['cv_std']), 'config': int(best['config'])}


def save_best(best):
    path = MODELS_DIR / 'best_params_lgbm.json'
    current = json.loads(path.read_text()) if path.exists() else {}
    current.update(best)
    path.write_text(json.dumps(current, indent=2))


def load_best():
    return json.loads((MODELS_DIR / 'best_params_lgbm.json').read_text())
