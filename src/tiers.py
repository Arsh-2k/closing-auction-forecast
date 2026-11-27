import numpy as np
import pandas as pd

from .config import RES_M3, SPLITS, TIER_CODE
from .cv import check_no_test_days, time_folds
from .metrics import mae
from .splits import clip_bounds, clip_X, clip_y, training_days
from .tuning import load_best, xgb_model

STRATEGIES = ['Pooled', 'Pooled + tier feature', 'Per tier', 'Per stock']
GROUP_COLUMN = {'Per tier': 'liquidity_tier', 'Per stock': 'stock_id'}


def fit_one(train, test, params, n_estimators, features, add_tier=False):
    """Clip bounds always come from the rows this model learns from."""
    bounds = clip_bounds(train)
    X_tr, X_te = clip_X(train, features, bounds), clip_X(test, features, bounds)
    if add_tier:
        X_tr = X_tr.assign(tier_code=train['liquidity_tier'].map(TIER_CODE))
        X_te = X_te.assign(tier_code=test['liquidity_tier'].map(TIER_CODE))
    model = xgb_model(params, n_estimators, early_stop=False)
    model.fit(X_tr, clip_y(train['target'], bounds))
    return pd.Series(model.predict(X_te), index=test.index), model


def fit_predict(train, test, strategy, params, n_estimators, features):
    if strategy not in GROUP_COLUMN:
        return fit_one(train, test, params, n_estimators, features, add_tier=strategy == 'Pooled + tier feature')[0]
    column = GROUP_COLUMN[strategy]
    preds = pd.Series(np.nan, index=test.index)
    for key, part in test.groupby(column):
        preds.loc[part.index] = fit_one(train[train[column] == key], part, params, n_estimators, features)[0]
    return preds


def cv_strategy(train_df, folds, strategy, best):
    scores = []
    for tr_days, va_days in folds:
        tr = train_df[train_df['date_id'].isin(tr_days)]
        va = train_df[train_df['date_id'].isin(va_days)]
        pred = fit_predict(tr, va, strategy, best['params'], best['n_estimators'], best['features'])
        scores.append(mae(va['target'], pred))
    return scores


def decide(table):
    """An alternative replaces the pooled model only if its CV MAE is lower on every split."""
    wide = table.pivot(index='Strategy', columns='Split', values='CV MAE')
    better = wide[(wide.lt(wide.loc['Pooled'])).all(axis=1)]
    if better.empty:
        return 'Pooled'
    return better.mean(axis=1).idxmin()


def run(df=None):
    from .data import load_preprocessed
    df = load_preprocessed() if df is None else df
    best_all = load_best()
    rows = []
    for split_name in SPLITS:
        train_df = training_days(df, split_name)
        folds = time_folds(train_df['date_id'].unique())
        check_no_test_days(folds, int(train_df['date_id'].max()))
        for strategy in STRATEGIES:
            scores = cv_strategy(train_df, folds, strategy, best_all[split_name])
            rows.append({'Split': split_name, 'Strategy': strategy, 'CV MAE': float(np.mean(scores)),
                         'CV std': float(np.std(scores)), **{f'fold_{k + 1}': s for k, s in enumerate(scores)}})
            print(f'  {split_name} {strategy:<22} CV MAE {rows[-1]["CV MAE"]:.4f}', flush=True)
    table = pd.DataFrame(rows)
    decision = decide(table)
    table['Chosen'] = table['Strategy'] == decision
    table.to_csv(RES_M3 / 'strategies_cv.csv', index=False)
    return table, decision
