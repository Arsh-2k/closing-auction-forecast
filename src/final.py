import json

import pandas as pd

from . import lgbm, tuning
from .config import MODELS_DIR, RES_M3, SPLITS, split_tag
from .data import load_preprocessed
from .metrics import mae
from .splits import clip_bounds, clip_X, clip_y, split_by_day
from .tiers import STRATEGIES, fit_one, fit_predict

ID_COLUMNS = ['stock_id', 'liquidity_tier', 'date_id', 'seconds_in_bucket', 'target']
_scored = set()


def select(xgb_best, lgbm_best, strategies):
    """All choices are made from CV on training days, before any test day is scored.
    Defaults (XGBoost, pooled) are replaced only by an option that wins on every split.
    The strategy comparison uses XGBoost, so if LightGBM wins, the pooled LightGBM model is used."""
    lgbm_wins = all(lgbm_best[s]['cv_mae'] < xgb_best[s]['cv_mae'] for s in SPLITS)
    family = 'LightGBM' if lgbm_wins else 'XGBoost'
    strategy = 'Pooled'
    if family == 'XGBoost':
        chosen = strategies[strategies['Chosen']]['Strategy'].unique()
        strategy = chosen[0] if len(chosen) else 'Pooled'
    return {'family': family, 'strategy': strategy, 'label': f'{family} {strategy.lower()}',
            'lgbm_wins_cv': lgbm_wins}


def fit_lgbm(train, test, best):
    bounds = clip_bounds(train)
    model = lgbm.lgbm_model(best['params'], best['n_estimators'])
    model.fit(clip_X(train, best['features'], bounds), clip_y(train['target'], bounds))
    return pd.Series(model.predict(clip_X(test, best['features'], bounds)), index=test.index), model


def score_test_once(split_name, selection, train, test, xgb_best, lgbm_best):
    if split_name in _scored:
        raise RuntimeError(f'test days of {split_name} were already scored in this run')
    _scored.add(split_name)
    if selection['family'] == 'LightGBM':
        pred, model = fit_lgbm(train, test, lgbm_best)
        model.booster_.save_model(str(MODELS_DIR / f'final_{split_tag(split_name)}.txt'))
    else:
        b = xgb_best
        pred = fit_predict(train, test, selection['strategy'], b['params'], b['n_estimators'], b['features'])
    print(f'TEST SCORED: {split_name} -> {selection["label"]}: MAE {mae(test["target"], pred):.4f}')
    return pred


def run():
    df = load_preprocessed()
    xgb_all, lgbm_all = tuning.load_best(), lgbm.load_best()
    strategies = pd.read_csv(RES_M3 / 'strategies_cv.csv')
    selection = select(xgb_all, lgbm_all, strategies)
    print('Selection made from CV only:', selection['label'])

    for split_name in SPLITS:
        train, test = split_by_day(df, split_name)
        xb, lb = xgb_all[split_name], lgbm_all[split_name]
        out = test[ID_COLUMNS].copy()
        out['mean_baseline'] = train['target'].mean()
        out['median_baseline'] = train['target'].median()
        out['final'] = score_test_once(split_name, selection, train, test, xb, lb)

        pooled, model = fit_one(train, test, xb['params'], xb['n_estimators'], xb['features'])
        model.save_model(str(MODELS_DIR / f'xgb_pooled_{split_tag(split_name)}.json'))
        out['XGBoost pooled'] = pooled
        for strategy in STRATEGIES[1:]:
            out[f'XGBoost {strategy.lower()}'] = fit_predict(train, test, strategy, xb['params'],
                                                             xb['n_estimators'], xb['features'])
        out['LightGBM pooled'] = fit_lgbm(train, test, lb)[0]
        out.to_csv(RES_M3 / f'final_predictions_{split_tag(split_name)}.csv', index=False)
        print(f'  {split_name}: alternatives scored for reporting only, after the selection was fixed')

    selection['features'] = {s: xgb_all[s]['features'] for s in SPLITS}
    (MODELS_DIR / 'selection.json').write_text(json.dumps(selection, indent=2))
    return selection
