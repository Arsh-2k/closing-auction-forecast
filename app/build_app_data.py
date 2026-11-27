import json
import shutil

import pandas as pd

from src.config import APP_DATA_DIR, FEATURES, MODELS_DIR, RES_M2, RES_M3, SPLITS, split_tag
from src.data import load_preprocessed
from src.splits import split_by_day

COPY = ['final_results.csv', 'bootstrap.csv', 'error_by_time.csv', 'error_by_stock.csv', 'error_by_band.csv',
        'error_by_regime.csv', 'pred_deciles.csv', 'shap_importance.csv', 'shap_by_time.csv', 'strategies_cv.csv',
        'strategies_test.csv']


def run():
    df = load_preprocessed()
    for split_name in SPLITS:
        tag = split_tag(split_name)
        _, test = split_by_day(df, split_name)
        fin = pd.read_csv(RES_M3 / f'final_predictions_{tag}.csv')
        m2 = pd.read_csv(RES_M2 / f'predictions_{tag}.csv')
        out = fin[['stock_id', 'liquidity_tier', 'date_id', 'seconds_in_bucket', 'target', 'median_baseline']].copy()
        out['prediction'] = fin['final']
        out['m2_xgboost'] = m2['XGBoost']
        for feature in FEATURES:
            if feature != 'seconds_in_bucket':
                out[feature] = test[feature].values
        out.to_csv(APP_DATA_DIR / f'predictions_{tag}.csv', index=False)
    for name in COPY:
        shutil.copy(RES_M3 / name, APP_DATA_DIR / name)
    shutil.copy(RES_M2 / 'experiments.csv', APP_DATA_DIR / 'm2_experiments.csv')
    meta = {
        'selection': json.loads((MODELS_DIR / 'selection.json').read_text()),
        'best_params': json.loads((MODELS_DIR / 'best_params.json').read_text()),
        'shap': json.loads((RES_M3 / 'shap_summary.json').read_text()),
    }
    (APP_DATA_DIR / 'meta.json').write_text(json.dumps(meta, indent=2))
    print(f'  app data written to {APP_DATA_DIR}')
