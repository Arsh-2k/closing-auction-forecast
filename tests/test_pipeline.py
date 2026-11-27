import json

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, MODELS_DIR, PREPROCESSED_PATH, RES_M3, SPLITS
from src.cv import check_no_test_days, fold_data, time_folds
from src.splits import clip_bounds, cut_day, split_by_day, training_days

HAS_DATA = PREPROCESSED_PATH.exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason='data/optiver_preprocessed.csv not found')


def toy_frame(days=100, rows_per_day=20, seed=0):
    rng = np.random.default_rng(seed)
    n = days * rows_per_day
    frame = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    frame['date_id'] = np.repeat(np.arange(days), rows_per_day)
    frame['target'] = rng.normal(size=n)
    return frame


@pytest.fixture(scope='module')
def df():
    from src.data import load_preprocessed
    return load_preprocessed()


def test_folds_keep_time_order():
    folds = time_folds(np.arange(336))
    assert [(va.min(), va.max()) for _, va in folds] == [(200, 233), (234, 267), (268, 301), (302, 335)]
    for tr, va in folds:
        assert tr.max() < va.min()
        assert np.intersect1d(tr, va).size == 0


def test_folds_80_20_blocks():
    folds = time_folds(np.arange(384))
    assert [(va.min(), va.max()) for _, va in folds] == [(232, 269), (270, 307), (308, 345), (346, 383)]


def test_fold_check_catches_test_days():
    with pytest.raises(AssertionError):
        check_no_test_days(time_folds(np.arange(340)), last_train_day=335)


def test_clip_bounds_ignore_validation_rows():
    frame = toy_frame()
    folds = time_folds(frame['date_id'].unique())
    tr_days, va_days = folds[0]
    *_, before = fold_data(frame, tr_days, va_days, FEATURES)
    changed = frame.copy()
    changed.loc[changed['date_id'].isin(va_days), FEATURES] = 1e6
    *_, after = fold_data(changed, tr_days, va_days, FEATURES)
    pd.testing.assert_series_equal(before['high'], after['high'])


def test_validation_target_not_clipped():
    frame = toy_frame()
    tr_days, va_days = time_folds(frame['date_id'].unique())[0]
    frame.loc[frame['date_id'] == va_days[0], 'target'] = 99.0
    _, _, _, y_va, _ = fold_data(frame, tr_days, va_days, FEATURES)
    assert y_va.max() == 99.0


@needs_data
def test_split_sizes(df):
    sizes = {name: tuple(map(len, split_by_day(df, name))) for name in SPLITS}
    assert sizes == {'70/30': (92400, 39875), '80/20': (105600, 26675)}
    assert cut_day(df, '70/30') == 336 and cut_day(df, '80/20') == 384


@needs_data
def test_training_days_never_include_test(df):
    for name in SPLITS:
        assert training_days(df, name)['date_id'].max() == cut_day(df, name) - 1


@needs_data
def test_clean_data(df):
    assert df.shape == (132275, 14)
    assert df['stock_id'].value_counts().eq(26455).all()
    assert np.isfinite(df[FEATURES].to_numpy()).all()
    assert sorted(df['stock_id'].unique()) == [45, 89, 112, 143, 168]


@needs_data
def test_xgboost_is_reproducible(df):
    import xgboost as xgb
    train, test = split_by_day(df[df['date_id'] < 60], '70/30')
    bounds = clip_bounds(train)
    preds = []
    for _ in range(2):
        model = xgb.XGBRegressor(n_estimators=30, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                                 objective='reg:absoluteerror', tree_method='hist', random_state=42)
        model.fit(train[FEATURES].clip(bounds['low'], bounds['high'], axis=1), train['target'])
        preds.append(model.predict(test[FEATURES]))
    assert np.array_equal(preds[0], preds[1])


@needs_data
@pytest.mark.skipif(not (MODELS_DIR / 'xgb_pooled_70_30.json').exists(), reason='run the pipeline first')
def test_shap_values_add_up(df):
    from src.explain import contributions, load_model, test_matrix
    selection = json.loads((MODELS_DIR / 'selection.json').read_text())
    X, _ = test_matrix(df, '70/30', selection['features']['70/30'])
    *_, gap = contributions(load_model('70/30'), X.iloc[:200])
    assert gap < 1e-3


@pytest.mark.skipif(not (RES_M3 / 'final_results.csv').exists(), reason='run the pipeline first')
def test_milestone2_rows_present():
    results = pd.read_csv(RES_M3 / 'final_results.csv')
    assert {'Median baseline', 'XGBoost untuned (M2)', 'XGBoost tuned (M3)'} <= set(results['Model'])
