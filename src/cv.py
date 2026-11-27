import numpy as np

from .config import CV_FOLDS, CV_VAL_SHARE
from .splits import clip_bounds, clip_X, clip_y


def time_folds(train_days, n_folds=CV_FOLDS, val_share=CV_VAL_SHARE):
    """Expanding-window folds on whole trading days, validation always after training.
    No purge gap is needed: the 60-second target never crosses a day boundary."""
    days = np.sort(np.unique(train_days))
    size = int(round(val_share * len(days)))
    folds = []
    for k in range(n_folds):
        start = len(days) - (n_folds - k) * size
        tr_days, va_days = days[:start], days[start:start + size]
        assert tr_days.max() < va_days.min(), 'validation must come after training'
        assert np.intersect1d(tr_days, va_days).size == 0, 'a day is in both parts of a fold'
        folds.append((tr_days, va_days))
    return folds


def check_no_test_days(folds, last_train_day):
    for tr_days, va_days in folds:
        assert tr_days.max() <= last_train_day and va_days.max() <= last_train_day, 'fold touches a test day'


def fold_data(df_train, tr_days, va_days, features):
    """Clip bounds come from the fold's training days only; validation target stays unclipped."""
    tr = df_train[df_train['date_id'].isin(tr_days)]
    va = df_train[df_train['date_id'].isin(va_days)]
    bounds = clip_bounds(tr)
    return clip_X(tr, features, bounds), clip_y(tr['target'], bounds), clip_X(va, features, bounds), va['target'], bounds


def describe_folds(folds):
    return [{'fold': i + 1, 'train_days': f'{tr.min()}-{tr.max()}', 'val_days': f'{va.min()}-{va.max()}',
             'n_train_days': len(tr), 'n_val_days': len(va)} for i, (tr, va) in enumerate(folds)]
