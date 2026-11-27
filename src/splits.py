import numpy as np

from .config import CLIP_HIGH, CLIP_LOW, FEATURES, SPLITS


def cut_day(df, split_name):
    """First test day: days[int(frac * n_days)] on the sorted unique trading days."""
    days = np.sort(df['date_id'].unique())
    return int(days[int(SPLITS[split_name] * len(days))])


def split_by_day(df, split_name):
    cut = cut_day(df, split_name)
    return df[df['date_id'] < cut], df[df['date_id'] >= cut]


def training_days(df, split_name):
    """Only the rows a split may learn from. Tuning code receives nothing else."""
    return df[df['date_id'] < cut_day(df, split_name)].copy()


def clip_bounds(train):
    return {
        'low': train[FEATURES].quantile(CLIP_LOW),
        'high': train[FEATURES].quantile(CLIP_HIGH),
        'target_low': train['target'].quantile(CLIP_LOW),
        'target_high': train['target'].quantile(CLIP_HIGH),
    }


def clip_X(df, features, bounds):
    return df[features].clip(bounds['low'][features], bounds['high'][features], axis=1)


def clip_y(y, bounds):
    return y.clip(bounds['target_low'], bounds['target_high'])
