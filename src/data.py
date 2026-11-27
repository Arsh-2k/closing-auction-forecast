import numpy as np
import pandas as pd

from .config import AUCTION, FEATURES, PREPROCESSED_PATH, RAW_PATH, SAVE_COLUMNS


def load_raw(path=RAW_PATH):
    return pd.read_csv(path)


def load_preprocessed(path=PREPROCESSED_PATH):
    return pd.read_csv(path, float_precision='round_trip')


def select_stocks(raw):
    """Three most liquid, the median and the least liquid stock by average matched_size."""
    liquidity = raw.groupby('stock_id')['matched_size'].mean().sort_values(ascending=False)
    ranked = liquidity.index.tolist()
    tiers = {sid: 'High' for sid in ranked[:3]}
    tiers[ranked[len(ranked) // 2]] = 'Mid'
    tiers[ranked[-1]] = 'Low'
    return tiers, liquidity


def add_market_features(raw):
    df = raw.sort_values(['stock_id', 'date_id', 'seconds_in_bucket']).reset_index(drop=True)
    df['imbalance_ratio'] = df['imbalance_size'] * df['imbalance_buy_sell_flag'] / (df['matched_size'] + 1)
    wap_before = df.groupby(['stock_id', 'date_id'])['wap'].shift(6)
    df['return_60s'] = (df['wap'] / wap_before - 1) * 1e4

    same_time = df.groupby(['date_id', 'seconds_in_bucket'])
    df['rel_imbalance'] = df['imbalance_ratio'] - same_time['imbalance_ratio'].transform('mean')
    df['rel_return_60s'] = df['return_60s'] - same_time['return_60s'].transform('mean')
    return df


def add_stock_features(df):
    df = df.copy()
    df['liquidity_imbalance'] = (df['bid_size'] - df['ask_size']) / (df['bid_size'] + df['ask_size'] + 1)
    df['spread'] = (df['ask_price'] - df['bid_price']) / df['wap'] * 1e4
    df['ref_price_dev'] = (df['wap'] - df['reference_price']) / df['reference_price'] * 1e4
    df['near_price_dev'] = (df['near_price'] - df['reference_price']) / df['reference_price'] * 1e4
    df['far_price_dev'] = (df['far_price'] - df['reference_price']) / df['reference_price'] * 1e4
    return df


def clean(df):
    df = df.dropna(subset=['target']).copy()
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    df[AUCTION] = df[AUCTION].fillna(0)
    df[['return_60s', 'rel_return_60s']] = df[['return_60s', 'rel_return_60s']].fillna(0)
    return df.dropna(subset=FEATURES).reset_index(drop=True)


def build_dataset(raw, tiers):
    market = add_market_features(raw)
    chosen = market[market['stock_id'].isin(list(tiers))]
    df = clean(add_stock_features(chosen))
    df['liquidity_tier'] = df['stock_id'].map(tiers)
    return df[SAVE_COLUMNS]


def save_preprocessed(df, path=PREPROCESSED_PATH):
    df[SAVE_COLUMNS].to_csv(path, index=False)
