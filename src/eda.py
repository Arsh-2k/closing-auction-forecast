import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import FEATURES, FEATURE_SETS, FIG_M2, RES_M2, SPLITS, TIER_ORDER
from .plots import BLUE, GREY, ORANGE, TIER_COLORS, save
from .splits import cut_day


def target_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    y = df['target']
    ax.hist(y.clip(-30, 30), bins=120, color=BLUE, alpha=0.85)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_title('Target distribution: centred on zero with fat tails')
    ax.set_xlabel('60-second relative move (bps), clipped to ±30 for display')
    ax.set_ylabel('Snapshots')
    q1, q3 = y.quantile([0.25, 0.75])
    ax.text(0.98, 0.95, f'min {y.min():.1f}  max {y.max():.1f}\nIQR {q1:.2f} to {q3:.2f}\nmedian {y.median():.2f}',
            transform=ax.transAxes, ha='right', va='top', fontsize=9)
    return save(fig, FIG_M2 / '01_target_distribution.png')


def stock_profile(df):
    stats = df.groupby(['stock_id', 'liquidity_tier']).agg(spread=('spread', 'median'),
                                                           move=('target', lambda s: s.abs().mean())).reset_index()
    stats['order'] = stats['liquidity_tier'].map({t: i for i, t in enumerate(TIER_ORDER)})
    stats = stats.sort_values(['order', 'spread'])
    labels = [f"{r.stock_id}\n{r.liquidity_tier}" for r in stats.itertuples()]
    colors = [TIER_COLORS[t] for t in stats['liquidity_tier']]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].bar(labels, stats['spread'], color=colors)
    axes[0].set_yscale('log')
    axes[0].set_title('Median bid-ask spread')
    axes[0].set_ylabel('bps (log scale)')
    axes[1].bar(labels, stats['move'], color=colors)
    axes[1].set_title('Average size of the target move')
    axes[1].set_ylabel('mean |target| (bps)')
    return save(fig, FIG_M2 / '02_stock_profile.png')


def correlation(df):
    corr = df[FEATURES + ['target']].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha='right')
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center', fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title('Feature correlation: every single feature is weakly linked to the target')
    return save(fig, FIG_M2 / '03_correlation.png')


def move_by_time(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    for tier in TIER_ORDER:
        part = df[df['liquidity_tier'] == tier]
        line = part.groupby('seconds_in_bucket')['target'].apply(lambda s: s.abs().mean())
        ax.plot(line.index, line.values, color=TIER_COLORS[tier], lw=2, label=tier)
    ax.axvline(300, color=GREY, ls='--', lw=1)
    ax.text(305, ax.get_ylim()[1] * 0.95, 'near/far prices published', fontsize=8, color=GREY, va='top')
    ax.set_title('Size of the 60-second move through the auction')
    ax.set_xlabel('Seconds since 15:50:00')
    ax.set_ylabel('mean |target| (bps)')
    ax.legend(title='Liquidity tier')
    return save(fig, FIG_M2 / '04_move_by_time.png')


def split_timeline(df):
    last = int(df['date_id'].max())
    fig, ax = plt.subplots(figsize=(8, 2.4))
    for i, name in enumerate(SPLITS):
        cut = cut_day(df, name)
        ax.barh(i, cut, color=BLUE, height=0.5)
        ax.barh(i, last - cut + 1, left=cut, color=ORANGE, height=0.5)
        ax.text(cut / 2, i, f'train 0-{cut - 1}', ha='center', va='center', color='white', fontsize=9)
        ax.text(cut + (last - cut) / 2, i, f'test {cut}-{last}', ha='center', va='center', color='white', fontsize=9)
    ax.set_yticks([0, 1], list(SPLITS))
    ax.set_xlabel('date_id (trading day)')
    ax.set_title('Chronological splits: the model is always tested on later days')
    ax.grid(False)
    return save(fig, FIG_M2 / '05_split_timeline.png')


def ablation(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    models = ['Linear', 'Polynomial (deg 2)', 'XGBoost']
    width = 0.26
    for ax, split_name in zip(axes, SPLITS):
        part = results[(results['Split'] == split_name) & (results['Features'] != '-')]
        for k, set_name in enumerate(FEATURE_SETS):
            vals = [part[(part['Model'] == m) & (part['Features'] == set_name)]['Improvement %'].iloc[0] for m in models]
            ax.bar(np.arange(3) + (k - 1) * width, vals, width, label=set_name,
                   color=[GREY, ORANGE, BLUE][k])
        ax.axhline(0, color='black', lw=0.8)
        ax.set_xticks(range(3), ['Linear', 'Polynomial', 'XGBoost'])
        ax.set_title(f'{split_name} split')
    axes[0].set_ylabel('MAE improvement vs mean baseline (%)')
    axes[1].legend(loc='lower left', fontsize=8)
    fig.suptitle('Milestone 2: only XGBoost beats the baseline, and market context adds most', fontweight='bold')
    return save(fig, FIG_M2 / '06_m2_ablation.png')


def per_stock(per_stock_df):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    stocks = per_stock_df[per_stock_df['Split'] == '70/30'].sort_values('Improvement %')['Stock'].tolist()
    width = 0.38
    for k, split_name in enumerate(SPLITS):
        part = per_stock_df[per_stock_df['Split'] == split_name].set_index('Stock').loc[stocks]
        ax.bar(np.arange(len(stocks)) + (k - 0.5) * width, part['Improvement %'], width,
               color=[BLUE, ORANGE][k], label=split_name)
    tiers = per_stock_df.drop_duplicates('Stock').set_index('Stock')['Tier']
    ax.set_xticks(range(len(stocks)), [f'{s}\n{tiers[s]}' for s in stocks])
    ax.axhline(0, color='black', lw=0.8)
    ax.set_ylabel('MAE improvement vs mean baseline (%)')
    ax.set_title('Milestone 2: untuned XGBoost beats the baseline on every stock')
    ax.legend()
    return save(fig, FIG_M2 / '07_m2_per_stock.png')


def run(df):
    results = pd.read_csv(RES_M2 / 'experiments.csv')
    per_stock_df = pd.read_csv(RES_M2 / 'per_stock.csv')
    paths = [target_distribution(df), stock_profile(df), correlation(df), move_by_time(df),
             split_timeline(df), ablation(results), per_stock(per_stock_df)]
    summary = {
        'rows': len(df), 'stocks': df['stock_id'].nunique(), 'days': df['date_id'].nunique(),
        'target_min': df['target'].min(), 'target_max': df['target'].max(),
        'target_q1': df['target'].quantile(0.25), 'target_q3': df['target'].quantile(0.75),
        'target_median': df['target'].median(), 'target_std': df['target'].std(),
    }
    for tier in TIER_ORDER:
        summary[f'spread_median_{tier}'] = df[df['liquidity_tier'] == tier]['spread'].median()
    corr = df[FEATURES + ['target']].corr()['target'].drop('target')
    summary['strongest_feature'] = corr.abs().idxmax()
    summary['strongest_corr'] = corr[corr.abs().idxmax()]
    summary['corr_imb_relimb'] = df['imbalance_ratio'].corr(df['rel_imbalance'])
    pd.Series(summary).to_csv(RES_M2 / 'eda_summary.csv', header=['value'])
    return paths
