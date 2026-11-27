import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIG_M3, MODELS_DIR, RES_M2, RES_M3, SEED, SPLITS, TIER_ORDER, split_tag
from .metrics import big_move_direction, direction_accuracy, improvement, mae, rmse
from .plots import BLUE, GREY, MODEL_COLORS, ORANGE, RED, save

DARK_TEXT = '#1F2430'

MODELS = {
    'Mean baseline': ('final', 'mean_baseline'),
    'Median baseline': ('final', 'median_baseline'),
    'Zero baseline': (None, None),
    'Linear (M2)': ('m2', 'Linear'),
    'Polynomial deg 2 (M2)': ('m2', 'Polynomial (deg 2)'),
    'XGBoost untuned (M2)': ('m2', 'XGBoost'),
    'XGBoost tuned (M3)': ('final', 'XGBoost pooled'),
    'LightGBM tuned (M3)': ('final', 'LightGBM pooled'),
}
STRATEGY_COLUMNS = ['XGBoost pooled', 'XGBoost pooled + tier feature', 'XGBoost per tier', 'XGBoost per stock']
BANDS = [(0, 50, '0-50 s: no 60 s return yet'), (60, 290, '60-290 s'), (300, 530, '300-530 s: near/far published'),
         (540, 540, '540 s: last minute, ends at the close')]


def load_predictions(split_name):
    tag = split_tag(split_name)
    m2 = pd.read_csv(RES_M2 / f'predictions_{tag}.csv')
    fin = pd.read_csv(RES_M3 / f'final_predictions_{tag}.csv')
    keys = ['stock_id', 'date_id', 'seconds_in_bucket']
    assert (m2[keys].values == fin[keys].values).all(), 'test rows differ between stages'
    frame = fin.copy()
    for name, (source, column) in MODELS.items():
        if source == 'm2':
            frame[name] = m2[column].values
        elif source == 'final':
            frame[name] = fin[column].values
        else:
            frame[name] = 0.0
    frame['Final model'] = fin['final'].values
    return frame


def metric_row(split_name, name, y, pred, base_mean, base_median):
    score = mae(y, pred)
    return {'Split': split_name, 'Model': name, 'MAE': score, 'RMSE': rmse(y, pred),
            'Direction %': direction_accuracy(y, pred), 'Big-move direction %': big_move_direction(y, pred),
            'vs mean %': improvement(base_mean, score), 'vs median %': improvement(base_median, score)}


def results_table(frames, selection):
    rows = []
    for split_name, f in frames.items():
        base_mean = mae(f['target'], f['Mean baseline'])
        base_median = mae(f['target'], f['Median baseline'])
        for name in MODELS:
            rows.append(metric_row(split_name, name, f['target'], f[name], base_mean, base_median))
    table = pd.DataFrame(rows)
    table['Selected'] = False
    if selection['strategy'] == 'Pooled':
        final_name = 'LightGBM tuned (M3)' if selection['family'] == 'LightGBM' else 'XGBoost tuned (M3)'
        table['Selected'] = table['Model'] == final_name
        return table
    extra = []
    for split_name, f in frames.items():
        row = metric_row(split_name, f"Final: {selection['label']} (M3)", f['target'], f['Final model'],
                         mae(f['target'], f['Mean baseline']), mae(f['target'], f['Median baseline']))
        extra.append({**row, 'Selected': True})
    return pd.concat([table, pd.DataFrame(extra)], ignore_index=True)


def strategies_table(frames):
    rows = []
    for split_name, f in frames.items():
        base = mae(f['target'], f['Median baseline'])
        for column in STRATEGY_COLUMNS:
            row = {'Split': split_name, 'Strategy': column.replace('XGBoost ', ''), 'MAE': mae(f['target'], f[column])}
            row['vs median %'] = improvement(base, row['MAE'])
            for sid, part in f.groupby('stock_id'):
                row[f'stock {sid}'] = improvement(mae(part['target'], part['Median baseline']),
                                                  mae(part['target'], part[column]))
            rows.append(row)
    return pd.DataFrame(rows)


def day_bootstrap(f, model_col, base_col, n=2000, seed=SEED):
    """Resample whole test days. Every day has the same number of rows, so the mean daily gain equals the MAE gain."""
    gain = (f['target'] - f[base_col]).abs() - (f['target'] - f[model_col]).abs()
    daily = gain.groupby(f['date_id']).mean()
    rng = np.random.default_rng(seed)
    draws = daily.values[rng.integers(0, len(daily), size=(n, len(daily)))].mean(axis=1)
    return {'mean_gain_bps': float(daily.mean()), 'ci_low': float(np.percentile(draws, 2.5)),
            'ci_high': float(np.percentile(draws, 97.5)), 'days_won_pct': float((daily > 0).mean() * 100),
            'n_days': int(len(daily))}, draws


def bootstrap_table(frames):
    pairs = [('Final model', 'Median baseline'), ('Final model', 'Mean baseline'),
             ('XGBoost untuned (M2)', 'Median baseline'), ('Final model', 'XGBoost untuned (M2)')]
    rows, draws = [], {}
    for split_name, f in frames.items():
        subsets = (('all snapshots', f), ('without 540 s', f[f['seconds_in_bucket'] < 540]),
                   ('540 s only', f[f['seconds_in_bucket'] == 540]))
        for subset, part in subsets:
            for model_col, base_col in pairs:
                stats, d = day_bootstrap(part, model_col, base_col)
                rows.append({'Split': split_name, 'Snapshots': subset, 'Model': model_col, 'Compared with': base_col,
                             **stats})
                draws[(split_name, subset, model_col, base_col)] = d
    return pd.DataFrame(rows), draws


def error_tables(frames):
    by_stock, by_time, by_band, by_regime, deciles = [], [], [], [], []
    for split_name, f in frames.items():
        err_m = (f['target'] - f['Final model']).abs()
        err_b = (f['target'] - f['Median baseline']).abs()
        ordinary = f['seconds_in_bucket'] < 540
        for sid, idx in f.groupby('stock_id').groups.items():
            rest = idx[ordinary[idx].values]
            by_stock.append({'Split': split_name, 'Stock': sid, 'Tier': f.loc[idx, 'liquidity_tier'].iloc[0],
                             'Model MAE': err_m[idx].mean(), 'Median baseline MAE': err_b[idx].mean(),
                             'vs median %': improvement(err_b[idx].mean(), err_m[idx].mean()),
                             'vs median % without 540 s': improvement(err_b[rest].mean(), err_m[rest].mean()),
                             'Direction %': direction_accuracy(f.loc[idx, 'target'], f.loc[idx, 'Final model'])})
        for sec, idx in f.groupby('seconds_in_bucket').groups.items():
            by_time.append({'Split': split_name, 'Second': sec, 'Model MAE': err_m[idx].mean(),
                            'Median baseline MAE': err_b[idx].mean(),
                            'vs median %': improvement(err_b[idx].mean(), err_m[idx].mean())})
        for lo, hi, label in BANDS:
            idx = f.index[(f['seconds_in_bucket'] >= lo) & (f['seconds_in_bucket'] <= hi)]
            total_gain = (err_b - err_m).sum()
            by_band.append({'Split': split_name, 'Band': label, 'Rows': len(idx), 'Model MAE': err_m[idx].mean(),
                            'Share of total gain %': (err_b[idx] - err_m[idx]).sum() / total_gain * 100,
                            'Median baseline MAE': err_b[idx].mean(),
                            'vs median %': improvement(err_b[idx].mean(), err_m[idx].mean()),
                            'Direction %': direction_accuracy(f.loc[idx, 'target'], f.loc[idx, 'Final model'])})
        day_vol = f.groupby('date_id')['target'].std()
        quartile = pd.qcut(day_vol, 4, labels=['Q1 calm', 'Q2', 'Q3', 'Q4 volatile'])
        f_q = f['date_id'].map(quartile)
        for q in ['Q1 calm', 'Q2', 'Q3', 'Q4 volatile']:
            idx = f.index[f_q == q]
            by_regime.append({'Split': split_name, 'Regime': q, 'Days': int((quartile == q).sum()),
                              'Model MAE': err_m[idx].mean(), 'Median baseline MAE': err_b[idx].mean(),
                              'vs median %': improvement(err_b[idx].mean(), err_m[idx].mean())})
        bins = pd.qcut(f['Final model'], 10, labels=False, duplicates='drop')
        for b, idx in f.groupby(bins).groups.items():
            deciles.append({'Split': split_name, 'Decile': int(b) + 1, 'Mean prediction': f.loc[idx, 'Final model'].mean(),
                            'Mean actual': f.loc[idx, 'target'].mean(), 'Rows': len(idx),
                            'Direction %': direction_accuracy(f.loc[idx, 'target'], f.loc[idx, 'Final model'])})
    names = ['error_by_stock', 'error_by_time', 'error_by_band', 'error_by_regime', 'pred_deciles']
    tables = dict(zip(names, map(pd.DataFrame, [by_stock, by_time, by_band, by_regime, deciles])))
    for name, table in tables.items():
        table.to_csv(RES_M3 / f'{name}.csv', index=False)
    return tables


def fig_cv_tuning():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    best = json.loads((MODELS_DIR / 'best_params.json').read_text())
    for ax, split_name in zip(axes, SPLITS):
        log = pd.read_csv(RES_M3 / f'tuning_log_{split_tag(split_name)}.csv').sort_values('cv_mae').reset_index(drop=True)
        colors = [ORANGE if c == 0 else (BLUE if c == best[split_name]['config'] else GREY) for c in log['config']]
        ax.bar(range(len(log)), log['cv_mae'], color=colors)
        low, high = log['cv_mae'].min(), log['cv_mae'].max()
        ax.set_ylim(low - (high - low) * 0.6, high + (high - low) * 0.4)
        ax.set_title(f'{split_name}: 40 settings ranked by CV MAE')
        ax.set_xlabel('setting (sorted, best on the left)')
        ax.set_ylabel('mean CV MAE (bps)')
        ax.bar([0], [0], color=BLUE, label='chosen')
        ax.bar([0], [0], color=ORANGE, label='Milestone 2 setting')
        ax.legend(loc='upper left', fontsize=8)
    return save(fig, FIG_M3 / '10_cv_tuning.png')


def fig_cv_folds():
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    for ax, split_name in zip(axes, SPLITS):
        folds = pd.read_csv(RES_M3 / f'cv_folds_{split_tag(split_name)}.csv')
        last_train = int(folds['val_days'].iloc[-1].split('-')[1])
        for i, r in folds.iterrows():
            t0, t1 = map(int, r['train_days'].split('-'))
            v0, v1 = map(int, r['val_days'].split('-'))
            y = len(folds) - i
            ax.barh(y, t1 - t0 + 1, left=t0, color=BLUE, height=0.6)
            ax.barh(y, v1 - v0 + 1, left=v0, color=ORANGE, height=0.6)
            ax.text(v1 + 3, y, f'validate {v0}-{v1}', va='center', fontsize=7.5)
        last_day = int(pd.read_csv(RES_M3 / f'final_predictions_{split_tag(split_name)}.csv')['date_id'].max())
        ax.barh(0, last_day - last_train, left=last_train + 1, color='#D5D8DD', height=0.6)
        ax.text(last_train + 6, 0, f'test {last_train + 1}-{last_day}: never seen while tuning', va='center', fontsize=7.5,
                color=DARK_TEXT)
        ax.set_yticks(list(range(len(folds), 0, -1)) + [0], [f'fold {k}' for k in range(1, len(folds) + 1)] + ['test'])
        ax.set_title(f'{split_name}: expanding-window folds on training days')
        ax.grid(False)
    axes[1].set_xlabel('date_id (trading day)')
    axes[1].set_xlim(0, 560)
    return save(fig, FIG_M3 / '11_cv_folds.png')


def fig_strategies():
    table = pd.read_csv(RES_M3 / 'strategies_cv.csv')
    fig, ax = plt.subplots(figsize=(8, 3.6))
    order = ['Pooled + tier feature', 'Per tier', 'Per stock']
    width = 0.38
    for k, split_name in enumerate(SPLITS):
        part = table[table['Split'] == split_name].set_index('Strategy')
        diff = [part.loc[s, 'CV MAE'] - part.loc['Pooled', 'CV MAE'] for s in order]
        ax.bar(np.arange(3) + (k - 0.5) * width, diff, width, color=[BLUE, ORANGE][k], label=split_name)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(range(3), order)
    ax.set_ylabel('CV MAE minus pooled CV MAE (bps)')
    ax.set_title('Alternatives to one pooled model (above zero = worse than pooled)')
    ax.legend()
    return save(fig, FIG_M3 / '12_strategies.png')


def fig_deciles(tables):
    d = tables['pred_deciles']
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for split_name, color in zip(SPLITS, [BLUE, ORANGE]):
        part = d[d['Split'] == split_name]
        ax.plot(part['Mean prediction'], part['Mean actual'], 'o-', color=color, label=split_name)
    lim = max(d['Mean prediction'].abs().max(), d['Mean actual'].abs().max()) * 1.15
    ax.plot([-lim, lim], [-lim, lim], color=GREY, ls='--', lw=1, label='perfect calibration')
    ax.axhline(0, color='black', lw=0.6)
    ax.axvline(0, color='black', lw=0.6)
    ax.set_xlabel('mean prediction in decile (bps)')
    ax.set_ylabel('mean actual move in decile (bps)')
    ax.set_title('Larger predicted moves are followed by larger actual moves')
    ax.legend(fontsize=8)
    return save(fig, FIG_M3 / '13_pred_deciles.png')


def fig_by_time(tables):
    t = tables['error_by_time']
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for split_name, color in zip(SPLITS, [BLUE, ORANGE]):
        part = t[t['Split'] == split_name]
        ax.plot(part['Second'], part['vs median %'].clip(upper=4), 'o-', ms=3, color=color, label=split_name)
        last = part[part['Second'] == 540]['vs median %'].iloc[0]
        ax.annotate(f'{last:+.1f}%', (540, 4), xytext=(470, 3.3 if split_name == '70/30' else 2.6),
                    color=color, fontsize=9, arrowprops={'arrowstyle': '->', 'color': color, 'lw': 0.8})
    ax.axhline(0, color='black', lw=0.8)
    ax.axvline(300, color=GREY, ls='--', lw=1)
    ax.text(306, -1.6, 'near/far prices published', fontsize=8, color=GREY)
    ax.set_ylim(-2, 4.3)
    ax.set_xlabel('seconds since 15:50:00 (540 s = 15:59:00, whose 60 s window ends at the close)')
    ax.set_ylabel('MAE improvement vs median baseline (%)')
    ax.set_title('Where in the auction the model helps: mostly the last minute')
    ax.legend(loc='upper left')
    return save(fig, FIG_M3 / '14_error_by_time.png')


def fig_by_stock(tables, frames):
    s = tables['error_by_stock']
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, split_name in zip(axes, SPLITS):
        part = s[s['Split'] == split_name].copy()
        part['order'] = part['Tier'].map({t: i for i, t in enumerate(TIER_ORDER)})
        part = part.sort_values(['order', 'Stock'])
        f = frames[split_name]
        m2_gain = []
        for sid in part['Stock']:
            g = f[f['stock_id'] == sid]
            m2_gain.append(improvement(mae(g['target'], g['Median baseline']), mae(g['target'], g['XGBoost untuned (M2)'])))
        x = np.arange(len(part))
        ax.bar(x - 0.2, m2_gain, 0.4, color=ORANGE, label='XGBoost untuned (M2)')
        ax.bar(x + 0.2, part['vs median %'], 0.4, color=BLUE, label='Final model (M3)')
        ax.set_xticks(x, [f'{r.Stock}\n{r.Tier}' for r in part.itertuples()])
        ax.axhline(0, color='black', lw=0.8)
        ax.set_title(f'{split_name} split')
    axes[0].set_ylabel('MAE improvement vs median baseline (%)')
    axes[0].legend(fontsize=8)
    fig.suptitle('Gain on every stock, before and after tuning', fontweight='bold')
    return save(fig, FIG_M3 / '15_error_by_stock.png')


def fig_regime(tables):
    r = tables['error_by_regime']
    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels = ['Q1 calm', 'Q2', 'Q3', 'Q4 volatile']
    for k, split_name in enumerate(SPLITS):
        part = r[r['Split'] == split_name].set_index('Regime').loc[labels]
        ax.bar(np.arange(4) + (k - 0.5) * 0.38, part['vs median %'], 0.38, color=[BLUE, ORANGE][k], label=split_name)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(range(4), labels)
    ax.set_xlabel('test days grouped by how volatile the day was')
    ax.set_ylabel('MAE improvement vs median baseline (%)')
    ax.set_title('Performance in calm and volatile days')
    ax.legend()
    return save(fig, FIG_M3 / '16_error_by_regime.png')


def fig_bootstrap(boot, draws):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, split_name in zip(axes, SPLITS):
        d = draws[(split_name, 'all snapshots', 'Final model', 'Median baseline')]
        row = boot[(boot['Split'] == split_name) & (boot['Snapshots'] == 'all snapshots') &
                   (boot['Model'] == 'Final model') & (boot['Compared with'] == 'Median baseline')].iloc[0]
        ax.hist(d, bins=50, color=BLUE, alpha=0.85)
        ax.axvline(0, color=RED, lw=1.2, label='no gain')
        for v in (row['ci_low'], row['ci_high']):
            ax.axvline(v, color='black', ls='--', lw=1)
        ax.set_title(f'{split_name}: 95% CI {row["ci_low"]:.3f} to {row["ci_high"]:.3f} bps')
        ax.set_xlabel('mean MAE gain over median baseline (bps), 2,000 day resamples')
        ax.legend(fontsize=8)
    axes[0].set_ylabel('resamples')
    return save(fig, FIG_M3 / '17_bootstrap.png')


def fig_residuals(frames):
    f = frames['70/30']
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(-25, 25, 101)
    ax.hist((f['target'] - f['Median baseline']).clip(-25, 25), bins=bins, color=GREY, alpha=0.6, label='median baseline')
    ax.hist((f['target'] - f['Final model']).clip(-25, 25), bins=bins, color=BLUE, alpha=0.6, label='final model')
    ax.set_xlabel('error = actual - prediction (bps), clipped to ±25 for display')
    ax.set_ylabel('test snapshots')
    ax.set_title('70/30 errors: the model narrows the centre, the tails remain')
    ax.legend()
    return save(fig, FIG_M3 / '18_residuals.png')


def fig_model_comparison(table):
    names = [n for n in MODELS if n not in ('Zero baseline', 'Median baseline')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split_name in zip(axes, SPLITS):
        part = table[table['Split'] == split_name].set_index('Model').loc[names]
        ax.barh(names, part['vs median %'], color=[MODEL_COLORS[n] for n in names])
        for i, v in enumerate(part['vs median %']):
            ax.text(v + (0.02 if v >= 0 else -0.02), i, f'{v:+.2f}%', va='center', ha='left' if v >= 0 else 'right', fontsize=8)
        ax.axvline(0, color='black', lw=0.8)
        ax.set_title(f'{split_name} split')
        ax.set_xlabel('MAE improvement vs median baseline (%)')
        lim = part['vs median %'].abs().max() * 1.45
        ax.set_xlim(-lim, lim)
    axes[0].invert_yaxis()
    fig.suptitle('Every model against the strictest constant baseline', fontweight='bold')
    return save(fig, FIG_M3 / '24_model_comparison.png')


def last_minute_correlations():
    """Descriptive: how each feature relates to the target at 15:59:00 and at every other snapshot (all days)."""
    from .config import FEATURES
    from .data import load_preprocessed
    df = load_preprocessed()
    last = df['seconds_in_bucket'] == 540
    rows = [{'feature': c, 'corr_540s': df.loc[last, c].corr(df.loc[last, 'target']),
             'corr_other': df.loc[~last, c].corr(df.loc[~last, 'target'])} for c in FEATURES if c != 'seconds_in_bucket']
    rows.append({'feature': 'target std (bps)', 'corr_540s': df.loc[last, 'target'].std(),
                 'corr_other': df.loc[~last, 'target'].std()})
    table = pd.DataFrame(rows)
    table.to_csv(RES_M3 / 'last_minute_corr.csv', index=False)
    return table


def run():
    last_minute_correlations()
    selection = json.loads((MODELS_DIR / 'selection.json').read_text())
    frames = {s: load_predictions(s) for s in SPLITS}
    table = results_table(frames, selection)
    table.to_csv(RES_M3 / 'final_results.csv', index=False)
    strategies = strategies_table(frames)
    strategies.to_csv(RES_M3 / 'strategies_test.csv', index=False)
    boot, draws = bootstrap_table(frames)
    boot.to_csv(RES_M3 / 'bootstrap.csv', index=False)
    tables = error_tables(frames)
    fig_cv_tuning()
    fig_cv_folds()
    fig_strategies()
    fig_deciles(tables)
    fig_by_time(tables)
    fig_by_stock(tables, frames)
    fig_regime(tables)
    fig_bootstrap(boot, draws)
    fig_residuals(frames)
    fig_model_comparison(table)
    return table
