"""Dark-theme versions of the key charts for the slides, drawn from the same result files."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import RES_M3, SPLITS, TIER_ORDER
from src.evaluate import day_bootstrap, load_predictions

# terminal theme to match the slides; series colours checked for colour-blind separation (OKLab, >= 8)
BG, PANEL, INK, MUTED, GRID = '#050806', '#050806', '#D7FBE0', '#7FA88A', '#1E3324'
BLUE, ORANGE, GREEN, RED, PURPLE = '#00E676', '#B388FF', '#FF80AB', '#FF5252', '#B388FF'


def style():
    plt.rcParams.update({
        'figure.facecolor': BG, 'axes.facecolor': PANEL, 'savefig.facecolor': BG, 'text.color': INK,
        'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': GRID,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
        'grid.alpha': 0.6, 'font.size': 13, 'axes.titlesize': 15, 'axes.titleweight': 'bold',
        'axes.titlecolor': INK, 'legend.frameon': False, 'font.family': 'DejaVu Sans',
    })


def save(fig, out, name):
    path = out / name
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path


def model_comparison(f, out):
    names = ['Mean baseline', 'Linear (M2)', 'Polynomial deg 2 (M2)', 'XGBoost untuned (M2)', 'LightGBM tuned (M3)',
             'XGBoost tuned (M3)']
    colors = [MUTED, '#3D5A45', '#3D5A45', ORANGE, GREEN, BLUE]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, s in zip(axes, SPLITS):
        vals = [f.r(s, n, 'vs median %') for n in names]
        ax.barh(names, vals, color=colors, height=0.62)
        for i, v in enumerate(vals):
            ax.text(v + (0.03 if v >= 0 else -0.03), i, f'{v:+.2f}%', va='center',
                    ha='left' if v >= 0 else 'right', fontsize=12, color=INK)
        ax.axvline(0, color=INK, lw=1)
        lim = max(abs(min(vals)), abs(max(vals))) * 1.55
        ax.set_xlim(-lim, lim)
        ax.set_title(f'{s} split')
        ax.set_xlabel('MAE gain vs median baseline (%)')
    axes[0].invert_yaxis()
    return save(fig, out, 'd_models.png')


def bootstrap(f, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, s in zip(axes, SPLITS):
        _, draws = day_bootstrap(load_predictions(s), 'Final model', 'Median baseline')
        ax.hist(draws, bins=50, color=BLUE, alpha=0.9)
        ax.axvline(0, color=RED, lw=2, label='no gain')
        for v in (f.b(s, column='ci_low'), f.b(s, column='ci_high')):
            ax.axvline(v, color=INK, ls='--', lw=1.2)
        ax.set_title(f'{s}: 95% CI {f.ci(s)}')
        ax.set_xlabel('mean gain over median baseline (bps)')
        ax.legend(loc='upper left')
    return save(fig, out, 'd_bootstrap.png')


def folds(f, out):
    fig, ax = plt.subplots(figsize=(12, 3.8))
    fo = f.folds['70/30']
    for i, r in fo.iterrows():
        t0, t1 = map(int, r['train_days'].split('-'))
        v0, v1 = map(int, r['val_days'].split('-'))
        y = len(fo) - i
        ax.barh(y, t1 - t0 + 1, left=t0, color=BLUE, height=0.6)
        ax.barh(y, v1 - v0 + 1, left=v0, color=ORANGE, height=0.6)
        ax.text(t0 + 6, y, f'fold {i + 1}: train 0-{t1}', va='center', fontsize=11, color='#050806')
    first_test = int(fo['val_days'].iloc[-1].split('-')[1]) + 1
    last_day = int(load_predictions('70/30')['date_id'].max())
    ax.barh(0, last_day - first_test + 1, left=first_test, color='#12201A', height=0.6, hatch='//', edgecolor=MUTED)
    ax.text(first_test + 6, 0, f'test {first_test}-{last_day}: locked', va='center', fontsize=11, color=INK)
    ax.set_yticks([])
    ax.set_xlabel('trading day (date_id)')
    ax.set_xlim(0, 490)
    ax.grid(False)
    ax.set_title('70/30: tuning only ever sees training days, validation always comes later')
    return save(fig, out, 'd_folds.png')


def tuning(f, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, s in zip(axes, SPLITS):
        log = f.logs[s].sort_values('cv_mae').reset_index(drop=True)
        best = f.best[s]['config']
        colors = [ORANGE if c == 0 else (BLUE if c == best else '#2A4031') for c in log['config']]
        ax.bar(range(len(log)), log['cv_mae'], color=colors)
        lo, hi = log['cv_mae'].min(), log['cv_mae'].max()
        ax.set_ylim(lo - (hi - lo) * 0.5, hi + (hi - lo) * 0.3)
        ax.set_title(f'{s}: {len(log)} settings, range {hi - lo:.4f} bps')
        ax.set_xlabel('settings ranked by CV MAE')
        ax.set_ylabel('CV MAE (bps)')
    axes[0].bar([0], [0], color=BLUE, label='chosen')
    axes[0].bar([0], [0], color=ORANGE, label='Milestone 2 setting')
    axes[0].legend(loc='upper left', fontsize=11)
    return save(fig, out, 'd_tuning.png')


def by_time(f, out):
    t = pd.read_csv(RES_M3 / 'error_by_time.csv')
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for s, c in zip(SPLITS, [BLUE, ORANGE]):
        part = t[t['Split'] == s]
        ax.plot(part['Second'], part['vs median %'], color=c, lw=2.2, marker='o', ms=3, label=s)
    ax.axhline(0, color=INK, lw=1)
    ax.axvline(300, color=MUTED, ls='--', lw=1)
    ax.annotate('15:59:00\nwindow ends\nat the close', (540, t['vs median %'].max() * 0.85), xytext=(380, 9),
                color=INK, fontsize=11, arrowprops={'arrowstyle': '->', 'color': INK})
    ax.set_xlabel('seconds since 15:50:00')
    ax.set_ylabel('MAE gain vs baseline (%)')
    ax.set_title('Gain at each second of the auction')
    ax.legend(loc='upper left')
    return save(fig, out, 'd_time.png')


def by_stock(f, out):
    s = f.stock.copy()
    s['order'] = s['Tier'].map({t: i for i, t in enumerate(TIER_ORDER)})
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    width = 0.38
    for k, (split, c) in enumerate(zip(SPLITS, [BLUE, ORANGE])):
        part = s[s['Split'] == split].sort_values(['order', 'Stock'])
        ax.bar(np.arange(len(part)) + (k - 0.5) * width, part['vs median %'], width, color=c, label=split)
    ax.set_xticks(range(len(part)), [f'{r.Stock}\n{r.Tier}' for r in part.itertuples()])
    ax.axhline(0, color=INK, lw=1)
    ax.set_ylabel('MAE gain vs baseline (%)')
    ax.set_title('Gain on every stock')
    ax.legend()
    return save(fig, out, 'd_stock.png')


def shap_bar(f, out):
    imp = f.shap.iloc[::-1]
    colors = {'A: Order book': BLUE, 'B: Auction': ORANGE, 'C: Market': GREEN}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(imp['feature'], imp['mean_abs_shap'], color=[colors[g] for g in imp['group']])
    for g, c in colors.items():
        ax.barh([imp['feature'].iloc[-1]], [0], color=c, label=g)
    ax.set_xlabel('mean |SHAP| (bps)')
    ax.set_title('What drives the forecast')
    ax.legend(loc='lower right', fontsize=10)
    return save(fig, out, 'd_shap.png')


def shap_time(f, out):
    t = pd.read_csv(RES_M3 / 'shap_by_time.csv')
    colors = {'A: Order book': BLUE, 'B: Auction': ORANGE, 'C: Market': GREEN}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for g, c in colors.items():
        ax.plot(t['seconds_in_bucket'], t[g], color=c, lw=2.4, label=g)
    ax.axvline(300, color=MUTED, ls='--', lw=1)
    ax.set_xlabel('seconds since 15:50:00')
    ax.set_ylabel('mean |SHAP| of group (bps)')
    ax.set_title('Which signals matter when')
    ax.legend(fontsize=10)
    return save(fig, out, 'd_shap_time.png')


def m2_recap(f, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    models = ['Linear', 'Polynomial (deg 2)', 'XGBoost']
    labels = ['Linear', 'Polynomial', 'XGBoost']
    width = 0.38
    for k, (s, c) in enumerate(zip(SPLITS, [BLUE, ORANGE])):
        vals = [f.m2r(s, m, column='Improvement %') for m in models]
        ax.bar(np.arange(3) + (k - 0.5) * width, vals, width, color=c, label=s)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(range(3), labels)
    ax.set_ylabel('MAE gain vs mean baseline (%)')
    ax.set_title('Milestone 2, all 10 features: only XGBoost beat the baseline')
    ax.legend()
    return save(fig, out, 'd_m2.png')


def run(f, out):
    style()
    out.mkdir(parents=True, exist_ok=True)
    return {fn.__name__: fn(f, out) for fn in
            [model_comparison, bootstrap, folds, tuning, by_time, by_stock, shap_bar, shap_time, m2_recap]}
