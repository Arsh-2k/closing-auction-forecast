import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from .config import APP_DATA_DIR, FIG_M3, GROUPS, MODELS_DIR, RES_M3, SEED, SPLITS, split_tag
from .data import load_preprocessed
from .plots import BLUE, GREEN, ORANGE, save
from .splits import clip_bounds, clip_X, split_by_day

GROUP_COLORS = {'A: Order book': BLUE, 'B: Auction': ORANGE, 'C: Market': GREEN}


def load_model(split_name):
    model = xgb.XGBRegressor()
    model.load_model(str(MODELS_DIR / f'xgb_pooled_{split_tag(split_name)}.json'))
    return model


def test_matrix(df, split_name, features):
    train, test = split_by_day(df, split_name)
    return clip_X(test, features, clip_bounds(train)), test


def contributions(model, X):
    """SHAP values from XGBoost's exact tree algorithm; the last column is the base value."""
    raw = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    values, base = raw[:, :-1], raw[:, -1]
    pred = model.predict(X)
    gap = float(np.max(np.abs(values.sum(axis=1) + base - pred)))
    assert gap < 1e-3, f'SHAP values do not add up to the prediction (max gap {gap})'
    return values, base, pred, gap


def stratified_sample(test, n_per_stock=1000):
    return test.groupby('stock_id', group_keys=False).sample(n=n_per_stock, random_state=SEED).index


def group_share(values, features):
    mean_abs = np.abs(values).mean(axis=0)
    importance = pd.DataFrame({'feature': features, 'mean_abs_shap': mean_abs})
    group_of = {f: g for g, cols in GROUPS.items() for f in cols}
    importance['group'] = importance['feature'].map(group_of)
    importance['share %'] = importance['mean_abs_shap'] / importance['mean_abs_shap'].sum() * 100
    return importance.sort_values('mean_abs_shap', ascending=False)


def fig_bar(importance):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    part = importance.iloc[::-1]
    ax.barh(part['feature'], part['mean_abs_shap'], color=[GROUP_COLORS[g] for g in part['group']])
    for g, c in GROUP_COLORS.items():
        ax.barh([part['feature'].iloc[-1]], [0], color=c, label=g)
    ax.set_xlabel('mean |SHAP value| (bps of predicted move)')
    ax.set_title('What the model relies on (70/30 final model, 5,000 test rows)')
    ax.legend(fontsize=8, loc='lower right')
    return save(fig, FIG_M3 / '19_shap_bar.png')


def fig_beeswarm(values, X, importance):
    order = importance['feature'].tolist()[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    rng = np.random.default_rng(SEED)
    for i, feature in enumerate(order):
        j = X.columns.get_loc(feature)
        v = X[feature].values
        lo, hi = np.percentile(v, [5, 95])
        colour = np.clip((v - lo) / (hi - lo + 1e-12), 0, 1)
        ax.scatter(values[:, j], i + rng.normal(0, 0.12, len(v)), c=colour, cmap='coolwarm', s=3, alpha=0.5)
    ax.set_yticks(range(len(order)), order)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_xlabel('SHAP value: effect on the predicted move (bps)')
    ax.set_title('Direction of each effect (red = high feature value, blue = low)')
    return save(fig, FIG_M3 / '20_shap_beeswarm.png')


def fig_dependence(values, X, importance):
    top = importance['feature'].tolist()[:3]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, feature in zip(axes, top):
        j = X.columns.get_loc(feature)
        sc = ax.scatter(X[feature], values[:, j], c=X['seconds_in_bucket'], cmap='viridis', s=3, alpha=0.5)
        ax.axhline(0, color='black', lw=0.6)
        ax.set_xlabel(feature)
        ax.set_title(feature)
    axes[0].set_ylabel('SHAP value (bps)')
    fig.colorbar(sc, ax=axes, shrink=0.8, label='seconds since 15:50')
    fig.suptitle('How the top three features move the prediction', fontweight='bold', y=1.02)
    fig.savefig(FIG_M3 / '21_shap_dependence.png', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return FIG_M3 / '21_shap_dependence.png'


def by_time(values, test_full, features):
    frame = pd.DataFrame(np.abs(values), columns=features, index=test_full.index)
    out = pd.DataFrame({'seconds_in_bucket': test_full['seconds_in_bucket']})
    for g, cols in GROUPS.items():
        out[g] = frame[[c for c in cols if c in features]].sum(axis=1)
    table = out.groupby('seconds_in_bucket').mean().reset_index()
    table.to_csv(RES_M3 / 'shap_by_time.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for g, c in GROUP_COLORS.items():
        ax.plot(table['seconds_in_bucket'], table[g], color=c, lw=2, label=g)
    ax.axvline(300, color='grey', ls='--', lw=1)
    ax.set_xlabel('seconds since 15:50:00')
    ax.set_ylabel('mean |SHAP| of the group (bps)')
    ax.set_title('Which signals matter at each moment of the auction')
    ax.legend(fontsize=8)
    save(fig, FIG_M3 / '22_shap_by_time.png')
    return table


def pick_examples(test_full, pred):
    y = test_full['target'].values
    correct = np.sign(y) == np.sign(pred)
    strong = np.where(correct, np.abs(pred), -1).argmax()
    error = np.abs(y - pred)
    worst = error.argmax()
    typical = np.abs(error - np.median(error)).argmin()
    return {'strong correct call': strong, 'largest error': worst, 'typical row': typical}


def fig_waterfalls(values, base, pred, X, test_full, examples):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (title, i) in zip(axes, examples.items()):
        contrib = pd.Series(values[i], index=X.columns)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:6][::-1]
        ax.barh(top.index, top.values, color=[GREEN if v > 0 else '#C0392B' for v in top.values])
        ax.axvline(0, color='black', lw=0.8)
        r = test_full.iloc[i]
        ax.set_title(f'{title}\nstock {int(r.stock_id)}, day {int(r.date_id)}, {int(r.seconds_in_bucket)} s', fontsize=10)
        ax.set_xlabel(f'base {base[i]:.2f} + effects = prediction {pred[i]:.2f}\nactual move {r.target:.2f} bps')
    fig.suptitle('Three single predictions explained', fontweight='bold')
    return save(fig, FIG_M3 / '23_shap_waterfalls.png')


def run():
    df = load_preprocessed()
    selection = json.loads((MODELS_DIR / 'selection.json').read_text())
    summary = {'explained_model': 'XGBoost pooled', 'selected_model': selection['label']}
    for split_name in SPLITS:
        features = selection['features'][split_name]
        model = load_model(split_name)
        X, test = test_matrix(df, split_name, features)
        values, base, pred, gap = contributions(model, X)
        summary[f'additivity_gap_{split_tag(split_name)}'] = gap
        shap_frame = pd.DataFrame(values, columns=features)
        shap_frame['base_value'] = base
        shap_frame.to_csv(APP_DATA_DIR / f'shap_{split_tag(split_name)}.csv', index=False)
        print(f'  {split_name}: SHAP additivity check passed (max gap {gap:.2e})')
        if split_name != '70/30':
            continue
        idx = stratified_sample(test)
        pos = test.index.get_indexer(idx)
        importance = group_share(values[pos], features)
        importance.to_csv(RES_M3 / 'shap_importance.csv', index=False)
        fig_bar(importance)
        fig_beeswarm(values[pos], X.iloc[pos], importance)
        fig_dependence(values[pos], X.iloc[pos], importance)
        by_time(values, test, features)
        last = (test['seconds_in_bucket'] == 540).values
        pd.DataFrame({'feature': features, 'mean_abs_shap_540s': np.abs(values[last]).mean(axis=0),
                      'mean_abs_shap_other': np.abs(values[~last]).mean(axis=0)}).sort_values(
            'mean_abs_shap_540s', ascending=False).to_csv(RES_M3 / 'shap_last_minute.csv', index=False)
        examples = pick_examples(test, pred)
        fig_waterfalls(values, base, pred, X, test, examples)
        summary['examples'] = {k: int(v) for k, v in examples.items()}
        shares = importance.groupby('group')['share %'].sum()
        summary['group_share'] = {g: float(v) for g, v in shares.items()}
    (RES_M3 / 'shap_summary.json').write_text(json.dumps(summary, indent=2))
    return summary
