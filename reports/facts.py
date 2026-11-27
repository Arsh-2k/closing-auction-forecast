"""One place that reads every saved result, so the report, deck and viva guide always quote the same numbers."""
import json

import pandas as pd

from src.config import FIG_M2, FIG_M3, MODELS_DIR, RES_M2, RES_M3, SPLITS, split_tag

REPO = 'https://github.com/Arsh-2k/closing-auction-forecast'
# XGBoost test MAE as submitted in Milestone 2 (other machine and library version)
M2_SUBMITTED = {'70/30': 4.9589, '80/20': 4.7310}
TUNED, UNTUNED, LGBM = 'XGBoost tuned (M3)', 'XGBoost untuned (M2)', 'LightGBM tuned (M3)'


class Facts:
    def __init__(self):
        self.results = pd.read_csv(RES_M3 / 'final_results.csv')
        self.boot = pd.read_csv(RES_M3 / 'bootstrap.csv')
        self.m2 = pd.read_csv(RES_M2 / 'experiments.csv')
        self.eda = pd.read_csv(RES_M2 / 'eda_summary.csv', index_col=0)['value']
        self.best = json.loads((MODELS_DIR / 'best_params.json').read_text())
        self.lgbm = json.loads((MODELS_DIR / 'best_params_lgbm.json').read_text())
        self.selection = json.loads((MODELS_DIR / 'selection.json').read_text())
        self.strat_cv = pd.read_csv(RES_M3 / 'strategies_cv.csv')
        self.band_table = pd.read_csv(RES_M3 / 'error_by_band.csv')
        self.last_corr = pd.read_csv(RES_M3 / 'last_minute_corr.csv')
        self.shap_last = pd.read_csv(RES_M3 / 'shap_last_minute.csv')
        self.stock = pd.read_csv(RES_M3 / 'error_by_stock.csv')
        self.deciles_table = pd.read_csv(RES_M3 / 'pred_deciles.csv')
        self.shap = pd.read_csv(RES_M3 / 'shap_importance.csv')
        self.shap_summary = json.loads((RES_M3 / 'shap_summary.json').read_text())
        self.folds = {s: pd.read_csv(RES_M3 / f'cv_folds_{split_tag(s)}.csv') for s in SPLITS}
        self.logs = {s: pd.read_csv(RES_M3 / f'tuning_log_{split_tag(s)}.csv') for s in SPLITS}
        self.feature_checks = {s: pd.read_csv(RES_M3 / f'feature_check_{split_tag(s)}.csv') for s in SPLITS}
        self.fig2, self.fig3 = FIG_M2, FIG_M3
        self.final_model = self._final_name()

    def _final_name(self):
        chosen = self.results[self.results['Selected']]
        return chosen['Model'].iloc[0] if len(chosen) else TUNED

    def r(self, split, model, column='MAE'):
        part = self.results[(self.results['Split'] == split) & (self.results['Model'] == model)]
        return float(part[column].iloc[0])

    def m2r(self, split, model, features='C: + Market', column='MAE'):
        part = self.m2[(self.m2['Split'] == split) & (self.m2['Model'] == model) & (self.m2['Features'] == features)]
        return float(part[column].iloc[0])

    def b(self, split, model='Final model', against='Median baseline', column='mean_gain_bps', subset='all snapshots'):
        part = self.boot[(self.boot['Split'] == split) & (self.boot['Model'] == model) &
                         (self.boot['Compared with'] == against) & (self.boot['Snapshots'] == subset)]
        return float(part[column].iloc[0])

    def ci(self, split, model='Final model', against='Median baseline', subset='all snapshots'):
        lo = self.b(split, model, against, 'ci_low', subset)
        hi = self.b(split, model, against, 'ci_high', subset)
        return f'{num(lo)} to {num(hi)} bps'

    def ci_excludes_zero(self, model='Final model', against='Median baseline', subset='all snapshots'):
        return all(self.b(s, model, against, 'ci_low', subset) > 0 for s in SPLITS)

    def band(self, split, start, column='vs median %'):
        part = self.band_table[(self.band_table['Split'] == split) & (self.band_table['Band'].str.startswith(start))]
        return float(part[column].iloc[0])

    def corr_540(self, feature, column='corr_540s'):
        return float(self.last_corr.set_index('feature').loc[feature, column])

    def tuning_helped(self):
        return all(self.r(s, TUNED) < self.r(s, UNTUNED) for s in SPLITS)

    def tuning_better_on(self):
        """Splits on which the tuned model has the lower test MAE than the untuned Milestone 2 model."""
        return [s for s in SPLITS if self.r(s, TUNED) < self.r(s, UNTUNED)]

    def ci_above_zero(self, split, model='Final model', against='Median baseline', subset='all snapshots'):
        return self.b(split, model, against, 'ci_low', subset) > 0

    def share_word(self, split):
        x = self.share_540(split)
        if x >= 80: return 'most'
        if x >= 60: return 'about two-thirds'
        if x >= 40: return 'about half'
        return 'about a third' if x >= 25 else 'a small part'

    def share_phrase(self):
        a, b = SPLITS
        wa, wb = self.share_word(a), self.share_word(b)
        if wa == wb:
            return f'{wa} ({self.share_540(a):.0f}% on {a} and {self.share_540(b):.0f}% on {b})'
        return f'{wa} on {a} ({self.share_540(a):.0f}%) and {wb.replace("about ", "about ")} on {b} ({self.share_540(b):.0f}%)'

    def dropped(self, split):
        """Feature removed by the feature check on this split, or None."""
        v = self.feature_choice(split)
        return v.replace('without ', '') if v.startswith('without') else None

    def top_shap_540(self, n=3):
        sl = self.shap_last.sort_values('mean_abs_shap_540s', ascending=False)
        return sl['feature'].head(n).tolist()

    def stocks_won(self, column='vs median %'):
        return int((self.stock[column] > 0).sum()), len(self.stock)

    def stocks_lost_rest(self):
        """Stocks below the baseline on every split once 15:59:00 is removed."""
        lost = self.stock[self.stock['vs median % without 540 s'] <= 0].groupby('Stock')['Split'].nunique()
        return sorted(lost[lost == len(SPLITS)].index.tolist())

    def market_relative_share(self):
        return float(self.shap.set_index('feature').reindex(['rel_imbalance', 'rel_return_60s'])['share %'].fillna(0).sum())

    def in_shap(self, feature):
        return feature in set(self.shap['feature'])

    def share_540(self, split):
        return self.band(split, '540', 'Share of total gain %')

    def deciles(self, split='70/30'):
        d = self.deciles_table[self.deciles_table['Split'] == split]
        return d['Mean prediction'].tolist(), d['Mean actual'].tolist()

    def feature_choice(self, split):
        fc = self.feature_checks[split]
        return fc[fc['chosen']]['variant'].iloc[0]

    def group_share(self):
        return self.shap_summary['group_share']

    def lgbm_wins(self):
        return [s for s in SPLITS if self.lgbm[s]['cv_mae'] < self.best[s]['cv_mae']]

    def strategy_cv(self, split, strategy):
        part = self.strat_cv[(self.strat_cv['Split'] == split) & (self.strat_cv['Strategy'] == strategy)]
        return float(part['CV MAE'].iloc[0])

    def decile_ends(self, split='70/30'):
        d = self.deciles_table[self.deciles_table['Split'] == split]
        return float(d['Mean actual'].iloc[0]), float(d['Mean actual'].iloc[-1])


def num(x):
    return f'{x:.4f}' if abs(x) < 0.001 else f'{x:.3f}'


def fmt(x, nd=4):
    return f'{x:.{nd}f}'


def pct(x, nd=2, sign=True):
    return f'{x:+.{nd}f}%' if sign else f'{x:.{nd}f}%'
