"""Builds the final presentation (PowerPoint) from the saved results.

    python -m reports.build_deck
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

from reports import deck_charts
from reports.facts import REPO, UNTUNED, Facts
from src.config import REPORTS_OUT, SPLITS

ROOT = Path(__file__).resolve().parents[1]
OUT = REPORTS_OUT / 'SML_Milestone3_Final_S25CSEU0980.pptx'
CHARTS = REPORTS_OUT / 'deck_charts'
SCREENS = ROOT / 'docs' / 'screens'
QR = ROOT / 'docs' / 'qr_repo.png'

# terminal theme: near-black, neon green primary, amber for the auction clock
BG, CARD, LINE = '050806', '0B140D', '1E3324'
INK, MUTED = 'D7FBE0', '7FA88A'
BLUE, ORANGE, GREEN, RED = '00E676', 'FFC857', '69F0AE', 'FF5252'
HEAD, ALT, HILITE = '0F2416', '08100A', '0F3D22'
BODY, MONO = 'Calibri', 'Consolas'
TOTAL = 15


def rgb(h):
    return RGBColor.from_string(h)


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.n = 0

    def slide(self, kicker, title, notes):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(BG)
        self.n += 1
        seconds = round((self.n - 1) * 600 / (TOTAL - 1))
        clock = f'{15 + (50 * 60 + seconds) // 3600}:{((50 * 60 + seconds) % 3600) // 60:02d}:{seconds % 60:02d}'
        self.text(s, 0.6, 0.35, 6, 0.35, f'{clock}  |  {kicker.upper()}', 12, ORANGE, font=MONO, bold=True)
        if title:
            self.text(s, 0.6, 0.7, 12.2, 0.9, title, 30, INK, bold=True)
        seg_w, gap = 12.133 / TOTAL, 0.05
        for i in range(TOTAL):
            seg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6 + i * seg_w), Inches(7.28),
                                     Inches(seg_w - gap), Inches(0.1))
            seg.fill.solid()
            seg.fill.fore_color.rgb = rgb(BLUE if i < self.n else LINE)
            seg.line.fill.background()
        self.text(s, 0.6, 6.92, 8, 0.3, 'Arshpreet Singh  |  S25CSEU0980  |  CSET211 Milestone 3', 10, MUTED)
        self.text(s, 10.4, 6.92, 2.33, 0.3, f'LVL {self.n:02d}/{TOTAL}', 10, BLUE, align=PP_ALIGN.RIGHT, font=MONO, bold=True)
        s.notes_slide.notes_text_frame.text = notes
        return s

    def text(self, s, x, y, w, h, text, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP):
        box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        for side in ('margin_left', 'margin_right', 'margin_top', 'margin_bottom'):
            setattr(tf, side, Emu(0))
        lines = text if isinstance(text, list) else [text]
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            r = p.add_run()
            r.text = line
            r.font.size, r.font.bold, r.font.name = Pt(size), bold, font
            r.font.color.rgb = rgb(color)
        return box

    def bullets(self, s, x, y, w, h, items, size=17, color=INK, gap=10):
        box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap = True
        for i, item in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(gap)
            dot = p.add_run()
            dot.text = '▸  '
            dot.font.color.rgb, dot.font.size, dot.font.name = rgb(BLUE), Pt(size), BODY
            r = p.add_run()
            r.text = item
            r.font.size, r.font.name = Pt(size), BODY
            r.font.color.rgb = rgb(color)
        return box

    def card(self, s, x, y, w, h, value, label, color=BLUE, value_size=30):
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.adjustments[0] = 0.08
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(CARD)
        shape.line.color.rgb = rgb(LINE)
        accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.15), Inches(0.06), Inches(h - 0.3))
        accent.fill.solid()
        accent.fill.fore_color.rgb = rgb(color)
        accent.line.fill.background()
        self.text(s, x + 0.25, y + 0.15, w - 0.4, h * 0.5, value, value_size, color, bold=True, font=MONO)
        self.text(s, x + 0.25, y + h * 0.55, w - 0.4, h * 0.42, label, 12.5, MUTED)

    def panel(self, s, x, y, w, h):
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.adjustments[0] = 0.05
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(CARD)
        shape.line.color.rgb = rgb(LINE)
        return shape

    def image(self, s, path, x, y, w=None, h=None):
        if not Path(path).exists():
            return None
        kwargs = {}
        if w:
            kwargs['width'] = Inches(w)
        if h:
            kwargs['height'] = Inches(h)
        return s.shapes.add_picture(str(path), Inches(x), Inches(y), **kwargs)

    def table(self, s, x, y, w, rows, col_widths, size=13, highlight_last=False):
        shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.4 * len(rows)))
        tbl = shape.table
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(cw)
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                cell = tbl.cell(i, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(HEAD if i == 0 else (CARD if i % 2 else ALT))
                if highlight_last and i == len(rows) - 1:
                    cell.fill.fore_color.rgb = rgb(HILITE)
                cell.margin_left = cell.margin_right = Inches(0.08)
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                r = p.add_run()
                r.text = str(value)
                r.font.size, r.font.name = Pt(size), BODY
                r.font.bold = i == 0
                r.font.color.rgb = rgb(INK if i else BLUE)
        return tbl

    def save(self, path):
        self.prs.save(str(path))
        return path


def build(f, charts):
    a, b = SPLITS
    fm = f.final_model
    d = Deck()

    s = d.slide('Final evaluation', None,
                'Good morning. This is the final evaluation of my project on forecasting 60-second relative price moves '
                'in the NASDAQ closing auction. The slides follow the auction clock from 15:50 to the close at 16:00. '
                'In Milestone 2 I showed a proof of concept; in Milestone 3 I rebuilt everything from scratch, tuned it '
                'properly without touching the test data, measured whether the gain is real, explained it, and built a '
                'dashboard you can use.')
    d.text(s, 0.6, 1.5, 12, 1.6, ['60-Second Relative Price', 'Forecasting for Market Makers'], 46, INK, bold=True)
    d.text(s, 0.6, 3.35, 12, 0.5, 'Milestone 3: from proof of concept to a tested, explained, working model', 20, MUTED)
    d.card(s, 0.6, 4.3, 3.6, 1.55, f'{f.r(a, fm, "vs median %"):+.2f}%', f'MAE vs strictest baseline ({a})', GREEN)
    d.card(s, 4.45, 4.3, 3.6, 1.55, f'{f.r(a, fm, "Direction %"):.1f}%', f'direction accuracy (constant forecast {f.r(a, "Median baseline", "Direction %"):.1f}%)', BLUE)
    d.card(s, 8.3, 4.3, 3.6, 1.55, f'{f.band(a, "540"):+.1f}%', 'MAE gain at 15:59:00, the last minute before the close', ORANGE)
    d.text(s, 0.6, 6.2, 11.2, 0.4, f'Arshpreet Singh  |  S25CSEU0980  |  Batch 33  |  {REPO.replace("https://", "")}', 13, MUTED, font=MONO)
    d.image(s, QR, 12.05, 5.75, w=0.95)

    s = d.slide('The problem', 'Will this stock beat the market in the next 60 seconds?',
                'The quantity I predict is the stock\'s move over the next 60 seconds minus the index move over the same '
                'minute, in basis points. A market maker hedges the market move, so what matters is the relative move: if '
                'the stock is expected to outperform, the market maker can skew quotes slightly. The data is Optiver\'s '
                'Kaggle Trading at the Close: 200 stocks, 481 days, a snapshot every 10 seconds in the last ten minutes. '
                'I use five stocks chosen across liquidity: the three most liquid, the median and the least liquid.')
    d.panel(s, 0.6, 1.75, 12.1, 1.2)
    d.text(s, 0.9, 1.95, 11.6, 0.8, 'target = (stock WAP return next 60 s - index WAP return next 60 s) x 10,000',
           18, ORANGE, font=MONO, anchor=MSO_ANCHOR.MIDDLE)
    d.bullets(s, 0.6, 3.25, 6.2, 3.4, [
        'NASDAQ closing cross, 15:50 to 16:00: sets the official close',
        'Market makers hedge the market, so the relative move is what pays',
        'Regression, scored by MAE in basis points, plus direction accuracy'])
    d.bullets(s, 7.1, 3.25, 5.6, 3.4, [
        'Optiver Kaggle data: 200 stocks, 481 days, 10 s snapshots',
        'Five stocks: 112, 45, 168 (high), 89 (mid), 143 (low liquidity)',
        '10 features: order book, auction prices, market context'])

    s = d.slide('Milestone 2 recap', 'Where Milestone 2 left us',
                f'In Milestone 2 I compared linear, polynomial and XGBoost models across three feature sets and two '
                f'chronological splits, 18 experiments. Only XGBoost beat the baseline, and the biggest gain came from '
                f'market-relative features. I rebuilt the whole pipeline from scratch and it reproduces those conclusions; '
                f'the baselines and linear models match to the last digit, and XGBoost differs only in the third decimal '
                f'because its random sampling depends on the library version and machine. '
                f'The open questions were: are the hand-picked settings good, is the gain real or luck, and why does the '
                f'model work.')
    d.image(s, charts['m2_recap'], 0.6, 1.7, w=6.6)
    d.bullets(s, 7.6, 1.9, 5.2, 4.6, [
        'Linear and polynomial models: worse than a constant',
        f'Untuned XGBoost: MAE {f.r(a, UNTUNED):.4f} / {f.r(b, UNTUNED):.4f} bps',
        'Market context gave the largest gain',
        'Open questions: are the settings right? Is the gain real? Why does it work?'], size=17)

    s = d.slide('Milestone 3 plan', 'What Milestone 3 set out to do',
                'Milestone 3 has five parts. Rebuild: everything from scratch, reproducing the Milestone 2 conclusions, with tests. Tune: '
                'XGBoost settings chosen by time-based cross-validation on training days only. Prove: a stricter median '
                'baseline and a bootstrap over whole days. Explain: SHAP by feature, by group and by second of the auction. '
                'Ship: the dashboard, the report and the notebook, all built from the same result files.')
    items = [('01', 'Rebuild', 'from scratch, reproduce M2, tests', BLUE),
             ('02', 'Tune', 'time-based CV on training days only', BLUE),
             ('03', 'Prove', 'median baseline + day bootstrap', GREEN),
             ('04', 'Explain', 'SHAP by feature, group, second', ORANGE),
             ('05', 'Ship', 'dashboard, report, notebook', ORANGE)]
    for i, (num, head, body, col) in enumerate(items):
        x = 0.6 + i * 2.48
        d.panel(s, x, 1.9, 2.3, 3.6)
        d.text(s, x + 0.25, 2.1, 1.8, 0.8, num, 36, col, bold=True, font=MONO)
        d.text(s, x + 0.25, 3.1, 1.9, 0.5, head, 22, INK, bold=True)
        d.text(s, x + 0.25, 3.7, 1.85, 1.6, body, 14, MUTED)
    d.text(s, 0.6, 5.85, 12, 0.5, 'Rule for every step: decide on training days, score the test days once.', 18, ORANGE, bold=True)

    s = d.slide('Time-based CV', 'Tuning never sees the test days',
                f'This is the most important design decision. All tuning happens inside the training days of a split. I '
                f'cut the last 40% of training days into four blocks; each fold trains on everything before its block and '
                f'validates on the block, so validation is always in the future, like real use. Clip limits are fitted '
                f'inside each fold. The test days are passed to nothing until every decision is made, and the code '
                f'refuses to score them twice. The two splits are tuned separately.')
    d.image(s, charts['folds'], 0.6, 1.65, w=12.1)
    d.bullets(s, 0.6, 5.55, 12.1, 1.3, [
        'Whole days only, expanding window, clip limits fitted inside each fold, validation target never clipped',
        'Family, features and strategy chosen from CV first; then each split\'s test days are scored once'], size=15, gap=4)

    s = d.slide('Tuning', 'Forty settings, a few hundredths of a basis point apart',
                f'I searched 40 XGBoost settings per split, including the Milestone 2 setting, with early stopping on each '
                f'fold. The chosen setting lowers CV MAE from {f.best[a]["m2_cv_mae"]:.4f} to {f.best[a]["cv_mae"]:.4f} on '
                f'70/30. The key message is the range: best and worst differ by only a few hundredths of a basis point. '
                f'The predictable part of the target is small, so tuning can only move results a little. That is a finding '
                f'about the market, not a failure of the method. These search scores use early stopping on each validation block, '
                f'so they are slightly optimistic; later checks refit with a fixed number of trees.')
    d.image(s, charts['tuning'], 0.6, 1.65, w=12.1)
    d.card(s, 0.6, 5.65, 3.9, 1.15, f'{f.best[a]["cv_mae"]:.4f}', f'chosen CV MAE ({a}), M2 setting {f.best[a]["m2_cv_mae"]:.4f}', BLUE, 24)
    d.card(s, 4.7, 5.65, 3.9, 1.15, f'{f.best[a]["n_estimators"]} trees', f'depth {f.best[a]["params"]["max_depth"]}, '
           f'learning rate {f.best[a]["params"]["learning_rate"]}', ORANGE, 24)
    d.card(s, 8.8, 5.65, 3.9, 1.15, f'{len(f.best[a]["features"])} features', f'kept by the feature check ({a})', GREEN, 24)

    s = d.slide('Decisions on CV', 'Three more choices, all made before testing',
                'With the same folds I made three more decisions. First, the two imbalance features are 0.99 correlated, so I '
                'checked whether dropping either costs anything. Second, LightGBM, the model most Kaggle teams used, tuned '
                'the same way. Third, one pooled model against per-tier and per-stock models. The rule was fixed in '
                'advance: an alternative replaces the default only if it wins on both splits. '
                + (f'The feature check dropped {f.dropped(a)} on {a} and kept all ten on {b}; the differences are in the '
                   f'fourth decimal, as expected for near-identical features. ' if f.dropped(a) and not f.dropped(b) else '')
                + ('The tier feature helped on one split only, so the pooled model stays.' if f.selection['strategy'] == 'Pooled' else ''))
    rows = [['Question', f'{a}', f'{b}', 'Decision']]
    same = f.feature_choice(a) == f.feature_choice(b)
    rows.append(['Drop an imbalance feature?', f.feature_choice(a), f.feature_choice(b),
                 ('keep all 10' if f.feature_choice(a) == 'all 10 features' else 'drop one') if same else 'differs by split'])
    rows.append(['LightGBM vs XGBoost (CV MAE)', f'{f.lgbm[a]["cv_mae"]:.4f} vs {f.best[a]["cv_mae"]:.4f}',
                 f'{f.lgbm[b]["cv_mae"]:.4f} vs {f.best[b]["cv_mae"]:.4f}', f.selection['family']])
    for strat in ['Pooled + tier feature', 'Per tier', 'Per stock']:
        rows.append([f'{strat} vs pooled (CV MAE)', f'{f.strategy_cv(a, strat) - f.strategy_cv(a, "Pooled"):+.4f}',
                     f'{f.strategy_cv(b, strat) - f.strategy_cv(b, "Pooled"):+.4f}', ''])
    rows.append(['Final model', '', '', f.selection['label']])
    d.table(s, 0.6, 1.8, 12.1, rows, [4.4, 2.9, 2.9, 1.9], size=14, highlight_last=True)
    d.text(s, 0.6, 5.6, 12, 0.9, 'Positive differences mean the alternative is worse than one pooled model. An alternative had to '
           'win on both splits to replace the default.', 15, MUTED)

    s = d.slide('Results', 'Every model against the strictest baseline',
                f'These are the test results on both splits, against the median baseline, the best possible constant under '
                f'MAE and stricter than the mean I used in Milestone 2. The final model improves MAE by '
                f'{f.r(a, fm, "vs median %"):.2f}% and {f.r(b, fm, "vs median %"):.2f}%, and gets the direction right '
                f'{f.r(a, fm, "Direction %"):.1f}% and {f.r(b, fm, "Direction %"):.1f}% of the time, rising to '
                f'{f.r(a, fm, "Big-move direction %"):.1f}% on moves larger than 5 basis points. Linear and polynomial '
                f'models are worse than the baseline. '
                + ('The tuned model also beats the untuned one.' if f.tuning_helped() else
                   (f'Against the untuned Milestone 2 model the result is mixed: slightly better on {f.tuning_better_on()[0]}, '
                    f'slightly worse on {[x for x in SPLITS if x not in f.tuning_better_on()][0]}. ' if f.tuning_better_on() else
                    f'One point to state directly: on test the tuned model is slightly worse than the untuned Milestone 2 model. ')
                   + 'I did not swap anything after seeing test scores, because that would be leakage. The next slides show '
                   'the difference is noise overall and comes from one snapshot.'))
    d.image(s, charts['model_comparison'], 0.6, 1.6, w=8.4)
    d.card(s, 9.3, 1.7, 3.4, 1.4, f'{f.r(a, fm):.4f}', f'test MAE {a} (bps), baseline {f.r(a, "Median baseline"):.4f}', BLUE, 26)
    d.card(s, 9.3, 3.25, 3.4, 1.4, f'{f.r(b, fm):.4f}', f'test MAE {b} (bps), baseline {f.r(b, "Median baseline"):.4f}', BLUE, 26)
    d.card(s, 9.3, 4.8, 3.4, 1.4, f'{f.r(a, fm, "Big-move direction %"):.1f}%', f'direction on moves > 5 bps ({a})', GREEN, 26)

    s = d.slide('Significance', 'Is the gain real? Resampling whole days',
                f'A one percent gain could be luck, so I resampled whole test days 2,000 times. Whole days, because '
                f'snapshots within a day are not independent. The 95% interval of the gain over the median baseline is '
                f'{f.ci(a)} on 70/30 and {f.ci(b)} on 80/20, and the model wins on {f.b(a, column="days_won_pct"):.0f}% and '
                f'{f.b(b, column="days_won_pct"):.0f}% of days. '
                + ('Both intervals are above zero. ' if f.ci_excludes_zero() else 'Not every interval is fully above zero, '
                   'so I present the gain as present on average but not firmly established. ')
                + f'Against the untuned Milestone 2 model the interval is {f.ci(a, against="XGBoost untuned (M2)")}, '
                + ('so tuning added a real improvement. ' if f.ci_excludes_zero('Final model', 'XGBoost untuned (M2)')
                   else 'so the two models cannot be told apart, which suggests the Milestone 2 settings were already close to the best. ')
                + f'Splitting by snapshot: at 15:59:00 alone the interval is {f.ci(a, subset="540 s only")}, large and '
                f'certain; over the other 54 snapshots it is {f.ci(a, subset="without 540 s")} on {a} and '
                f'{f.ci(b, subset="without 540 s")} on {b}, '
                + ('small but above zero on both.' if f.ci_excludes_zero(subset='without 540 s') else
                   ('small: just above zero on one split and touching zero on the other.'
                    if any(f.ci_above_zero(x, subset='without 540 s') for x in SPLITS) else 'small and touching zero.')))
    d.image(s, charts['bootstrap'], 0.6, 1.6, w=12.1)
    d.text(s, 0.6, 5.85, 12.1, 0.9, [
        f'All snapshots: 95% CI {f.ci(a)} ({a}), {f.ci(b)} ({b});  days won {f.b(a, column="days_won_pct"):.0f}% / '
        f'{f.b(b, column="days_won_pct"):.0f}%',
        f'15:59:00 only: {f.ci(a, subset="540 s only")} ({a})   |   other 54 snapshots: {f.ci(a, subset="without 540 s")} ({a}), '
        f'{f.ci(b, subset="without 540 s")} ({b})'],
           15, INK, bold=True)

    s = d.slide('Error analysis', 'The edge is in the last minute before the close',
                f'This is the key finding. Breaking the error down by second, {f.share_phrase()} of the gain '
                f'sits at one snapshot, 15:59:00, whose 60-second window ends at the closing cross. There the model cuts error by '
                f'{f.band(a, "540"):.1f}% and gets the direction right {f.band(a, "540", "Direction %"):.0f}% of the time. '
                f'Elsewhere the gain is a fraction of a percent. Why: in the last minute prices converge to the auction '
                f'price, so the gap between the price and the auction reference price has correlation '
                f'{f.corr_540("ref_price_dev"):+.2f} with the next move, and imbalance {f.corr_540("imbalance_ratio"):+.2f}; '
                f'at every other snapshot both are near zero. This is published information, not leakage. It also explains '
                f'the tuning result: tuning optimised the average over 55 snapshots and probably under-fits the special last one, '
                f'though I have not tested that.')
    d.image(s, charts['by_time'], 0.6, 1.6, w=6.3)
    d.card(s, 7.3, 1.7, 2.6, 1.45, f'{f.band(a, "540"):+.1f}%', f'MAE gain at 15:59:00 ({a})', GREEN, 26)
    d.card(s, 10.1, 1.7, 2.6, 1.45, f'{f.band(a, "540", "Direction %"):.0f}%', 'direction right at 15:59:00', GREEN, 26)
    d.card(s, 7.3, 3.3, 2.6, 1.45, f'{f.corr_540("ref_price_dev"):+.2f}', 'corr. of price vs reference with next move', BLUE, 26)
    d.card(s, 10.1, 3.3, 2.6, 1.45, f'{f.band(a, "60"):+.2f}%', 'MAE gain at 60-290 s, for comparison', MUTED, 26)
    d.bullets(s, 0.6, 5.35, 12.1, 1.4, [
        f'{f.share_540(a):.0f}% of the total gain comes from this 1 snapshot in 55; without it stock '
        f'{", ".join(map(str, f.stocks_lost_rest())) or "none"} falls below the baseline',
        'Practical reading: trust the forecast most in the final minute, when inventory carried into the close matters most'],
              size=15, gap=4)

    g = f.group_share()
    s = d.slide('Explainability', 'Why the model predicts what it predicts',
                f'SHAP splits every prediction into contributions that add up exactly. The top feature is '
                f'{f.shap["feature"].iloc[0]}. By group, the order book carries {g["A: Order book"]:.0f}%, auction prices '
                f'{g["B: Auction"]:.0f}% and market context {g["C: Market"]:.0f}% of attribution, more than the auction prices, '
                f'matching the Milestone 2 ablation. '
                + (f'On {a} the feature check dropped {f.dropped(a)}, so its near-twin imbalance_ratio carries that signal. '
                   if f.dropped(a) else '')
                + f'On the right, auction prices matter almost only from '
                f'300 seconds (15:55:00), because they do not exist before then, and at 15:59:00 attribution jumps, led by the time '
                f'feature and the price-versus-reference gap: the model has learned that the last snapshot is special. '
                f'That is the kind of behaviour a trader can check, and it builds trust.')
    d.image(s, charts['shap_bar'], 0.6, 1.6, w=6.0)
    d.image(s, charts['shap_time'], 6.75, 1.6, w=6.0)
    d.text(s, 0.6, 5.55, 12, 0.9, f'Order book {g["A: Order book"]:.0f}%  |  Auction {g["B: Auction"]:.0f}%  |  '
           f'Market context {g["C: Market"]:.0f}%  of total attribution', 17, INK, bold=True)

    s = d.slide('Live demo', 'The Closing Auction Forecaster',
                'Now the demo. The dashboard reads files the pipeline writes, so it starts instantly and works offline. '
                'Every page fits on one screen. Overview shows the headline numbers. Replay a day lets me pick a stock '
                'and a test day, play the auction, and click any snapshot to see its SHAP breakdown next to the chart. '
                'Where the edge is shows what the model relies on and where it gains. The challenge page lets you call the '
                'direction against the model. If the live demo '
                'fails, I switch to the backup recording and these screenshots.')
    if not d.image(s, SCREENS / 'replay.png', 0.6, 1.6, w=8.0):
        d.panel(s, 0.6, 1.6, 8.0, 5.0)
    d.bullets(s, 9.0, 1.7, 3.8, 3.2, ['Overview', 'Replay a day + explain', 'Where the edge is', 'Challenge', 'About'], size=16, gap=6)
    d.text(s, 9.0, 4.75, 3.8, 0.4, 'streamlit run app/streamlit_app.py', 12, ORANGE, font=MONO)
    d.image(s, QR, 9.0, 5.25, w=1.35)
    d.text(s, 10.55, 5.5, 2.2, 1.0, 'source code and setup', 12, MUTED)

    s = d.slide('Context', 'How this compares with existing work',
                'Top Kaggle teams used LightGBM on all 200 stocks with past targets and report one leaderboard score; the '
                'ESANN 2024 paper reached 5.2164, top 5%, and noted the top models were all similar. Deep order-book models '
                'need full-depth data and, in the LOBCAST benchmark, all fifteen dropped significantly on new data. My project is '
                'not chasing the leaderboard. It is a small, interpretable model evaluated the way a desk would need: '
                'forward in time, with a strict baseline, an uncertainty interval, per-stock and per-second behaviour, and '
                'explanations.')
    rows = [['', 'Kaggle top solutions', 'Deep LOB models', 'This project'],
            ['Data', '200 stocks, past targets', 'full-depth books', '5 stocks across liquidity'],
            ['Model', 'LightGBM ensembles', 'CNN / LSTM / transformers', 'tuned XGBoost (+ LightGBM check)'],
            ['Evaluation', 'one leaderboard score', 'held-out accuracy', 'CV on train days, day bootstrap'],
            ['Explains itself?', 'rarely', 'no', 'SHAP per prediction and per second'],
            ['On new data', 'top 5% all similar', 'all 15 drop significantly', 'two later, overlapping test periods']]
    d.table(s, 0.6, 1.8, 12.1, rows, [2.4, 3.1, 3.0, 3.6], size=14)
    d.text(s, 0.6, 5.85, 12, 0.5, 'Sources: Hettich et al., ESANN 2024; Prata et al., LOBCAST benchmark, 2024.', 12, MUTED)

    s = d.slide('Limits and next steps', 'What this does not show yet',
                'I want to be clear about the limits. Five stocks, top-of-book data, one horizon, and no simulation of '
                'trading costs, so the value to a market maker is argued rather than measured in money, and outside the '
                'final minute the edge is thin: its interval is just above zero on one split and touches zero on the other. Next steps: a dedicated final-minute model chosen by CV, add '
                'past revealed targets, scale to all 200 stocks, simulate quote skewing with costs, and add more horizons '
                'with rolling retraining.')
    d.text(s, 0.6, 1.8, 5.8, 0.5, 'Limits', 22, RED, bold=True)
    d.bullets(s, 0.6, 2.4, 5.8, 3.8, ['Five stocks, not all 200', 'Top-of-book data only', 'One 60-second horizon',
                                      'No trading-cost simulation', 'Edge outside the last minute is thin'], size=17)
    d.text(s, 6.9, 1.8, 5.8, 0.5, 'Next steps', 22, GREEN, bold=True)
    d.bullets(s, 6.9, 2.4, 5.8, 3.8, ['Dedicated final-minute model, chosen by CV', 'Past revealed targets as features',
                                      'Scale to all 200 stocks',
                                      'Quote-skew simulation with costs', '10 s / 30 s / 60 s horizons, rolling retrain'], size=17)

    s = d.slide('The close', None,
                f'To close: a pipeline rebuilt from scratch, every decision made on training days, a final model that beats '
                f'the strictest baseline on both test periods with a measured confidence interval, the finding that the '
                f'predictable part lives in the final minute before the close, explanations that match market intuition, '
                f'and a working dashboard. Thank you, I am happy to take questions.')
    d.text(s, 0.6, 1.3, 12, 0.9, '16:00:00  The closing cross', 40, INK, bold=True)
    d.bullets(s, 0.6, 2.5, 8.4, 3.5, [
        'Rebuilt from scratch; Milestone 2 conclusions reproduced',
        'Every choice made on training days; test scored once',
        f'{f.r(a, fm, "vs median %"):+.2f}% / {f.r(b, fm, "vs median %"):+.2f}% MAE vs strictest baseline' + (', CI above zero' if f.ci_excludes_zero() else ''),
        f'The edge lives in the final minute: {f.band(a, "540"):.1f}% lower error, {f.band(a, "540", "Direction %"):.0f}% direction',
        'SHAP explanations match market intuition',
        'Working dashboard: replay and explain any forecast'], size=19)
    d.image(s, QR, 9.9, 2.5, w=2.6)
    d.text(s, 9.6, 5.25, 3.3, 0.6, 'github.com/Arsh-2k/\nclosing-auction-forecast', 12, MUTED, font=MONO, align=PP_ALIGN.CENTER)
    d.text(s, 0.6, 6.1, 9, 0.6, 'Thank you. Questions?', 26, ORANGE, bold=True)
    return d


def run():
    f = Facts()
    charts = deck_charts.run(f, CHARTS)
    deck = build(f, charts)
    deck.save(OUT)
    print(f'  deck: {OUT} ({deck.n} slides)')
    return OUT


if __name__ == '__main__':
    run()
