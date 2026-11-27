"""Builds the viva preparation guide (Word) from the saved results.

    python -m reports.build_viva
"""
from reports.docx_kit import Doc
from reports.facts import UNTUNED, Facts
from src.config import REPORTS_OUT, SPLITS

OUT = REPORTS_OUT / 'M3_Viva_Guide_S25CSEU0980.docx'


def numbers_table(doc, f):
    a, b = SPLITS
    fm = f.final_model
    rows = [
        ['Final model', f.selection['label'], f.selection['label']],
        ['Test MAE, final model (bps)', f'{f.r(a, fm):.4f}', f'{f.r(b, fm):.4f}'],
        ['Test MAE, median baseline (bps)', f'{f.r(a, "Median baseline"):.4f}', f'{f.r(b, "Median baseline"):.4f}'],
        ['Test MAE, mean baseline (bps)', f'{f.r(a, "Mean baseline"):.4f}', f'{f.r(b, "Mean baseline"):.4f}'],
        ['Test MAE, untuned XGBoost (M2)', f'{f.r(a, UNTUNED):.4f}', f'{f.r(b, UNTUNED):.4f}'],
        ['Gain vs median baseline', f'{f.r(a, fm, "vs median %"):+.2f}%', f'{f.r(b, fm, "vs median %"):+.2f}%'],
        ['Gain vs mean baseline', f'{f.r(a, fm, "vs mean %"):+.2f}%', f'{f.r(b, fm, "vs mean %"):+.2f}%'],
        ['Direction accuracy', f'{f.r(a, fm, "Direction %"):.1f}%', f'{f.r(b, fm, "Direction %"):.1f}%'],
        ['Direction on moves > 5 bps', f'{f.r(a, fm, "Big-move direction %"):.1f}%', f'{f.r(b, fm, "Big-move direction %"):.1f}%'],
        ['95% CI of gain vs median (bps)', f.ci(a), f.ci(b)],
        ['Test days won', f'{f.b(a, column="days_won_pct"):.0f}%', f'{f.b(b, column="days_won_pct"):.0f}%'],
        ['CV MAE: chosen vs M2 setting', f'{f.best[a]["cv_mae"]:.4f} vs {f.best[a]["m2_cv_mae"]:.4f}',
         f'{f.best[b]["cv_mae"]:.4f} vs {f.best[b]["m2_cv_mae"]:.4f}'],
        ['CV MAE: LightGBM', f'{f.lgbm[a]["cv_mae"]:.4f}', f'{f.lgbm[b]["cv_mae"]:.4f}'],
        ['Trees / depth / learning rate', f'{f.best[a]["n_estimators"]} / {f.best[a]["params"]["max_depth"]} / '
                                          f'{f.best[a]["params"]["learning_rate"]}',
         f'{f.best[b]["n_estimators"]} / {f.best[b]["params"]["max_depth"]} / {f.best[b]["params"]["learning_rate"]}'],
        ['Gain at 15:59:00 (last snapshot)', f'{f.band(a, "540"):+.1f}%', f'{f.band(b, "540"):+.1f}%'],
        ['Direction at 15:59:00', f'{f.band(a, "540", "Direction %"):.0f}%', f'{f.band(b, "540", "Direction %"):.0f}%'],
        ['95% CI, other 54 snapshots', f.ci(a, subset='without 540 s'), f.ci(b, subset='without 540 s')],
        ['95% CI, tuned vs untuned', f.ci(a, against='XGBoost untuned (M2)'), f.ci(b, against='XGBoost untuned (M2)')],
        ['Training / test rows', '92,400 / 39,875', '105,600 / 26,675'],
        ['Training / test days', '0-335 / 336-480', '0-383 / 384-480'],
    ]
    doc.table(['Number', a, b], rows, caption='Numbers to remember', widths=[6.2, 4.9, 4.9], size=10.5)
    g = f.group_share()
    doc.p(f'SHAP: top feature {f.shap["feature"].iloc[0]}; order book {g["A: Order book"]:.0f}%, auction prices '
          f'{g["B: Auction"]:.0f}%, market context {g["C: Market"]:.0f}% of attribution. Spreads: '
          f'{float(f.eda["spread_median_High"]):.2f} bps (high) to {float(f.eda["spread_median_Low"]):.2f} bps (stock 143).')


def qa(f):
    a, b = SPLITS
    fm = f.final_model
    g = f.group_share()
    excl = f.ci_excludes_zero()
    tuned_real = f.ci_excludes_zero('Final model', 'XGBoost untuned (M2)')
    p = f.best[a]['params']
    return {
        'Problem and data': [
            ('What exactly do you predict?',
             'The stock\'s WAP return over the next 60 seconds minus the index WAP return over the same 60 seconds, times '
             '10,000, so in basis points. It is regression. Relative, because a market maker hedges the market move; what '
             'it can act on is whether this stock will beat or lag the market.'),
            ('Why only five stocks?',
             'To study a small set carefully across the full liquidity range: the three most liquid, the median and the '
             'least liquid by average matched size (3+1+1). It lets me test whether one model works from very liquid to '
             'very illiquid stocks. Scaling to all 200 is the first item of future work.'),
            ('Why MAE and not RMSE?',
             f'It is the competition metric, and the target has heavy tails ({float(f.eda["target_min"]):.0f} to '
             f'+{float(f.eda["target_max"]):.0f} bps for these five stocks). Squared error would be '
             'dominated by a few extreme moves. Under MAE the best constant forecast is the median, which is why I use the '
             'median baseline.'),
            ('Why market-relative features?',
             'rel_imbalance and rel_return_60s subtract the average over all 200 stocks at the same second, so they isolate '
             'what is special about this stock right now. In Milestone 2 the market group gave the largest gain. In '
             f'Milestone 3 the feature check dropped {f.dropped(a) or "neither of them"} on {a}, because it is 0.99 correlated '
             'with imbalance_ratio and removing it did not raise CV error, so the same information now reaches the model '
             f'through imbalance_ratio. The market group still carries {g["C: Market"]:.0f}% of attribution, more than the '
             'auction prices.'),
            ('Why are near and far price features zero before 300 seconds?',
             'NASDAQ only publishes them from 15:55. Zero means "not yet available", and trees can split on that. SHAP by '
             'time confirms their contribution is near zero before 300 seconds and appears from 300 seconds (15:55:00).'),
        ],
        'Leakage and validation': [
            ('How do you stop the test data leaking into tuning?',
             'The tuning functions only ever receive the training-day rows of a split. Folds are whole days, validation '
             'always later than training, and an assertion fails if any fold touches a test day. Clip limits are fitted '
             'inside each fold. Family, features and strategy are all chosen from cross-validation, printed, and only then '
             'is each split\'s test scored, once; the code raises an error on a second scoring. Unit tests check all of this.'),
            ('Why not ordinary k-fold cross-validation?',
             'Random folds would train on the future and validate on the past, and snapshots of the same day would sit in '
             'both parts. That inflates scores. Expanding-window folds on whole days copy real use: learn from the past, '
             'predict later days.'),
            ('Why no gap between training and validation days?',
             'The target is a 60-second move inside the same day and never crosses into the next day, and every feature '
             'uses only the current and earlier snapshots of that day. So the last training day cannot contain information '
             'about the first validation day\'s targets.'),
            ('Why clip the training target but not the validation or test target?',
             'Clipping the training target at its 1st and 99th percentiles stops extreme moves from pulling the fit. The '
             'evaluation must reflect reality, so test targets are never clipped, and validation targets are left '
             'unclipped too so that CV error is comparable with test error.'),
            ('Why two splits?',
             'To check that conclusions survive a longer training period. The test periods overlap: days 384 to 480 are '
             'in both, so they are not independent confirmations. The 80/20 test period is calmer (lower MAE for every '
             'model); the main results agree on both, but some details differ, such as the 300-530 s band, which is slightly '
             'negative on 80/20.'),
            ('Did you change anything after seeing results?',
             'Nothing was changed after seeing test results in Milestone 3. During development I corrected the feature-check '
             'rule. The first version allowed dropping a feature if CV MAE stayed within one standard error of the fold-to-fold '
             'spread, which mostly reflects how hard each block of days is, so the tolerance was far too loose. Now a feature '
             'is dropped only if mean CV MAE on the same folds is no higher without it. That change was made on training-day CV only, before any '
             'test scoring. In Milestone 2 the feature set was redesigned after early results, which I disclosed then.'),
        ],
        'Models and tuning': [
            ('Why XGBoost?',
             'Each feature on its own is almost uncorrelated with the target (largest about 0.05), so the signal is in '
             'interactions and thresholds. Gradient-boosted trees learn those, work well on tabular data, can minimise '
             'absolute error directly and are fast to tune.'),
            ('Explain how XGBoost works in one minute.',
             'It builds decision trees one after another (depth 4 to 8 here). Each new tree is fitted to the gradient of the loss of '
             'the current model, that is, to what the trees so far still get wrong, and is added with a small weight (the '
             'learning rate). Leaf values and splits are chosen to reduce the loss, with penalties on tree complexity '
             '(lambda, gamma) and random row and column sampling to avoid overfitting. With absolute-error loss the '
             'gradient is just the sign of the error.'),
            ('What do your chosen hyperparameters mean?',
             f'For {a}: max_depth {p["max_depth"]} (how many questions each tree may ask), learning_rate '
             f'{p["learning_rate"]} (how much each tree adds), min_child_weight {p["min_child_weight"]} (minimum data in a '
             f'leaf), subsample {p["subsample"]} and colsample_bytree {p["colsample_bytree"]} (share of rows and features '
             f'each tree sees), reg_lambda {p["reg_lambda"]} and reg_alpha {p["reg_alpha"]} (shrink leaf values), gamma '
             f'{p["gamma"]} (minimum gain to split), {f.best[a]["n_estimators"]} trees.'),
            ('On one split your tuned model is worse on test than the untuned one. Why not use the untuned model there?',
             f'Because that would be choosing the model by its test score, which is exactly the leakage the protocol forbids. '
             f'The choice was fixed from cross-validation before the test was scored. On test the tuned model\'s MAE is '
             f'{f.r(a, fm) - f.r(a, UNTUNED):+.4f} bps against the untuned model on {a} and '
             f'{f.r(b, fm) - f.r(b, UNTUNED):+.4f} on {b}, one split each way. The bootstrap intervals for the gain over '
             f'the untuned model, {f.ci(a, against="XGBoost untuned (M2)")} and {f.ci(b, against="XGBoost untuned (M2)")}, '
             'both include zero: the two models cannot be told apart overall. The breakdown shows the tuned model is '
             'slightly better on the 54 ordinary snapshots and worse at 15:59:00.'),
            ('Why did tuning improve things so little?',
             f'Because the predictable part of the target is small. The best and worst of 40 settings differ by '
             f'{f.logs[a]["cv_mae"].max() - f.logs[a]["cv_mae"].min():.4f} bps of CV MAE on {a}. In a competitive market '
             'most of the next minute is noise. The search optimises average error, dominated 54 to 1 by ordinary '
             f'snapshots. My hypothesis, not tested, is the total amount of boosting, trees times learning rate: '
             f'{f.best[a]["n_estimators"] * f.best[a]["params"]["learning_rate"]:.1f} ({a}) and '
             f'{f.best[b]["n_estimators"] * f.best[b]["params"]["learning_rate"]:.1f} ({b}) against 15.0 for the untuned '
             'model; both tuned models are worse at 15:59:00, which fits that idea. '
             + (f'On test the tuned model was better on {f.tuning_better_on()[0]} and worse on the other split, neither '
                'significantly. ' if len(f.tuning_better_on()) == 1 else '')
             + 
             'Also, the search scores use early stopping, so they are slightly optimistic. A dedicated '
             'final-minute model chosen by cross-validation is the natural next step.'),
            ('With 40 settings so close, is the chosen one really the best?',
             f'Probably not reliably. The chosen setting beats the Milestone 2 setting by '
             f'{f.best[a]["m2_cv_mae"] - f.best[a]["cv_mae"]:.4f} bps of CV MAE on {a}, while fold errors vary by about '
             f'{f.logs[a]["cv_std"].median():.2f} bps. Picking the best of 40 such close scores partly picks noise (the '
             'winner\'s curse), which is also why the order of the tuned and untuned models can reverse on test. That is '
             'why I report the bootstrap comparison and do not claim tuning improved the model.'),
            ('Why compare LightGBM?',
             f'It is what most Kaggle teams used, so I tested it under exactly the same folds. Its CV MAE was '
             f'{f.lgbm[a]["cv_mae"]:.4f} vs {f.best[a]["cv_mae"]:.4f} for XGBoost on {a} and {f.lgbm[b]["cv_mae"]:.4f} vs '
             f'{f.best[b]["cv_mae"]:.4f} on {b}. The rule keeps XGBoost unless LightGBM wins on both splits; the family kept '
             f'is {f.selection["family"]}.'),
            ('Why not one model per liquidity tier?',
             f'Each tier model learns from fewer rows, and the mid and low tiers have one stock each. Under CV the strategy '
             f'kept is {f.selection["strategy"].lower()}. The pooled model can still treat stocks differently through '
             'features such as the spread.'),
            ('The pooled model with the tier feature had a lower CV error on one split. Why not choose it?',
             'The rule fixed in advance needs a win on both splits. In CV the change from adding the tier feature was '
             f'{f.strategy_cv(a, "Pooled + tier feature") - f.strategy_cv(a, "Pooled"):+.4f} bps on {a} and '
             f'{f.strategy_cv(b, "Pooled + tier feature") - f.strategy_cv(b, "Pooled"):+.4f} bps on {b} (negative is '
             'better), so it did not win on both and did not qualify. Differences of this size are far inside the noise, '
             'and any test result for it was seen only after the choice was fixed, so switching now would be choosing by '
             'test score.'),
            ('Why did linear and polynomial regression fail?',
             'The relation is weak and non-linear, with thresholds and interactions. A straight line cannot represent that, '
             'and adding polynomial terms adds variance faster than signal; in Milestone 2 higher degrees fitted training '
             'data better but tested worse.'),
            ('Why the median baseline?',
             'Under absolute error the best constant forecast is the median, so beating it is the strictest test for a '
             'constant. The mean baseline from Milestone 2 is still reported for continuity.'),
        ],
        'Evaluation and significance': [
            ('Is a one-percent improvement meaningful?',
             f'Over the whole auction it is small but consistent: both splits, {f.stocks_won()[0]} of {f.stocks_won()[1]} '
             f'stock-split pairs, '
             f'{f.b(a, column="days_won_pct"):.0f}% and {f.b(b, column="days_won_pct"):.0f}% of days, and a 95% interval of '
             f'{f.ci(a)} and {f.ci(b)}. ' + ('Both intervals are above zero. ' if excl else 'Not every interval is fully '
                                             'above zero, so I describe it as present but not firmly established. ')
             + f'But {f.share_phrase()} of it comes from the 15:59:00 snapshot, where the gain is '
             f'{f.band(a, "540"):.1f}% ({a}), and without that snapshot stock {", ".join(map(str, f.stocks_lost_rest()))} is below '
             'the baseline. So the meaningful edge is in the final minute; elsewhere it is thin. The top Kaggle '
             'models were also within a narrow band of each other.'),
            ('Your correlations and calm/volatile groups use test days. Is that peeking?',
             'They are descriptive analysis after the model was fixed, used for no choice. Calm and volatile days are '
             'quartiles of each test day\'s standard deviation of the target; the last-minute correlations use all 481 '
             'days. Any further model built on these findings, such as a final-minute model, would have to be chosen by '
             'cross-validation on training days.'),
            ('What does your bootstrap do?',
             'For each test day I compute baseline MAE minus model MAE. I resample those days with replacement 2,000 times '
             'and take the 2.5th and 97.5th percentiles of the mean gain. Whole days are resampled because snapshots of '
             'the same day are correlated; resampling single rows would make the interval too narrow.'),
            ('Why is about 54% direction accuracy good?',
             f'A constant forecast gets about {f.r(a, "Median baseline", "Direction %"):.0f}%. On moves larger than 5 bps, '
             f'the ones that matter, the model is right {f.r(a, fm, "Big-move direction %"):.1f}% of the time on {a}. Over '
             'many decisions a small edge adds up.'),
            ('Where does the gain come from?',
             f'{f.share_phrase()[0].upper() + f.share_phrase()[1:]} comes from one snapshot, '
             f'15:59:00, whose 60-second window ends at the closing cross. There the model cuts '
             f'error by {f.band(a, "540"):.1f}% ({a}) and calls the direction right {f.band(a, "540", "Direction %"):.0f}% of '
             f'the time. At other snapshots the gain is a fraction of a percent ({f.band(a, "60"):.2f}% at 60-290 s).'),
            ('Why is the last minute so predictable? Is that leakage?',
             f'Not leakage: everything used is published by NASDAQ at 15:59:00, before the move. In the last minute the '
             f'price converges to the auction clearing price, so the gap between the WAP and the auction reference price '
             f'has correlation {f.corr_540("ref_price_dev"):+.2f} with the next move, and imbalance '
             f'{f.corr_540("imbalance_ratio"):+.2f}. At every other snapshot both are near zero. The target is also more '
             'volatile then, so there is more to predict.'),
            ('So is the model useless outside the last minute?',
             f'Its edge there is small: {f.b(a, subset="without 540 s"):+.4f} bps with interval '
             f'{f.ci(a, subset="without 540 s")} on {a}, and {f.b(b, subset="without 540 s"):+.4f} bps with interval '
             f'{f.ci(b, subset="without 540 s")} on {b}'
             + ('. Both are above zero, but small. ' if f.ci_excludes_zero(subset='without 540 s') else
                ('. One interval is just above zero and the other touches zero, so I call it marginal, not established. '
                 if any(f.ci_above_zero(x, subset='without 540 s') for x in SPLITS) else
                 '. Both touch zero, so I report that it is not established. '))
             + 'The practical reading for a market maker is to trust the forecast most in the final minute.'),
            ('Are the predictions calibrated?',
             f'Roughly. The lowest decile predicts {f.deciles(a)[0][0]:.2f} bps and sees {f.deciles(a)[1][0]:.2f}; the highest '
             f'predicts {f.deciles(a)[0][-1]:.2f} and sees {f.deciles(a)[1][-1]:.2f}, so the order is right at the extremes '
             'and the largest positive calls overshoot. In the middle deciles, close to zero, the order is not clean.'),
            ('Where does the model fail?',
             'On large tail moves, which these features cannot foresee. Outside the final minute its advantage is only '
             f'marginal, and for stock {", ".join(map(str, f.stocks_lost_rest()))} it is negative there.'),
        ],
        'Explanations': [
            ('What is SHAP?',
             'Shapley values from game theory: each feature gets its fair share of the difference between the prediction '
             'and the average prediction. For trees they are computed exactly, and they add up to the prediction; I check '
             'this for every row.'),
            ('What did SHAP show?',
             f'The top feature is {f.shap["feature"].iloc[0]}. By group: order book {g["A: Order book"]:.0f}%, auction prices '
             f'{g["B: Auction"]:.0f}%, market context {g["C: Market"]:.0f}% ({f.shap.set_index("feature").loc["seconds_in_bucket", "share %"]:.0f} points of '
             'that from the time feature). '
             'Auction prices matter almost only from 15:55:00, '
             'exactly when they are published.'),
            ('Does SHAP tell you what causes prices to move?',
             'No. It explains the model, not the market. When two features carry the same information, such as '
             'imbalance_ratio and rel_imbalance (correlation 0.99), the model may split credit between them arbitrarily; '
             'that is one reason the feature check removes one of them when it costs nothing.'),
        ],
        'Prototype, code and context': [
            ('How does the dashboard work?',
             'Streamlit app that reads small files written by the pipeline, so it needs no training and runs offline. '
             'Pages: overview, replay a day (with the explanation of any clicked snapshot), where the edge is, a challenge '
             'page and about. Each page fits on one screen.'),
            ('How do you make results reproducible?',
             'Fixed seeds, pinned package versions, a pipeline with stages that each read the previous stage\'s files, and '
             'unit tests. XGBoost and LightGBM sampling depends slightly on the operating system, so exact digits can differ '
             'between Windows and Linux; no conclusion is expected to change.'),
            ('Why is the data not on GitHub?',
             'Kaggle competition rules restrict sharing the data. The README explains how to download it and rebuild '
             'everything with one command.'),
            ('How is this different from the Kaggle solutions?',
             'They optimise one leaderboard score on all 200 stocks with past targets and large feature sets. This project '
             'uses a small interpretable feature set and focuses on evaluation a desk would need: strictly forward in '
             'time, a strict baseline, confidence intervals, per-stock and per-second behaviour, and explanations.'),
            ('Could a firm use this tomorrow?',
             'Not as it is. It would need all stocks, a cost and latency model, a quote-skew simulation, monitoring and '
             'rolling retraining. It is a proof of concept of the forecasting and evaluation part.'),
            ('What was the hardest part?',
             'Designing an evaluation that cannot fool me: when the signal is this small, any leakage or test-set tuning '
             'would create a fake improvement larger than the real one.'),
        ],
    }


def run():
    f = Facts()
    a, b = SPLITS
    doc = Doc(footer_text='Milestone 3 viva guide | Arshpreet Singh')
    doc.p('**Milestone 3 Viva Guide**', align='center', size=16)
    doc.p('60-Second Relative Price Forecasting for Market Makers | Arshpreet Singh (S25CSEU0980)', align='center')
    doc.h1('1  The One-Minute Pitch')
    doc.p(f'I predict whether a NASDAQ stock will beat or lag the market over the next 60 seconds during the closing '
          f'auction, which a market maker can use to skew quotes. Milestone 2 showed only a non-linear model, XGBoost, '
          f'beats a constant forecast. In Milestone 3 I rebuilt everything from scratch, tuned it with cross-validation '
          f'that never sees the test days, compared LightGBM and per-tier models under the same rules, and tested the '
          f'gain with a bootstrap over days. The final model improves MAE over the strictest baseline by '
          f'{f.r(a, f.final_model, "vs median %"):.2f}% and {f.r(b, f.final_model, "vs median %"):.2f}% on two later, overlapping '
          f'test periods, and the analysis shows where that comes from: the final minute before the close, where the '
          f'model cuts error by {f.band(a, "540"):.0f}% and calls the direction right {f.band(a, "540", "Direction %"):.0f}% '
          f'of the time. SHAP shows why each forecast is made, and a dashboard replays any day and explains any prediction.')
    doc.h1('2  Numbers to Remember')
    numbers_table(doc, f)
    doc.h1('3  Questions and Answers')
    for section, items in qa(f).items():
        doc.h2(section)
        for q, ans in items:
            doc.p(f'**Q. {q}**', align='left', space_after=2)
            doc.p(ans)
    doc.h1('4  Demo Checklist')
    doc.bullets([
        'Before the viva: run "streamlit run app/streamlit_app.py" once with Wi-Fi off; keep the browser tab open.',
        'Overview: read the five numbers at the top, then point to the gain-by-second chart.',
        'Replay a day: stock 45, press Play day, then click the 15:59:00 point and read the explanation on the right.',
        'Where the edge is: SHAP importance, then gain by stock with and without 15:59:00 (stock 143).',
        'Challenge: switch to "Last minute only" and play two rounds.',
        'Backup: record the walkthrough beforehand (docs/demo_script.md) and keep the screenshots in the slides.',
    ])
    doc.save(OUT)
    print(f'  viva guide: {OUT}')
    return OUT


if __name__ == '__main__':
    run()
