"""Builds the final project report (Word) from the saved results.

    python -m reports.build_report
"""
import re
from pathlib import Path

from reports.docx_kit import Doc
from reports.facts import LGBM, M2_SUBMITTED, REPO, TUNED, UNTUNED, Facts, fmt, pct
from src.config import REPORTS_OUT, SPLITS

SCREENS = Path(__file__).resolve().parents[1] / 'docs' / 'screens'
OUT = REPORTS_OUT / 'M3_Final_Report_S25CSEU0980.docx'

FEATURE_ROWS = [
    ('imbalance_ratio', 'A: Order book', 'imbalance_size x buy/sell flag / (matched_size + 1): signed auction imbalance'),
    ('liquidity_imbalance', 'A: Order book', '(bid_size - ask_size) / (bid_size + ask_size + 1): top-of-book pressure'),
    ('spread', 'A: Order book', '(ask - bid) / wap x 10^4: cost of crossing the book, bps'),
    ('ref_price_dev', 'A: Order book', '(wap - reference_price) / reference_price x 10^4, bps'),
    ('return_60s', 'A: Order book', 'stock WAP return over the previous 60 s (6 snapshots), bps'),
    ('near_price_dev', 'B: Auction', 'near (indicative) price vs reference, bps; 0 before it is published'),
    ('far_price_dev', 'B: Auction', 'far (auction-only) price vs reference, bps; 0 before it is published'),
    ('rel_imbalance', 'C: Market', 'imbalance_ratio minus the mean over all 200 stocks at the same second'),
    ('rel_return_60s', 'C: Market', 'return_60s minus the mean over all 200 stocks at the same second'),
    ('seconds_in_bucket', 'C: Market', 'time since 15:50:00 (0 to 540 s)'),
]

REFERENCES = [
    'Optiver, "Optiver - Trading at the Close," Kaggle competition, 2023. [Online]. Available: https://www.kaggle.com/competitions/optiver-trading-at-the-close',
    'Optiver, "Kaggle and Optiver: predicting Nasdaq\'s closing cross auction movements." [Online]. Available: https://optiver.com/kaggle-and-optiver-predicting-nasdaqs-closing-cross-auction-movements/',
    'M. Hettich, P. Bielefeld, C. Schomers, S. Cohen and T. Friedrich, "Predicting the Closing Cross Auction Results at the NASDAQ Stock Exchange," in Proc. ESANN, 2024. [Online]. Available: https://www.esann.org/sites/default/files/proceedings/2024/ES2024-159.pdf',
    'V. Bogousslavsky and D. Muravyev, "Who trades at the close? Implications for price discovery and liquidity," Journal of Financial Markets, vol. 66, 2023, doi: 10.1016/j.finmar.2023.100852.',
    'M. Prata, G. Masi, L. Berti, V. Arrigoni, A. Coletta, I. Cannistraci, S. Vyetrenko, P. Velardi and N. Bartolini, "LOB-based deep learning models for stock price trend prediction: a benchmark study," Artificial Intelligence Review, 2024, doi: 10.1007/s10462-024-10715-4 (arXiv:2308.01915).',
    'P. N. Kolm, J. Turiel and N. Westray, "Deep order flow imbalance: Extracting alpha at multiple horizons from the limit order book," Mathematical Finance, vol. 33, no. 4, pp. 1044-1081, 2023.',
    'J. Sirignano and R. Cont, "Universal features of price formation in financial markets: perspectives from deep learning," Quantitative Finance, vol. 19, no. 9, pp. 1449-1459, 2019.',
    'R. Cont, A. Kukanov and S. Stoikov, "The price impact of order book events," Journal of Financial Econometrics, vol. 12, no. 1, pp. 47-88, 2014.',
    'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD, 2016, pp. 785-794.',
    'G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in Advances in Neural Information Processing Systems 30, 2017.',
    'S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Advances in Neural Information Processing Systems 30, 2017.',
    'S. M. Lundberg et al., "From local explanations to global understanding with explainable AI for trees," Nature Machine Intelligence, vol. 2, pp. 56-67, 2020.',
    'B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York: Chapman and Hall, 1993.',
    'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.',
    f'A. Singh, "closing-auction-forecast," GitHub repository, 2026. [Online]. Available: {REPO}',
]


def title_page(doc, f):
    for _ in range(3):
        doc.p('')
    doc.p('**Proof of Concept: 60-Second Relative Price Forecasting for Market Makers**', align='center', size=18)
    doc.p('Milestone 3: Final Project Report', align='center', size=14)
    doc.p('')
    doc.p('CSET211 Statistical Machine Learning', align='center')
    doc.p('School of Computer Science Engineering and Technology, Bennett University', align='center')
    doc.p('')
    doc.p('**Arshpreet Singh**', align='center')
    doc.p('Roll No. S25CSEU0980 | B.Tech CSE | Batch 33', align='center')
    doc.p('November 2026', align='center')
    doc.p('')
    doc.p('Source code:', align='center', space_after=0)
    doc.link(REPO, align='center')
    doc.page_break()


def abstract(doc, f):
    doc.h1('Abstract')
    a, b = SPLITS
    excl = f.ci_excludes_zero()
    doc.p(
        'A market maker quoting NASDAQ stocks in the closing auction needs to know, minute by minute, whether a stock '
        'is about to beat or lag the market. This project predicts that quantity: the move of a stock over the next '
        '60 seconds minus the move of the index, in basis points, using the Optiver "Trading at the Close" data. '
        'Milestone 2 showed that among linear, polynomial and gradient-boosted models only XGBoost beat a constant '
        'forecast by a meaningful margin. Milestone 3 rebuilds the pipeline from scratch and turns that proof of concept into a tested, '
        'explained and demonstrable model. XGBoost is tuned with expanding-window cross-validation that sees '
        'training days only; LightGBM and per-liquidity-tier models are compared under the same rules; the final '
        'choice is fixed before any test day is scored. '
        f'The final model ({f.selection["label"]}) reaches a test MAE of {fmt(f.r(a, f.final_model))} bps on the '
        f'{a} split and {fmt(f.r(b, f.final_model))} bps on the {b} split, {f.r(a, f.final_model, "vs median %"):.2f}% '
        f'and {f.r(b, f.final_model, "vs median %"):.2f}% lower than the median baseline, the best constant forecast '
        f'under MAE. Direction accuracy is {f.r(a, f.final_model, "Direction %"):.1f}% and '
        f'{f.r(b, f.final_model, "Direction %"):.1f}%. A bootstrap over whole test days gives a 95% interval for the '
        f'gain of {f.ci(a)} and {f.ci(b)}'
        + (', so the improvement is small but clearly above zero. ' if excl else ', so the improvement is small and not '
           'clearly separated from zero on every split. ')
        + f'The gain is concentrated in the last snapshot, 15:59:00, whose 60-second window ends at the closing cross: there '
        f'the model cuts error by {f.band(a, "540"):.1f}% and {f.band(b, "540"):.1f}% and calls the direction right '
        f'{f.band(a, "540", "Direction %"):.0f}% and {f.band(b, "540", "Direction %"):.0f}% of the time, because the gap '
        'between price and auction reference price '
        'becomes strongly predictive. Over the rest of the auction the edge is a fraction of a percent. '
        + 'SHAP explanations show which signals drive each forecast and how their importance changes through the '
        'auction. A Streamlit dashboard replays any test day and explains any single prediction.')
    doc.p('**Keywords:** closing auction, market making, order book, gradient boosting, time-series cross-validation, '
          'bootstrap, SHAP', align='left')
    doc.page_break()


def contents(doc):
    doc.h1('Contents')
    doc.bullets(['1  Introduction', '2  Existing Approaches', '3  Dataset and Preprocessing', '4  Methodology',
                 '5  Results', '6  Explaining the Model', '7  Working Prototype', '8  Discussion and Limitations',
                 '9  Conclusion and Future Work', 'References', 'Appendix A  Chosen Hyperparameters',
                 'Appendix B  How to Reproduce', 'Appendix C  Repository Structure'])
    doc.page_break()


def introduction(doc, f):
    doc.h1('1  Introduction')
    doc.h2('1.1  Background')
    doc.p('Every NASDAQ trading day ends with the closing cross, an auction that sets the official closing price '
          'used by index funds, ETFs and derivatives. From 15:50 to 16:00 NASDAQ publishes the auction order book '
          'every few seconds: the imbalance between buy and sell orders, the reference price and, from 15:55, '
          'indicative near and far prices. The closing auction has grown into a large share of daily activity: '
          'Bogousslavsky and Muravyev report that closing auctions accounted for 7.5% of daily volume in 2018, up '
          'from 3.1% in 2010, and that auction price deviations reverse quickly [4]. Optiver released ten minutes of '
          'this auction data for 200 stocks over 481 days as a public Kaggle competition [1], [2].')
    doc.p('A market maker quotes both sides of a stock during this window. If it expects the stock to outperform '
          'the market over the next minute, it can skew its quotes, buying a little more readily and selling a '
          'little less readily, and the reverse when it expects underperformance. What matters is the stock\'s move '
          'relative to the market, because the market move itself is usually hedged.')
    doc.h2('1.2  Problem Statement')
    doc.p('Given the order book and auction information of a stock at a 10-second snapshot, predict the target: the '
          'stock\'s weighted average price (WAP) return over the next 60 seconds minus the index WAP return over the '
          'same 60 seconds, multiplied by 10,000 (basis points). This is supervised regression. The main metric is '
          'mean absolute error (MAE) in bps, the competition metric; the second is direction accuracy, the share of '
          'snapshots where the predicted sign matches the actual sign.')
    doc.h2('1.3  Objectives of Milestone 3')
    doc.numbered([
        'Rebuild the full pipeline from scratch and reproduce the Milestone 2 results.',
        'Tune XGBoost with cross-validation that uses training days only, and compare LightGBM and per-tier models '
        'under the same rules.',
        'Measure the final model against stricter baselines and test whether the gain is distinguishable from noise.',
        'Explain what drives the forecasts and how that changes through the auction.',
        'Deliver a working prototype that replays and explains forecasts, with tests and documentation.',
    ])
    doc.h2('1.4  Contributions')
    doc.p('Feature engineering on its own is standard practice, so the contributions claimed here are about how the '
          'model is evaluated and used, not about the features alone:')
    doc.bullets([
        '**A leakage-controlled evaluation protocol** for this dataset: whole-day expanding-window folds, clipping '
        'fitted inside each fold, model choices fixed from cross-validation before test scoring, and separate tuning '
        'per split. The rules are enforced by assertions and unit tests.',
        '**A realistic effect size**: comparison with the median baseline (the best constant under MAE, stricter than '
        'the mean used in Milestone 2) and a day-level bootstrap confidence interval.',
        '**Cross-liquidity analysis**: the same model is tested on stocks whose spreads differ by more than an order '
        'of magnitude, and one pooled model is compared with per-tier and per-stock models.',
        '**Where the signal lives**: a breakdown by auction second, backed by correlations and SHAP, shows that the '
        'predictable part of the target is concentrated in the final minute before the close, and why.',
        '**Auction-time explanations**: SHAP values grouped by feature family and by second of the auction show when '
        'each kind of signal matters.',
        '**A working replay-and-explain dashboard** aimed at the market-maker use case.',
    ])


def existing(doc, f):
    doc.h1('2  Existing Approaches')
    doc.p('**Kaggle solutions.** The competition attracted thousands of teams. Hettich et al. describe a LightGBM '
          'model with engineered features, revealed-target features and scaling that achieved a public score of '
          '5.2164, 141st of 3,336 entries (top 5%) [3]. They note that the top 5% of models performed similarly and '
          'suggest the provided inputs may limit how much better any model can do. Leaderboard solutions use all 200 '
          'stocks, past targets released during the competition and large feature sets, and report a single score.')
    doc.p('**Deep learning on the limit order book.** Sirignano and Cont train a universal deep model across many '
          'stocks and find that price formation shares common features [7]. Kolm, Turiel and Westray forecast '
          'returns for 115 NASDAQ stocks and find that simple networks on stationary order-flow features reach '
          'state-of-the-art accuracy and outperform models on raw order book states [6]. The LOBCAST benchmark '
          'tested fifteen deep LOB models and found that all of them show a significant performance drop on new '
          'data [5]. These models need full-depth order books, which this dataset does not provide.')
    doc.p('**Order flow and price impact.** Cont, Kukanov and Stoikov show that order flow imbalance at the top of the '
          'book explains short-horizon price changes [8], which motivates the imbalance features used here.')
    doc.table(
        ['Approach', 'Data', 'Model', 'How it is evaluated', 'This project'],
        [['Kaggle top solutions [3]', 'All 200 stocks, revealed targets', 'LightGBM, ensembles',
          'One leaderboard score', 'Five stocks across liquidity tiers, CV on training days, confidence intervals'],
         ['Deep LOB models [5], [6], [7]', 'Full-depth order books', 'CNN, LSTM, transformers',
          'Accuracy on held-out periods; often weak on new data', 'Top-of-book data only, interpretable trees, SHAP'],
         ['Order-flow studies [6], [8]', 'Order events, many stocks', 'Linear and neural models',
          'Explained variance, forecasts', 'Same intuition (imbalance) applied to the closing auction'],
         ['This project', '5 stocks, 481 days, 10 features', 'Tuned XGBoost, compared with LightGBM',
          'Two chronological splits, day bootstrap, per-stock and per-second analysis', '-']],
        caption='How this project relates to existing work', widths=[3, 3, 2.6, 3.4, 4.2], size=9.5)
    doc.p('The gap this project addresses is therefore not a higher leaderboard score. It is a small, interpretable '
          'model evaluated the way a trading desk would need: strictly forward in time, with a strict baseline, an '
          'uncertainty estimate, behaviour broken down by stock and by auction second, and explanations of individual '
          'forecasts.')


def dataset(doc, f):
    doc.h1('3  Dataset and Preprocessing')
    doc.h2('3.1  Data')
    doc.p('The Kaggle training file has 5,237,980 rows: 200 stocks, 481 trading days (date_id 0 to 480) and a '
          'snapshot every 10 seconds from 15:50:00 (seconds_in_bucket 0 to 540, 55 snapshots per stock per day). '
          'Each row holds the auction imbalance, matched size, reference, near and far prices, the best bid and ask '
          'with sizes, the WAP and the target.')
    doc.h2('3.2  Stock Selection')
    doc.p('Five stocks were chosen by average matched size across all 200 stocks: the three most liquid, the median '
          'and the least liquid (the "3+1+1" design from Milestone 2). This keeps the dataset small enough to study '
          'carefully while covering the full range of liquidity.')
    rows = []
    for sid, tier in [(112, 'High'), (45, 'High'), (168, 'High'), (89, 'Mid'), (143, 'Low')]:
        rows.append([sid, tier, '26,455'])
    doc.table(['Stock', 'Liquidity tier', 'Rows (481 days x 55 snapshots)'], rows,
              caption='Selected stocks', widths=[3, 4, 6])
    doc.h2('3.3  Features')
    doc.p('Ten features in three groups describe the order book, the auction prices and the market context. The '
          'market averages are computed over all 200 stocks at the same date and second, before the five stocks are '
          'selected, so "relative" means relative to the whole market.')
    doc.table(['Feature', 'Group', 'Definition'], FEATURE_ROWS, caption='Features', widths=[3.6, 2.8, 9.6], size=10)
    doc.h2('3.4  Cleaning')
    doc.p('Rows with a missing target are removed (none for these five stocks). Infinite values become missing. Near '
          'and far price deviations are set to 0 before 15:55, when NASDAQ has not yet published them. The 60-second '
          'returns are set to 0 in the first minute of each day, when no earlier price exists. The cleaned file has '
          f'{int(float(f.eda["rows"])):,} rows and 14 columns with no missing values.')
    doc.h2('3.5  Exploratory Findings')
    doc.figure(f.fig2 / '01_target_distribution.png', 'Distribution of the target')
    doc.p(f'The target ranges from {float(f.eda["target_min"]):.2f} to {float(f.eda["target_max"]):.2f} bps, but half '
          f'of all values lie between {float(f.eda["target_q1"]):.2f} and {float(f.eda["target_q3"]):.2f} bps. The '
          'tails are heavy, which is why MAE is the right metric and why the training target is clipped at its 1st '
          'and 99th percentiles before fitting.')
    doc.figure(f.fig2 / '02_stock_profile.png', 'Spread and typical move size by stock')
    doc.p(f'Median spread is {float(f.eda["spread_median_High"]):.2f} bps for the liquid stocks, '
          f'{float(f.eda["spread_median_Mid"]):.2f} bps for stock 89 and {float(f.eda["spread_median_Low"]):.2f} bps for '
          'stock 143. The illiquid stock also moves much more, so a single model must cope with very different scales.')
    doc.figure(f.fig2 / '03_correlation.png', 'Correlation between features and target', width_cm=13)
    doc.p(f'No single feature is strongly correlated with the target: the largest absolute correlation is '
          f'{float(f.eda["strongest_corr"]):.3f} ({f.eda["strongest_feature"]}). Any signal must come from '
          f'combinations of features, which favours non-linear models. The features imbalance_ratio and rel_imbalance are almost '
          f'identical (correlation {float(f.eda["corr_imb_relimb"]):.2f}), which Section 4.5 tests directly.')
    doc.figure(f.fig2 / '04_move_by_time.png', 'Average size of the move through the auction')


def methodology(doc, f):
    doc.h1('4  Methodology')
    doc.h2('4.1  Chronological Splits')
    doc.figure(f.fig2 / '05_split_timeline.png', 'The two chronological splits')
    doc.p('Days are never shuffled. The 70/30 split trains on days 0 to 335 (92,400 rows) and tests on days 336 to 480 '
          '(39,875 rows); the 80/20 split trains on days 0 to 383 (105,600 rows) and tests on days 384 to 480 (26,675 '
          'rows). The second split shows whether conclusions survive a longer training period; the two test periods '
          'overlap (days 384 to 480 belong to both), so they are not independent confirmations. Features and the training '
          'target are clipped at the 1st and 99th percentiles of the training rows; the test target is never clipped.')
    doc.h2('4.2  Models')
    doc.p('Milestone 2 compared a mean baseline, linear regression, polynomial regression of degree 2 and XGBoost with '
          'hand-chosen settings [9]. Milestone 3 keeps all of them as reference points and adds a tuned XGBoost and a '
          'tuned LightGBM [10], all built with scikit-learn and the boosting libraries [14]. Both boosting models minimise absolute error directly (reg:absoluteerror and l1), so '
          'the training loss matches the evaluation metric and extreme moves cannot dominate the fit.')
    doc.h2('4.3  Time-Based Cross-Validation')
    doc.figure(f.fig3 / '11_cv_folds.png', 'Expanding-window folds on training days')
    fo = f.folds['70/30']
    doc.p(f'Tuning uses only the training days of a split. The last 40% of those days is cut into four blocks of '
          f'{int(fo["n_val_days"].iloc[0])} days (70/30) or {int(f.folds["80/20"]["n_val_days"].iloc[0])} days (80/20). '
          'Each fold trains on every day before its block and validates on the block, so validation is always in '
          'the future of training, as in real use. No gap between training and validation is needed because the '
          '60-second target never crosses from one day into the next.')
    doc.h2('4.4  Hyperparameter Search')
    doc.p('Forty XGBoost settings were evaluated on each split: the Milestone 2 setting plus 39 random draws from the '
          'grid below, fixed by a seed so both splits see the same settings. Each fold uses early stopping (100 rounds, '
          'up to 2,000 trees) on its own validation days. The setting with the lowest mean CV MAE is kept, and the final '
          'number of trees is the median of the best iterations across folds.')
    doc.table(['Parameter', 'Values searched'], [
        ['max_depth', '3, 4, 5, 6, 8'], ['learning_rate', '0.02, 0.03, 0.05, 0.1'],
        ['min_child_weight', '1, 5, 10, 25, 50'], ['subsample', '0.6, 0.7, 0.8, 0.9, 1.0'],
        ['colsample_bytree', '0.5, 0.7, 0.8, 1.0'], ['reg_lambda', '0, 1, 5, 10, 20'],
        ['reg_alpha', '0, 0.1, 1'], ['gamma', '0, 0.1, 0.5']], caption='XGBoost search space', widths=[5, 9])
    doc.h2('4.5  Feature Check, LightGBM and Per-Tier Models')
    doc.p('Three further choices are made with the same folds. First, because imbalance_ratio and rel_imbalance are '
          'almost identical, the model is refitted without each of them on the same folds; one is dropped only if its mean '
          'CV MAE is no higher than with all ten features. Second, LightGBM is tuned on 20 random settings. Third, the pooled model is '
          'compared with a pooled model that also receives the liquidity tier, one model per tier and one model per '
          'stock. An alternative replaces the default (pooled XGBoost) only if it has lower CV MAE on both splits.')
    doc.h2('4.6  Controls Against Leakage')
    doc.table(['Risk', 'Control', 'Where it is enforced'], [
        ['Tuning on test days', 'Search functions receive only the training-day rows', 'training_days(); assertion on every fold'],
        ['Validation before training', 'Expanding window; max training day < min validation day', 'time_folds() assertion; unit test'],
        ['Statistics from validation rows', 'Clip limits fitted on each fold\'s training part', 'fold_data(); unit test'],
        ['Optimistic CV error', 'Validation target never clipped, same as test', 'fold_data(); unit test'],
        ['Choosing by test score', 'Family, features and strategy fixed from CV first', 'final.select(); printed before scoring'],
        ['Scoring test repeatedly', 'One scoring of the selected model per split per run; alternatives scored '
         'afterwards for reporting only', 'score_test_once() raises on a second call'],
        ['Split contamination', 'Each split tuned on its own days; 70/30 never sees 80/20 results', 'separate calls in the tune stage'],
        ['Future information', 'No feature uses later rows or any stock\'s target', 'feature definitions (Section 3.3)']],
        caption='Leakage controls', widths=[3.8, 6.4, 5.8], size=9.5)
    doc.h2('4.7  Metrics, Baselines and Significance')
    doc.p('Models are scored by MAE, RMSE, direction accuracy and direction accuracy on large moves (|target| > 5 bps). '
          'Three constant baselines are reported: the training mean (used in Milestone 2), the training median and '
          'zero. Under absolute error the median is the best possible constant, so improvement over the median is '
          'the stricter test. To check whether a gain is more than luck, the daily MAE gain over the baseline is '
          'computed for every test day and the days are resampled with replacement 2,000 times [13]; resampling '
          'whole days keeps the dependence between snapshots of the same day.')
    doc.h2('4.8  Explanations')
    doc.p('SHAP values [11], [12] split each prediction into a base value plus one contribution per feature. They are '
          'computed exactly for tree models by XGBoost itself and checked to add up to the prediction. They are '
          'summarised globally, by feature group, by second of the auction and for single predictions.')


def results(doc, f):
    a, b = SPLITS
    doc.h1('5  Results')
    doc.h2('5.1  Milestone 2 Reproduced')
    rows = []
    for model, label in [('Naive baseline', 'Mean baseline'), ('Linear', 'Linear'),
                         ('Polynomial (deg 2)', 'Polynomial (deg 2)'), ('XGBoost', 'XGBoost (untuned)')]:
        feats = '-' if model == 'Naive baseline' else 'C: + Market'
        rows.append([label, fmt(f.m2r(a, model, feats)), fmt(f.m2r(b, model, feats)),
                     f"{f.m2r(a, model, feats, 'Direction %'):.1f}%", f"{f.m2r(b, model, feats, 'Direction %'):.1f}%"])
    doc.table(['Model (all 10 features)', f'MAE {a}', f'MAE {b}', f'Direction {a}', f'Direction {b}'], rows,
              caption='Milestone 2 models rebuilt from scratch', widths=[4.6, 2.6, 2.6, 2.8, 2.8])
    doc.figure(f.fig2 / '06_m2_ablation.png', 'Milestone 2 ablation: improvement over the mean baseline')
    m2x = {s: f.m2r(s, 'XGBoost') for s in SPLITS}
    doc.p('The rebuilt pipeline reproduces the conclusions of Milestone 2: the linear and polynomial models are worse than '
          'the baseline and only XGBoost beats it by a meaningful margin, with market context giving the largest gain. The '
          'baselines, linear and polynomial models match the submitted Milestone 2 values to every printed digit. XGBoost '
          f'does not match exactly: it gives {fmt(m2x[a])} and {fmt(m2x[b])} bps against the submitted '
          f'{fmt(M2_SUBMITTED[a])} and {fmt(M2_SUBMITTED[b])}, with the same settings and seed. Its row and column sampling '
          'depends on the XGBoost version and the operating system, so the last digits move between machines. Every '
          'comparison in this report uses the values produced in this run, so all models are compared under the same '
          'conditions.')
    doc.h2('5.2  Tuning')
    doc.figure(f.fig3 / '10_cv_tuning.png', 'Forty XGBoost settings ranked by mean CV MAE')
    rows = [[s, f.best[s]['config'], fmt(f.best[s]['cv_mae']), fmt(f.best[s]['m2_cv_mae']), f.best[s]['n_estimators'],
             f"{f.logs[s]['cv_mae'].max() - f.logs[s]['cv_mae'].min():.4f}"] for s in SPLITS]
    doc.table(['Split', 'Chosen setting', 'CV MAE', 'CV MAE of M2 setting', 'Trees', 'Best-to-worst range'], rows,
              caption='Result of the search (bps)', widths=[2, 2.6, 2.4, 3.4, 2, 3.4])
    doc.p(f'The chosen settings lower mean CV MAE from {fmt(f.best[a]["m2_cv_mae"])} to {fmt(f.best[a]["cv_mae"])} bps '
          f'on {a} and from {fmt(f.best[b]["m2_cv_mae"])} to {fmt(f.best[b]["cv_mae"])} bps on {b}. The whole range '
          'between the best and worst of forty settings is a few hundredths of a basis point: the predictable part of '
          'the target is small, so no setting can move the error much. Full settings are in Appendix A.')
    doc.p(f'Two notes on these numbers. The search scores use early stopping on each validation block, so they are '
          f'slightly optimistic; the feature check (Table 8) and the strategy comparison refit with a fixed number of '
          f'trees, which is why the same setting scores {fmt(f.feature_checks[a]["cv_mae"].iloc[0])} there ({a}). And the '
          f'Milestone 2 setting stopped early in CV, whereas the untuned Milestone 2 model scored on test uses its fixed '
          f'300 trees, so the CV comparison and the test comparison are not between identical models.')
    doc.h2('5.3  Feature Check, LightGBM and Per-Tier Models')
    rows = []
    for s in SPLITS:
        for _, r in f.feature_checks[s].iterrows():
            rows.append([s, r['variant'], fmt(r['cv_mae']), f"{r['diff_vs_all']:+.4f}", 'yes' if r['chosen'] else ''])
    doc.table(['Split', 'Variant', 'CV MAE', 'Change vs all 10', 'Kept'], rows,
              caption='Feature check on the two imbalance features', widths=[2, 5, 2.6, 3.2, 1.8])
    drops = {s: f.dropped(s) for s in SPLITS}
    if all(drops.values()) and len(set(drops.values())) == 1:
        fc_text = f'On both splits the model without {drops[a]} is no worse in CV, so {drops[a]} is dropped.'
    elif any(drops.values()):
        parts = [f'{drops[s]} is dropped on {s}' if drops[s] else f'all ten features are kept on {s}' for s in SPLITS]
        fc_text = ('The check is applied to each split separately: ' + ' and '.join(parts) + '. The differences are '
                   'in the fourth decimal place, which is expected for two features with correlation 0.99; whichever one '
                   'remains carries almost the same information.')
    else:
        fc_text = 'Removing either feature raises CV MAE on both splits, so all ten features are kept.'
    doc.p(fc_text)
    rows = [[s, fmt(f.best[s]['cv_mae']), fmt(f.lgbm[s]['cv_mae'])] for s in SPLITS]
    doc.table(['Split', 'XGBoost CV MAE', 'LightGBM CV MAE'], rows, caption='XGBoost and LightGBM under the same folds',
              widths=[3, 4, 4])
    wins = f.lgbm_wins()
    if len(wins) == 2:
        doc.p('LightGBM has the lower CV MAE on both splits, so under the rule it replaces XGBoost.')
    elif wins:
        doc.p(f'LightGBM is better in CV only on {wins[0]}; the rule requires both splits, so XGBoost is kept.')
    else:
        doc.p('LightGBM has a higher CV MAE than XGBoost on both splits, so XGBoost is kept.')
    doc.figure(f.fig3 / '12_strategies.png', 'Per-tier and per-stock models compared with one pooled model (CV)')
    doc.p(('No alternative beat one pooled model on both splits, so the pooled model is kept. '
           if f.selection['strategy'] == 'Pooled' else f'Under the rule the {f.selection["strategy"].lower()} strategy is kept. ')
          + 'Splitting the data by tier or by stock '
          'leaves each model with fewer rows; the mid and low tiers contain a single stock each, so the per-tier and '
          'per-stock models are the same for them.')
    doc.h2('5.4  Final Results')
    names = ['Mean baseline', 'Median baseline', 'Zero baseline', 'Linear (M2)', 'Polynomial deg 2 (M2)', UNTUNED, TUNED, LGBM]
    rows = []
    for n in names:
        rows.append([n + (' *' if n == f.final_model else ''), fmt(f.r(a, n)), fmt(f.r(b, n)),
                     '-' if n == 'Zero baseline' else f"{f.r(a, n, 'Direction %'):.1f}%",
                     '-' if n == 'Zero baseline' else f"{f.r(b, n, 'Direction %'):.1f}%",
                     pct(f.r(a, n, 'vs median %')), pct(f.r(b, n, 'vs median %'))])
    doc.table(['Model', f'MAE {a}', f'MAE {b}', f'Dir. {a}', f'Dir. {b}', f'vs median {a}', f'vs median {b}'], rows,
              caption='All models on the same test days (* final model)', widths=[4.2, 1.9, 1.9, 1.7, 1.7, 2.3, 2.3],
              size=9.5)
    doc.figure(f.fig3 / '24_model_comparison.png', 'Improvement over the median baseline')
    fm = f.final_model
    doc.p(f'The final model improves MAE over the median baseline by {f.r(a, fm, "vs median %"):.2f}% on {a} and '
          f'{f.r(b, fm, "vs median %"):.2f}% on {b}. Direction accuracy is {f.r(a, fm, "Direction %"):.1f}% and '
          f'{f.r(b, fm, "Direction %"):.1f}%, against {f.r(a, "Median baseline", "Direction %"):.1f}% and '
          f'{f.r(b, "Median baseline", "Direction %"):.1f}% for a constant forecast, and {f.r(a, fm, "Big-move direction %"):.1f}% on moves larger than 5 bps ({a}). Linear and polynomial '
          'models remain worse than a constant, and the three constant baselines are within 0.04% of each other. The final '
          'model is the pooled XGBoost model: it appears as "XGBoost tuned (M3)" in the results table and as "Final model" '
          'in the bootstrap table.')
    better = f.tuning_better_on()
    if f.tuning_helped():
        doc.p('The tuned model is also better on test than the untuned Milestone 2 model on both splits.')
    elif better:
        worse = [s for s in SPLITS if s not in better][0]
        doc.p(f'Against the untuned Milestone 2 model the test result is mixed: the tuned model is better on {better[0]} '
              f'({fmt(f.r(better[0], fm))} against {fmt(f.r(better[0], UNTUNED))} bps) and slightly worse on {worse} '
              f'({fmt(f.r(worse, fm))} against {fmt(f.r(worse, UNTUNED))} bps), although it had the better '
              'cross-validation error on both. Section 5.5 shows that the difference is not significant on either split, '
              'and Section 5.6 shows where the two models differ: mainly at the final snapshot of the auction. Replacing '
              'the selected model with the untuned one on the split where it scored better would be choosing on the test '
              'set, so the selection made from cross-validation stands.')
    else:
        doc.p(f'One result needs a direct statement: on test, the tuned model is slightly worse than the untuned Milestone 2 '
              f'model ({fmt(f.r(a, fm))} against {fmt(f.r(a, UNTUNED))} bps on {a}, {fmt(f.r(b, fm))} against '
              f'{fmt(f.r(b, UNTUNED))} on {b}), although it had the better cross-validation error. Section 5.6 shows why: the '
              'two models differ mainly at the final snapshot of the auction. Replacing the selected model with the '
              'untuned one now, because it scored better on test, would be choosing on the test set, so the selection made '
              'from cross-validation stands and this outcome is reported as it is.')
    doc.h2('5.5  Is the Gain Real?')
    rows = []
    for s in SPLITS:
        for subset, model, against in [('all snapshots', 'Final model', 'Median baseline'),
                                       ('all snapshots', 'XGBoost untuned (M2)', 'Median baseline'),
                                       ('all snapshots', 'Final model', 'XGBoost untuned (M2)'),
                                       ('without 540 s', 'Final model', 'Median baseline'),
                                       ('540 s only', 'Final model', 'Median baseline')]:
            label = against if against.startswith('XGBoost') else against.lower()
            rows.append([s, subset, f'{model} vs {label}', f"{f.b(s, model, against, subset=subset):+.4f}",
                         f.ci(s, model, against, subset), f"{f.b(s, model, against, 'days_won_pct', subset):.0f}%"])
    doc.table(['Split', 'Snapshots', 'Comparison', 'Mean gain (bps)', '95% interval', 'Days won'], rows,
              caption='Day-level bootstrap (2,000 resamples of test days)', widths=[1.4, 2.4, 5.0, 2.2, 3.4, 1.6], size=9)
    doc.figure(f.fig3 / '17_bootstrap.png', 'Bootstrap distribution of the gain over the median baseline')
    excl = f.ci_excludes_zero()
    excl_rest = f.ci_excludes_zero(subset='without 540 s')
    up = [x for x in SPLITS if f.ci_above_zero(x, subset='without 540 s')]
    doc.p(('Over all snapshots, the whole 95% interval of the gain over the median baseline lies above zero on both splits, '
           'and the model wins on ' if excl else 'Over all snapshots, the 95% interval of the gain does not lie fully above '
           'zero on every split; the model wins on ')
          + f'{f.b(a, column="days_won_pct"):.0f}% and {f.b(b, column="days_won_pct"):.0f}% of test days. '
          f'The interval for the tuned against the untuned model ({f.ci(a, against="XGBoost untuned (M2)")} on {a}, '
          f'{f.ci(b, against="XGBoost untuned (M2)")} on {b}) includes zero, so the two cannot be told apart over the '
          'whole auction. '
          f'The "without 540 s" and "540 s only" rows split the gain: at the single snapshot of 15:59:00 it is large and certain '
          f'({f.ci(a, subset="540 s only")} on {a}), while over the other 54 snapshots it is '
          f'{f.b(a, subset="without 540 s"):+.4f} bps on {a} (interval {f.ci(a, subset="without 540 s")}) and '
          f'{f.b(b, subset="without 540 s"):+.4f} bps on {b} (interval {f.ci(b, subset="without 540 s")})'
          + ('. Both intervals stay above zero.' if excl_rest else
             (f'. The {up[0]} interval stays just above zero; the {[x for x in SPLITS if x not in up][0]} interval '
              'touches zero. Outside the final minute the model\'s edge is therefore small and only marginally established.'
              if up else '. Both intervals touch zero, so outside the final minute the model\'s edge is not established.')))
    doc.h2('5.6  Where the Model Works: the Final Minute')
    rows = []
    for s in SPLITS:
        for _, r in f.band_table[f.band_table['Split'] == s].iterrows():
            rows.append([s, r['Band'], f"{int(r['Rows']):,}", fmt(r['Model MAE']), fmt(r['Median baseline MAE']),
                         pct(r['vs median %']), f"{r['Direction %']:.1f}%"])
    doc.table(['Split', 'Part of the auction', 'Rows', 'Model MAE', 'Baseline MAE', 'vs median', 'Direction'], rows,
              caption='Results by part of the auction', widths=[1.3, 5.2, 1.6, 2.0, 2.2, 1.9, 1.8], size=9)
    doc.figure(f.fig3 / '14_error_by_time.png', 'Improvement over the baseline at each second of the auction (axis capped '
               'at 4%; the 540 s values are labelled)')
    doc.p(f'The breakdown by second is the most important result of the project. At 540 s (15:59:00), the last snapshot, '
          f'whose 60-second window ends at the 16:00 closing cross, the model cuts MAE by {f.band(a, "540"):.1f}% ({a}) and '
          f'{f.band(b, "540"):.1f}% ({b}) and calls the direction right {f.band(a, "540", "Direction %"):.0f}% and '
          f'{f.band(b, "540", "Direction %"):.0f}% of the time. This one snapshot, 1 in 55, supplies '
          f'{f.share_540(a):.0f}% and {f.share_540(b):.0f}% of the total gain. Elsewhere the gain is a fraction of a percent: '
          f'{f.band(a, "60"):.2f}% between 60 and 290 s and {f.band(a, "300"):.2f}% between 300 and 530 s on {a}, and '
          f'{f.band(b, "300"):+.2f}% between 300 and 530 s on {b}.')
    lc = f.last_corr.set_index('feature')
    doc.table(['Feature', 'Correlation with target at 15:59:00', 'At every other snapshot'],
              [[c, f"{lc.loc[c, 'corr_540s']:+.3f}", f"{lc.loc[c, 'corr_other']:+.3f}"]
               for c in ['ref_price_dev', 'imbalance_ratio', 'rel_imbalance', 'far_price_dev', 'near_price_dev']]
              + [['target standard deviation (bps)', f"{lc.loc['target std (bps)', 'corr_540s']:.2f}",
                  f"{lc.loc['target std (bps)', 'corr_other']:.2f}"]],
              caption='Why the last snapshot is different (all 481 days)', widths=[5.2, 5.4, 4.6], size=10)
    doc.p(f'The reason is market structure, not leakage. Over the last minute the stock\'s price converges to the auction '
          f'clearing price. At 15:59:00 the gap between the WAP and the auction reference price has correlation '
          f'{f.corr_540("ref_price_dev"):+.2f} with the move that follows, and the auction imbalance '
          f'{f.corr_540("imbalance_ratio"):+.2f}; at every other snapshot both are close to zero. All of this information is '
          'published by NASDAQ at 15:59:00, before the move it predicts. The correlations use all 481 days and are descriptive '
          'only; no modelling choice was based on them. The finding is also useful in practice: the '
          'final minute is when a market maker carries inventory into the close and most needs a view on the closing price.')
    rest = f.b(a, against=UNTUNED, subset='without 540 s')
    rest_word = 'slightly better' if rest > 0 else 'slightly worse'
    last_worse = all(f.b(s, against=UNTUNED, column='ci_high', subset='540 s only') < 0 for s in SPLITS)
    last_word = 'clearly worse' if last_worse else 'not clearly different'
    doc.p(f'It also explains the tuning result. The tuned model is {rest_word} than the untuned one on the 54 ordinary '
          f'snapshots ({rest:+.4f} bps on {a}) and {last_word} at 15:59:00 (interval {f.ci(a, against="XGBoost untuned (M2)", subset="540 s only")} on {a}, '
          f'{f.ci(b, against="XGBoost untuned (M2)", subset="540 s only")} on {b}). The search optimises the average error '
          'over all snapshots, which the ordinary ones dominate 54 to 1. A possible explanation, not tested here, is the '
          'total amount of boosting, trees times learning rate: '
          f'{f.best[a]["n_estimators"] * f.best[a]["params"]["learning_rate"]:.1f} for the chosen {a} setting (depth '
          f'{f.best[a]["params"]["max_depth"]}) and {f.best[b]["n_estimators"] * f.best[b]["params"]["learning_rate"]:.1f} '
          f'for {b} (depth {f.best[b]["params"]["max_depth"]}), against 15.0 for the untuned model (300 trees at 0.05, depth '
          '4). Less boosting suits the noisy ordinary snapshots but may under-fit the rare, large final-minute moves. A model or setting dedicated to the final minute, chosen by cross-validation, is the clearest '
          'next step (Section 9).')
    won, total = f.stocks_won()
    doc.figure(f.fig3 / '15_error_by_stock.png', 'Improvement by stock before and after tuning')
    lost = f.stocks_lost_rest()
    doc.p(f'Over all snapshots the model beats the median baseline on {won} of {total} stock-split combinations and on calm '
          'and volatile days alike. '
          + (f'Without the 15:59:00 snapshot, however, stock {", ".join(map(str, lost))} is worse than the baseline on '
             'both splits: for the least liquid stock the gain comes entirely from the final minute.' if lost else
             'This also holds without the 15:59:00 snapshot.'))
    doc.p('Calm and volatile days are defined as quartiles of each test day\'s standard deviation of the target. This is a '
          'descriptive grouping after the fact, not used for any choice.')
    doc.figure(f.fig3 / '16_error_by_regime.png', 'Improvement on calm and volatile test days', width_cm=12)
    doc.figure(f.fig3 / '13_pred_deciles.png', 'Calibration: mean actual move in each decile of the prediction', width_cm=11)
    pr, ac = f.deciles(a)
    doc.p(f'The forecasts are roughly ordered. On {a} the lowest decile predicts {pr[0]:.2f} bps and is followed by '
          f'{ac[0]:.2f} bps; the highest predicts {pr[-1]:.2f} bps and is followed by {ac[-1]:.2f} bps, so the largest '
          'positive calls overshoot. In the middle deciles, where predictions are close to zero, the order is not clean, '
          f'and on {b} it is noisier. Individual predictions are much smaller than individual moves, because the model can '
          'only forecast the predictable part.')
    doc.figure(f.fig3 / '18_residuals.png', 'Errors of the model and of the median baseline ({})'.format(a))
    doc.p('The error histogram shows the same picture: the model narrows the distribution slightly, while the large tail '
          'moves remain unpredictable from these features.')


def explanations(doc, f):
    a, b = SPLITS
    doc.h1('6  Explaining the Model')
    imp = f.shap
    g = f.group_share()
    doc.figure(f.fig3 / '19_shap_bar.png', 'Mean absolute SHAP value per feature', width_cm=13)
    doc.p(f'SHAP values were computed for every test row and checked to add up to the prediction (largest gap '
          f'{f.shap_summary["additivity_gap_70_30"]:.1e} bps). The most important feature is {imp["feature"].iloc[0]}, '
          f'followed by {imp["feature"].iloc[1]} and {imp["feature"].iloc[2]}. By group, the order book accounts for '
          f'{g["A: Order book"]:.0f}% of total attribution, market context for {g["C: Market"]:.0f}% and auction prices for '
          f'{g["B: Auction"]:.0f}% (importance computed on 5,000 test rows of the {list(SPLITS)[0]} split, 1,000 per stock). '
          + (f'On this split the feature check dropped {f.dropped(a)}, so the model has nine features and its near-twin '
             f'imbalance_ratio carries that information ({imp.set_index("feature").loc["imbalance_ratio", "share %"]:.0f}%). '
             if f.dropped(a) else '')
          + 'The market group still carries more than the auction-price group, consistent with the Milestone 2 ablation, '
          'and the two auction-price features, which added little there, carry the least.')
    doc.figure(f.fig3 / '20_shap_beeswarm.png', 'Direction of each feature\'s effect', width_cm=14)
    doc.figure(f.fig3 / '21_shap_dependence.png', 'How the three most important features move the prediction')
    doc.p('The dependence plots show the shape of each effect. The feature liquidity_imbalance has a falling, almost linear '
          'effect, from about +1 bps at -1 to about -0.5 bps at +1: when bid size outweighs ask size the WAP already leans '
          'towards the ask, and the model expects less further outperformance. The feature ref_price_dev shows reversion: '
          'when the price sits below the auction reference price the forecast rises slightly, and when it sits above, the '
          'forecast falls, most strongly between about 2 and 10 bps and less towards the +20 bps clipping limit. The '
          'feature spread has almost no effect below about 10 bps; at the clipped value of about 32 bps, which belongs '
          'mainly to the least liquid stock, its contributions range from about -0.8 to +1.2 bps, so its effect depends on '
          'the other features. The sign change, the peak and this interaction, together with the time dependence below, '
          'are what a linear model cannot represent.')
    doc.figure(f.fig3 / '22_shap_by_time.png', 'Importance of each feature group through the auction')
    sl = f.shap_last.set_index('feature')
    doc.p('Importance also changes through the auction. Auction prices contribute almost nothing before 15:55, when they are '
          'not yet published, and appear from 300 s (15:55:00). At 15:59:00 attribution jumps: the time feature (mean |SHAP| '
          f'{sl.loc["seconds_in_bucket", "mean_abs_shap_540s"]:.2f} bps against {sl.loc["seconds_in_bucket", "mean_abs_shap_other"]:.2f} '
          f'elsewhere), ref_price_dev ({sl.loc["ref_price_dev", "mean_abs_shap_540s"]:.2f} against '
          f'{sl.loc["ref_price_dev", "mean_abs_shap_other"]:.2f}) dominate, and far_price_dev rises '
          f'({sl.loc["far_price_dev", "mean_abs_shap_540s"]:.2f} against {sl.loc["far_price_dev", "mean_abs_shap_other"]:.2f}), '
          f'while liquidity_imbalance, the most important feature overall, matters less there '
          f'({sl.loc["liquidity_imbalance", "mean_abs_shap_540s"]:.2f} against '
          f'{sl.loc["liquidity_imbalance", "mean_abs_shap_other"]:.2f}). The model has learned that the last '
          'snapshot is different and which signals matter there, the same conclusion as the correlations in Section 5.6. '
          'Because this behaviour can be checked against market intuition, the explanations make the model easier to trust.')
    doc.figure(f.fig3 / '23_shap_waterfalls.png', 'Three individual predictions explained')
    doc.p('For a single forecast, the explanation lists which signals pushed the prediction up or down and by how many '
          'basis points. The same view is available interactively in the dashboard.')


def prototype(doc, f):
    doc.h1('7  Working Prototype')
    doc.p('The dashboard is a Streamlit application (app/streamlit_app.py, in the project repository [15]) that reads '
          'small files written by the pipeline and needs no training at run time. It runs locally with "streamlit run app/streamlit_app.py". '
          'Every page is laid out to fit on one screen without scrolling. A page selector and a split selector (70/30 or 80/20) '
          'sit at the top, and every chart shows exact values on hover.')
    doc.table(['Page', 'What it shows'], [
        ['Overview', 'Final model MAE, improvement over the median baseline, direction accuracy, bootstrap interval and the '
                     'gain at 15:59:00; every model against the baseline; the gain at each second; how the result was tested'],
        ['Replay a day', 'Choose a stock and a test day: actual move, forecast and baseline over the 55 snapshots, with wrong '
                         'directions marked. "Play day" animates the auction from 15:50:00 to 15:59:00. Clicking any snapshot '
                         'shows its SHAP breakdown next to the chart'],
        ['Where the edge is', 'Feature importance, feature groups through the auction, gain by stock with and without '
                              '15:59:00, and calibration'],
        ['Challenge', 'The user sees the same inputs as the model for a random test snapshot, calls the direction, and is '
                      'scored against the model; a last-minute mode uses only 15:59:00'],
        ['About', 'Problem, data, method, limitations and how to use the dashboard']],
        caption='Dashboard pages', widths=[3.5, 12.5])
    for name, caption in [('overview.png', 'Dashboard: overview page'),
                          ('replay.png', 'Dashboard: replaying one day, with the explanation of the selected snapshot'),
                          ('edge.png', 'Dashboard: where the edge comes from'),
                          ('game.png', 'Dashboard: the challenge page')]:
        doc.figure(SCREENS / name, caption)


def discussion(doc, f):
    a, b = SPLITS
    doc.h1('8  Discussion and Limitations')
    doc.p('**What the results mean.** Over the whole auction the model\'s advantage over a constant forecast is small but '
          'consistent: it holds on both splits, on every stock over all snapshots, on calm and volatile days and on most test '
          f'days. Of that gain, {f.share_phrase()} comes from one moment, 15:59:00, where the model is genuinely strong ({f.band(a, "540"):.1f}% '
          f'lower error, {f.band(a, "540", "Direction %"):.0f}% direction accuracy on {a}). For the other nine minutes the '
          'features carry very little predictable information, which matches the observation of Hettich et al. that the top '
          'Kaggle models were all close to each other [3]. For a market maker the practical reading is: trust the forecast '
          'most in the final minute, when inventory carried into the close matters most.')
    tb = f.tuning_better_on()
    doc.p('**Tuning.** The search improved cross-validation error only slightly, and on test '
          + ('it improved error on both splits. ' if len(tb) == len(SPLITS) else
             f'it helped on {tb[0]} and not on {[s for s in SPLITS if s not in tb][0]}, with neither difference significant. '
             if tb else 'it did not improve error. ')
          + 'This is itself informative: it suggests the Milestone 2 settings were already near the best for the ordinary '
          'snapshots, and that a single setting tuned on the average error under-serves the final minute.')
    doc.p('**Comparison with Kaggle scores.** Leaderboard MAEs (for example 5.2164 in [3]) are not directly comparable: '
          'they cover all 200 stocks over a different test period and use past targets released during the competition. '
          'This project\'s numbers should be compared with its own baselines on the same days, which is what the results table in Section 5.4 does.')
    doc.p('**Limitations.**')
    doc.bullets([
        'Five stocks: chosen to span liquidity, but conclusions may not hold for all 200.',
        ('Outside the final minute the gain is small: its interval is just above zero on one split and touches zero on '
         'the other, so the model\'s value there is only marginally established.'
         if f.ci_above_zero(a, subset='without 540 s') != f.ci_above_zero(b, subset='without 540 s') else
         'Outside the final minute the gain is small; the model\'s value there rests on a thin margin.'),
        'Top-of-book data only: deeper order book levels, used by the strongest deep-learning models, are not available.',
        'One horizon: only the 60-second target of the competition is modelled.',
        'No trading costs or quote simulation: the value to a market maker is argued, not measured in profit.',
        'Platform differences: XGBoost and LightGBM sampling depend slightly on the library version and operating system, '
        'so exact digits differ between machines (Section 5.1); no conclusion is expected to change.',
    ])


def conclusion(doc, f):
    a, b = SPLITS
    doc.h1('9  Conclusion and Future Work')
    doc.p(f'Milestone 3 turned a proof of concept into a complete, tested and explained model. A pipeline rebuilt from '
          f'scratch reproduces the Milestone 2 conclusions; tuning, model family, features and strategy are chosen by time-based '
          f'cross-validation that never sees test days; and the final model ({f.selection["label"]}) improves MAE over '
          f'the strictest constant baseline by {f.r(a, f.final_model, "vs median %"):.2f}% and '
          f'{f.r(b, f.final_model, "vs median %"):.2f}% on two overlapping test periods, with day-level confidence '
          'intervals. The '
          'analysis shows where that gain comes from: the final minute before the close, where the auction reference price '
          'and imbalance become strongly predictive. SHAP explanations match market intuition, and a dashboard makes the '
          'forecasts usable.')
    doc.p('Future work, in order of expected value:')
    doc.numbered([
        'A dedicated model or tuning objective for the final snapshot, selected by cross-validation on training days, '
        'since the single shared setting under-fits it.',
        'Use past targets (the previous day\'s revealed values), which top Kaggle solutions found helpful [3].',
        'Extend to all 200 stocks and test the pooled model across the full cross-section.',
        'Simulate quote skewing with transaction costs to measure value in money, not only MAE.',
        'Add multiple horizons (10 s, 30 s, 60 s) and retrain on a rolling window as new days arrive.',
    ])


def clean(value, key):
    whole = {'max_depth', 'min_child_weight', 'reg_lambda', 'reg_alpha', 'gamma', 'num_leaves', 'min_child_samples'}
    return int(value) if key in whole and float(value).is_integer() else value


def references(doc):
    doc.h1('References')
    order = sorted(range(1, len(REFERENCES) + 1), key=lambda k: (doc.cite_map or {}).get(k, k))
    doc.cite_raw = True
    for new, old in enumerate(order, start=1):
        doc.p(f'[{new}] {REFERENCES[old - 1]}', align='left', size=11, space_after=3)
    doc.cite_raw = False


def appendices(doc, f):
    doc.h1('Appendix A  Chosen Hyperparameters')
    keys = list(f.best['70/30']['params'])
    rows = [[k] + [clean(f.best[s]['params'][k], k) for s in SPLITS] for k in keys]
    rows.append(['number of trees'] + [f.best[s]['n_estimators'] for s in SPLITS])
    rows.append(['features'] + [len(f.best[s]['features']) for s in SPLITS])
    doc.table(['XGBoost parameter'] + list(SPLITS), rows, caption='Final XGBoost settings', widths=[5, 4, 4])
    keys = list(f.lgbm['70/30']['params'])
    rows = [[k] + [clean(f.lgbm[s]['params'][k], k) for s in SPLITS] for k in keys]
    rows.append(['number of trees'] + [f.lgbm[s]['n_estimators'] for s in SPLITS])
    doc.table(['LightGBM parameter'] + list(SPLITS), rows, caption='Best LightGBM settings', widths=[5, 4, 4])
    doc.p('Fixed for every model: objective absolute error, histogram tree method, random seed 42.')
    doc.h1('Appendix B  How to Reproduce')
    doc.bullets([
        'Python 3.10. Create a virtual environment and run: pip install -r requirements.txt',
        'Download train.csv from the Kaggle competition page [1] into the data folder.',
        'Run the whole pipeline: python run_pipeline.py --stage all (or --stage all-from-preprocessed if '
        'data/optiver_preprocessed.csv already exists).',
        'Run the tests: pytest -q',
        'Open the dashboard: streamlit run app/streamlit_app.py',
        'Rebuild this report and the slides from the new results: python run_pipeline.py --stage report',
    ])
    doc.h1('Appendix C  Repository Structure')
    doc.table(['Path', 'Contents'], [
        ['src/data.py', 'Loading, 3+1+1 stock selection, features, cleaning'],
        ['src/baseline_m2.py, src/eda.py', 'Milestone 2 models, 18 experiments, exploratory figures'],
        ['src/cv.py, src/tuning.py', 'Expanding-window folds, XGBoost search, feature check'],
        ['src/lgbm.py, src/tiers.py, src/final.py', 'LightGBM search, per-tier models, CV-based selection, single test scoring'],
        ['src/evaluate.py, src/explain.py', 'Metrics, bootstrap, error analysis, SHAP'],
        ['app/', 'Streamlit dashboard and the files it reads'],
        ['notebooks/milestone3_final.ipynb', 'Step-by-step walkthrough of the final project'],
        ['tests/test_pipeline.py', 'Unit tests for splits, folds, clipping, reproducibility and SHAP'],
        ['reports/', 'Scripts that rebuild this report and the slides from the result files'],
        ['results/, figures/', 'Every table (CSV) and figure (PNG) quoted in this report']],
        caption='Main files', widths=[6, 10])


def first_cited(path):
    """Order in which reference numbers first appear in the body, paragraphs and tables in document order."""
    from docx import Document
    from docx.oxml.ns import qn
    seen = []
    for block in Document(str(path)).element.body.iterchildren():
        text = ''.join(t.text or '' for t in block.iter(qn('w:t')))
        style = block.find(qn('w:pPr') + '/' + qn('w:pStyle'))
        if style is not None and style.get(qn('w:val')).startswith('Heading') and text.strip() == 'References':
            break
        for n in re.findall(r'\[(\d{1,2})\]', text):
            if int(n) not in seen:
                seen.append(int(n))
    return seen


def build(f, cite_map=None):
    doc = Doc(footer_text='CSET211 Milestone 3 | Arshpreet Singh | S25CSEU0980')
    doc.cite_map = cite_map
    for part in (title_page, abstract):
        part(doc, f)
    contents(doc)
    for part in (introduction, existing, dataset, methodology, results, explanations, prototype, discussion, conclusion):
        part(doc, f)
    references(doc)
    appendices(doc, f)
    return doc


def run():
    f = Facts()
    build(f).save(OUT)
    seen = first_cited(OUT)
    seen += [k for k in range(1, len(REFERENCES) + 1) if k not in seen]
    build(f, {old: new for new, old in enumerate(seen, start=1)}).save(OUT)
    print(f'  report: {OUT}')
    return OUT


if __name__ == '__main__':
    run()
