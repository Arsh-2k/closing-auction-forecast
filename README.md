# Closing Auction Forecast

**60-second relative price forecasting for market makers in the NASDAQ closing auction**

Arshpreet Singh (S25CSEU0980), CSET211 Statistical Machine Learning, Bennett University

In the last ten minutes of NASDAQ trading (15:50 to 16:00), a market maker quoting a stock wants to know whether it will
beat or lag the market over the next minute. This project predicts that move, the stock's 60-second WAP return minus the
index's, in basis points, from the closing-auction order book in Optiver's
[Trading at the Close](https://www.kaggle.com/competitions/optiver-trading-at-the-close) data.

Milestone 2 showed that only a non-linear model (XGBoost) beats a constant forecast. Milestone 3 rebuilds the pipeline
from scratch and turns that proof of concept into a tested, explained, working model:

- XGBoost tuned with **expanding-window cross-validation on training days only**; LightGBM and per-tier models compared
  under the same rules; every choice fixed before any test day is scored, and each split's test days scored once.
- Results against the **median baseline** (the best constant under MAE) with a **day-level bootstrap** confidence interval.
- **SHAP** explanations by feature, by feature group and by second of the auction.
- A **Streamlit dashboard** that replays any test day and explains any single prediction.

<!-- RESULTS START -->
## Results

Final model: **XGBoost pooled**, chosen by cross-validation on training days.

| Model | MAE 70/30 | MAE 80/20 | vs median 70/30 | vs median 80/20 | Direction 70/30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Median baseline | 5.0021 | 4.7783 | +0.00% | +0.00% | 51.4% |
| Mean baseline | 5.0037 | 4.7798 | -0.03% | -0.03% | 48.5% |
| Linear (M2) | 5.0191 | 4.7966 | -0.34% | -0.38% | 51.6% |
| Polynomial deg 2 (M2) | 5.0271 | 4.8058 | -0.50% | -0.58% | 52.3% |
| XGBoost untuned (M2) | 4.9666 | 4.7346 | +0.71% | +0.91% | 53.9% |
| LightGBM tuned (M3) | 4.9716 | 4.7435 | +0.61% | +0.73% | 53.6% |
| XGBoost tuned (M3) | 4.9710 | 4.7334 | +0.62% | +0.94% | 53.9% |

Day-level bootstrap, gain of the final model over the median baseline: 95% CI 0.017 to 0.045 bps (70/30), 0.029 to 0.061 bps (80/20); the model wins on 65% and 74% of test days.

![Model comparison](figures/m3/24_model_comparison.png)

![SHAP importance](figures/m3/19_shap_bar.png)
<!-- RESULTS END -->

The Milestone 2 version of this repository is kept as the tag `m2-submitted`.

## Setup

Python 3.10.

```
py -3.10 -m venv .venv
.venv\Scripts\activate          (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Download `train.csv` from the [Kaggle competition](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data)
into `data/`. The data is not included in this repository because the competition rules restrict sharing it.

## Run

```
python run_pipeline.py --stage all                     from data/train.csv, about 60-90 minutes on a laptop
python run_pipeline.py --stage all-from-preprocessed   if data/optiver_preprocessed.csv already exists
pytest -q
streamlit run app/streamlit_app.py
```

| Stage | What it does | Main outputs |
| --- | --- | --- |
| `data` | 3+1+1 stock selection, 10 features, cleaning | `data/optiver_preprocessed.csv` |
| `m2` | Milestone 2 rebuild: 18 experiments, exploratory figures | `results/m2/`, `figures/m2/` |
| `tune` | 40 XGBoost settings, expanding-window CV per split, feature check | `results/m3/tuning_log_*.csv`, `models/best_params.json` |
| `lgbm` | LightGBM, 20 settings, same folds | `results/m3/tuning_log_lgbm_*.csv` |
| `tiers` | pooled vs pooled+tier vs per-tier vs per-stock, CV | `results/m3/strategies_cv.csv` |
| `final` | selection from CV, then one test scoring per split | `results/m3/final_predictions_*.csv`, `models/selection.json` |
| `evaluate` | metrics, baselines, day bootstrap, error analysis | `results/m3/final_results.csv`, `figures/m3/10-18, 24` |
| `explain` | SHAP values, importance, by-time, examples | `results/m3/shap_*.csv`, `figures/m3/19-23` |
| `app-data` | small files for the dashboard | `app/data/` |
| `report` | final report, slides and viva guide rebuilt from the results | `reports/out/` |

Exact XGBoost and LightGBM digits depend slightly on the operating system, because their row and column sampling uses
the platform's random number library. Run `--stage report` after the pipeline so the documents quote your machine's
numbers. No conclusion is expected to change.

## Leakage controls

| Risk | Control |
| --- | --- |
| Tuning on test days | Search functions receive only `training_days(df, split)`; every fold is asserted to stay inside them |
| Validation before training | Whole-day expanding window; `max(train day) < min(validation day)` asserted |
| Statistics from validation rows | Clip limits fitted on each fold's training part only |
| Choosing by test score | Family, features and strategy chosen from CV and printed before scoring |
| Scoring test repeatedly | `score_test_once()` raises on a second call for the same split |

## Repository structure

```
src/
  config.py         paths, features, splits, settings
  data.py           loading, stock selection, features, cleaning
  splits.py         chronological splits and clipping
  metrics.py        MAE, RMSE, direction accuracy
  baseline_m2.py    Milestone 2 models and experiments
  eda.py            exploratory figures
  cv.py             expanding-window folds on training days
  tuning.py         XGBoost search and feature check
  lgbm.py           LightGBM search
  tiers.py          pooled vs per-tier vs per-stock
  final.py          CV-based selection and single test scoring
  evaluate.py       results, bootstrap, error analysis, figures
  explain.py        SHAP
app/                Streamlit dashboard
notebooks/          milestone3_final.ipynb, step-by-step walkthrough
reports/            report, slide and viva-guide generators (output in reports/out/)
tests/              pytest checks for splits, folds, clipping, reproducibility, SHAP
results/, figures/  every table and figure quoted in the report
```

## References

- Optiver, *Trading at the Close*, Kaggle competition, 2023.
- M. Hettich et al., *Predicting the Closing Cross Auction Results at the NASDAQ Stock Exchange*, ESANN 2024.
- V. Bogousslavsky and D. Muravyev, *Who trades at the close?*, Journal of Financial Markets, 2023.
- T. Chen and C. Guestrin, *XGBoost: A scalable tree boosting system*, KDD 2016.
- S. M. Lundberg and S.-I. Lee, *A unified approach to interpreting model predictions*, NeurIPS 2017.
