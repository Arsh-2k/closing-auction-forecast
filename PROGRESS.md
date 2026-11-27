# Progress

Milestone 3 work log for the final submission. Numbers come from `results/`; rerun the pipeline and
`python run_pipeline.py --stage report` to refresh every document on your own machine.

| Step | Status | Output |
| --- | --- | --- |
| Rebuild from scratch, reproduce Milestone 2 | Done | `src/data.py`, `src/baseline_m2.py`, `results/m2/` |
| Time-based CV on training days, 40-setting XGBoost search | Done | `src/cv.py`, `src/tuning.py`, `results/m3/tuning_log_*.csv` |
| Feature check on the two imbalance features | Done | `results/m3/feature_check_*.csv` |
| LightGBM under the same folds | Done | `src/lgbm.py`, `results/m3/tuning_log_lgbm_*.csv` |
| Pooled vs per-tier vs per-stock | Done | `src/tiers.py`, `results/m3/strategies_cv.csv` |
| Selection from CV, single test scoring per split | Done | `src/final.py`, `models/selection.json` |
| Evaluation: baselines, day bootstrap, error analysis | Done | `src/evaluate.py`, `results/m3/final_results.csv`, `figures/m3/` |
| SHAP explanations | Done | `src/explain.py`, `figures/m3/19-23` |
| Streamlit dashboard | Done | `app/streamlit_app.py` |
| Tests | Done | `tests/test_pipeline.py` |
| Final notebook | Done | `notebooks/milestone3_final.ipynb` |
| Final report, slides, viva guide | Done | `reports/out/` |

## Decisions and why

- **Median baseline added.** Under absolute error the best constant forecast is the median, so it is the strictest
  constant to beat. The Milestone 2 mean baseline is kept for continuity.
- **Selection rule fixed in advance.** XGBoost pooled is the default; LightGBM or a per-tier strategy replaces it only if
  its CV MAE is lower on both splits.
- **Feature-check rule tightened.** The first version allowed dropping a feature if CV MAE stayed within one standard
  error of the fold-to-fold spread, which mostly reflects how hard each block of days is, so it would have dropped a
  feature that made CV error worse. Now a feature is dropped only if mean CV MAE on the same folds is no higher.
  Corrected on training-day CV only, before any test day was scored.
- **Main finding.** The 15:59:00 snapshot, whose 60-second window ends at the closing cross, gives 51% of the gain on
  70/30 and 67% on 80/20. Outside it the gain is small: its interval is just above zero on 70/30 and touches zero on
  80/20. A dedicated final-minute model is future work; building it now would be designed on test results.
- **Tuning result reported as it is.** Against the untuned Milestone 2 model the tuned model is better on 80/20 and
  slightly worse on 70/30; both bootstrap intervals include zero. The model was not swapped after seeing the test.
- **Platform note.** XGBoost and LightGBM row and column sampling depends on the library version and operating system,
  so exact digits differ slightly between machines (untuned XGBoost: 4.9666 / 4.7346 here against 4.9589 / 4.7310 as
  submitted in Milestone 2). Baselines, linear and polynomial models match exactly.

## Before the viva

- [x] Run `python run_pipeline.py --stage all-from-preprocessed` on the laptop, then `--stage report`
- [x] `pytest -q` passes (11 tests)
- [ ] Open the dashboard once offline; record the backup video (`docs/demo_script.md`)
- [ ] Export the report and slides to PDF from Word and PowerPoint
- [ ] Read the viva guide twice; three timed rehearsals of the slides
