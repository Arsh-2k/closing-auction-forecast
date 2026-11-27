"""Runs the project end to end.

    python run_pipeline.py --stage all

Stages, in order: data, m2, tune, lgbm, tiers, final, evaluate, explain, app-data, report.
Each stage reads what the previous one saved, so any stage can be rerun alone.
"""
import argparse
import time

from src import config

STAGES = ['data', 'm2', 'tune', 'lgbm', 'tiers', 'final', 'evaluate', 'explain', 'app-data', 'report']


def stage_data():
    from src import data
    print('Loading', config.RAW_PATH)
    raw = data.load_raw()
    tiers, liquidity = data.select_stocks(raw)
    for sid, tier in tiers.items():
        print(f'  stock {sid:>3}  {tier:<4}  average matched size {liquidity[sid]:>16,.0f}')
    found = {t: sorted(s for s, v in tiers.items() if v == t) for t in config.TIER_ORDER}
    expected = {t: sorted(v) for t, v in config.EXPECTED_TIERS.items()}
    assert found == expected, f'stock selection changed: {found}'
    df = data.build_dataset(raw, tiers)
    data.save_preprocessed(df)
    print(f'  saved {config.PREPROCESSED_PATH.name}: {len(df):,} rows x {df.shape[1]} columns')
    print('  rows per stock:', df['stock_id'].value_counts().sort_index().to_dict())


def stage_m2():
    from src import baseline_m2, data, eda
    df = data.load_preprocessed()
    results, _, splits = baseline_m2.run(df)
    for name, s in splits.items():
        print(f'  {name}: train {len(s["train"]):,} rows (days 0-{s["cut"] - 1}), test {len(s["test"]):,} rows')
    eda.run(df)
    table = results[results['Features'].isin(['-', 'C: + Market'])]
    print(table[['Split', 'Model', 'MAE', 'Direction %', 'Improvement %']].round(4).to_string(index=False))


def stage_tune():
    from src import data, splits, tuning
    df = data.load_preprocessed()
    for name in config.SPLITS:
        train_df = splits.training_days(df, name)
        print(f'Tuning XGBoost on {name} training days 0-{train_df["date_id"].max()} only')
        best = tuning.tune_split(name, train_df)
        tuning.save_best({name: best})
        print(f'  best config {best["config"]}: CV MAE {best["cv_mae"]:.4f} (M2 setting {best["m2_cv_mae"]:.4f}), '
              f'{best["n_estimators"]} trees, {len(best["features"])} features')
        print('  params:', best['params'])


def stage_lgbm():
    from src import data, lgbm, splits, tuning
    df = data.load_preprocessed()
    xgb_best = tuning.load_best()
    for name in config.SPLITS:
        train_df = splits.training_days(df, name)
        print(f'Tuning LightGBM on {name} training days only')
        best = lgbm.tune_split(name, train_df, xgb_best[name]['features'])
        lgbm.save_best({name: best})
        print(f'  best LightGBM CV MAE {best["cv_mae"]:.4f} vs XGBoost {xgb_best[name]["cv_mae"]:.4f}')


def stage_tiers():
    from src import tiers
    table, decision = tiers.run()
    print(table.round(4).to_string(index=False))
    print('  decision:', decision)


def stage_final():
    from src import final
    final.run()


def stage_evaluate():
    from src import evaluate
    results = evaluate.run()
    print(results[['Split', 'Model', 'MAE', 'Direction %', 'vs median %']].round(4).to_string(index=False))


def stage_explain():
    from src import explain
    explain.run()


def stage_app_data():
    from app import build_app_data
    build_app_data.run()


def stage_report():
    from reports import build_deck, build_report, build_viva, readme_results
    readme_results.run()
    build_report.run()
    build_deck.run()
    build_viva.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', default='all', choices=STAGES + ['all', 'all-from-preprocessed'])
    args = parser.parse_args()
    if args.stage == 'all':
        chosen = STAGES
    elif args.stage == 'all-from-preprocessed':
        chosen = STAGES[1:]
    else:
        chosen = [args.stage]
    total = time.time()
    for stage in chosen:
        start = time.time()
        print(f'\n=== {stage} ===')
        globals()['stage_' + stage.replace('-', '_')]()
        print(f'--- {stage} done in {time.time() - start:.0f}s')
    print(f'\nFinished in {(time.time() - total) / 60:.1f} min')


if __name__ == '__main__':
    main()
