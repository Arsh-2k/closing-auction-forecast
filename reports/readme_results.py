"""Writes the results block of README.md from the saved results."""
from pathlib import Path

from reports.facts import LGBM, TUNED, UNTUNED, Facts
from src.config import SPLITS

README = Path(__file__).resolve().parents[1] / 'README.md'
START, END = '<!-- RESULTS START -->', '<!-- RESULTS END -->'


def block(f):
    a, b = SPLITS
    lines = ['## Results', '',
             f'Final model: **{f.selection["label"]}**, chosen by cross-validation on training days.', '',
             f'| Model | MAE {a} | MAE {b} | vs median {a} | vs median {b} | Direction {a} |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name in ['Median baseline', 'Mean baseline', 'Linear (M2)', 'Polynomial deg 2 (M2)', UNTUNED, LGBM, TUNED]:
        lines.append(f'| {name} | {f.r(a, name):.4f} | {f.r(b, name):.4f} | {f.r(a, name, "vs median %"):+.2f}% | '
                     f'{f.r(b, name, "vs median %"):+.2f}% | {f.r(a, name, "Direction %"):.1f}% |')
    lines += ['', f'Day-level bootstrap, gain of the final model over the median baseline: 95% CI {f.ci(a)} ({a}), '
                  f'{f.ci(b)} ({b}); the model wins on {f.b(a, column="days_won_pct"):.0f}% and '
                  f'{f.b(b, column="days_won_pct"):.0f}% of test days.', '',
              '![Model comparison](figures/m3/24_model_comparison.png)', '',
              '![SHAP importance](figures/m3/19_shap_bar.png)']
    return '\n'.join(lines)


def run():
    text = README.read_text(encoding='utf-8')
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    README.write_text(head + START + '\n' + block(Facts()) + '\n' + END + tail, encoding='utf-8')
    print('  README results updated')
