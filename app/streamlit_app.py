"""Closing Auction Forecaster: dashboard for the Milestone 3 model.

    streamlit run app/streamlit_app.py

Reads only the small files in app/data written by the pipeline (python run_pipeline.py --stage app).
Every page is laid out to fit on one screen without scrolling.
"""
import json
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent / 'data'
REPO = 'https://github.com/Arsh-2k/closing-auction-forecast'

BG, PANEL, BORDER = '#0B0F0D', '#111714', '#22302A'
INK, MUTED, FAINT = '#E4EBE6', '#8B9A91', '#3A4A41'
GREEN, BLUE, AMBER, RED, GRAY = '#3DDC84', '#6EA8FE', '#F2B84B', '#F06262', '#7D8A83'
SANS = 'IBM Plex Sans, Segoe UI, Helvetica, Arial, sans-serif'
GROUPS = {'A: Order book': ('order book', GREEN), 'B: Auction': ('auction prices', BLUE),
          'C: Market': ('market context', AMBER)}
TIER = {'High': 'high liquidity', 'Mid': 'mid liquidity', 'Low': 'low liquidity'}
LABEL = {
    'imbalance_ratio': 'Auction imbalance',
    'liquidity_imbalance': 'Bid vs ask size',
    'spread': 'Bid-ask spread',
    'ref_price_dev': 'Price vs reference',
    'return_60s': 'Last 60 s move',
    'near_price_dev': 'Near price vs ref.',
    'far_price_dev': 'Far price vs ref.',
    'rel_imbalance': 'Imbalance vs market',
    'rel_return_60s': 'Last 60 s vs market',
    'seconds_in_bucket': 'Time in auction',
}
PAGES = ['Overview', 'Replay a day', 'Where the edge is', 'Challenge', 'About']

st.set_page_config(page_title='Closing Auction Forecaster', layout='wide', initial_sidebar_state='collapsed')
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, .stApp, .stMarkdown, button, input, label, select {{ font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif; }}
.stApp {{ background: {BG}; }}
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"], footer {{ display: none; }}
.block-container {{ padding: 0.9rem 1.6rem 0.4rem 1.6rem; max-width: 100%; }}
div[data-testid="stVerticalBlock"] {{ gap: 0.55rem; }}
div[data-testid="stHorizontalBlock"] {{ gap: 0.9rem; }}
.brand {{ font-weight: 600; font-size: 1.05rem; color: {INK}; line-height: 1.2; }}
.brand span {{ color: {GREEN}; }}
.sub {{ color: {MUTED}; font-size: 0.78rem; }}
.hint {{ color: {MUTED}; font-size: 0.8rem; margin: -2px 0 2px 0; }}
.kpi {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; padding: 9px 12px; }}
.kpi .k {{ color: {MUTED}; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em; }}
.kpi .v {{ font-family: 'IBM Plex Mono', Consolas, monospace; font-size: 1.32rem; color: {INK}; margin-top: 2px; }}
.kpi .v.g {{ color: {GREEN}; }} .kpi .v.r {{ color: {RED}; }} .kpi .v.a {{ color: {AMBER}; }}
.kpi .n {{ color: {MUTED}; font-size: 0.72rem; margin-top: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.ptitle {{ color: {INK}; font-size: 0.86rem; font-weight: 600; line-height: 1.35; margin: 2px 0 6px 0; }}
.ptitle span {{ color: {MUTED}; font-weight: 400; }}
table.t {{ width: 100%; border-collapse: collapse; font-size: 0.8rem; }}
table.t td {{ padding: 5px 6px; border-bottom: 1px solid {BORDER}; color: {INK}; }}
table.t td:first-child {{ color: {MUTED}; }}
table.t td.num {{ font-family: 'IBM Plex Mono', monospace; text-align: right; }}
.ok {{ color: {GREEN}; }} .no {{ color: {RED}; }} .warn {{ color: {AMBER}; }}
.status {{ font-size: 0.85rem; color: {INK}; background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px;
           padding: 7px 12px; }}
.big {{ font-family: 'IBM Plex Mono', monospace; font-size: 2.3rem; text-align: center; line-height: 1.1; }}
.cap {{ color: {MUTED}; font-size: 0.75rem; text-align: center; }}
.about p, .about li {{ font-size: 0.86rem; color: {INK}; line-height: 1.5; }}
.about h4 {{ color: {GREEN}; font-size: 0.9rem; margin: 0.2rem 0 0.1rem 0; }}
a {{ color: {GREEN} !important; }}
div[data-testid="stSegmentedControl"] button {{ font-size: 0.82rem; }}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data
def load_tables():
    names = ['final_results', 'bootstrap', 'error_by_time', 'error_by_stock', 'error_by_band', 'error_by_regime',
             'pred_deciles', 'shap_importance', 'shap_by_time']
    tables = {n: pd.read_csv(DATA / f'{n}.csv') for n in names}
    tables['meta'] = json.loads((DATA / 'meta.json').read_text())
    return tables


@st.cache_data
def load_split(tag):
    return pd.read_csv(DATA / f'predictions_{tag}.csv'), pd.read_csv(DATA / f'shap_{tag}.csv')


def clock(seconds):
    total = 50 * 60 + int(seconds)
    return f'15:{total // 60:02d}:{total % 60:02d}'


def num(v):
    return f'{v:+.3f}' if abs(v) < 0.1 else f'{v:+.2f}'


def kpi(col, label, value, note='', tone=''):
    col.markdown(f'<div class="kpi"><div class="k">{label}</div><div class="v {tone}">{value}</div>'
                 f'<div class="n">{note}</div></div>', unsafe_allow_html=True)


def ptitle(text, aside=''):
    st.markdown(f'<div class="ptitle">{text} <span>{aside}</span></div>', unsafe_allow_html=True)


def style(c, height):
    return c.properties(height=height, background=BG).configure_view(stroke=None).configure_axis(
        labelColor=MUTED, titleColor=MUTED, gridColor='#18211C', domainColor=FAINT, tickColor=FAINT,
        labelFont=SANS, titleFont=SANS, labelFontSize=11, titleFontSize=11, titleFontWeight='normal').configure_legend(
        labelColor=INK, titleColor=MUTED, labelFont=SANS, labelFontSize=11, orient='top', title=None,
        symbolSize=80).configure_text(font=SANS)


def show(c, height, **kw):
    return st.altair_chart(style(c, height), width='stretch', theme=None, **kw)


def pick(df, **conds):
    for k, v in conds.items():
        df = df[df[k] == v]
    return df.iloc[0]


if not (DATA / 'meta.json').exists():
    st.error('app/data is missing. Run:  python run_pipeline.py --stage app')
    st.stop()

T = load_tables()
META = T['meta']

# ------------------------------------------------------------------ header
h1, h2, h3 = st.columns([1.35, 2.6, 0.95], vertical_alignment='center')
h1.markdown('<div class="brand">Closing Auction <span>Forecaster</span></div>'
            '<div class="sub">NASDAQ closing cross · 60 s relative move · CSET211 M3</div>', unsafe_allow_html=True)
with h2:
    page = st.segmented_control('Page', PAGES, default='Overview', key='page', label_visibility='collapsed') or 'Overview'
with h3:
    split = st.segmented_control('Split', ['70/30', '80/20'], default='70/30', key='split',
                                 label_visibility='collapsed', help='Chronological split by trading day.') or '70/30'

tag = split.replace('/', '_')
PRED, SHAP = load_split(tag)
FEATS = META['selection']['features'][split]
R = T['final_results'][T['final_results']['Split'] == split]
FINAL = R.loc[R['Selected'], 'Model'].iloc[0]
BOOT = T['bootstrap'][T['bootstrap']['Split'] == split]
BAND = T['error_by_band'][T['error_by_band']['Split'] == split]
LAST = BAND[BAND['Band'].str.startswith('540')].iloc[0]
TIERS_OF = PRED.groupby('stock_id')['liquidity_tier'].first()


def boot(against='Median baseline', subset='all snapshots'):
    return pick(BOOT, Model='Final model', **{'Compared with': against, 'Snapshots': subset})


# ------------------------------------------------------------------ pages
def overview():
    fin, base = pick(R, Model=FINAL), pick(R, Model='Median baseline')
    b = boot()
    c = st.columns(5)
    kpi(c[0], 'Test MAE', f'{fin["MAE"]:.4f}', f'bps · median baseline {base["MAE"]:.4f}')
    kpi(c[1], 'Error vs baseline', f'{-fin["vs median %"]:+.2f}%', 'lower than the best constant forecast', 'g')
    kpi(c[2], 'Direction right', f'{fin["Direction %"]:.1f}%', f'constant forecast {base["Direction %"]:.1f}%')
    kpi(c[3], '95% interval of gain', f'{b["ci_low"]:.3f}–{b["ci_high"]:.3f}', f'bps · wins {b["days_won_pct"]:.0f}% of test days')
    kpi(c[4], 'Error at 15:59:00', f'{-LAST["vs median %"]:+.1f}%', f'direction right {LAST["Direction %"]:.0f}% · last minute', 'a')

    left, mid, right = st.columns([1.15, 1.25, 0.9])
    with left:
        ptitle('Every model against the median baseline', f'test days, {split}')
        m = R[R['Model'] != 'Median baseline'][['Model', 'vs median %']].copy()
        m['kind'] = np.where(m['Model'] == FINAL, 'final', np.where(m['Model'].str.contains('baseline'), 'base', 'other'))
        m['label'] = m['vs median %'].map(lambda v: f'{v:+.2f}%')
        order = m.sort_values('vs median %')['Model'].tolist()
        enc_y = alt.Y('Model:N', sort=order, title=None, axis=alt.Axis(labelLimit=200))
        bars = alt.Chart(m).mark_bar(height=16, cornerRadiusEnd=2).encode(
            y=enc_y, x=alt.X('vs median %:Q', title='MAE gain vs median baseline (%)',
                             scale=alt.Scale(domain=[min(0, m['vs median %'].min()) - 0.3, m['vs median %'].max() + 0.25])),
            color=alt.Color('kind:N', scale=alt.Scale(domain=['final', 'other', 'base'], range=[GREEN, GRAY, FAINT]),
                            legend=None),
            tooltip=['Model', alt.Tooltip('vs median %:Q', format='+.3f')])
        text = (alt.Chart(m[m['vs median %'] >= 0]).mark_text(align='left', dx=4, color=INK, fontSize=11).encode(
                    y=enc_y, x=alt.X('vs median %:Q'), text='label:N')
                + alt.Chart(m[m['vs median %'] < 0]).mark_text(align='right', dx=-4, color=INK, fontSize=11).encode(
                    y=enc_y, x=alt.X('vs median %:Q'), text='label:N'))
        zero = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color=MUTED).encode(x='x:Q')
        show(bars + zero + text, 365)
    with mid:
        t = T['error_by_time'].copy()
        off = t[t['Second'] == 540].set_index('Split')['vs median %']
        ptitle('Gain at each second of the auction',
               '15:59:00 is off the scale: ' + ', '.join(f'{k} {v:+.1f}%' for k, v in off.items()))
        t['shown'] = t['vs median %'].clip(upper=5)
        hover = alt.selection_point(fields=['Second'], nearest=True, on='pointerover', empty=False)
        base_c = alt.Chart(t).encode(x=alt.X('Second:Q', title='seconds since 15:50:00', scale=alt.Scale(domain=[0, 540])))
        lines = base_c.mark_line(strokeWidth=2).encode(
            y=alt.Y('shown:Q', title='MAE gain vs baseline (%), capped at 5'),
            color=alt.Color('Split:N', scale=alt.Scale(domain=['70/30', '80/20'], range=[GREEN, BLUE])))
        rule = base_c.mark_rule(color=MUTED).encode(
            opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
            tooltip=[alt.Tooltip('Second:Q', title='second'), alt.Tooltip('Split:N'),
                     alt.Tooltip('vs median %:Q', format='+.2f', title='gain %')]).add_params(hover)
        pts = lines.mark_point(filled=True, size=40).encode(opacity=alt.condition(hover, alt.value(1), alt.value(0)))
        zero = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color=FAINT).encode(y='y:Q')
        show(zero + lines + pts + rule, 365)
    with right:
        ptitle('How the result was tested')
        tr = META['best_params'][split]['last_train_day']
        rest = boot(subset='without 540 s')
        tun = boot(against='XGBoost untuned (M2)')
        rows = [
            ('Training days', f'0–{tr}'),
            ('Test days', f'{PRED["date_id"].min()}–{PRED["date_id"].max()}'),
            ('Test snapshots', f'{len(PRED):,}'),
            ('Model chosen by', 'CV on training days'),
            ('Test days scored', 'once, after the choice'),
            ('Final model', f'{META["selection"]["label"]}, {len(FEATS)} features'),
            ('Gain without 15:59:00', f'<span class="{"ok" if rest["ci_low"] > 0 else "warn"}">'
             f'{rest["ci_low"]:.4f} to {rest["ci_high"]:.4f}</span>'),
            ('Tuned vs untuned', f'<span class="warn">{tun["ci_low"]:.4f} to {tun["ci_high"]:.4f}</span>'),
        ]
        st.markdown('<table class="t">' + ''.join(f'<tr><td>{a}</td><td class="num">{v}</td></tr>' for a, v in rows)
                    + '</table><div class="hint" style="margin-top:6px">Intervals in bps from 2,000 resamples of whole '
                    'test days. Amber means the interval includes zero.</div>', unsafe_allow_html=True)


def day_chart(d, snap=None, upto=None, interactive=False):
    view = d if upto is None else d[d['seconds_in_bucket'] <= upto]
    long = view.melt(id_vars=['seconds_in_bucket', 'time'], value_vars=['target', 'prediction', 'median_baseline'],
                     var_name='series', value_name='bps')
    names = {'target': 'actual move', 'prediction': 'model forecast', 'median_baseline': 'median baseline'}
    long['series'] = long['series'].map(names)
    dom = list(names.values())
    lo, hi = min(d['target'].min(), d['prediction'].min()), max(d['target'].max(), d['prediction'].max())
    pad = (hi - lo) * 0.08 + 0.5
    x = alt.X('seconds_in_bucket:Q', title='seconds since 15:50:00', scale=alt.Scale(domain=[0, 540]))
    y = alt.Y('bps:Q', title='move vs market, next 60 s (bps)', scale=alt.Scale(domain=[lo - pad, hi + pad]))
    lines = alt.Chart(long).mark_line(strokeWidth=1.8).encode(
        x=x, y=y, color=alt.Color('series:N', scale=alt.Scale(domain=dom, range=[INK, GREEN, GRAY])),
        strokeDash=alt.StrokeDash('series:N', scale=alt.Scale(domain=dom, range=[[1, 0], [1, 0], [4, 3]]), legend=None))
    view = view.assign(call=np.where(view['hit'], 'direction right', 'direction wrong'))
    marks = alt.Chart(view).mark_point(size=34, filled=True).encode(
        x=x, y=alt.Y('prediction:Q'),
        color=alt.Color('call:N', scale=alt.Scale(domain=['direction right', 'direction wrong'], range=[GREEN, RED]),
                        legend=None),
        shape=alt.Shape('call:N', scale=alt.Scale(domain=['direction right', 'direction wrong'],
                                                 range=['circle', 'cross']), legend=None))
    layers = [alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color=FAINT).encode(y='y:Q'),
              alt.Chart(pd.DataFrame({'x': [540]})).mark_rule(color=AMBER, strokeDash=[2, 3]).encode(x='x:Q'),
              lines, marks]
    if snap is not None:
        layers.insert(1, alt.Chart(pd.DataFrame({'x': [snap]})).mark_rule(color=INK, opacity=0.45, strokeWidth=6).encode(x='x:Q'))
    if interactive:
        sel = alt.selection_point(name='pick', fields=['seconds_in_bucket'], on='click', nearest=True, empty=False)
        layers.append(alt.Chart(d).mark_point(size=300, opacity=0).encode(
            x=x, y=alt.Y('prediction:Q'),
            tooltip=[alt.Tooltip('time:N', title='time'), alt.Tooltip('target:Q', format='+.2f', title='actual'),
                     alt.Tooltip('prediction:Q', format='+.2f', title='forecast')]).add_params(sel))
    return alt.layer(*layers).resolve_scale(color='independent')


def on_pick():
    ev = st.session_state.get('daychart')
    try:
        pts = ev['selection']['pick']
    except (KeyError, TypeError):
        pts = None
    if pts:
        st.session_state['snap'] = int(pts[0]['seconds_in_bucket'])


def replay():
    c1, c2, c3, c4 = st.columns([1.1, 1.6, 1.6, 0.8], vertical_alignment='bottom')
    stocks = sorted(PRED['stock_id'].unique())
    stock = c1.selectbox('Stock', stocks, format_func=lambda s: f'{s} · {TIER[TIERS_OF[s]]}', key='stock')
    days = sorted(PRED.loc[PRED['stock_id'] == stock, 'date_id'].unique())
    if st.session_state.get('day') not in days:
        st.session_state['day'] = days[len(days) // 2]
    day = c2.select_slider('Test day', days, key='day')
    st.session_state.setdefault('snap', 540)
    snap = c3.select_slider('Snapshot (or click the chart)', list(range(0, 550, 10)), format_func=clock, key='snap')
    play = c4.button('▶  Play day', width='stretch', help='Replays the auction from 15:50:00 to 15:59:00.')

    d = PRED[(PRED['stock_id'] == stock) & (PRED['date_id'] == day)].sort_values('seconds_in_bucket').copy()
    d['time'] = d['seconds_in_bucket'].map(clock)
    d['hit'] = np.sign(d['prediction']) == np.sign(d['target'])
    mae_m, mae_b = (d['target'] - d['prediction']).abs().mean(), (d['target'] - d['median_baseline']).abs().mean()
    won = mae_m < mae_b
    st.markdown(f'<div class="status">Day {day}, stock {stock}: model error {mae_m:.3f} bps against {mae_b:.3f} for the '
                f'baseline (<span class="{"ok" if won else "no"}">{(mae_b - mae_m) / mae_b * 100:+.1f}%, day '
                f'{"won" if won else "lost"}</span>) · direction right on {int(d["hit"].sum())} of {len(d)} snapshots'
                f'</div>', unsafe_allow_html=True)

    left, right = st.columns([1.55, 1])
    with left:
        ptitle('The day, snapshot by snapshot', 'white = actual, green = forecast, ✕ = wrong direction, amber = 15:59:00')
        holder = st.empty()
        if play:
            for k in range(0, 550, 10):
                holder.altair_chart(style(day_chart(d, snap=k, upto=k), 430), width='stretch', theme=None)
                time.sleep(0.05)
        holder.altair_chart(style(day_chart(d, snap=snap, interactive=True), 430), width='stretch', theme=None,
                            on_select=on_pick, key='daychart', selection_mode='pick')
    with right:
        row = d[d['seconds_in_bucket'] == snap]
        if row.empty:
            st.info('No snapshot at this time on this day.')
            return
        i = row.index[0]
        row, contrib = PRED.loc[i], SHAP.loc[i]
        base = float(contrib['base_value'])
        parts = pd.DataFrame({'feature': FEATS, 'shap': [float(contrib[f]) for f in FEATS]})
        parts['value'] = [clock(snap) if f == 'seconds_in_bucket' else num(row[f]) for f in FEATS]
        parts['label'] = [f'{LABEL[f]} = {v}' for f, v in zip(parts['feature'], parts['value'])]
        parts['push'] = np.where(parts['shap'] > 0, 'up', 'down')
        parts = parts.reindex(parts['shap'].abs().sort_values(ascending=False).index)
        pred = base + parts['shap'].sum()
        hit = np.sign(pred) == np.sign(row['target'])
        ptitle(f'Why the model forecast {pred:+.2f} bps at {clock(snap)}')
        k = st.columns(3)
        kpi(k[0], 'Forecast', f'{pred:+.2f}', 'bps', 'g')
        kpi(k[1], 'Actual', f'{row["target"]:+.2f}', 'bps')
        kpi(k[2], 'Direction', 'right' if hit else 'wrong', 'sign of forecast', 'g' if hit else 'r')
        order = parts['label'].tolist()
        bars = alt.Chart(parts).mark_bar(height=14, cornerRadiusEnd=2).encode(
            y=alt.Y('label:N', sort=order, title=None, axis=alt.Axis(labelLimit=230)),
            x=alt.X('shap:Q', title=f'contribution (bps), starting from average {base:+.2f}'),
            color=alt.Color('push:N', scale=alt.Scale(domain=['up', 'down'], range=[GREEN, BLUE]), legend=None),
            tooltip=[alt.Tooltip('label:N', title='feature'), alt.Tooltip('shap:Q', format='+.3f', title='contribution')])
        zero = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color=MUTED).encode(x='x:Q')
        show(bars + zero, 285)
        top = parts.iloc[0]
        st.markdown(f'<div class="hint">Green pushes the forecast up, blue pushes it down. Biggest effect here: '
                    f'{LABEL[top["feature"]].lower()} ({top["shap"]:+.2f} bps). SHAP values add up exactly to the '
                    f'forecast.</div>', unsafe_allow_html=True)


def edge():
    a, b = st.columns(2)
    with a:
        ptitle('What the model relies on', 'share of SHAP attribution, 70/30 model')
        imp = T['shap_importance'].copy()
        imp['name'] = imp['feature'].map(LABEL)
        imp['group'] = imp['group'].map(lambda g: GROUPS[g][0])
        show(alt.Chart(imp).mark_bar(height=13, cornerRadiusEnd=2).encode(
            y=alt.Y('name:N', sort='-x', title=None),
            x=alt.X('share %:Q', title='share of total attribution (%)'),
            color=alt.Color('group:N', scale=alt.Scale(domain=[v[0] for v in GROUPS.values()],
                                                       range=[v[1] for v in GROUPS.values()])),
            tooltip=['feature', 'group', alt.Tooltip('share %:Q', format='.1f')]), 245)
    with b:
        ptitle('When each group of signals matters', 'mean |SHAP| by second')
        sbt = T['shap_by_time'].melt(id_vars='seconds_in_bucket', var_name='group', value_name='v')
        sbt['group'] = sbt['group'].map(lambda g: GROUPS[g][0])
        dom = [v[0] for v in GROUPS.values()]
        show(alt.Chart(sbt).mark_line(strokeWidth=2).encode(
            x=alt.X('seconds_in_bucket:Q', title='seconds since 15:50:00'),
            y=alt.Y('v:Q', title='mean |SHAP| (bps)'),
            color=alt.Color('group:N', scale=alt.Scale(domain=dom, range=[v[1] for v in GROUPS.values()])),
            strokeDash=alt.StrokeDash('group:N', scale=alt.Scale(domain=dom, range=[[1, 0], [5, 3], [2, 2]]), legend=None),
            tooltip=['seconds_in_bucket', 'group', alt.Tooltip('v:Q', format='.3f', title='mean |SHAP|')]), 245)
    a, b = st.columns(2)
    with a:
        ptitle('Gain by stock', f'with and without the 15:59:00 snapshot, {split}')
        s = T['error_by_stock'][T['error_by_stock']['Split'] == split]
        s = s.melt(id_vars=['Stock', 'Tier'], value_vars=['vs median %', 'vs median % without 540 s'],
                   var_name='which', value_name='gain')
        s['which'] = s['which'].map({'vs median %': 'all snapshots', 'vs median % without 540 s': 'without 15:59:00'})
        s['stock'] = s['Stock'].astype(str) + ' · ' + s['Tier'].str.lower()
        s['rank'] = s['Tier'].map({'High': 0, 'Mid': 1, 'Low': 2})
        order = s.sort_values(['rank', 'Stock'])['stock'].unique().tolist()
        show(alt.Chart(s).mark_bar(height=9, cornerRadiusEnd=2).encode(
            y=alt.Y('stock:N', title=None, sort=order), yOffset='which:N',
            x=alt.X('gain:Q', title='MAE gain vs median baseline (%)'),
            color=alt.Color('which:N', scale=alt.Scale(domain=['all snapshots', 'without 15:59:00'], range=[GREEN, GRAY])),
            tooltip=['stock', 'which', alt.Tooltip('gain:Q', format='+.2f')])
            + alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color=MUTED).encode(x='x:Q'), 245)
    with b:
        ptitle('Calibration', f'mean actual move in each decile of the forecast, {split}')
        dec = T['pred_deciles'][T['pred_deciles']['Split'] == split]
        lim = float(max(dec['Mean prediction'].abs().max(), dec['Mean actual'].abs().max())) * 1.15
        diag = alt.Chart(pd.DataFrame({'x': [-lim, lim]})).mark_line(color=FAINT, strokeDash=[4, 3]).encode(
            x=alt.X('x:Q', scale=alt.Scale(domain=[-lim, lim])), y=alt.Y('x:Q', scale=alt.Scale(domain=[-lim, lim])))
        dots = alt.Chart(dec).mark_line(color=GREEN, point=alt.OverlayMarkDef(color=GREEN, size=50)).encode(
            x=alt.X('Mean prediction:Q', title='mean forecast (bps)'), y=alt.Y('Mean actual:Q', title='mean actual (bps)'),
            tooltip=['Decile', alt.Tooltip('Mean prediction:Q', format='+.2f'), alt.Tooltip('Mean actual:Q', format='+.2f')])
        show(diag + dots, 245)
    st.markdown(f'<div class="hint">At 15:59:00 the 60-second window ends at the closing cross, so the price converges to '
                f'the auction price. That one snapshot gives {LAST["Share of total gain %"]:.0f}% of the total gain on '
                f'{split}. The dashed line on the right is perfect calibration.</div>', unsafe_allow_html=True)


GAME = {'g_you': 0, 'g_model': 0, 'g_rounds': 0, 'g_streak': 0, 'g_best': 0, 'g_idx': None, 'g_guess': None, 'g_seed': 11}


def game_pool(mode, stock):
    pool = PRED[PRED['target'] != 0]
    if mode == 'Last minute only':
        pool = pool[pool['seconds_in_bucket'] == 540]
    if stock != 'All stocks':
        pool = pool[pool['stock_id'] == stock]
    return pool.index.to_numpy()


def next_round(pool):
    rng = np.random.default_rng(st.session_state['g_seed'] + 7919 * st.session_state['g_rounds'])
    st.session_state['g_idx'], st.session_state['g_guess'] = int(rng.choice(pool)), None


def answer(direction):
    row = PRED.loc[st.session_state['g_idx']]
    truth = np.sign(row['target'])
    you, model = direction == truth, np.sign(row['prediction']) == truth
    s = st.session_state
    s['g_guess'], s['g_rounds'] = direction, s['g_rounds'] + 1
    s['g_you'] += int(you)
    s['g_model'] += int(model)
    s['g_streak'] = s['g_streak'] + 1 if you else 0
    s['g_best'] = max(s['g_best'], s['g_streak'])
    s['g_log'] = ([{'Time': clock(row['seconds_in_bucket']), 'Stock': int(row['stock_id']),
                    'Actual': f'{row["target"]:+.2f}', 'You': '✓' if you else '✕', 'Model': '✓' if model else '✕'}]
                  + s.get('g_log', []))[:7]


def reset():
    for k, v in GAME.items():
        st.session_state[k] = v
    st.session_state['g_log'] = []
    st.session_state['g_seed'] = int(np.random.default_rng().integers(1, 100_000))


def challenge():
    for k, v in GAME.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault('g_log', [])
    c1, c2, c3, _ = st.columns([1.1, 1, 0.55, 1.3], vertical_alignment='bottom')
    mode = c1.segmented_control('Rounds', ['All snapshots', 'Last minute only'], default='All snapshots',
                                key='g_mode') or 'All snapshots'
    stock = c2.selectbox('Stock', ['All stocks'] + sorted(PRED['stock_id'].unique().tolist()), key='g_stock')
    c3.button('New game', on_click=reset, width='stretch')
    pool = game_pool(mode, stock)
    if st.session_state['g_idx'] not in set(pool):
        next_round(pool)
    row = PRED.loc[st.session_state['g_idx']]
    sec = int(row['seconds_in_bucket'])

    left, right = st.columns([1.35, 1])
    with left:
        ptitle(f'{clock(sec)} · stock {int(row["stock_id"])} ({TIER[row["liquidity_tier"]]}) · day {int(row["date_id"])}',
               'will it beat or lag the market over the next 60 s?')
        clues = [('Auction imbalance', 'imbalance_ratio', 'share of matched size; + = buy side larger'),
                 ('Bid vs ask size', 'liquidity_imbalance', '+ = more size on the bid'),
                 ('Price vs reference', 'ref_price_dev', 'bps above (+) or below the auction reference'),
                 ('Last 60 s move', 'return_60s', 'bps'),
                 ('Last 60 s vs market', 'rel_return_60s', 'bps relative to the index'),
                 ('Bid-ask spread', 'spread', 'bps')]
        if sec >= 300:
            clues += [('Near price vs ref.', 'near_price_dev', 'bps, published from 15:55'),
                      ('Far price vs ref.', 'far_price_dev', 'bps, published from 15:55')]
        st.markdown('<table class="t">' + ''.join(
            f'<tr><td>{n}</td><td class="num">{num(row[c])}</td><td style="color:{MUTED};font-size:0.74rem">{h}</td></tr>'
            for n, c, h in clues) + '</table>', unsafe_allow_html=True)
        if st.session_state['g_guess'] is None:
            b1, b2 = st.columns(2)
            b1.button('▲  Beats the market', on_click=answer, args=(1,), type='primary', width='stretch')
            b2.button('▼  Lags the market', on_click=answer, args=(-1,), width='stretch')
        else:
            truth = np.sign(row['target'])
            you = st.session_state['g_guess'] == truth
            mok = np.sign(row['prediction']) == truth
            st.markdown(f'<div class="status"><span class="{"ok" if you else "no"}">{"Correct" if you else "Wrong"}.'
                        f'</span> Actual move {row["target"]:+.2f} bps ({"beat" if truth > 0 else "lagged"} the market). '
                        f'The model forecast {row["prediction"]:+.2f} bps: <span class="{"ok" if mok else "no"}">'
                        f'{"right" if mok else "wrong"}</span>.</div>', unsafe_allow_html=True)
            st.button('Next round  ▶', on_click=next_round, args=(pool,), type='primary', width='stretch')
    with right:
        s = st.session_state
        k = st.columns(2)
        k[0].markdown(f'<div class="kpi"><div class="big" style="color:{GREEN}">{s["g_you"]}</div>'
                      f'<div class="cap">you</div></div>', unsafe_allow_html=True)
        k[1].markdown(f'<div class="kpi"><div class="big" style="color:{INK}">{s["g_model"]}</div>'
                      f'<div class="cap">model</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="hint" style="text-align:center;margin-top:4px">{s["g_rounds"]} round{"" if s["g_rounds"] == 1 else "s"} · streak {s["g_streak"]} · '
                    f'best {s["g_best"]}</div>', unsafe_allow_html=True)
        if s['g_log']:
            st.dataframe(pd.DataFrame(s['g_log']), hide_index=True, width='stretch', height=210)
        acc = (np.sign(PRED.loc[pool, 'prediction']) == np.sign(PRED.loc[pool, 'target'])).mean() * 100
        st.markdown(f'<div class="hint">Over all {len(pool):,} snapshots in this set the model is right '
                    f'{acc:.1f}% of the time; a coin flip gets about 50%.</div>', unsafe_allow_html=True)


def about():
    best = META['best_params'][split]
    a, b = st.columns(2)
    a.markdown(f"""<div class="about">
<h4>Problem</h4><p>In the NASDAQ closing auction (15:50 to 16:00) a market maker wants to know whether a stock will beat
or lag the market over the next minute. The target is the stock's 60-second WAP return minus the index return, in basis
points.</p>
<h4>Data</h4><p>Optiver <i>Trading at the Close</i> (Kaggle). Five stocks across liquidity: 112, 45 and 168 (high), 89
(mid), 143 (low). 481 trading days, one snapshot every 10 seconds. Split chronologically by day into 70/30 and 80/20.</p>
<h4>Method</h4><p>XGBoost tuned over 40 settings with expanding-window cross-validation on training days only. A feature
check, LightGBM and per-tier and per-stock models were compared on the same folds; a change had to win on both splits.
The test days were scored once, after the choice was fixed. On {split}: {best['n_estimators']} trees, depth
{best['params']['max_depth']}, learning rate {best['params']['learning_rate']}, {len(FEATS)} features.</p>
</div>""", unsafe_allow_html=True)
    b.markdown(f"""<div class="about">
<h4>Evaluation</h4><p>MAE against the median baseline (the best constant forecast under MAE), direction accuracy, a
bootstrap over whole test days, and breakdowns by second, stock and volatility. SHAP explains every forecast.</p>
<h4>Limits</h4><p>Five stocks, top-of-book data only, one horizon and no trading-cost simulation. Most of the gain comes
from the 15:59:00 snapshot; elsewhere the edge is small.</p>
<h4>Using this dashboard</h4><p><b>Overview</b>: headline results. <b>Replay a day</b>: pick a stock and day, press
Play, click any point to see why the model forecast it. <b>Where the edge is</b>: what the model relies on and where it
gains. <b>Challenge</b>: try to call the direction better than the model.</p>
<p>Arshpreet Singh · S25CSEU0980 · CSET211 Statistical Machine Learning<br><a href="{REPO}">{REPO.replace('https://', '')}</a></p>
</div>""", unsafe_allow_html=True)


{'Overview': overview, 'Replay a day': replay, 'Where the edge is': edge, 'Challenge': challenge, 'About': about}[page]()
