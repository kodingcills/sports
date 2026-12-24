#!/usr/bin/env python3
"""Track 2: is the post-HRRR trade uptick actually the hourly METAR release (~:51-:56 valid, disseminated minutes later)?
Repeat the NWP window metrics (a) on same-day brackets and (b) on NEXT-day brackets (where today's obs barely matter
but model releases do), and (c) split HRRR arrivals by whether a routine METAR valid time falls in [-10, +5] min."""
import json, pathlib, datetime as dt, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import importlib.util
D = pathlib.Path('/Users/tofuinparis/Projects/sports/data/track2_leadlag')
spec = importlib.util.spec_from_file_location('ln', pathlib.Path(__file__).parent / 'leadlag_nwp.py')
# reuse functions by exec of definitions only (leadlag_nwp runs on import) -> re-implement minimal copy
Z = np.load(D / 'tape_tob_trades.npz')
ARR = json.load(open(D / 'nwp_arrivals.json'))
MON = {m: i + 1 for i, m in enumerate(['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC'])}
T_START = dt.datetime(2026, 12, 21, 8, 0, tzinfo=dt.timezone.utc).timestamp()
T_END = dt.datetime(2026, 12, 24, 4, 30, tzinfo=dt.timezone.utc).timestamp()
tk_changes = {}; tk_trades = {}; tk_day = {}
for k in Z.files:
    tk = k.split('|')[0]; dd = tk.split('-')[1]
    tk_day[tk] = dt.date(2000 + int(dd[:2]), MON[dd[2:5]], int(dd[5:]))
    if k.endswith('|tob'):
        a = Z[k]; b = a[:, 1]; c = a[:, 2]
        pb = np.r_[np.nan, b[:-1]]; pc = np.r_[np.nan, c[:-1]]
        ch = ~((b == pb) | (np.isnan(b) & np.isnan(pb))) | ~((c == pc) | (np.isnan(c) & np.isnan(pc))); ch[0] = False
        mid = (np.where(np.isnan(b), 0.0, b) + np.where(np.isnan(c), 100.0, c)) / 2
        tk_changes[tk] = (a[ch, 0], mid, a[:, 0])
    else:
        tk_trades[tk] = Z[k]
def tickers(t, offset_days):
    d = dt.datetime.fromtimestamp(t - 5 * 3600, dt.timezone.utc).date() + dt.timedelta(days=offset_days)
    return [tk for tk, dd in tk_day.items() if dd == d and tk in tk_changes]
def mid_at(tk, t):
    _, mid, allt = tk_changes[tk]; i = np.searchsorted(allt, t, side='right') - 1
    return mid[i] if i >= 0 else np.nan
W = [(-30, -15), (-15, -5), (-5, 0), (0, 5), (5, 15), (15, 30)]
def metrics(t, off):
    tks = tickers(t, off); out = {}
    for (w0, w1) in W:
        a, b = t + w0 * 60, t + w1 * 60; mins = w1 - w0
        q = am = n = 0.0; drift = []
        for tk in tks:
            ct, mid, allt = tk_changes[tk]
            q += np.searchsorted(ct, b, side='left') - np.searchsorted(ct, a, side='left')
            j0 = np.searchsorted(allt, a, side='right') - 1; j1 = np.searchsorted(allt, b, side='right') - 1
            if j0 >= 0 and j1 > j0: am += np.abs(np.diff(mid[j0:j1 + 1])).sum()
            m0 = mid_at(tk, a); m1 = mid_at(tk, b)
            if not np.isnan(m0) and not np.isnan(m1): drift.append(m1 - m0)
            tr = tk_trades.get(tk)
            if tr is not None and len(tr):
                m = (tr[:, 0] >= a) & (tr[:, 0] < b); n += m.sum()
        N = max(len(tks), 1); lab = f'[{w0},{w1})'
        out[f'q{lab}'] = q / N / mins; out[f'am{lab}'] = am / N / mins; out[f'tr{lab}'] = n / N / mins
        out[f'absdrift{lab}'] = float(np.mean(np.abs(drift))) if drift else np.nan
    out['n_brackets'] = len(tks)
    return out
rng = np.random.default_rng(5)
def boot(v, B=2000):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) == 0: return [None, None, None, 0]
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3), int(len(v))]
real = [r for r in ARR if r['last_modified'] is not None and T_START + 1800 <= r['last_modified'] <= T_END - 1800]
all_arr_t = np.array(sorted(r['last_modified'] for r in ARR if r['last_modified'] is not None))
rows = []
for off, lab in [(0, 'same_day'), (1, 'next_day')]:
    for r in real:
        t = r['last_modified']
        rows.append({'set': lab, 'source': r['source'], 'kind': 'real', 't': t, **metrics(t, off)})
        for sh in (-1800, 1800):
            tp = t + sh
            if not (T_START <= tp <= T_END): continue
            if np.any(np.abs(all_arr_t - tp) <= 900): continue
            rows.append({'set': lab, 'source': r['source'], 'kind': 'placebo', 't': tp, **metrics(tp, off)})
df = pd.DataFrame(rows)
df['minute'] = [dt.datetime.fromtimestamp(t, dt.timezone.utc).minute for t in df.t]
df.to_parquet(D / 'nwp_event_rows_sameday_nextday.parquet', index=False)
out = {}
for lab in ['same_day', 'next_day']:
    for src in ['HRRR', 'NBM', 'GFS', 'ECMWF_IFS']:
        for kind in ['real', 'placebo']:
            x = df[(df.set == lab) & (df.source == src) & (df.kind == kind)]
            if not len(x): continue
            s = {'n': int(len(x)), 'mean_brackets': round(float(x.n_brackets.mean()), 1)}
            for m in ['q', 'am', 'tr', 'absdrift']:
                s[m] = [round(float(x[f'{m}[{a},{b})'].mean()), 3) for a, b in W]
            # post window [0,15) vs pre [-15,0): average per-minute rates
            for m in ['q', 'am', 'tr']:
                pre = (x[f'{m}[-15,-5)'] * 10 + x[f'{m}[-5,0)'] * 5) / 15
                post = (x[f'{m}[0,5)'] * 5 + x[f'{m}[5,15)'] * 10) / 15
                s[f'{m}_post0_15_minus_pre'] = boot((post - pre).values)
            out[f'{lab}|{src}|{kind}'] = s
json.dump(out, open(D / 'nwp_confound_summary.json', 'w'), indent=1)
for k, s in out.items():
    print(k, 'n', s['n'], 'brk', s['mean_brackets'], 'q', s['q'], 'am', s['am'], 'tr', s['tr'], 'absdrift', s['absdrift'])
    print('     post[0,15)-pre[-15,0): q', s['q_post0_15_minus_pre'], 'am', s['am_post0_15_minus_pre'], 'tr', s['tr_post0_15_minus_pre'])
