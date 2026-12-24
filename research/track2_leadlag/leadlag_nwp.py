#!/usr/bin/env python3
"""Track 2 trigger 2: do Kalshi KXHIGH L2 books react around NWP release times?
Arrival proxy = public S3 LastModified of the run's GRIB (HEAD only). Sources: hourly HRRR (f01), hourly NBM core
(f024), GFS 0.25 (f024, 00/06/12/18Z), ECMWF IFS open data (24h, 00/06/12/18Z).
Metrics per arrival, averaged over all same-day KXHIGH brackets on tape:
  quote_rate  : TOB price changes (best bid or ask price changed) per bracket per minute
  absmid      : sum |mid change| per bracket per minute (cents)
  trades      : trade count per bracket per minute; volume: contracts per bracket per minute
  drift       : signed mid change per bracket (cents) -- no direction is implied by a release, so also |drift|
Windows relative to arrival: [-30,-15), [-15,-5), [-5,0), [0,+5), [+5,+15), [+15,+30) minutes.
Placebo: same clock time shifted -30 and +30 min, kept only if no real arrival of ANY source within +/-15 min.
Also a clock-minute profile: mean quote rate by minute-of-hour across the 3 days.
Tape covers Dec 21 02:57 ET .. Dec 23 23:59 ET."""
import json, pathlib, collections, datetime as dt
import numpy as np, pandas as pd
D = pathlib.Path('/Users/tofuinparis/Projects/sports/data/track2_leadlag')
Z = np.load(D / 'tape_tob_trades.npz')
ARR = json.load(open(D / 'nwp_arrivals.json'))
MON = {m: i + 1 for i, m in enumerate(['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC'])}
T_START = dt.datetime(2026, 12, 21, 8, 0, tzinfo=dt.timezone.utc).timestamp()   # 03:00 ET
T_END = dt.datetime(2026, 12, 24, 4, 30, tzinfo=dt.timezone.utc).timestamp()

# per-ticker change arrays
tk_changes = {}; tk_trades = {}; tk_day = {}
for k in Z.files:
    tk = k.split('|')[0]; dd = tk.split('-')[1]
    day = dt.date(2000 + int(dd[:2]), MON[dd[2:5]], int(dd[5:]))
    tk_day[tk] = day
    if k.endswith('|tob'):
        a = Z[k]
        b = a[:, 1]; c = a[:, 2]
        pb = np.r_[np.nan, b[:-1]]; pc = np.r_[np.nan, c[:-1]]
        ch = ~((b == pb) | (np.isnan(b) & np.isnan(pb))) | ~((c == pc) | (np.isnan(c) & np.isnan(pc)))
        ch[0] = False
        bb = np.where(np.isnan(b), 0.0, b); cc = np.where(np.isnan(c), 100.0, c)
        mid = (bb + cc) / 2
        tk_changes[tk] = (a[ch, 0], mid, a[:, 0])
    else:
        tk_trades[tk] = Z[k]

def same_day_tickers(t):
    # tickers whose climate day is the ET calendar date of t (LST day ~ ET day in winter for ET; west coast LST day ends 03:00 ET)
    d = dt.datetime.fromtimestamp(t - 5 * 3600, dt.timezone.utc).date()
    return [tk for tk, dd in tk_day.items() if dd == d and tk in tk_changes]

def mid_at(tk, t):
    _, mid, allt = tk_changes[tk]
    i = np.searchsorted(allt, t, side='right') - 1
    return mid[i] if i >= 0 else np.nan

W = [(-30, -15), (-15, -5), (-5, 0), (0, 5), (5, 15), (15, 30)]
def metrics(t):
    tks = same_day_tickers(t)
    out = {}
    for (w0, w1) in W:
        a, b = t + w0 * 60, t + w1 * 60; mins = w1 - w0
        q = am = n = vol = 0.0; drift = []
        for tk in tks:
            ct, mid, allt = tk_changes[tk]
            i0 = np.searchsorted(ct, a, side='left'); i1 = np.searchsorted(ct, b, side='left')
            q += i1 - i0
            m0 = mid_at(tk, a); m1 = mid_at(tk, b)
            # abs mid path
            j0 = np.searchsorted(allt, a, side='right') - 1; j1 = np.searchsorted(allt, b, side='right') - 1
            if j0 >= 0 and j1 > j0:
                am += np.abs(np.diff(mid[j0:j1 + 1])).sum()
            if not np.isnan(m0) and not np.isnan(m1): drift.append(m1 - m0)
            tr = tk_trades.get(tk)
            if tr is not None and len(tr):
                m = (tr[:, 0] >= a) & (tr[:, 0] < b); n += m.sum(); vol += tr[m, 2].sum()
        N = max(len(tks), 1)
        lab = f'[{w0},{w1})'
        out[f'quote_rate{lab}'] = q / N / mins
        out[f'absmid{lab}'] = am / N / mins
        out[f'trades{lab}'] = n / N / mins
        out[f'volume{lab}'] = vol / N / mins
        out[f'drift{lab}'] = float(np.mean(drift)) if drift else np.nan
        out[f'absdrift{lab}'] = float(np.mean(np.abs(drift))) if drift else np.nan
    out['n_brackets'] = len(tks)
    return out

real = [r for r in ARR if r['last_modified'] is not None and T_START + 1800 <= r['last_modified'] <= T_END - 1800]
all_arr_t = np.array(sorted(r['last_modified'] for r in ARR if r['last_modified'] is not None))
rows = []
for r in real:
    t = r['last_modified']
    rows.append({'source': r['source'], 'kind': 'real', 't': t, 'lag_min': r['lag_min'], **metrics(t)})
    for sh in (-1800, 1800):
        tp = t + sh
        if not (T_START <= tp <= T_END): continue
        if np.any(np.abs(all_arr_t - tp) <= 900): continue
        rows.append({'source': r['source'], 'kind': 'placebo', 't': tp, 'lag_min': r['lag_min'], **metrics(tp)})
df = pd.DataFrame(rows)
df.to_parquet(D / 'nwp_event_rows.parquet', index=False)

rng = np.random.default_rng(3)
def boot(v, B=2000):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) == 0: return [None, None, None, 0]
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3), int(len(v))]

summary = {'arrivals': {}, 'by_source': {}}
for src in ['HRRR', 'NBM', 'GFS', 'ECMWF_IFS']:
    lags = [r['lag_min'] for r in ARR if r['source'] == src and r['lag_min'] is not None]
    summary['arrivals'][src] = {'n_runs': len(lags), 'lag_min_median': float(np.median(lags)), 'lag_min_min': float(min(lags)), 'lag_min_max': float(max(lags))}
    for kind in ['real', 'placebo']:
        x = df[(df.source == src) & (df.kind == kind)]
        if len(x) == 0: continue
        s = {'n': int(len(x))}
        for col in x.columns:
            if col in ('source', 'kind', 't', 'lag_min', 'n_brackets'): continue
            s[col] = boot(x[col].values)
        # post/pre ratios
        pre = x['quote_rate[-15,-5)'].mean(); post = x['quote_rate[0,5)'].mean()
        s['quote_ratio_0_5_vs_-15_-5'] = round(float(post / pre), 3) if pre else None
        pre = x['absmid[-15,-5)'].mean(); post = x['absmid[0,5)'].mean()
        s['absmid_ratio_0_5_vs_-15_-5'] = round(float(post / pre), 3) if pre else None
        pre = x['trades[-15,-5)'].mean(); post = x['trades[0,5)'].mean()
        s['trades_ratio_0_5_vs_-15_-5'] = round(float(post / pre), 3) if pre else None
        # event-level ratio test: per-event post minus pre
        s['quote_post_minus_pre'] = boot((x['quote_rate[0,5)'] - x['quote_rate[-15,-5)']).values)
        s['absmid_post_minus_pre'] = boot((x['absmid[0,5)'] - x['absmid[-15,-5)']).values)
        s['trades_post_minus_pre'] = boot((x['trades[0,5)'] - x['trades[-15,-5)']).values)
        summary['by_source'][f'{src}|{kind}'] = s

# clock-minute profile of quote rate (same-day brackets), per minute
prof = np.zeros(60); cnt = np.zeros(60)
t = T_START
while t < T_END:
    tks = same_day_tickers(t)
    q = 0
    for tk in tks:
        ct = tk_changes[tk][0]
        q += np.searchsorted(ct, t + 60) - np.searchsorted(ct, t)
    m = dt.datetime.fromtimestamp(t, dt.timezone.utc).minute
    prof[m] += q / max(len(tks), 1); cnt[m] += 1
    t += 60
prof = prof / np.maximum(cnt, 1)
summary['minute_of_hour_quote_rate'] = [round(float(v), 3) for v in prof]
json.dump(summary, open(D / 'nwp_summary.json', 'w'), indent=1)
print(json.dumps(summary['arrivals']))
for k, s in summary['by_source'].items():
    print(k, 'n', s['n'], 'qr', [s[f'quote_rate[{a},{b})'][0] for a, b in W], 'absmid', [s[f'absmid[{a},{b})'][0] for a, b in W],
          'trades', [s[f'trades[{a},{b})'][0] for a, b in W], 'absdrift', [s[f'absdrift[{a},{b})'][0] for a, b in W], 'drift', [s[f'drift[{a},{b})'][0] for a, b in W])
    print('    ratios q/abs/tr', s['quote_ratio_0_5_vs_-15_-5'], s['absmid_ratio_0_5_vs_-15_-5'], s['trades_ratio_0_5_vs_-15_-5'],
          'post-pre q', s['quote_post_minus_pre'], 'absmid', s['absmid_post_minus_pre'], 'trades', s['trades_post_minus_pre'])
print('minute profile', summary['minute_of_hour_quote_rate'])
