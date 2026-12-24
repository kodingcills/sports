#!/usr/bin/env python3
"""Track 2: summarize obs->L2 event study (reads data/track2_leadlag/obs_event_rows.parquet)."""
import pandas as pd, numpy as np, json, datetime as dt, pathlib
D = pathlib.Path('/Users/tofuinparis/Projects/sports/data/track2_leadlag')
df = pd.read_parquet(D / 'obs_event_rows.parquet')
H = [15, 30, 60, 180, 300, 600, 1800]
rng = np.random.default_rng(7)

def sgn(side):
    return np.where(side == 'no', -1.0, 1.0)

def cluster_ci(vals, clusters, B=2000):
    vals = np.asarray(vals, float); clusters = np.asarray(clusters)
    ok = ~np.isnan(vals); vals, clusters = vals[ok], clusters[ok]
    if len(vals) == 0: return (np.nan, np.nan, np.nan, 0)
    uc = np.unique(clusters)
    sums = np.array([vals[clusters == c].sum() for c in uc]); cnt = np.array([(clusters == c).sum() for c in uc])
    bs = []
    for _ in range(B):
        idx = rng.integers(0, len(uc), len(uc))
        bs.append(sums[idx].sum() / cnt[idx].sum())
    return (float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(vals)))

out = {}
def fav_moves(x):
    s = sgn(x.side.values)
    r = {'pre_m60_to_valid': s * (x['mid_at_valid'].values - x['mid_m60'].values)}
    for h in H:
        r[f'valid_to_p{h}'] = s * (x[f'midv_{h}'].values - x['mid_at_valid'].values)
    return r

# mid at obs valid time and at valid+h (delay-independent), from delay 0 rows: mid_0 is at td=t0 for delay 0
base = df[df.delay == 0].copy()
base['mid_at_valid'] = base['mid_0']
for h in H: base[f'midv_{h}'] = base[f'mid_{h}']

res = {}
for stream in ['hf5', 'metar']:
    for et in ['cross', 'newmax', 'jump_up']:
        for placebo in [False, True]:
            x = base[(base.stream == stream) & (base.base_event == et) & (base.placebo == placebo)].copy()
            if et == 'cross':
                x = x[x.event == 'cross']
            else:
                # directional expectation for newmax/jump: brackets whose YES is hurt by warming below, helped above.
                x = x[x.side.notna()]
                if et == 'newmax':
                    x = x[x.event == 'newmax']  # exclude the crossing brackets (counted under cross)
            if len(x) == 0: continue
            key = f'{stream}|{et}|{"placebo" if placebo else "real"}'
            cl = (x.station + x.day).values
            r = {'rows': int(len(x)), 'events': int(x.drop_duplicates(['station', 'day', 't0']).shape[0]),
                 'station_days': int(len(set(cl)))}
            fm = fav_moves(x)
            for k, v in fm.items():
                m, lo, hi, n = cluster_ci(v, cl, 500)
                r[k] = [round(m, 3), round(lo, 3), round(hi, 3), n]
            # contested subset: side price at valid time between 5 and 95
            res[key] = r
out['leadlag_mid_favored_cents'] = res

# ---- trading: cross events, enter at decision time (valid + delay), hold to settlement ----
tr = {}
for stream in ['hf5', 'metar']:
    for delay in [0, 60, 180, 300]:
        x = df[(df.stream == stream) & (df.delay == delay) & (df.event == 'cross') & (~df.placebo)].copy()
        for label, xx in [('all_fillable', x[x.settle_pnl.notna()]),
                          ('contested_entry_5_95', x[x.settle_pnl.notna() & (x.entry >= 5) & (x.entry <= 95)])]:
            cl = (xx.station + xx.day).values
            m, lo, hi, n = cluster_ci(xx.settle_pnl.values, cl)
            key = f'{stream}|delay{delay}|{label}'
            rr = {'n': n, 'events': int(xx.drop_duplicates(['station', 'day', 't0']).shape[0]),
                  'station_days': int(len(set(cl))), 'mean_settle_pnl_c': round(m, 2) if n else None,
                  'ci95_cluster': [round(lo, 2), round(hi, 2)] if n else None,
                  'win_rate': round(float((xx.settle_pnl > 0).mean()), 3) if n else None,
                  'mean_entry_c': round(float(xx.entry.mean()), 2) if n else None,
                  'median_touch_qty': round(float(xx.entry_touch_qty.median()), 1) if n else None,
                  'side_counts': xx.side.value_counts().to_dict()}
            # markouts to mid (favored), net of fee, from entry
            s = sgn(xx.side.values)
            for h in [60, 300, 1800]:
                mid_side = np.where(xx.side.values == 'no', 100 - xx[f'mid_{h}'].values, xx[f'mid_{h}'].values)
                mo = mid_side - xx.entry.values - xx.fee.values
                mm, l2, h2, n2 = cluster_ci(mo, cl, 500)
                rr[f'markout_mid_p{h}_net_c'] = [round(mm, 2), round(l2, 2), round(h2, 2)]
            if label == 'contested_entry_5_95' and n:
                rr['trades'] = xx[['station', 'day', 'ticker', 'side', 't0', 'obs_f', 'new_max', 'cli', 'bid', 'ask', 'entry', 'settle_pnl']].assign(
                    utc=lambda z: [dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%H:%M:%S') for t in z.t0]).drop(columns='t0').round(2).to_dict('records')
            tr[key] = rr
out['cross_trades'] = tr
json.dump(out, open(D / 'obs_summary.json', 'w'), indent=1, default=str)
for k, v in res.items():
    print(k, 'rows', v['rows'], 'events', v['events'], 'sd', v['station_days'])
    print('   ', {kk: vv[:3] for kk, vv in v.items() if isinstance(vv, list)})
for k, v in tr.items():
    print(k, {kk: vv for kk, vv in v.items() if kk != 'trades'})
