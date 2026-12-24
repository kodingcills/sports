#!/usr/bin/env python3
"""Track 2: (a) lead-lag curves for bracket-crossing / new-max / jump events vs placebo, favoured-direction mid moves;
(b) cross-trade EV with CLI label and with an obs-consistent label sensitivity; time-to-reprice."""
import pandas as pd, numpy as np, json, datetime as dt, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
D = pathlib.Path('/Users/tofuinparis/Projects/sports/data/track2_leadlag')
df = pd.read_parquet(D / 'obs_event_rows.parquet')
rng = np.random.default_rng(11)
HS = [15, 30, 60, 180, 300, 600, 1800]

def cci(vals, cl, B=1000):
    vals = np.asarray(vals, float); cl = np.asarray(cl)
    ok = ~np.isnan(vals); vals, cl = vals[ok], cl[ok]
    if len(vals) == 0: return [None, None, None, 0]
    uc = np.unique(cl); sums = np.array([vals[cl == c].sum() for c in uc]); cnt = np.array([(cl == c).sum() for c in uc])
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(uc), len(uc)); bs.append(sums[i].sum() / max(cnt[i].sum(), 1))
    return [round(float(vals.mean()), 2), round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2), int(len(vals))]

def direction(x):
    """favoured YES-direction: cross uses its side; newmax (non-cross) & jump_up: brackets fully below the new obs
    temp -> YES down; brackets fully above -> YES up; bracket containing it -> excluded."""
    s = np.full(len(x), np.nan)
    for i, r in enumerate(x.itertuples()):
        if r.event == 'cross':
            s[i] = -1.0 if r.side == 'no' else 1.0
            continue
        br = r.bracket
        if br.startswith('B'):
            fl = int(float(br[1:])); cp = fl + 1; kind = 'between'
        else:
            continue  # tails handled below via side assigned in builder for jump_up only
        ref = r.new_max if r.base_event == 'newmax' else int(np.floor(r.obs_f + 0.5))
        if cp < ref: s[i] = -1.0
        elif fl > ref: s[i] = 1.0
    # tails: use builder side where present (jump_up) 
    m = np.isnan(s) & x.bracket.str.startswith('T').values & x.side.notna().values & (x.event.values != 'cross')
    s[m] = np.where(x.side.values[m] == 'no', -1.0, 1.0)
    return s

base = df[df.delay == 0].copy()
out = {'leadlag': {}, 'cross_trades': {}, 'time_to_reprice': {}}
for stream in ['hf5', 'metar', 'asos1', 'asos5']:
    for et in ['cross', 'newmax', 'jump_up']:
        for placebo in [False, True]:
            x = base[(base.stream == stream) & ((base.event == 'cross') if et == 'cross' else (base.base_event == et)) & (base.placebo == placebo)].copy()
            if et == 'newmax': x = x[x.event == 'newmax']
            if et == 'cross':
                x_all = x[x.event == 'cross']
                # contested: YES mid at valid-60s within 5..95 (bracket still priced alive before the obs)
                subsets = {'all': x_all, 'contested_prem60': x_all[(x_all.mid_m60 >= 5) & (x_all.mid_m60 <= 95)]}
            else:
                subsets = {'all': x}
            for sn, xx in subsets.items():
                if len(xx) == 0: continue
                s = direction(xx); keep = ~np.isnan(s); xx = xx[keep]; s = s[keep]
                cl = (xx.station + xx.day).values
                r = {'rows': int(len(xx)), 'events': int(xx.drop_duplicates(['station', 'day', 't0']).shape[0]), 'station_days': int(len(set(cl)))}
                r['pre_-60s_to_valid'] = cci(s * (xx.mid_0.values - xx.mid_m60.values), cl)
                for h in HS:
                    r[f'valid_to_+{h}s'] = cci(s * (xx[f'mid_{h}'].values - xx.mid_0.values), cl)
                # absolute activity: mean abs mid change across horizons (unsigned), all rows
                out['leadlag'][f'{stream}|{et}|{sn}|{"placebo" if placebo else "real"}'] = r

# time to reprice for contested cross events: first time after t0-60 at which favoured move from mid(t0-60) reaches
# 50% of its eventual (t0+1800) move; measured relative to obs valid time
Z = np.load(D / 'tape_tob_trades.npz')
def mid_series(tk):
    a = Z[tk + '|tob']; b = a[:, 1].copy(); k = a[:, 2].copy()
    b[np.isnan(b)] = 0.0; k[np.isnan(k)] = 100.0
    return a[:, 0], (b + k) / 2
for stream in ['hf5', 'metar', 'asos1', 'asos5']:
    x = base[(base.stream == stream) & (base.event == 'cross') & (~base.placebo)]
    x = x[(x.mid_m60 >= 5) & (x.mid_m60 <= 95)]
    tt = []
    for r in x.itertuples():
        t, m = mid_series(r.ticker)
        s = -1.0 if r.side == 'no' else 1.0
        i0 = np.searchsorted(t, r.t0 - 60, side='right') - 1
        if i0 < 0: continue
        m0 = m[i0]
        j_end = np.searchsorted(t, r.t0 + 1800, side='right') - 1
        final = s * (m[j_end] - m0)
        if final < 3: tt.append({'station': r.station, 'day': r.day, 'ticker': r.ticker, 'final_move': round(final, 1), 't_half': None, 'note': 'no >=3c move'}); continue
        seg = np.arange(i0, j_end + 1)
        mv = s * (m[seg] - m0)
        hit = np.where(mv >= 0.5 * final)[0]
        th = float(t[seg[hit[0]]] - r.t0) if len(hit) else None
        tt.append({'station': r.station, 'day': r.day, 'ticker': r.ticker, 'utc': dt.datetime.fromtimestamp(r.t0, dt.timezone.utc).strftime('%H:%M:%S'),
                   'final_move': round(final, 1), 't_half_s': None if th is None else round(th, 1)})
    out['time_to_reprice'][stream] = tt

# cross trades incl. obs-consistent label sensitivity: label = max(CLI, final running max from obs stream)? Instead:
# flag trades where obs new_max > CLI (obs/CLI disagreement -> obs overshoot)
for stream in ['hf5', 'metar', 'asos1', 'asos5']:
    for delay in [0, 60, 180, 300]:
        x = df[(df.stream == stream) & (df.delay == delay) & (df.event == 'cross') & (~df.placebo)].copy()
        for lab, xx in [('fillable', x[x.entry.notna() & (x.entry > 0) & (x.entry < 100)]), ]: 
            pass
        n_total = int(len(x))
        fill = x[x.settle_pnl.notna()]
        cont = fill[(fill.mid_m60 >= 5) & (fill.mid_m60 <= 95)]
        for lab, xx in [('all_fillable', fill), ('contested_prem60_5_95', cont)]:
            cl = (xx.station + xx.day).values
            rr = {'n_cross_rows': n_total, 'n': int(len(xx)), 'station_days': int(len(set(cl))),
                  'settle_pnl_c': cci(xx.settle_pnl.values, cl),
                  'win_rate': round(float((xx.settle_pnl > 0).mean()), 3) if len(xx) else None,
                  'mean_entry_c': round(float(xx.entry.mean()), 1) if len(xx) else None,
                  'median_touch_qty': round(float(xx.entry_touch_qty.median()), 1) if len(xx) else None,
                  'obs_exceeds_cli_n': int((xx.new_max > xx.cli).sum()) if len(xx) else 0}
            # pnl if label were max(cli, obs new_max): obs says bracket dead, so NO wins unless side yes
            if len(xx):
                alt = np.where(xx.side.values == 'no', 100.0, 0.0) - xx.entry.values - xx.fee.values
                rr['pnl_if_obs_label_c'] = cci(alt, cl)
                s = np.where(xx.side.values == 'no', -1.0, 1.0)
                for h in [60, 300, 1800]:
                    ms = np.where(xx.side.values == 'no', 100 - xx[f'mid_{h}'].values, xx[f'mid_{h}'].values)
                    rr[f'markout_mid_+{h}s_net_c'] = cci(ms - xx.entry.values - xx.fee.values, cl)
                rr['by_day'] = {d: [int(len(g)), round(float(g.settle_pnl.mean()), 2)] for d, g in xx.groupby('day')}
            out['cross_trades'][f'{stream}|delay{delay}|{lab}'] = rr
json.dump(out, open(D / 'obs_summary2.json', 'w'), indent=1, default=str)
for k, v in out['leadlag'].items():
    print(k, 'rows', v['rows'], 'ev', v['events'], 'sd', v['station_days'], {kk: vv[:3] for kk, vv in v.items() if isinstance(vv, list)})
for k, v in out['cross_trades'].items():
    print(k, v)
for k, v in out['time_to_reprice'].items():
    th = [z['t_half_s'] for z in v if z.get('t_half_s') is not None]
    print('TTR', k, 'n', len(v), 'with move', len(th), 'median t_half', np.median(th) if th else None, 'quartiles', np.percentile(th, [25, 75]) if th else None)
    for z in v: print('   ', z)
