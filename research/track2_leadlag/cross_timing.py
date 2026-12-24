#!/usr/bin/env python3
"""Track 2: for each bracket-crossing (station-day-ticker), compare WHEN each obs feed first shows the crossing
(hf5 5-min HFMETAR, asos1 1-min ASOS, asos5 5-min ASOS, metar routine+SPECI), and the market half-reprice time
relative to the earliest feed. Also lists contested cross trades with CLI label and obs-vs-CLI disagreement."""
import pandas as pd, numpy as np, json, datetime as dt, pathlib
D = pathlib.Path('/Users/tofuinparis/Projects/sports/data/track2_leadlag')
df = pd.read_parquet(D / 'obs_event_rows.parquet')
x = df[(df.event == 'cross') & (~df.placebo) & (df.delay == 0)]
first = x.groupby(['station', 'day', 'ticker', 'side', 'stream']).t0.min().unstack('stream')
for s in ['hf5', 'asos1', 'asos5', 'metar']:
    if s not in first: first[s] = np.nan
out = {}
for s in ['hf5', 'asos5', 'metar']:
    d = (first[s] - first['asos1']).dropna() / 60
    out[f'{s}_minus_asos1_min'] = {'n': int(len(d)), 'median': round(float(d.median()), 2), 'p25': round(float(d.quantile(.25)), 2),
                                  'p75': round(float(d.quantile(.75)), 2), 'share_asos1_earlier': round(float((d > 0).mean()), 3)}
d = (first['metar'] - first['hf5']).dropna() / 60
out['metar_minus_hf5_min'] = {'n': int(len(d)), 'median': round(float(d.median()), 2), 'p25': round(float(d.quantile(.25)), 2), 'p75': round(float(d.quantile(.75)), 2)}
print(json.dumps(out, indent=1))
# contested trades listing per stream/delay
L = []
for (s, delay), g in df[(df.event == 'cross') & (~df.placebo) & df.settle_pnl.notna() & (df.mid_m60 >= 5) & (df.mid_m60 <= 95)].groupby(['stream', 'delay']):
    for r in g.itertuples():
        L.append({'stream': s, 'delay': delay, 'station': r.station, 'day': r.day, 'ticker': r.ticker, 'side': r.side,
                  'utc': dt.datetime.fromtimestamp(r.t0, dt.timezone.utc).strftime('%H:%M'), 'obs_f': r.obs_f, 'new_max': r.new_max,
                  'cli': r.cli, 'bid': r.bid, 'ask': r.ask, 'entry': r.entry, 'touch_qty': r.entry_touch_qty, 'pnl': r.settle_pnl})
T = pd.DataFrame(L); T.to_csv(D / 'cross_contested_trades.csv', index=False)
# obs vs CLI disagreement losses
for s in ['hf5', 'metar', 'asos1', 'asos5']:
    g = T[(T.stream == s) & (T.delay == 60)]
    bad = g[g.pnl < 0]
    print(s, 'delay60 contested n', len(g), 'losers', len(bad), 'losers with obs new_max > CLI', int((bad.new_max > bad.cli).sum()),
          'median touch qty', g.touch_qty.median(), 'sum pnl c (1 contract each)', round(g.pnl.sum(), 1))
    if s in ('hf5', 'metar'):
        print(g.to_string())
json.dump(out, open(D / 'cross_timing.json', 'w'), indent=1)
