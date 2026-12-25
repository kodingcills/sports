#!/usr/bin/env python3
"""Track 2 live-latency verdict, part 2: for each distinct contested Dec 24 crossing (station x bracket), take the
EARLIEST post-startup first_seen_utc across all four free feeds (the first moment any free public feed showed the
new running high), and read the L2 book there. Also: seconds after valid time until the favoured touch disappears.
Reads data/spl78/track2_live_latency_verdict.json written by live_latency_verdict.py. $0 BQ, zero Kalshi REST."""
import json, pathlib, datetime as dt
import numpy as np
REPO = pathlib.Path('/Users/tofuinparis/Projects/sports')
Z = np.load(REPO / 'data/spl78/tape_tob_trades_dec24.npz')
R = json.load(open(REPO / 'data/spl78/track2_live_latency_verdict.json'))
def ep(s): return dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
def fee_c(p): return float(np.ceil(np.round(0.07 * (p / 100.0) * (1 - p / 100.0) * 100.0, 9)))

groups = {}
for c in R['cross_rows']:
    if not c['contested']:
        continue
    if c['ticker'] == 'KXHIGHTSFO-26DEC24-T56':
        c['settled_yes'] = False; c['trade_wins'] = True   # Dec 25 tape: SFO Dec 24 settled in B56.5
    groups.setdefault((c['station'], c['ticker']), []).append(c)

out = []
for (st, tk), cs in sorted(groups.items()):
    cs.sort(key=lambda c: c['first_seen_utc'])
    first = cs[0]
    a = Z[tk + '|tob']
    vt = ep(first['valid_utc'])
    gone = (np.isnan(a[:, 1]) | (a[:, 3] <= 0)) if first['side'] == 'no' else (np.isnan(a[:, 2]) | (a[:, 4] <= 0))
    i0 = max(np.searchsorted(a[:, 0], vt - 60, side='right') - 1, 0)
    idx = np.where(gone[i0:])[0]
    tgone = float(a[idx[0] + i0, 0]) - vt if len(idx) else None
    f = first['at_first_seen']
    entry = f['entry_c'] if f else None
    win = first['trade_wins']
    pnl = None
    if entry is not None and 0 < entry < 100 and win is not None:
        pnl = round((100.0 if win else 0.0) - entry - fee_c(entry), 2)
    out.append({'station': st, 'ticker': tk, 'side': first['side'], 'earliest_feed': first['feed'],
                'valid_et': first['valid_et'], 'first_seen_et': first['first_seen_et'], 'pub_lag_s': first['pub_lag_s'],
                'feeds_showing': sorted({c['feed'] for c in cs}),
                'touch_gone_s_after_valid': None if tgone is None else round(tgone, 1),
                'yes_bid': f['yes_bid'] if f else None, 'yes_ask': f['yes_ask'] if f else None,
                'spread_c': f['spread_c'] if f else None, 'entry_c': entry, 'touch_qty': f['touch_qty'] if f else None,
                'fav_mid_move_c': first.get('fav_mid_move_valid_to_first_seen_c'), 'trade_wins': win, 'pnl_1ct_c': pnl,
                'per_feed': [{'feed': c['feed'], 'valid_et': c['valid_et'], 'lag_s': c['pub_lag_s'],
                              'entry_at_first_seen': c['at_first_seen']['entry_c'] if c['at_first_seen'] else None,
                              'touch_qty': c['at_first_seen']['touch_qty'] if c['at_first_seen'] else None} for c in cs]})
json.dump(out, open(REPO / 'data/spl78/track2_live_latency_earliest.json', 'w'), indent=1)
for o in out:
    print(o['station'], o['ticker'].split('-')[2], o['side'], 'earliest', o['earliest_feed'], 'valid', o['valid_et'],
          'seen', o['first_seen_et'], 'lag', o['pub_lag_s'], 'gone_s', o['touch_gone_s_after_valid'],
          'bid', o['yes_bid'], 'ask', o['yes_ask'], 'entry', o['entry_c'], 'tq', o['touch_qty'], 'mv', o['fav_mid_move_c'],
          'win', o['trade_wins'], 'pnl', o['pnl_1ct_c'])
print('events', len(out), 'fillable at earliest free first_seen', sum(o['entry_c'] is not None for o in out))
