#!/usr/bin/env python3
"""Track 2 final free-feed verdict: align the passive obs-latency logger's live first_seen_utc times
(Dec 24 12:04 ET -> Dec 25 morning) with the closed Dec 24 WS L2 tape.

1. Publication-lag distribution per feed (post-startup rows only), AW routine METAR vs SPECI separated;
   NWS METAR rows carry no raw text, so their SPECI flag is recovered by matching (station, valid time)
   against AviationWeather SPECI rows.
2. Every post-startup new-running-high observation on LST climate day 2026-12-24 that killed (or locked)
   a contested (YES mid 5-95c, 60 s before valid time) same-day KXHIGH bracket.
3. L2 book at valid_ts, valid_ts+60s and the exact first_seen_utc: touch, size, spread, favoured-mid move,
   and hold-to-settlement PnL net of taker fee for crossing the touch.
Settlement label: the Dec 24 bracket whose YES bid ended the ET day at >= 95c on the tape (market-implied
settled bracket); cross-checked against IEM CLI where available. Track 2 is model-free and is not the
d0_00z_rev holdout. $0 BQ, zero Kalshi REST, $0 capital."""
import gzip, json, collections, datetime as dt, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from obs_build import SERIES, rhu

REPO = pathlib.Path('/Users/tofuinparis/Projects/sports')
LOGD = REPO / 'data/track2_leadlag/obs_latency'
Z = np.load(REPO / 'data/spl78/tape_tob_trades_dec24.npz')
OUT = REPO / 'data/spl78/track2_live_latency_verdict.json'
MON = {m: i + 1 for i, m in enumerate(['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC'])}
ST2SER = {st: ser for ser, (st, off) in SERIES.items()}
OFF = {st: off for ser, (st, off) in SERIES.items()}

def ep(s):
    return dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
def et(t):
    return dt.datetime.fromtimestamp(t, dt.timezone(dt.timedelta(hours=-5))).strftime('%H:%M:%S')
def fee_c(p):
    return float(np.ceil(np.round(0.07 * (p / 100.0) * (1 - p / 100.0) * 100.0, 9)))

rows = []
for p in [LOGD / '2026-12-24.jsonl.gz', LOGD / '2026-12-25.jsonl']:
    op = gzip.open if str(p).endswith('.gz') else open
    with op(p, 'rt') as f:
        for l in f:
            if l.strip():
                rows.append(json.loads(l))

aw_speci = {(r['station'], r['valid_ts_utc']) for r in rows if r['source'] == 'aw_metar' and r['is_speci']}
for r in rows:
    r['speci_eff'] = bool(r['is_speci']) or (r['source'] == 'nws_metar' and (r['station'], r['valid_ts_utc']) in aw_speci)
    r['vt'] = ep(r['valid_ts_utc']); r['fs'] = ep(r['first_seen_utc'])

def feed(r):
    if r['source'] in ('aw_metar', 'nws_metar'):
        return r['source'] + ('_speci' if r['speci_eff'] else '_routine')
    return r['source']
FEEDS = ['aw_metar_routine', 'aw_metar_speci', 'iem_hfmetar', 'nws_hfm', 'nws_metar_routine', 'nws_metar_speci']

def q(a):
    a = np.asarray(a, float)
    if len(a) == 0:
        return {'n': 0}
    P = lambda x: round(float(np.percentile(a, x)), 1)
    return {'n': int(len(a)), 'min': round(float(a.min()), 1), 'p10': P(10), 'p25': P(25), 'median': P(50),
            'p75': P(75), 'p90': P(90), 'max': round(float(a.max()), 1)}

post = [r for r in rows if not r['is_startup_backfill']]
lat = {}
for fd in FEEDS:
    s = [r for r in post if feed(r) == fd]
    d = q([r['pub_lag_s'] for r in s])
    d['stations'] = len({r['station'] for r in s})
    d['median_min'] = round(d['median'] / 60, 2) if s else None
    d['share_le_60s'] = round(float(np.mean([r['pub_lag_s'] <= 60 for r in s])), 4) if s else None
    d['share_le_180s'] = round(float(np.mean([r['pub_lag_s'] <= 180 for r in s])), 4) if s else None
    d['by_lst_day'] = {day: q([r['pub_lag_s'] for r in s if r['lst_day'] == day]) for day in sorted({r['lst_day'] for r in s})}
    if fd.startswith('aw'):
        rr = [r for r in s if r.get('aw_receipt_utc')]
        d['aw_receipt_lag_s'] = q([ep(r['aw_receipt_utc']) - r['vt'] for r in rr])
        d['first_seen_minus_aw_receipt_s'] = q([r['fs'] - ep(r['aw_receipt_utc']) for r in rr])
    lat[fd] = d
span_h = (max(r['fs'] for r in post) - min(r['fs'] for r in post)) / 3600

# ---------------- markets ----------------
MK = collections.defaultdict(list)
for k in Z.files:
    tk = k.split('|')[0]
    if not k.endswith('|tob'):
        continue
    ser, dd, br = tk.split('-')
    if ser not in SERIES:
        continue
    day = dt.date(2000 + int(dd[:2]), MON[dd[2:5]], int(dd[5:]))
    MK[(ser, day)].append(tk)
for v in MK.values():
    v.sort()

def bracket(tk, ev):
    br = tk.split('-')[2]
    if br.startswith('B'):
        x = int(float(br[1:])); return ('between', x, x + 1)
    x = int(br[1:])
    ts = sorted(int(t.split('-')[2][1:]) for t in ev if t.split('-')[2].startswith('T'))
    return ('less', None, x) if x == ts[0] else ('greater', x, None)
def yes_wins(b, h):
    kind, fl, cp = b
    if kind == 'between': return fl <= h <= cp
    if kind == 'less': return h < cp
    return h > fl
def dead(b, m):
    kind, fl, cp = b
    if kind == 'between': return m > cp
    if kind == 'less': return m >= cp
    return False
def locked(b, m):
    return b[0] == 'greater' and m > b[1]

class Book:
    def __init__(s, tk):
        a = Z[tk + '|tob']
        s.t = a[:, 0]; s.bid = a[:, 1]; s.ask = a[:, 2]; s.bq = a[:, 3]; s.aq = a[:, 4]
    def at(s, t):
        i = np.searchsorted(s.t, t, side='right') - 1
        if i < 0: return None
        return float(s.bid[i]), float(s.ask[i]), float(s.bq[i]), float(s.aq[i])
def mid_yes(st):
    if st is None: return np.nan
    b, a = st[0], st[1]
    if np.isnan(b) and np.isnan(a): return np.nan
    if np.isnan(b): return a / 2.0
    if np.isnan(a): return (b + 100.0) / 2.0
    return (a + b) / 2.0
def spread(st):
    if st is None or np.isnan(st[0]) or np.isnan(st[1]): return None
    return st[1] - st[0]

# settlement label from end-of-day tape
D24 = dt.date(2026, 12, 24)
SETTLE = {}
for (ser, day), tks in MK.items():
    if day != D24: continue
    win = []
    info = {}
    for tk in tks:
        a = Z[tk + '|tob']
        ib = np.where(~np.isnan(a[:, 1]))[0]
        lb = float(a[ib[-1], 1]) if len(ib) else None
        info[tk] = lb
        if lb is not None and lb >= 95:
            win.append(tk)
    SETTLE[ser] = {'winners': win, 'last_bids': info}

def label_yes(ser, tk):
    w = SETTLE[ser]['winners']
    if len(w) != 1:
        return None
    return tk == w[0]

# ---------------- running max in valid-time order, per source ----------------
bysrc = collections.defaultdict(list)
for r in rows:
    bysrc[(r['source'], r['station'], r['lst_day'])].append(r)
events = []
for key, lst in bysrc.items():
    lst.sort(key=lambda r: (r['vt'], r['fs']))
    rmax = None
    for r in lst:
        w = rhu(r['temp_f'])
        if rmax is None:
            rmax = w; continue
        if w > rmax:
            r['prev_max_vt'] = rmax; r['new_max_vt'] = w
            events.append(r)
            rmax = w

def lst_bounds(day, off):
    a = dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() - off * 3600
    return a, a + 86400

def state(bk, side, t):
    st = bk.at(t)
    if st is None:
        return None
    bid, ask, bq, aq = st
    if side == 'no':
        entry = 100.0 - bid if not np.isnan(bid) else None
        size = bq if not np.isnan(bid) else 0.0
    else:
        entry = ask if not np.isnan(ask) else None
        size = aq if not np.isnan(ask) else 0.0
    m = mid_yes(st)
    fav = (100.0 - m) if side == 'no' else m
    return {'yes_bid': None if np.isnan(bid) else bid, 'yes_ask': None if np.isnan(ask) else ask,
            'yes_bid_qty': bq, 'yes_ask_qty': aq, 'spread_c': spread(st),
            'yes_mid': None if np.isnan(m) else round(float(m), 2), 'fav_mid': None if np.isnan(fav) else round(float(fav), 2),
            'entry_c': entry, 'touch_qty': size}

def pnl(entry, win):
    if entry is None or not (0 < entry < 100) or win is None:
        return None
    return round((100.0 if win else 0.0) - entry - fee_c(entry), 2)

cross_rows = []
nrh_rows = []
for r in events:
    if r['is_startup_backfill'] or r['lst_day'] != '2026-12-24':
        continue
    st = r['station']; ser = ST2SER[st]
    a, b = lst_bounds(D24, OFF[st])
    if not (a <= r['vt'] < b):
        continue
    tks = MK.get((ser, D24), [])
    base = {'feed': feed(r), 'station': st, 'valid_utc': r['valid_ts_utc'], 'valid_et': et(r['vt']),
            'first_seen_utc': r['first_seen_utc'], 'first_seen_et': et(r['fs']), 'pub_lag_s': r['pub_lag_s'],
            'temp_f': r['temp_f'], 'prev_max': r['prev_max_vt'], 'new_max': r['new_max_vt'],
            'logger_flag': r['new_running_high']}
    nrh_rows.append(base)
    for tk in tks:
        br = bracket(tk, tks); bk = Book(tk)
        mb, ma = r['prev_max_vt'], r['new_max_vt']
        side = None
        if dead(br, ma) and not dead(br, mb): side = 'no'
        elif locked(br, ma) and not locked(br, mb): side = 'yes'
        if side is None:
            continue
        m60 = mid_yes(bk.at(r['vt'] - 60))
        contested = (not np.isnan(m60)) and 5 <= m60 <= 95
        sv, s60, sf = state(bk, side, r['vt']), state(bk, side, r['vt'] + 60), state(bk, side, r['fs'])
        ly = label_yes(ser, tk)
        if ly is None and ser == 'KXHIGHTSFO':
            # SFO Dec 24 climate day ends 03:00 ET Dec 25; the Dec 25 tape shows B56.5 ending with YES bid 99.
            ly = tk == 'KXHIGHTSFO-26DEC24-B56.5'
        win = None if ly is None else ((not ly) if side == 'no' else ly)
        rec = dict(base, ticker=tk, bracket=tk.split('-')[2], side=side,
                   yes_mid_m60=None if np.isnan(m60) else round(float(m60), 2), contested=bool(contested),
                   settled_yes=ly, trade_wins=win, at_valid=sv, at_valid_p60=s60, at_first_seen=sf)
        if sv and sf and sv['fav_mid'] is not None and sf['fav_mid'] is not None:
            rec['fav_mid_move_valid_to_first_seen_c'] = round(sf['fav_mid'] - sv['fav_mid'], 2)
        if sv and s60 and sv['fav_mid'] is not None and s60['fav_mid'] is not None:
            rec['fav_mid_move_valid_to_p60_c'] = round(s60['fav_mid'] - sv['fav_mid'], 2)
        for nm, s_ in (('valid', sv), ('p60', s60), ('first_seen', sf)):
            rec['pnl_' + nm] = pnl(s_['entry_c'], win) if s_ else None
        cross_rows.append(rec)

res = {
    'logger_rows_total': len(rows), 'post_startup_rows': len(post),
    'post_startup_span_hours': round(span_h, 2),
    'post_startup_first_seen_range_utc': [min(r['first_seen_utc'] for r in post), max(r['first_seen_utc'] for r in post)],
    'latency_post_startup': lat,
    'settlement_from_tape': {ser: v['winners'] for ser, v in SETTLE.items()},
    'n_new_running_high_post_startup_dec24': len(nrh_rows),
    'new_running_high_by_feed': dict(collections.Counter(x['feed'] for x in nrh_rows)),
    'logger_flag_agreement': {'recomputed': len(nrh_rows), 'logger_flag_true_among_recomputed': sum(x['logger_flag'] for x in nrh_rows)},
    'cross_rows': cross_rows,
}
json.dump(res, open(OUT, 'w'), indent=1, default=str)
print('post', len(post), 'span_h', round(span_h, 2), 'nrh', len(nrh_rows), 'cross rows', len(cross_rows),
      'contested', sum(c['contested'] for c in cross_rows))
for fd in FEEDS:
    print(fd, {k: lat[fd].get(k) for k in ('n', 'min', 'p10', 'median', 'p90', 'max', 'median_min', 'share_le_60s', 'share_le_180s')})
for ser, v in SETTLE.items():
    print(ser, v['winners'])
