#!/usr/bin/env python3
"""Track 2 trigger 1: live ASOS obs -> Kalshi KXHIGH L2 lead-lag event study on the closed Dec 21-23 WS tape.

Streams: hf5 = 5-min HFMETAR (0.1 C T-group; KNYC has none -> KNYC 5-min asos1min, only through Dec 22 ~17:25Z),
         metar = routine METAR + SPECI (0.1 C T-group).
Events per station x climate day (LST day), same-day markets only:
  newmax   : obs sets a new running daily max in whole F (round-half-up)
  cross    : newmax that pushes the running max above a bracket top (a bracket becomes impossible -> buy NO)
             or above the upper-tail floor (upper tail becomes certain -> buy YES)
  jump_up  : obs temp >= previous obs + 1.0 F (any time of day)
Placebo  : same station-day, same clock time shifted +/-60 and +/-90 min (only kept if no real event of the same
           type within +/-15 min and inside the LST day).
Decision time = obs valid time + publication delay (0, 60, 180, 300 s). Entry crosses the spread at the TOB as of
decision time (last tape row <= t). Markouts to mid at t+h. Hold-to-settlement EV uses NWS CLI daily high as label
(Kalshi settles on The Weather Company; CLI is a proxy). Taker fee = ceil(0.07*p*(1-p)) cents per contract.
$0 BQ, zero Kalshi REST."""
import sys, json, re, datetime as dt, collections, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from obs_build import SERIES, streams, rhu

REPO = pathlib.Path('/Users/tofuinparis/Projects/sports')
D = REPO / 'data/track2_leadlag'
Z = np.load(D / 'tape_tob_trades.npz')
CLI = json.load(open(D / 'cli_highs.json'))
H = [-60, 0, 15, 30, 60, 180, 300, 600, 1800]
DELAYS = [0, 60, 180, 300]
MON = {m: i + 1 for i, m in enumerate(['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC'])}

def fee_c(p):
    p = p / 100.0
    return float(np.ceil(np.round(0.07 * p * (1 - p) * 100.0, 9)))

# markets
MK = collections.defaultdict(list)
for k in Z.files:
    tk = k.split('|')[0]
    ser, dd, br = tk.split('-')
    if ser not in SERIES: continue
    day = dt.date(2000 + int(dd[:2]), MON[dd[2:5]], int(dd[5:]))
    if not k.endswith('|tob'): continue
    MK[(ser, day)].append(tk)
for v in MK.values(): v.sort()

def bracket(tk, ev_tickers):
    br = tk.split('-')[2]
    if br.startswith('B'):
        x = int(float(br[1:])); return ('between', x, x + 1)
    x = int(br[1:])
    ts = sorted(int(t.split('-')[2][1:]) for t in ev_tickers if t.split('-')[2].startswith('T'))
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
        s.trades = Z[tk + '|trades'] if tk + '|trades' in Z.files else np.zeros((0, 4))
    def at(s, t):
        i = np.searchsorted(s.t, t, side='right') - 1
        if i < 0: return None
        return s.bid[i], s.ask[i], s.bq[i], s.aq[i]

BOOKS = {}
def book(tk):
    if tk not in BOOKS: BOOKS[tk] = Book(tk)
    return BOOKS[tk]

def mid_yes(st):
    if st is None: return np.nan
    b, a = st[0], st[1]
    if np.isnan(b) and np.isnan(a): return np.nan
    if np.isnan(b): return a / 2.0          # no YES bid: treat as 0 bid
    if np.isnan(a): return (b + 100.0) / 2.0  # no YES ask: treat as 100 ask
    return (a + b) / 2.0

def lst_bounds(day, off):
    a = dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() - off * 3600
    return a, a + 86400

def build_events(stream_obs, a, b):
    obs = [(t, f) for t, f in stream_obs if a <= t < b]
    ev = []
    rmax = None; prev = None
    for i, (t, f) in enumerate(obs):
        w = rhu(f)
        if rmax is None:
            rmax = w
        elif w > rmax:
            ev.append({'type': 'newmax', 't': t, 'f': f, 'prev_max': rmax, 'new_max': w}); rmax = w
        if prev is not None and f >= prev + 1.0 - 1e-9:
            ev.append({'type': 'jump_up', 't': t, 'f': f, 'prev_f': prev, 'new_max': rmax})
        prev = f
    return ev, obs

rows = []
coverage = []
for stream in ['hf5', 'metar', 'asos1', 'asos5']:
    for ser, (st, off) in SERIES.items():
        S = streams(st)[stream]
        for day in [dt.date(2026, 12, d) for d in (21, 22, 23)]:
            tickers = MK.get((ser, day))
            if not tickers: continue
            a, b = lst_bounds(day, off)
            inwin = [(t, f) for t, f in S if a <= t < b]
            # coverage: fraction of the LST day spanned by obs
            if inwin:
                gaps = np.diff([a] + [t for t, _ in inwin] + [b])
                maxgap_min = float(gaps.max() / 60)
            else:
                maxgap_min = 1440.0
            coverage.append({'stream': stream, 'station': st, 'day': str(day), 'n_obs': len(inwin), 'max_gap_min': round(maxgap_min, 1)})
            ev, obs = build_events(S, a, b)
            brs = {tk: bracket(tk, tickers) for tk in tickers}
            cli = CLI[st].get(str(day))
            evtimes = {typ: [e['t'] for e in ev if e['type'] == typ] for typ in ('newmax', 'jump_up')}
            alle = []
            for e in ev:
                alle.append((e, False))
                for sh in (-5400, -3600, 3600, 5400):
                    tp = e['t'] + sh
                    if not (a + 1800 <= tp <= b - 1800): continue
                    if any(abs(tp - x) <= 900 for x in evtimes[e['type']]): continue
                    alle.append((dict(e, t=tp, real_t=e['t']), True))
            for e, placebo in alle:
                t0 = e['t']
                # running max known just before t0 (from obs strictly before t0)
                before = [rhu(f) for t, f in obs if t < t0]
                m_before = max(before) if before else None
                for delay in DELAYS:
                    td = t0 + delay
                    for tk in tickers:
                        bk = book(tk); br = brs[tk]
                        s_m60 = bk.at(t0 - 60)
                        sd = bk.at(td)
                        if sd is None: continue
                        # model-free direction from obs
                        side = None; etype = e['type']
                        mb = m_before
                        if etype == 'newmax':
                            ma = e['new_max']
                            if mb is not None and dead(br, ma) and not dead(br, mb): side = 'no'; etype = 'cross'
                            elif mb is not None and locked(br, ma) and not locked(br, mb): side = 'yes'; etype = 'cross'
                            elif mb is None and dead(br, ma): side = 'no'; etype = 'cross'
                        if etype == 'jump_up':
                            # trajectory: warming favours brackets above current temp
                            ref = rhu(e['f'])
                            kind, fl, cp = br
                            if dead(br, ref) or (kind != 'greater' and (cp is not None and cp < ref)):
                                side = 'no'
                            elif (kind == 'between' and fl > ref) or (kind == 'greater' and fl >= ref):
                                side = 'yes'
                        rec = {'stream': stream, 'station': st, 'series': ser, 'day': str(day), 'ticker': tk,
                               'bracket': tk.split('-')[2], 'event': etype, 'base_event': e['type'], 'placebo': placebo,
                               't0': t0, 'delay': delay, 'side': side, 'obs_f': round(e['f'], 2),
                               'm_before': mb, 'new_max': e.get('new_max'), 'cli': cli}
                        bid, ask, bq, aq = sd
                        rec['bid'] = bid; rec['ask'] = ask; rec['bid_qty'] = bq; rec['ask_qty'] = aq
                        rec['mid_m60'] = mid_yes(s_m60)
                        for h in H:
                            rec[f'mid_{h}'] = mid_yes(bk.at(td + h)) if h >= 0 else np.nan
                        rec['mid_0'] = mid_yes(sd)
                        # trades in (t0-60, t0+600]
                        tr = bk.trades
                        if len(tr):
                            m1 = (tr[:, 0] > t0 - 60) & (tr[:, 0] <= t0 + 600)
                            rec['trade_ct_m60_p600'] = float(tr[m1, 2].sum())
                        else:
                            rec['trade_ct_m60_p600'] = 0.0
                        if side is not None:
                            if side == 'no':
                                entry = 100.0 - bid if not np.isnan(bid) else np.nan
                                size = bq
                            else:
                                entry = ask if not np.isnan(ask) else np.nan
                                size = aq
                            rec['entry'] = entry; rec['entry_touch_qty'] = size
                            if not np.isnan(entry) and 0 < entry < 100:
                                rec['fee'] = fee_c(entry)
                                if cli is not None:
                                    win = (not yes_wins(br, cli)) if side == 'no' else yes_wins(br, cli)
                                    rec['settle_pnl'] = (100.0 if win else 0.0) - entry - rec['fee']
                        rows.append(rec)

import pandas as pd
df = pd.DataFrame(rows)
df.to_parquet(D / 'obs_event_rows.parquet', index=False)
json.dump(coverage, open(D / 'obs_coverage.json', 'w'), indent=1)
print(len(df), df.groupby(['stream', 'event', 'placebo']).size())
