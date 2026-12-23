#!/usr/bin/env python3
"""Read-only 2-day WS L2 microstructure replay: per-day tape integrity (lines, events, seq gaps, coverage)
and book-walk slippage at 50/100/200/250 contracts plus depth within 5c, at station-local 06/10/14/17h,
for same-day KXHIGH markets (two-sided, mid 20-80c, valid book), buy-YES and buy-NO.
$0 BigQuery, $0 capital. Never writes to the tape, never touches the recorder."""
import sys, json, gzip, datetime as dt, collections, argparse
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
REPO = Path('/Users/tofuinparis/Projects/sports')
sys.path.insert(0, str(REPO / 'research'))
import ws_tape_io as WTO
ET = ZoneInfo('America/New_York')
SERIES_STN = {"KXHIGHAUS": "KAUS", "KXHIGHCHI": "KMDW", "KXHIGHDEN": "KDEN", "KXHIGHLAX": "KLAX", "KXHIGHTATL": "KATL",
              "KXHIGHTBOS": "KBOS", "KXHIGHTDC": "KDCA", "KXHIGHTDAL": "KDFW", "KXHIGHTEWR": "KEWR", "KXHIGHTHOU": "KHOU",
              "KXHIGHTLV": "KLAS", "KXHIGHTMIN": "KMSP", "KXHIGHTNOLA": "KMSY", "KXHIGHNY": "KNYC", "KXHIGHTOKC": "KOKC",
              "KXHIGHPHIL": "KPHL", "KXHIGHTPHX": "KPHX", "KXHIGHTSAN": "KSAN", "KXHIGHTSATX": "KSAT", "KXHIGHTSDF": "KSDF",
              "KXHIGHTSEA": "KSEA", "KXHIGHTSFO": "KSFO", "KXHIGHTTTN": "KTTN", "KXHIGHMIA": "KMIA"}
TZ = {**{s: "America/New_York" for s in ["KATL", "KBOS", "KDCA", "KEWR", "KMIA", "KNYC", "KPHL", "KTTN", "KSDF"]},
      **{s: "America/Chicago" for s in ["KAUS", "KDFW", "KHOU", "KMDW", "KMSP", "KMSY", "KOKC", "KSAT"]},
      **{s: "America/Denver" for s in ["KDEN"]}, "KPHX": "America/Phoenix",
      **{s: "America/Los_Angeles" for s in ["KLAS", "KLAX", "KSAN", "KSEA", "KSFO"]}}
ap = argparse.ArgumentParser(); ap.add_argument('--dates', default='2026-12-21,2026-12-22')
ap.add_argument('--hours', default='6,10,14,17'); ap.add_argument('--out', default=str(REPO / 'data/diag_ws_l2_depth_2day.json'))
ap.add_argument('--samples-out', default=str(REPO / 'data/diag_ws_l2_depth_2day_samples.parquet'))
A = ap.parse_args()
DAYS = [dt.date.fromisoformat(x) for x in A.dates.split(',')]
HOURS = [int(x) for x in A.hours.split(',')]
ROOT = REPO / 'data/ws_l2_tape'
PLAN, WARM = WTO.plan_replay(ROOT, DAYS)

def meta(t):
    p = t.split('-'); return SERIES_STN.get(p[0]), (p[1] if len(p) > 1 else None)

books, valid = {}, {}
targets = []
for day in DAYS:
    SAME = WTO.same_day_tag(day)
    for tz in sorted(set(TZ.values())):
        for h in HOURS:
            ts = dt.datetime(day.year, day.month, day.day, h, 0, tzinfo=ZoneInfo(tz))
            targets.append((int(ts.timestamp()*1e9), tz, h, day, SAME))
targets.sort(); ti = 0
samples = []

def asks_for(t, side):
    b = books.get(t)
    if not b: return []
    opp = b['no'] if side == 'yes' else b['yes']
    lv = [(int(round((1.0-p)*100)), q) for p, q in opp.items() if q > 1e-9]; lv.sort(); return lv

def walk(lv, N):
    need, cost, filled = float(N), 0.0, 0.0
    for p, q in lv:
        take = min(q, need); cost += take*p; filled += take; need -= take
        if need <= 1e-9: break
    return filled, (cost/filled if filled > 0 else np.nan)

def snapshot(ts, tz, h, day, SAME):
    for t in list(books):
        stn, d = meta(t)
        if stn is None or TZ.get(stn) != tz or d != SAME or not valid.get(t, False): continue
        b = books[t]
        yb = [p for p, q in b['yes'].items() if q > 1e-9]; nb = [p for p, q in b['no'].items() if q > 1e-9]
        if not yb or not nb: continue
        bb = int(round(max(yb)*100)); ba = 100 - int(round(max(nb)*100))
        if ba <= bb: continue
        mid = (bb+ba)/2
        if not (20 <= mid <= 80): continue
        for side in ('yes', 'no'):
            lv = asks_for(t, side)
            if not lv: continue
            best = lv[0][0]
            row = dict(tape_date=day.isoformat(), ticker=t, station=stn, hour=h, side=side, best_c=best, spread_c=ba-bb, mid=mid,
                       tob_qty=lv[0][1], within1c_qty=sum(q for p, q in lv if p <= best+1),
                       within5c_qty=sum(q for p, q in lv if p <= best+5), total_depth=sum(q for _, q in lv))
            for N in (50, 100, 200, 250):
                f, v = walk(lv, N); row[f'fill_{N}'] = f; row[f'slip_{N}'] = (v-best) if f > 0 else np.nan
            samples.append(row)

integ = {d.isoformat(): dict(lines=0, by_type=collections.Counter(), seq_gaps=0, gap_detail=[], seq_resets_on_reconnect=0, first=None, last=None,
                            hours_with_events=set(), tickers=set(), snapshots=0, reconnect_resets=0) for d in DAYS}
last_seq = {}
for fd, line in WTO.iter_lines(PLAN):
    key = fd.isoformat() if isinstance(fd, dt.date) else str(fd)
    I = integ.get(key)
    try: o = json.loads(line)
    except Exception: continue
    ts = o.get('recv_ts_ns')
    while ti < len(targets) and targets[ti][0] <= ts:
        snapshot(*targets[ti]); ti += 1
    m = o.get('msg') or {}
    if I is not None:
        I['lines'] += 1
        if I['first'] is None: I['first'] = ts
        I['last'] = ts
        I['hours_with_events'].add(dt.datetime.fromtimestamp(ts/1e9, ET).hour)
    if o.get('dir') == 'out':
        if I is not None: I['by_type']['out:' + str(m.get('cmd'))] += 1
        continue
    typ = m.get('type')
    if I is not None: I['by_type'][str(typ)] += 1
    sid, seq = m.get('sid'), m.get('seq')
    if seq is not None and sid is not None:
        prev = last_seq.get(sid)
        if prev is not None and seq != prev + 1 and seq == 1 and I is not None:
            # per-sid seq restarts at 1 on every reconnect/resubscribe; not a data gap
            I['seq_resets_on_reconnect'] += 1
        elif prev is not None and seq != prev + 1 and I is not None:
            I['seq_gaps'] += 1
            if len(I['gap_detail']) < 20:
                I['gap_detail'].append(dict(sid=sid, expected=prev+1, got=seq, at=dt.datetime.fromtimestamp(ts/1e9, ET).isoformat(), type=typ))
        last_seq[sid] = seq
    mm = m.get('msg') or {}
    t = mm.get('market_ticker')
    if t and I is not None: I['tickers'].add(t)
    if typ == 'orderbook_snapshot':
        books[t] = {'yes': {float(p): float(q) for p, q in mm.get('yes_dollars_fp', []) or []},
                    'no': {float(p): float(q) for p, q in mm.get('no_dollars_fp', []) or []}}
        valid[t] = True
    elif typ == 'orderbook_delta':
        b = books.setdefault(t, {'yes': {}, 'no': {}})
        side = mm['side']; p = float(mm['price_dollars'])
        b[side][p] = b[side].get(p, 0.0) + float(mm['delta_fp'])
while ti < len(targets):
    snapshot(*targets[ti]); ti += 1

S = pd.DataFrame(samples); S.to_parquet(A.samples_out)
out = {'tape_days': [d.isoformat() for d in DAYS], 'integrity': {}, 'samples': len(S)}
for k, I in integ.items():
    f = lambda x: dt.datetime.fromtimestamp(x/1e9, ET).isoformat() if x else None
    bydate = collections.Counter(t.split('-')[1] for t in I['tickers'])
    out['integrity'][k] = dict(lines=I['lines'], by_type=dict(I['by_type']), seq_gaps=I['seq_gaps'], seq_resets_on_reconnect=I['seq_resets_on_reconnect'], gap_detail=I['gap_detail'],
        first_et=f(I['first']), last_et=f(I['last']), et_hours_with_events=sorted(I['hours_with_events']),
        n_et_hours_with_events=len(I['hours_with_events']), distinct_tickers=len(I['tickers']), tickers_by_market_date=dict(bydate))
Path(A.out).write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str))
