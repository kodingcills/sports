import json, datetime, collections, sys
from zoneinfo import ZoneInfo
ET = ZoneInfo('America/New_York')
TAPE = '../../data/ws_l2_tape/2026-12-24/'
poly = json.load(__import__('gzip').open(sorted(__import__('glob').glob('all_books_batch_*.json.gz'))[-1]))
def iso_ns(s):
    return int(datetime.datetime.fromisoformat(s).timestamp() * 1e9)
snaps_ns = [iso_ns(poly['start']), iso_ns(poly['end'])]
# capture times: start, middle, end of poly snapshot + fixed local hours today
caps = {'poly_start': snaps_ns[0], 'poly_mid': (snaps_ns[0]+snaps_ns[1])//2, 'poly_end': snaps_ns[1]}
today = datetime.date(2026,12,24)
for h in [6, 10]:
    for tz, name in [(ET, 'ET')]:
        pass
caps = dict(sorted(caps.items(), key=lambda kv: kv[1]))
books = collections.defaultdict(lambda: {'yes': {}, 'no': {}})
seeded = set()
out = {}
trades = collections.defaultdict(list)  # ticker -> list of (ts_ns, price, count, taker_side)
cap_items = list(caps.items())
ci = 0
def dump_state():
    st = {}
    for t, b in books.items():
        if t in seeded:
            st[t] = {'yes': sorted(b['yes'].items()), 'no': sorted(b['no'].items())}
    return st
last_seq = None; gaps = 0
with open(TAPE + 'raw_events.jsonl') as f:
    for line in f:
        try:
            d = json.loads(line)
        except Exception:
            continue
        ts = d['recv_ts_ns']
        while ci < len(cap_items) and ts > cap_items[ci][1]:
            out[cap_items[ci][0]] = dump_state(); ci += 1
        m = d.get('msg') or {}
        typ = m.get('type')
        if m.get('sid') == 1 and 'seq' in m:
            if last_seq is not None and m['seq'] != last_seq + 1:
                gaps += 1
            last_seq = m['seq']
        if typ == 'orderbook_snapshot':
            mm = m['msg']; t = mm['market_ticker']
            b = {'yes': {}, 'no': {}}
            for side, key in [('yes','yes_dollars_fp'), ('no','no_dollars_fp')]:
                for p, q in (mm.get(key) or []):
                    b[side][round(float(p), 4)] = float(q)
            # older format fallback
            for side, key in [('yes','yes_dollars'), ('no','no_dollars')]:
                for p, q in (mm.get(key) or []):
                    b[side][round(float(p), 4)] = float(q)
            books[t] = b; seeded.add(t)
        elif typ == 'orderbook_delta':
            mm = m['msg']; t = mm['market_ticker']
            if t not in seeded: continue
            p = round(float(mm['price_dollars']), 4); dq = float(mm['delta_fp'])
            lv = books[t][mm['side']]
            nq = lv.get(p, 0.0) + dq
            if nq <= 1e-9: lv.pop(p, None)
            else: lv[p] = nq
        elif typ == 'trade':
            mm = m['msg']
            trades[mm['market_ticker']].append((ts, float(mm['yes_price_dollars']), float(mm['count_fp']), mm.get('taker_side')))
while ci < len(cap_items):
    out[cap_items[ci][0]] = dump_state(); ci += 1
json.dump({'caps': caps, 'states': out, 'gaps_sid1_today': gaps,
           'trades': {k: v for k, v in trades.items()},
           'tape_last_ts': ts}, open('kalshi_tape_states_1220.json', 'w'))
print('caps', {k: datetime.datetime.fromtimestamp(v/1e9, ET).isoformat() for k, v in caps.items()})
print('gaps', gaps, 'markets in end state', len(out['poly_end']), 'last tape ts', datetime.datetime.fromtimestamp(ts/1e9, ET))

