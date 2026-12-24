# Live CLOB liquidity audit for open international daily-temperature events.
import json, gzip, glob, re, math, statistics, collections, datetime
from zoneinfo import ZoneInfo
from polymarket_intl_stations import STATIONS, US
US_SLUG = {u.replace(' ', '-') for u in US}
snap = json.load(gzip.open(sorted(glob.glob('all_books_batch_*.json.gz'))[-1]))

def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs: return None
    i = (len(xs) - 1) * q; lo = math.floor(i); hi = math.ceil(i)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (i - lo), 4)

def pbooks(mk):
    toks = json.loads(mk['clobTokenIds']) if isinstance(mk['clobTokenIds'], str) else mk['clobTokenIds']
    yb = snap['books'].get(toks[0], {}).get('book') or {}
    nb = snap['books'].get(toks[1], {}).get('book') or {}
    ya = [(float(a['price']), float(a['size'])) for a in yb.get('asks', [])]
    ybids = [(float(b['price']), float(b['size'])) for b in yb.get('bids', [])]
    na = [(float(a['price']), float(a['size'])) for a in nb.get('asks', [])]
    nbids = [(float(b['price']), float(b['size'])) for b in nb.get('bids', [])]
    # merge complement of NO book: NO bid at q == YES ask at 1-q; NO ask at q == YES bid at 1-q
    asks = collections.defaultdict(float); bids = collections.defaultdict(float)
    for p, s in ya: asks[round(p, 4)] += s
    for p, s in nbids: asks[round(1 - p, 4)] += s
    for p, s in ybids: bids[round(p, 4)] += s
    for p, s in na: bids[round(1 - p, 4)] += s
    return sorted(bids.items(), reverse=True), sorted(asks.items())

def cost_to_buy(asks, usd):
    spent = 0.0; shares = 0.0
    for p, s in asks:
        lvl = p * s
        take = min(lvl, usd - spent)
        spent += take; shares += take / p
        if spent >= usd - 1e-9: break
    return spent, shares

rows = []
snap_t = datetime.datetime.fromisoformat(snap['start'])
for e in snap['events']:
    m = re.match(r'(highest|lowest)-temperature-in-(.+)-on-(november|december)-(\d+)-2026', e['slug'])
    kind, city, day = m.group(1), m.group(2).replace('-', ' '), int(m.group(4))
    city_key = city if city in STATIONS else m.group(2)
    is_us = m.group(2) in US_SLUG
    tz = STATIONS.get(city_key, STATIONS.get(m.group(2), (None, 'UTC')))[1]
    for mk in e['markets']:
        bids, asks = pbooks(mk)
        bid = bids[0][0] if bids else None; ask = asks[0][0] if asks else None
        mid = (bid + ask) / 2 if bid is not None and ask is not None else None
        r = {'event': e['slug'], 'kind': kind, 'city': city_key, 'us': is_us, 'day': day, 'bracket': mk['groupItemTitle'], 'bid': bid, 'ask': ask, 'mid': mid,
             'spread': (ask - bid) if mid is not None else None, 'tick': mk.get('orderPriceMinTickSize'),
             'bid_touch_ct': bids[0][1] if bids else 0, 'ask_touch_ct': asks[0][1] if asks else 0,
             'bid_touch_usd': bids[0][0] * bids[0][1] if bids else 0, 'ask_touch_usd': asks[0][0] * asks[0][1] if asks else 0,
             'ask_usd_1c_mid': sum(p * s for p, s in asks if mid is not None and p <= mid + 0.01 + 1e-9),
             'bid_usd_1c_mid': sum(p * s for p, s in bids if mid is not None and p >= mid - 0.01 - 1e-9),
             'ask_usd_2c_mid': sum(p * s for p, s in asks if mid is not None and p <= mid + 0.02 + 1e-9),
             'bid_usd_2c_mid': sum(p * s for p, s in bids if mid is not None and p >= mid - 0.02 - 1e-9),
             'ask_usd_2c_touch': sum(p * s for p, s in asks if ask is not None and p <= ask + 0.02 + 1e-9),
             'bid_usd_2c_touch': sum(p * s for p, s in bids if bid is not None and p >= bid - 0.02 - 1e-9),
             'fee': mk.get('feeSchedule'), 'vol': float(mk.get('volume') or 0)}
        # slippage to buy $100 / $500 of YES at asks, relative to mid and to touch
        for usd in (100, 500):
            spent, sh = cost_to_buy(asks, usd)
            r[f'buy{usd}_filled_usd'] = round(spent, 2)
            r[f'buy{usd}_vwap_minus_mid'] = round(spent / sh - mid, 4) if sh > 0 and mid is not None else None
        rows.append(r)

def summ(rs, label):
    two = [r for r in rs if r['spread'] is not None]
    con = [r for r in two if 0.10 <= r['mid'] <= 0.90]
    return {'label': label, 'events': len(set(r['event'] for r in rs)), 'brackets': len(rs), 'two_sided': len(two), 'contested': len(con),
        'median_spread_contested_c': round(100 * pct([r['spread'] for r in con], 0.5), 2) if con else None,
        'p75_spread_contested_c': round(100 * pct([r['spread'] for r in con], 0.75), 2) if con else None,
        'median_ask_touch_ct': pct([r['ask_touch_ct'] for r in con], 0.5), 'median_bid_touch_ct': pct([r['bid_touch_ct'] for r in con], 0.5),
        'median_ask_touch_usd': pct([r['ask_touch_usd'] for r in con], 0.5), 'median_bid_touch_usd': pct([r['bid_touch_usd'] for r in con], 0.5),
        'median_ask_usd_within_1c_mid': pct([r['ask_usd_1c_mid'] for r in con], 0.5), 'median_bid_usd_within_1c_mid': pct([r['bid_usd_1c_mid'] for r in con], 0.5),
        'median_ask_usd_within_2c_mid': pct([r['ask_usd_2c_mid'] for r in con], 0.5), 'median_bid_usd_within_2c_mid': pct([r['bid_usd_2c_mid'] for r in con], 0.5),
        'median_ask_usd_within_2c_touch': pct([r['ask_usd_2c_touch'] for r in con], 0.5), 'median_bid_usd_within_2c_touch': pct([r['bid_usd_2c_touch'] for r in con], 0.5),
        'median_buy100_vwap_minus_mid_c': round(100 * pct([r['buy100_vwap_minus_mid'] for r in con], 0.5), 2) if con else None,
        'median_buy500_vwap_minus_mid_c': round(100 * pct([r['buy500_vwap_minus_mid'] for r in con], 0.5), 2) if con else None,
        'share_contested_spread_le_2c': round(sum(r['spread'] <= 0.02 + 1e-9 for r in con) / len(con), 3) if con else None,
        'ticks': dict(collections.Counter(r['tick'] for r in rs))}

out = {'snapshot_start': snap['start'], 'snapshot_end': snap['end'], 'summary': [], 'by_city_high': {}, 'fees': dict(collections.Counter(json.dumps(r['fee'], sort_keys=True) for r in rows))}
for kind in ['highest', 'lowest']:
    for day in [24, 25, 26]:
        rs = [r for r in rows if r['kind'] == kind and r['day'] == day and not r['us']]
        if rs: out['summary'].append(summ(rs, f'intl {kind} Dec {day}'))
out['summary'].append(summ([r for r in rows if r['kind'] == 'highest' and not r['us']], 'intl highest all open'))
for c in sorted(set(r['city'] for r in rows if r['kind'] == 'highest' and not r['us'])):
    rs = [r for r in rows if r['kind'] == 'highest' and r['city'] == c]
    out['by_city_high'][c] = summ(rs, c)
# capacity: sum over contested brackets of USD within 2c of mid on ask side (cost to lift), per day
cap = {}
for day in [24, 25, 26]:
    con = [r for r in rows if r['kind'] == 'highest' and not r['us'] and r['day'] == day and r['mid'] is not None and 0.10 <= r['mid'] <= 0.90]
    cap[f'Dec{day}'] = {'contested_brackets': len(con), 'sum_ask_usd_within_2c_mid': round(sum(r['ask_usd_2c_mid'] for r in con)),
        'sum_bid_usd_within_2c_mid': round(sum(r['bid_usd_2c_mid'] for r in con)), 'sum_ask_touch_usd': round(sum(r['ask_touch_usd'] for r in con)),
        'sum_ask_usd_within_2c_touch': round(sum(r['ask_usd_2c_touch'] for r in con))}
out['capacity_high'] = cap
json.dump({'summary': out, 'rows': rows}, open('liquidity_intl.json', 'w'), indent=1)
for kind in ['highest', 'lowest']:
    for day in [24, 25, 26]:
        rs = [r for r in rows if r['kind'] == kind and r['day'] == day and r['us']]
        if rs: out['summary'].append(summ(rs, f'US poly {kind} Dec {day}'))
for s in out['summary']: print(json.dumps(s))
print('fees', out['fees']); print('capacity', json.dumps(cap))
for c, s in out['by_city_high'].items():
    print(c.ljust(16), 'con', s['contested'], 'spr', s['median_spread_contested_c'], 'askTouch$', s['median_ask_touch_usd'], 'ask2cMid$', s['median_ask_usd_within_2c_mid'], 'bid2cMid$', s['median_bid_usd_within_2c_mid'], 'buy100slip_c', s['median_buy100_vwap_minus_mid_c'])
