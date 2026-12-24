import json, gzip, glob, re, math, statistics, collections
poly = json.load(gzip.open(sorted(glob.glob('poly_snapshot_*.json.gz'))[-1]))
kal = json.load(open('kalshi_tape_states_today.json'))
live = json.load(open('live_cross_venue.json'))

def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs: return None
    i = (len(xs) - 1) * q; lo = math.floor(i); hi = math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)

# ---------- Polymarket liquidity across all fetched US events ----------
def pbooks(m):
    toks = json.loads(m['clobTokenIds']) if isinstance(m['clobTokenIds'], str) else m['clobTokenIds']
    yb = poly['books'].get(toks[0], {}).get('book') or {}
    nb = poly['books'].get(toks[1], {}).get('book') or {}
    ya = sorted((float(a['price']), float(a['size'])) for a in yb.get('asks', []))
    ybids = sorted(((float(b['price']), float(b['size'])) for b in yb.get('bids', [])), reverse=True)
    na = sorted((float(a['price']), float(a['size'])) for a in nb.get('asks', []))
    nbids = sorted(((float(b['price']), float(b['size'])) for b in nb.get('bids', [])), reverse=True)
    yes_asks = sorted(ya + [(round(1 - p, 4), s) for p, s in nbids])
    yes_bids = sorted(ybids + [(round(1 - p, 4), s) for p, s in na], reverse=True)
    return yes_bids, yes_asks

def walk_notional(levels, n):
    got = 0.0
    for p, q in levels:
        got += min(q, n - got)
        if got >= n - 1e-9: break
    return got

poly_rows = []
for e in poly['events']:
    m = re.match(r'(highest|lowest)-temperature-in-(.+)-on-december-(\d+)-2026', e['slug'])
    kind, city, day = m.group(1), m.group(2), int(m.group(3))
    for mk in e['markets']:
        yb, ya = pbooks(mk)
        bid = yb[0][0] if yb else None; ask = ya[0][0] if ya else None
        mid = (bid + ask) / 2 if bid is not None and ask is not None else None
        poly_rows.append({'event': e['slug'], 'kind': kind, 'city': city, 'day': day, 'bracket': mk['groupItemTitle'],
            'bid': bid, 'ask': ask, 'mid': mid, 'spread': (ask - bid) if mid is not None else None,
            'depth_ask_50': walk_notional(ya, 50), 'depth_ask_100': walk_notional(ya, 100), 'depth_ask_250': walk_notional(ya, 250), 'depth_ask_500': walk_notional(ya, 500),
            'ask_usd_within_2c': sum(p * q for p, q in ya if ask is not None and p <= ask + 0.02 + 1e-9),
            'bid_usd_within_2c': sum((1 - p) * q for p, q in yb if bid is not None and p >= bid - 0.02 - 1e-9),
            'vol': float(mk.get('volume') or 0), 'tick': mk.get('orderPriceMinTickSize')})

def summarize(rows, label):
    contested = [r for r in rows if r['mid'] is not None and 0.10 <= r['mid'] <= 0.90]
    two = [r for r in rows if r['spread'] is not None]
    return {'label': label, 'n_brackets': len(rows), 'n_two_sided': len(two), 'n_contested_two_sided': len(contested),
            'median_spread_all_two_sided': pct([r['spread'] for r in two], 0.5),
            'median_spread_contested': pct([r['spread'] for r in contested], 0.5),
            'p75_spread_contested': pct([r['spread'] for r in contested], 0.75),
            'median_depth_ask_fill_100_contested': pct([r['depth_ask_100'] for r in contested], 0.5),
            'share_contested_fill_100': round(sum(r['depth_ask_100'] >= 100 for r in contested) / len(contested), 3) if contested else None,
            'share_contested_fill_500': round(sum(r['depth_ask_500'] >= 500 for r in contested) / len(contested), 3) if contested else None,
            'median_ask_usd_within_2c_contested': pct([r['ask_usd_within_2c'] for r in contested], 0.5),
            'median_bid_usd_within_2c_contested': pct([r['bid_usd_within_2c'] for r in contested], 0.5)}

poly_summary = []
for kind in ['highest', 'lowest']:
    for day in [24, 25, 26]:
        rows = [r for r in poly_rows if r['kind'] == kind and r['day'] == day]
        if rows: poly_summary.append(summarize(rows, f'poly {kind} Dec {day}'))

# event volumes
ev_vol = []
for e in poly['events']:
    m = re.match(r'(highest|lowest)-temperature-in-(.+)-on-december-(\d+)-2026', e['slug'])
    ev_vol.append({'event': e['slug'], 'kind': m.group(1), 'city': m.group(2), 'day': int(m.group(3)), 'volume': e.get('volume'), 'volume24hr': e.get('volume24hr'), 'liquidity': e.get('liquidity')})

# ---------- Kalshi liquidity from tape state at poly_mid, Dec 24 highs ----------
st = kal['states']['poly_mid']
kal_rows = []
for t, s in st.items():
    ev = t[:t.rfind('-')]
    if not ev.endswith('26DEC24'): continue
    yes = sorted(((float(p), q) for p, q in s['yes']), reverse=True)
    no = sorted(((float(p), q) for p, q in s['no']), reverse=True)
    ya = sorted((round(1 - p, 4), q) for p, q in no)
    bid = yes[0][0] if yes else None; ask = ya[0][0] if ya else None
    mid = (bid + ask) / 2 if bid is not None and ask is not None else None
    kal_rows.append({'ticker': t, 'event': ev, 'bid': bid, 'ask': ask, 'mid': mid, 'spread': (ask - bid) if mid is not None else None,
        'depth_ask_100': walk_notional(ya, 100), 'depth_ask_500': walk_notional(ya, 500),
        'ask_usd_within_2c': sum(p * q for p, q in ya if ask is not None and p <= ask + 0.02 + 1e-9),
        'bid_usd_within_2c': sum(p * q for p, q in yes if bid is not None and p >= bid - 0.02 - 1e-9)})
overlap_series = {'KXHIGHTATL','KXHIGHAUS','KXHIGHCHI','KXHIGHTDAL','KXHIGHDEN','KXHIGHTHOU','KXHIGHLAX','KXHIGHMIA','KXHIGHNY','KXHIGHTSFO','KXHIGHTSEA'}
kal_summary = [summarize(kal_rows, 'kalshi KXHIGH all 24 series Dec 24'),
               summarize([r for r in kal_rows if r['event'].split('-')[0] in overlap_series], 'kalshi KXHIGH 11 overlap cities Dec 24')]
# Kalshi traded contracts today so far per event from tape trades
kvol = collections.Counter()
for t, v in kal['trades'].items():
    ev = t[:t.rfind('-')]
    if ev.endswith('26DEC24'): kvol[ev] += sum(x[2] for x in v)

# ---------- cross venue discrepancy stats (exact-match brackets), across 3 capture times ----------
cross = []
for ev in live['events']:
    for b in ev['brackets']:
        if not b['exact_match']: continue
        c = b.get('cross', {})
        cross.append({'cap': ev['cap'], 'city': ev['city'], 'same_station': ev['poly_station'] == ev['kalshi_station'], 'ticker': b['kalshi_ticker'],
            'k_bid': b['kalshi_yes_bid'], 'k_ask': b['kalshi_yes_ask'], 'p_bid': b.get('poly_yes_bid'), 'p_ask': b.get('poly_yes_ask'),
            'k_mid': b['kalshi_mid'], 'p_mid': b.get('poly_mid'), 'dmid': b.get('mid_diff_poly_minus_kalshi'),
            'k_spread': b['kalshi_spread'], 'p_spread': b.get('poly_spread'),
            'net_poly_yes_kalshi_no': c.get('buy_poly_yes_kalshi_no', {}).get('net'), 'net_kalshi_yes_poly_no': c.get('buy_kalshi_yes_poly_no', {}).get('net'),
            'gross_poly_yes_kalshi_no': c.get('buy_poly_yes_kalshi_no', {}).get('gross'), 'gross_kalshi_yes_poly_no': c.get('buy_kalshi_yes_poly_no', {}).get('gross'),
            'net50_py_kn': c.get('buy_poly_yes_kalshi_no_50'), 'net50_ky_pn': c.get('buy_kalshi_yes_poly_no_50'),
            'net100_py_kn': c.get('buy_poly_yes_kalshi_no_100'), 'net100_ky_pn': c.get('buy_kalshi_yes_poly_no_100'),
            'k_depth100': b['kalshi_depth']['100']['buy_yes_vwap'], 'p_depth100': b['poly_depth']['100']['buy_yes_vwap'],
            'k_fill100': b['kalshi_depth']['100']['filled'], 'p_fill100': b['poly_depth']['100']['filled'],
            'k_fill500': b['kalshi_depth']['500']['filled'], 'p_fill500': b['poly_depth']['500']['filled']})

out = {'poly_liquidity': poly_summary, 'kalshi_liquidity': kal_summary, 'poly_event_volumes': ev_vol,
       'kalshi_tape_contracts_today_by_event': dict(kvol), 'cross': cross}
json.dump(out, open('liquidity_and_cross_summary.json', 'w'), indent=1)
for s in poly_summary + kal_summary: print(json.dumps(s))
print('--- poly event volumes')
for v in sorted(ev_vol, key=lambda v: (v['kind'], v['day'], v['city'])):
    print(v['kind'], v['day'], v['city'], 'vol', round(v['volume'] or 0), '24h', round(v['volume24hr'] or 0), 'liq', round(v['liquidity'] or 0))
print('--- kalshi tape contracts since 00:00 ET today', {k: round(v) for k, v in sorted(kvol.items())})
print('--- cross exact brackets')
for c in cross:
    print(c['cap'], c['city'].ljust(13), c['ticker'].split('-')[-1], 'same_stn' if c['same_station'] else 'DIFF_stn', 'K', c['k_bid'], c['k_ask'], 'P', c['p_bid'], c['p_ask'], 'dmid', c['dmid'],
          'netPYKN', c['net_poly_yes_kalshi_no'], 'netKYPN', c['net_kalshi_yes_poly_no'], 'net100', c['net100_py_kn'], c['net100_ky_pn'])

