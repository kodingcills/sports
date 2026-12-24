# Kalshi KXHIGH liquidity at the same moment as the Polymarket batch snapshot, from the local WS L2 tape (no Kalshi REST).
import json, math, collections
def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs: return None
    i = (len(xs) - 1) * q; lo = math.floor(i); hi = math.ceil(i)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (i - lo), 4)
def cost_to_buy(asks, usd):
    spent = 0.0; sh = 0.0
    for p, q in asks:
        take = min(p * q, usd - spent); spent += take; sh += take / p
        if spent >= usd - 1e-9: break
    return spent, sh
d = json.load(open('kalshi_tape_states_1220.json'))
st = d['states']['poly_mid']
rows = []
for t, s in st.items():
    if '-26DEC2' not in t: continue
    day = int(t.split('-')[1][-2:])
    if day not in (24, 25): continue
    yes = sorted(((float(p), q) for p, q in s['yes']), reverse=True)
    no = sorted(((float(p), q) for p, q in s['no']), reverse=True)
    asks = sorted((round(1 - p, 4), q) for p, q in no)
    bids = yes
    bid = bids[0][0] if bids else None; ask = asks[0][0] if asks else None
    mid = (bid + ask) / 2 if bid is not None and ask is not None else None
    r = {'ticker': t, 'series': t.split('-')[0], 'day': day, 'bid': bid, 'ask': ask, 'mid': mid, 'spread': (ask - bid) if mid is not None else None,
         'ask_touch_ct': asks[0][1] if asks else 0, 'bid_touch_ct': bids[0][1] if bids else 0,
         'ask_touch_usd': asks[0][0] * asks[0][1] if asks else 0, 'bid_touch_usd': bids[0][0] * bids[0][1] if bids else 0,
         'ask_usd_2c_mid': sum(p * q for p, q in asks if mid is not None and p <= mid + 0.02 + 1e-9),
         'bid_usd_2c_mid': sum(p * q for p, q in bids if mid is not None and p >= mid - 0.02 - 1e-9),
         'ask_usd_2c_touch': sum(p * q for p, q in asks if ask is not None and p <= ask + 0.02 + 1e-9),
         'bid_usd_2c_touch': sum(p * q for p, q in bids if bid is not None and p >= bid - 0.02 - 1e-9)}
    for usd in (100, 500):
        spent, sh = cost_to_buy(asks, usd)
        r[f'buy{usd}_vwap_minus_mid'] = round(spent / sh - mid, 4) if sh > 0 and mid is not None else None
        r[f'buy{usd}_filled'] = round(spent, 2)
    rows.append(r)
out = {}
for day in (24, 25):
    rs = [r for r in rows if r['day'] == day]
    two = [r for r in rs if r['spread'] is not None]
    con = [r for r in two if 0.10 <= r['mid'] <= 0.90]
    out[f'kalshi_Dec{day}'] = {'series': len(set(r['series'] for r in rs)), 'brackets': len(rs), 'two_sided': len(two), 'contested': len(con),
        'median_spread_contested_c': round(100 * pct([r['spread'] for r in con], 0.5), 2),
        'median_ask_touch_ct': pct([r['ask_touch_ct'] for r in con], 0.5), 'median_ask_touch_usd': pct([r['ask_touch_usd'] for r in con], 0.5),
        'median_bid_touch_usd': pct([r['bid_touch_usd'] for r in con], 0.5),
        'median_ask_usd_within_2c_mid': pct([r['ask_usd_2c_mid'] for r in con], 0.5), 'median_bid_usd_within_2c_mid': pct([r['bid_usd_2c_mid'] for r in con], 0.5),
        'median_ask_usd_within_2c_touch': pct([r['ask_usd_2c_touch'] for r in con], 0.5),
        'median_buy100_vwap_minus_mid_c': round(100 * pct([r['buy100_vwap_minus_mid'] for r in con], 0.5), 2),
        'median_buy500_vwap_minus_mid_c': round(100 * pct([r['buy500_vwap_minus_mid'] for r in con], 0.5), 2),
        'share_contested_spread_le_2c': round(sum(r['spread'] <= 0.02 + 1e-9 for r in con) / len(con), 3),
        'sum_ask_usd_within_2c_mid': round(sum(r['ask_usd_2c_mid'] for r in con)), 'sum_ask_usd_within_2c_touch': round(sum(r['ask_usd_2c_touch'] for r in con)),
        'sum_ask_touch_usd': round(sum(r['ask_touch_usd'] for r in con))}
    print(day, json.dumps(out[f'kalshi_Dec{day}']))
json.dump(out, open('kalshi_tape_liquidity_1220.json', 'w'), indent=1)
