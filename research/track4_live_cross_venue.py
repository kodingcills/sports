import json, gzip, glob, re, math, statistics, collections

poly = json.load(gzip.open(sorted(glob.glob('poly_snapshot_*.json.gz'))[-1]))
kal = json.load(open('kalshi_tape_states_today.json'))

CITY = {  # poly city slug -> (poly city name, kalshi series, poly station, kalshi station)
 'atlanta': ('KXHIGHTATL', 'KATL', 'KATL'), 'austin': ('KXHIGHAUS', 'KAUS', 'KAUS'), 'chicago': ('KXHIGHCHI', 'KORD', 'KMDW'),
 'dallas': ('KXHIGHTDAL', 'KDAL', 'KDFW'), 'denver': ('KXHIGHDEN', 'KDEN', 'KDEN'), 'houston': ('KXHIGHTHOU', 'KHOU', 'KHOU'),
 'los-angeles': ('KXHIGHLAX', 'KLAX', 'KLAX'), 'miami': ('KXHIGHMIA', 'KMIA', 'KMIA'), 'nyc': ('KXHIGHNY', 'KLGA', 'KNYC'),
 'san-francisco': ('KXHIGHTSFO', 'KSFO', 'KSFO'), 'seattle': ('KXHIGHTSEA', 'KSEA', 'KSEA')}

def kfee(p):  # per contract, Kalshi taker, rounded up to cent (per-contract equivalent)
    return math.ceil(round(0.07 * p * (1 - p) * 100.0, 9)) / 100.0
def pfee(p):
    return 0.01 * p * (1 - p)

def bounds(title):
    t = title.replace('\u00b0F', '')
    nums = [int(x) for x in re.findall(r'(?<![0-9])-?[0-9]+', t)]
    if 'below' in t: return (-999, nums[0])
    if 'higher' in t or 'above' in t: return (nums[0], 999)
    return (nums[0], nums[-1])

def kalshi_interval(ticker, ev_tickers):
    suf = ticker.split('-')[-1]
    if suf.startswith('B'):
        c = float(suf[1:]); return (int(round(c - 0.5)), int(round(c + 0.5)))
    x = int(suf[1:])
    ts = sorted(int(t.split('-')[-1][1:]) for t in ev_tickers if t.split('-')[-1].startswith('T'))
    return (-999, x - 1) if x == ts[0] else (x + 1, 999)

def poly_books(m):
    toks = json.loads(m['clobTokenIds']) if isinstance(m['clobTokenIds'], str) else m['clobTokenIds']
    yb = poly['books'].get(toks[0], {}).get('book') or {}
    nb = poly['books'].get(toks[1], {}).get('book') or {}
    ya = sorted((float(a['price']), float(a['size'])) for a in yb.get('asks', []))
    ybids = sorted(((float(b['price']), float(b['size'])) for b in yb.get('bids', [])), reverse=True)
    na = sorted((float(a['price']), float(a['size'])) for a in nb.get('asks', []))
    nbids = sorted(((float(b['price']), float(b['size'])) for b in nb.get('bids', [])), reverse=True)
    # merge complement: buy YES = min(YES asks, 1 - NO bids); sell YES = max(YES bids, 1 - NO asks)
    yes_asks = sorted(ya + [(round(1 - p, 4), s) for p, s in nbids])
    yes_bids = sorted(ybids + [(round(1 - p, 4), s) for p, s in na], reverse=True)
    no_asks = sorted(na + [(round(1 - p, 4), s) for p, s in ybids])
    return yes_bids, yes_asks, no_asks

def kalshi_books(state):
    yes = sorted(((float(p), q) for p, q in state['yes']), reverse=True)
    no = sorted(((float(p), q) for p, q in state['no']), reverse=True)
    yes_asks = sorted((round(1 - p, 4), q) for p, q in no)
    no_asks = sorted((round(1 - p, 4), q) for p, q in yes)
    return yes, yes_asks, no_asks

def walk(levels, n):
    got = 0.0; cost = 0.0
    for p, q in levels:
        take = min(q, n - got)
        got += take; cost += take * p
        if got >= n - 1e-9: break
    return (cost / got if got > 0 else None), got

def depth_within(levels, best, cents):
    if best is None: return 0.0
    return sum(q for p, q in levels if p <= best + cents + 1e-9)

SIZES = [50, 100, 250, 500]
results = {'snapshot': {'poly_start': poly['start'], 'poly_end': poly['end']}, 'events': []}
for cap in ['poly_start', 'poly_mid', 'poly_end']:
    state = kal['states'][cap]
    for e in poly['events']:
        m = re.match(r'(highest|lowest)-temperature-in-(.+)-on-december-(\d+)-2026', e['slug'])
        kind, cityslug, day = m.group(1), m.group(2), int(m.group(3))
        if kind != 'highest' or day != 24 or cityslug not in CITY:
            continue
        kser = CITY[cityslug][0]
        kev = f'{kser}-26DEC24'
        ktick = sorted(t for t in state if t.startswith(kev + '-'))
        if not ktick:
            continue
        # polymarket brackets
        pb = []
        for mk in e['markets']:
            lo, hi = bounds(mk['groupItemTitle'])
            yb, ya, na = poly_books(mk)
            pb.append({'title': mk['groupItemTitle'], 'lo': lo, 'hi': hi, 'yb': yb, 'ya': ya, 'na': na,
                       'vol': float(mk.get('volume') or 0), 'tick': mk.get('orderPriceMinTickSize')})
        # polymarket ladder consistency
        sum_ask_all = sum(b['ya'][0][0] for b in pb if b['ya'])
        sum_bid_all = sum(b['yb'][0][0] for b in pb if b['yb'])
        ev_row = {'cap': cap, 'city': cityslug, 'poly_event': e['slug'], 'kalshi_event': kev, 'poly_station': CITY[cityslug][1],
                  'kalshi_station': CITY[cityslug][2], 'poly_event_volume': e.get('volume'), 'poly_event_volume24hr': e.get('volume24hr'),
                  'poly_sum_best_asks_all_brackets': round(sum_ask_all, 4), 'poly_sum_best_bids_all_brackets': round(sum_bid_all, 4),
                  'brackets': []}
        ks_sum_ask = 0; ks_sum_bid = 0
        for kt in ktick:
            klo, khi = kalshi_interval(kt, ktick)
            kb, ka, kna = kalshi_books(state[kt])
            if ka: ks_sum_ask += ka[0][0]
            if kb: ks_sum_bid += kb[0][0]
            inside = [b for b in pb if b['lo'] >= klo and b['hi'] <= khi]
            exact = len(inside) == 1 and inside[0]['lo'] == klo and inside[0]['hi'] == khi
            # synthetic poly bracket: buy YES on set = buy YES each inside; buy NO on set = buy NO on each inside... for union, NO on union = all inside resolve NO -> not a single instrument.
            row = {'kalshi_ticker': kt, 'kalshi_interval': [klo, khi], 'n_poly_brackets_inside': len(inside), 'exact_match': exact,
                   'poly_titles_inside': [b['title'] for b in inside]}
            k_bid = kb[0][0] if kb else None; k_ask = ka[0][0] if ka else None
            row['kalshi_yes_bid'] = k_bid; row['kalshi_yes_ask'] = k_ask
            row['kalshi_spread'] = round(k_ask - k_bid, 4) if (k_bid is not None and k_ask is not None) else None
            row['kalshi_mid'] = round((k_ask + k_bid) / 2, 4) if (k_bid is not None and k_ask is not None) else None
            row['kalshi_depth'] = {str(n): {'buy_yes_vwap': walk(ka, n)[0], 'filled': walk(ka, n)[1], 'buy_no_vwap': walk(kna, n)[0], 'filled_no': walk(kna, n)[1]} for n in SIZES}
            row['kalshi_ask_qty_within_2c'] = depth_within(ka, k_ask, 0.02)
            row['kalshi_bid_qty_top'] = kb[0][1] if kb else 0
            row['kalshi_ask_qty_top'] = ka[0][1] if ka else 0
            if exact:
                b = inside[0]
                p_bid = b['yb'][0][0] if b['yb'] else None; p_ask = b['ya'][0][0] if b['ya'] else None
                p_no_ask = b['na'][0][0] if b['na'] else None
                k_no_ask = kna[0][0] if kna else None
                row['poly_yes_bid'] = p_bid; row['poly_yes_ask'] = p_ask
                row['poly_spread'] = round(p_ask - p_bid, 4) if (p_bid is not None and p_ask is not None) else None
                row['poly_mid'] = round((p_ask + p_bid) / 2, 4) if (p_bid is not None and p_ask is not None) else None
                row['poly_depth'] = {str(n): {'buy_yes_vwap': walk(b['ya'], n)[0], 'filled': walk(b['ya'], n)[1], 'buy_no_vwap': walk(b['na'], n)[0], 'filled_no': walk(b['na'], n)[1]} for n in SIZES}
                row['poly_ask_qty_within_2c'] = depth_within(b['ya'], p_ask, 0.02)
                row['poly_bid_qty_top'] = b['yb'][0][1] if b['yb'] else 0
                row['poly_ask_qty_top'] = b['ya'][0][1] if b['ya'] else 0
                row['poly_bracket_volume'] = b['vol']
                # cross-venue: buy YES on one venue + NO on the other
                arbs = {}
                if p_ask is not None and k_no_ask is not None:
                    g = 1 - (p_ask + k_no_ask); arbs['buy_poly_yes_kalshi_no'] = {'gross': round(g, 4), 'net': round(g - pfee(p_ask) - kfee(k_no_ask), 4)}
                if k_ask is not None and p_no_ask is not None:
                    g = 1 - (k_ask + p_no_ask); arbs['buy_kalshi_yes_poly_no'] = {'gross': round(g, 4), 'net': round(g - kfee(k_ask) - pfee(p_no_ask), 4)}
                # depth-aware net at 50/100
                for n in [50, 100]:
                    py, fy = walk(b['ya'], n); kn, fkn = walk(kna, n)
                    if py is not None and kn is not None and fy >= n and fkn >= n:
                        arbs[f'buy_poly_yes_kalshi_no_{n}'] = round(1 - py - kn - pfee(py) - kfee(kn), 4)
                    ky, fky = walk(ka, n); pn, fpn = walk(b['na'], n)
                    if ky is not None and pn is not None and fky >= n and fpn >= n:
                        arbs[f'buy_kalshi_yes_poly_no_{n}'] = round(1 - ky - pn - kfee(ky) - pfee(pn), 4)
                row['cross'] = arbs
                if row['poly_mid'] is not None and row['kalshi_mid'] is not None:
                    row['mid_diff_poly_minus_kalshi'] = round(row['poly_mid'] - row['kalshi_mid'], 4)
            elif inside:
                # union: synthetic YES cost on poly = sum of asks of inside brackets
                if all(b['ya'] for b in inside):
                    p_ask_u = sum(b['ya'][0][0] for b in inside)
                    row['poly_union_yes_ask'] = round(p_ask_u, 4)
                if all(b['yb'] for b in inside):
                    row['poly_union_yes_bid'] = round(sum(b['yb'][0][0] for b in inside), 4)
                if 'poly_union_yes_ask' in row and 'poly_union_yes_bid' in row:
                    row['poly_mid'] = round((row['poly_union_yes_ask'] + row['poly_union_yes_bid']) / 2, 4)
                    if row['kalshi_mid'] is not None:
                        row['mid_diff_poly_minus_kalshi'] = round(row['poly_mid'] - row['kalshi_mid'], 4)
                # union NO on poly: buying NO on every inside bracket pays (k-1) if none hits + k if... not equivalent; skip
            ev_row['brackets'].append(row)
        ev_row['kalshi_sum_best_asks'] = round(ks_sum_ask, 4); ev_row['kalshi_sum_best_bids'] = round(ks_sum_bid, 4)
        results['events'].append(ev_row)

json.dump(results, open('live_cross_venue.json', 'w'), indent=1)

# print summary for poly_mid
for ev_row in results['events']:
    if ev_row['cap'] != 'poly_mid': continue
    print('==', ev_row['city'], ev_row['kalshi_event'], 'poly', ev_row['poly_station'], 'kalshi', ev_row['kalshi_station'],
          '| poly sum asks', ev_row['poly_sum_best_asks_all_brackets'], 'bids', ev_row['poly_sum_best_bids_all_brackets'],
          '| kalshi sum asks', ev_row['kalshi_sum_best_asks'], 'bids', ev_row['kalshi_sum_best_bids'], '| poly vol', round(ev_row['poly_event_volume'] or 0))
    for r in ev_row['brackets']:
        if r['exact_match']:
            c = r['cross']
            print('   ', r['kalshi_ticker'].ljust(26), r['poly_titles_inside'][0].ljust(16),
                  'K', r['kalshi_yes_bid'], r['kalshi_yes_ask'], 'P', r.get('poly_yes_bid'), r.get('poly_yes_ask'),
                  'dmid', r.get('mid_diff_poly_minus_kalshi'),
                  '| P>K', c.get('buy_poly_yes_kalshi_no', {}).get('net'), 'K>P', c.get('buy_kalshi_yes_poly_no', {}).get('net'),
                  '| depth100 K', r['kalshi_depth']['100']['buy_yes_vwap'], 'P', r['poly_depth']['100']['buy_yes_vwap'])
        else:
            print('   ', r['kalshi_ticker'].ljust(26), 'UNION', r['poly_titles_inside'], 'K mid', r['kalshi_mid'], 'P union mid', r.get('poly_mid'), 'dmid', r.get('mid_diff_poly_minus_kalshi'))

