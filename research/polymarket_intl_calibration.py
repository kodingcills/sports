# Historical calibration of Polymarket international daily-high prices vs settled outcomes, with US Polymarket highs as benchmark.
import json, gzip, re, math, collections, datetime, random
from zoneinfo import ZoneInfo
from polymarket_intl_stations import STATIONS, US, US_TZ
UTC = datetime.timezone.utc
hist = json.load(gzip.open('intl_price_history.json.gz'))
settle = {(x['city'], x['date']): x for x in json.load(open('settlement_check.json'))['rows'] if x['kind'] == 'highest'}

def bounds(title):
    t = title.replace('\u00b0C', '').replace('\u00b0F', '')
    nums = [int(x) for x in re.findall(r'(?<![0-9])-?[0-9]+', t)]
    if 'below' in t: return (-999, nums[0])
    if 'higher' in t or 'above' in t: return (nums[0], 999)
    return (nums[0], nums[-1])

by_event = collections.defaultdict(list)
for tok, v in hist.items():
    by_event[v['event']].append(v)

def price_asof(h, ts):
    best = None
    for x in h:
        if x['timestamp'] <= ts: best = x
        else: break
    return best

SNAPS = [('prev18', -1, 18), ('00', 0, 0), ('06', 0, 6), ('10', 0, 10), ('12', 0, 12), ('14', 0, 14)]
rows = []
stale_flags = {}
for slug, lst in by_event.items():
    m = re.match(r'highest-temperature-in-(.+)-on-(november|december)-(\d+)-2026$', slug)
    city = m.group(1).replace('-', ' ')
    day = int(m.group(3)); mon = 11 if m.group(2) == 'november' else 12
    d = datetime.date(2026, mon, day)
    us = city in US
    tz = US_TZ[city] if us else STATIONS[city][1]
    winners = [v for v in lst if v['winner']]
    if len(winners) != 1: continue
    br = []
    for v in lst:
        lo, hi = bounds(v['title'])
        br.append({'title': v['title'], 'lo': lo, 'hi': hi, 'win': v['winner'], 'h': sorted(v['history'], key=lambda x: x['timestamp'])})
    br.sort(key=lambda b: b['lo'])
    widx = [i for i, b in enumerate(br) if b['win']][0]
    for name, dd, hh in SNAPS:
        tloc = datetime.datetime.combine(d + datetime.timedelta(days=dd), datetime.time(hh, 0), tzinfo=ZoneInfo(tz))
        ts = tloc.timestamp()
        got = [price_asof(b['h'], ts) for b in br]
        if any(g is None for g in got): continue
        ps = [g['price'] for g in got]
        age_h = max((ts - g['timestamp']) / 3600 for g in got)
        stale_nondead = any((ts - g['timestamp']) / 3600 > 3 and g['price'] > 0.02 for g in got)
        if stale_nondead: stale_flags[slug, name] = True
        s = sum(ps)
        if s <= 0: continue
        pn = [p / s for p in ps]
        top = max(range(len(pn)), key=lambda i: pn[i])
        # expected value index
        rows.append({'stale_nondead': stale_flags.get((slug, name), False), 'event': slug, 'city': city, 'us': us, 'date': d.isoformat(), 'snap': name, 'sum_raw': s, 'max_age_h': age_h,
            'p': pn, 'win_idx': widx, 'top_idx': top, 'n': len(br),
            'brier': sum((p - (1 if b['win'] else 0)) ** 2 for p, b in zip(pn, br)),
            'logloss': -math.log(max(1e-4, pn[widx])), 'top_hit': top == widx, 'top_prob': pn[top],
            'p_win': pn[widx], 'recon_match': None if us else settle.get((city, d.isoformat()), {}).get('match')})

def mean(xs): return sum(xs) / len(xs) if xs else None
def boot_ci(vals_by_date, B=2000, seed=7):
    rng = random.Random(seed); dates = list(vals_by_date)
    ms = []
    for _ in range(B):
        samp = [vals_by_date[rng.choice(dates)] for _ in dates]
        flat = [x for v in samp for x in v]
        ms.append(mean(flat))
    ms.sort(); return round(ms[int(0.025 * B)], 4), round(ms[int(0.975 * B)], 4)

summary = {}
for grp, cond in [('intl', lambda r: not r['us']), ('us', lambda r: r['us'])]:
    for snap, _, _ in SNAPS:
        rs = [r for r in rows if cond(r) and r['snap'] == snap]
        if not rs: continue
        bd = collections.defaultdict(list)
        for r in rs: bd[r['date']].append(r['logloss'])
        summary[f'{grp}_{snap}'] = {'n_events': len(rs), 'n_dates': len(bd), 'dates': [min(bd), max(bd)],
            'logloss': round(mean([r['logloss'] for r in rs]), 4), 'logloss_ci95_dateboot': boot_ci(bd),
            'brier': round(mean([r['brier'] for r in rs]), 4), 'top_hit': round(mean([r['top_hit'] for r in rs]), 4),
            'top_prob': round(mean([r['top_prob'] for r in rs]), 4),
            'mean_sum_raw': round(mean([r['sum_raw'] for r in rs]), 4),
            'n_stale_nondead': sum(r['stale_nondead'] for r in rs)}
# reliability by bracket probability bin
rel = {}
for grp, cond in [('intl', lambda r: not r['us']), ('us', lambda r: r['us'])]:
    for snap in ['prev18', '06', '10']:
        bins = collections.defaultdict(lambda: [0, 0.0, 0])
        for r in rows:
            if not cond(r) or r['snap'] != snap: continue
            for i, p in enumerate(r['p']):
                k = min(int(p * 10), 9)
                bins[k][0] += 1; bins[k][1] += p; bins[k][2] += (i == r['win_idx'])
        rel[f'{grp}_{snap}'] = {f'{k/10:.1f}-{(k+1)/10:.1f}': {'n': v[0], 'mean_p': round(v[1] / v[0], 4), 'hit_rate': round(v[2] / v[0], 4)} for k, v in sorted(bins.items())}
# favorite-longshot on modal bracket and tails
fav = {}
for grp, cond in [('intl', lambda r: not r['us']), ('us', lambda r: r['us'])]:
    for snap in ['prev18', '06', '10']:
        rs = [r for r in rows if cond(r) and r['snap'] == snap]
        modal = [(r['top_prob'], r['top_hit']) for r in rs]
        cheap = [(p, i == r['win_idx']) for r in rs for i, p in enumerate(r['p']) if p < 0.05]
        mid = [(p, i == r['win_idx']) for r in rs for i, p in enumerate(r['p']) if 0.05 <= p < 0.20]
        fav[f'{grp}_{snap}'] = {'modal_mean_p': round(mean([a for a, _ in modal]), 4), 'modal_hit': round(mean([b for _, b in modal]), 4),
            'p_lt_5c_n': len(cheap), 'p_lt_5c_mean_p': round(mean([a for a, _ in cheap]), 4), 'p_lt_5c_hit': round(mean([b for _, b in cheap]), 4),
            'p_5_20c_n': len(mid), 'p_5_20c_mean_p': round(mean([a for a, _ in mid]), 4), 'p_5_20c_hit': round(mean([b for _, b in mid]), 4)}
# by city intl at 06 and 10
bycity = {}
for c in sorted(set(r['city'] for r in rows if not r['us'])):
    bycity[c] = {}
    for snap in ['06', '10']:
        rs = [r for r in rows if r['city'] == c and r['snap'] == snap]
        bycity[c][snap] = {'n': len(rs), 'logloss': round(mean([r['logloss'] for r in rs]), 4) if rs else None,
                           'brier': round(mean([r['brier'] for r in rs]), 4) if rs else None, 'top_hit': round(mean([r['top_hit'] for r in rs]), 4) if rs else None}
# uniform baseline over 11 brackets
summary['uniform_11_logloss'] = round(math.log(11), 4)
json.dump({'summary': summary, 'reliability': rel, 'favorite_longshot': fav, 'by_city': bycity, 'rows': rows}, open('calibration_intl.json', 'w'), indent=1)
for k, v in summary.items(): print(k, json.dumps(v))
for k, v in fav.items(): print('FL', k, json.dumps(v))
for k, v in rel.items(): print('REL', k, json.dumps(v))
for c, v in bycity.items(): print('CITY', c.ljust(16), json.dumps(v))
