# Enumerate international daily temperature events: stations, rules, brackets, volumes.
import json, gzip, re, collections, datetime
from polymarket_intl_stations import STATIONS, US
MON={m:i for i,m in enumerate(['january','february','march','april','may','june','july','august','september','october','november','december'],1)}
ev = json.load(gzip.open('gamma_weather_events_fresh.json.gz'))
rows = []
for e in ev:
    m = re.match(r'(highest|lowest) temperature in (.+?) on ([a-z]+) (\d+)(?:,? (\d{4}))?\??$', e['title'].lower())
    if not m: continue
    kind, city = m.group(1), m.group(2)
    d = datetime.date(2026, MON[m.group(3)], int(m.group(4)))
    mk = e['markets']
    w = [x['groupItemTitle'] for x in mk if json.loads(x.get('outcomePrices') or '[null]')[0] in ('1', '1.0')]
    units = collections.Counter('C' if 'C' in (x['groupItemTitle'] or '') else 'F' for x in mk)
    desc = e.get('description') or ''
    src = ('AWC METAR routine' if 'aviationweather' in (e.get('resolutionSource') or '') else
           'HKO Daily Extract' if 'Hong Kong Observatory' in desc else
           'Wunderground' if 'wunderground' in desc.lower() else 'other')
    rows.append({'kind': kind, 'city': city, 'us': city in US, 'date': d.isoformat(), 'slug': e['slug'], 'closed': bool(e.get('closed')),
        'volume': float(e.get('volume') or 0), 'volume24hr': float(e.get('volume24hr') or 0), 'liquidity': float(e.get('liquidity') or 0),
        'n_brackets': len(mk), 'unit': units.most_common(1)[0][0], 'winner': w[0] if w else None, 'n_winners': len(w),
        'brackets': [x['groupItemTitle'] for x in mk], 'source': src, 'resolutionSource': e.get('resolutionSource'),
        'fee': mk[0].get('feeSchedule'), 'tick': mk[0].get('orderPriceMinTickSize'), 'negRisk': e.get('negRisk'),
        'closedTime': e.get('closedTime'), 'startDate': e.get('startDate'), 'rewards': (mk[0].get('rewardsMaxSpread'), mk[0].get('rewardsMinSize'))})
json.dump(rows, open('catalog_rows.json', 'w'), indent=0)
intl_high = [r for r in rows if r['kind'] == 'highest' and not r['us']]
print('intl high events', len(intl_high), 'cities', len(set(r['city'] for r in intl_high)))
print('units', collections.Counter(r['unit'] for r in intl_high))
print('brackets', collections.Counter(r['n_brackets'] for r in intl_high))
print('fees', collections.Counter(json.dumps(r['fee'], sort_keys=True) for r in rows if not r['us']))
print('ticks', collections.Counter(r['tick'] for r in rows if not r['us']))
print('sources by era', collections.Counter((r['date'][:7], r['source']) for r in intl_high))
# daily totals
bydate = collections.defaultdict(lambda: [0, 0.0, 0, 0.0])
for r in rows:
    if r['us']: continue
    i = 0 if r['kind'] == 'highest' else 2
    bydate[r['date']][i] += 1; bydate[r['date']][i+1] += r['volume']
for d in sorted(bydate):
    v = bydate[d]; print(d, 'high events', v[0], 'high vol', round(v[1]), 'low events', v[2], 'low vol', round(v[3]))
# per city settled volumes
print('\nCITY TABLE')
for city in sorted(set(r['city'] for r in intl_high)):
    rs = [r for r in intl_high if r['city'] == city]
    dec = [r for r in rs if r['closed'] and r['date'] >= '2026-11-27' and r['date'] <= '2026-12-23']
    vols = sorted(r['volume'] for r in dec)
    st = STATIONS.get(city, ('?', '?'))
    apr = [r for r in rs if r['date'] < '2026-05']
    srcs = collections.Counter(r['source'] for r in dec)
    print(city.ljust(16), st[0], st[1].ljust(28), 'settled', len(dec), 'first', min(r['date'] for r in rs), 'median', round(vols[len(vols)//2]) if vols else None,
          'mean', round(sum(vols)/len(vols)) if vols else None, 'min', round(vols[0]) if vols else None, 'max', round(vols[-1]) if vols else None,
          'apr_median', round(sorted(r['volume'] for r in apr)[len(apr)//2]) if apr else None, dict(srcs),
          'brackets', rs[-1]['brackets'][0], '|', rs[-1]['brackets'][1], '|', rs[-1]['brackets'][-1], 'winners_ne1', sum(1 for r in dec if r['n_winners'] != 1))
