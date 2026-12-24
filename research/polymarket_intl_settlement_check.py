# Reconstruct Polymarket international settlement from free archives and compare with resolved brackets.
# METAR cities: max body/T-group temperature over routine (non-SPECI) reports on the station's local calendar day,
#   rounded half toward +infinity to whole deg C (rules text). Hong Kong: HKO Daily Extract absolute daily max, truncated to whole deg C.
import json, gzip, re, csv, os, math, collections, datetime
from zoneinfo import ZoneInfo
from polymarket_intl_stations import STATIONS
MON={m:i for i,m in enumerate(['january','february','march','april','may','june','july','august','september','october','november','december'],1)}

def bounds(title):
    t = title.replace('\u00b0C', '')
    nums = [int(x) for x in re.findall(r'(?<![0-9])-?[0-9]+', t)]
    if 'below' in t: return (-999, nums[0])
    if 'higher' in t or 'above' in t: return (nums[0], 999)
    return (nums[0], nums[-1])

def parse(stn):
    rows = []
    fn = f'metar/{stn}.csv'
    if not os.path.exists(fn): return rows
    with open(fn) as f:
        for r in csv.DictReader(f):
            raw = (r.get('metar') or '').strip()
            if not raw: continue
            ts = datetime.datetime.strptime(r['valid'], '%Y-%m-%d %H:%M').replace(tzinfo=datetime.timezone.utc)
            body = raw.split(' RMK ')[0]
            speci = raw.startswith('SPECI') or body.startswith('SPECI')
            t = None; src = None
            m = re.search(r'\bT([01])(\d{3})[01]\d{3}\b', raw)
            if m:
                t = int(m.group(2)) / 10 * (-1 if m.group(1) == '1' else 1); src = 'T'
            else:
                for tok in body.split():
                    mm = re.fullmatch(r'(M?\d{2})/(M?\d{2}|//|XX)?', tok)
                    if mm:
                        v = mm.group(1); t = -int(v[1:]) if v.startswith('M') else int(v); src = 'body'; break
            rows.append({'ts': ts, 'raw': raw, 'speci': speci, 't': t, 'src': src, 'lat': r.get('lat'), 'lon': r.get('lon')})
    return rows

def round_half_up(x):
    return int(math.floor(x + 0.5))

rows = json.load(open('catalog_rows.json'))
obs = {s: parse(s) for s, _ in set(STATIONS.values())}
coords = {}
for s, rr in obs.items():
    if rr: coords[s] = (float(rr[0]['lat']), float(rr[0]['lon']))
coords['HKO'] = (22.3019, 114.1742)

hko = {}
for mon, fn in [(11, 'hko_daily_202611.json'), (12, 'hko_daily_202612.json')]:
    d = json.load(open(fn))
    for md in d['stn']['data']:
        if md['month'] == mon:
            for r in md['dayData']:
                if r[0].strip().isdigit():
                    try: hko[(datetime.date(2026, mon, int(r[0])), 'highest')] = float(r[2])
                    except: pass
                    try: hko[(datetime.date(2026, mon, int(r[0])), 'lowest')] = float(r[4])
                    except: pass

out = []
for r in rows:
    if r['us'] or not r['closed'] or r['date'] < '2026-11-27' or r['date'] > '2026-12-23': continue
    if r['city'] not in STATIONS: continue
    stn, tz = STATIONS[r['city']]
    d = datetime.date.fromisoformat(r['date'])
    rec = dict(kind=r['kind'], city=r['city'], date=r['date'], station=stn, winner=r['winner'])
    if r['winner'] is None:
        rec['status'] = 'no_winner'; out.append(rec); continue
    lo, hi = bounds(r['winner'])
    if stn == 'HKO':
        v = hko.get((d, r['kind']))
        rec['recon_raw'] = v
        rec['recon'] = math.floor(v) if v is not None else None
        rec['n_obs'] = None
    else:
        vals = []; n_t = 0
        for o in obs.get(stn, []):
            if o['speci'] or o['t'] is None: continue
            if o['ts'].astimezone(ZoneInfo(tz)).date() == d:
                vals.append(o['t']); n_t += o['src'] == 'T'
        if vals:
            v = max(vals) if r['kind'] == 'highest' else min(vals)
            rec['recon_raw'] = v; rec['recon'] = round_half_up(v)
        else:
            rec['recon_raw'] = None; rec['recon'] = None
        rec['n_obs'] = len(vals); rec['n_tgroup'] = n_t
    rec['match'] = rec['recon'] is not None and lo <= rec['recon'] <= hi
    rec['bounds'] = [lo, hi]
    out.append(rec)
json.dump({'rows': out, 'coords': coords}, open('settlement_check.json', 'w'), indent=1)
for kind in ['highest', 'lowest']:
    rs = [x for x in out if x['kind'] == kind]
    print('\n###', kind, 'city-days', len(rs))
    by = collections.defaultdict(list)
    for x in rs: by[x['city']].append(x)
    tot = ok = 0
    for c, lst in sorted(by.items()):
        m = sum(1 for x in lst if x.get('match')); n = sum(1 for x in lst if x.get('recon') is not None)
        tot += len(lst); ok += m
        print(c.ljust(16), lst[0]['station'], f'{m}/{len(lst)}', 'recon_avail', n, 'median_obs', sorted(x['n_obs'] or 0 for x in lst)[len(lst)//2] if lst[0]['station'] != 'HKO' else '',
              'Tgrp', sum(x.get('n_tgroup') or 0 for x in lst),
              ' '.join(f"{x['date'][5:]}:{x['winner']}~{x.get('recon_raw')}" for x in lst if not x.get('match')))
    print('TOTAL', ok, '/', tot, round(ok / tot, 4) if tot else None)
print('coords', coords)
