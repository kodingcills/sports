import json, gzip, re, csv, datetime, collections, math
from zoneinfo import ZoneInfo
from decimal import Decimal, ROUND_HALF_UP

TZ = {'KLGA':'America/New_York','KNYC':'America/New_York','KMIA':'America/New_York','KATL':'America/New_York',
      'KORD':'America/Chicago','KMDW':'America/Chicago','KAUS':'America/Chicago','KHOU':'America/Chicago','KDAL':'America/Chicago','KDFW':'America/Chicago',
      'KDEN':'America/Denver','KLAX':'America/Los_Angeles','KSEA':'America/Los_Angeles','KSFO':'America/Los_Angeles'}
CITY = {  # poly city -> (poly station, kalshi series, kalshi station)
 'nyc': ('KLGA','KXHIGHNY','KNYC'), 'chicago': ('KORD','KXHIGHCHI','KMDW'), 'miami': ('KMIA','KXHIGHMIA','KMIA'),
 'los angeles': ('KLAX','KXHIGHLAX','KLAX'), 'austin': ('KAUS','KXHIGHAUS','KAUS'), 'denver': ('KDEN','KXHIGHDEN','KDEN'),
 'houston': ('KHOU','KXHIGHTHOU','KHOU'), 'atlanta': ('KATL','KXHIGHTATL','KATL'), 'dallas': ('KDAL','KXHIGHTDAL','KDFW'),
 'seattle': ('KSEA','KXHIGHTSEA','KSEA'), 'san francisco': ('KSFO','KXHIGHTSFO','KSFO')}
MON={m:i for i,m in enumerate(['january','february','march','april','may','june','july','august','september','october','november','december'],1)}

def c_to_f_round(c):
    f = Decimal(str(c)) * Decimal(9) / Decimal(5) + 32
    return int((f).quantize(Decimal('1'), rounding=ROUND_HALF_UP))

def parse_metar_file(stn):
    rows = []
    with open(f'metar/{stn}.csv') as f:
        for r in csv.DictReader(f):
            raw = r['metar'].strip()
            ts = datetime.datetime.strptime(r['valid'], '%Y-%m-%d %H:%M').replace(tzinfo=datetime.timezone.utc)
            body = raw.split(' RMK ')[0]
            speci = body.startswith('SPECI')
            t = None; src = None
            m = re.search(r'\bT([01])(\d{3})[01]\d{3}\b', raw)
            if m:
                t = int(m.group(2)) / 10 * (-1 if m.group(1) == '1' else 1); src = 'Tgroup'
            else:
                # body temp group: tokens like 08/M03 or M02/M05
                for tok in body.split():
                    mm = re.fullmatch(r'(M?\d{2})/(M?\d{2}|//)?', tok)
                    if mm:
                        v = mm.group(1); t = -int(v[1:]) if v.startswith('M') else int(v); src = 'body'; break
            rows.append({'ts': ts, 'raw': raw, 'speci': speci, 't_c': t, 'src': src})
    return rows

def daily_extreme(stn, rows, kind='max', routine_only=True):
    tz = ZoneInfo(TZ[stn]); out = collections.defaultdict(list)
    for r in rows:
        if routine_only and r['speci']: continue
        if r['t_c'] is None: continue
        d = r['ts'].astimezone(tz).date()
        out[d].append(r['t_c'])
    res = {}
    for d, v in out.items():
        c = max(v) if kind == 'max' else min(v)
        res[d] = (c, c_to_f_round(c), len(v))
    return res

metar = {s: parse_metar_file(s) for s in TZ}
cli = {}
for s in ['KNYC','KLGA','KMDW','KORD','KMIA','KLAX','KAUS','KDEN','KHOU','KATL','KDFW','KSEA','KSFO']:
    cli[s] = {datetime.date.fromisoformat(r['valid']): (r['high'], r['low']) for r in json.load(open(f'cli/{s}.json'))['results']}

def bracket_bounds(title):
    t = title.replace('\u00b0F', '').replace('\u00b0C','C')
    nums = [int(x) for x in re.findall(r'(?<![0-9])-?[0-9]+', t)]
    if 'or below' in t: return (-999, nums[0])
    if 'or higher' in t or 'or above' in t: return (nums[0], 999)
    return (nums[0], nums[-1])

ev = json.load(gzip.open('polymarket_weather_events.json.gz'))
poly = {}
for e in ev:
    m = re.match(r'(highest|lowest) temperature in (.+?) on ([a-z]+) (\d+)(?:,? (\d{4}))?\??$', e['title'].lower())
    if not m or m.group(2) not in CITY: continue
    d = datetime.date(int(m.group(5) or 2026), MON[m.group(3)], int(m.group(4)))
    if not e.get('closed'): continue
    w = [mm for mm in e['markets'] if json.loads(mm['outcomePrices'])[0] in ('1', '1.0')]
    unit = 'C' if 'C' in w[0]['groupItemTitle'] else 'F'
    poly[(m.group(1), m.group(2), d)] = {'winner': w[0]['groupItemTitle'], 'bounds': bracket_bounds(w[0]['groupItemTitle']), 'unit': unit,
        'brackets': [mm['groupItemTitle'] for mm in e['markets']], 'volume': e.get('volume')}

# Kalshi settled highs for 5 series from local DB
import duckdb
kal = {}
c = duckdb.connect('../../data/dev_1y.duckdb', read_only=True)
for s, d, lab, k in c.execute("select series_ticker, climate_date, label_f, kalshi_settled_high from settlement_labels").fetchall():
    kal[(s, d)] = lab if lab is not None else k
report = []
for (kind, city, d), p in sorted(poly.items(), key=lambda x: (x[0][1], x[0][2])):
    if d.month != 12: continue
    pstn, kser, kstn = CITY[city]
    ext = daily_extreme(pstn, metar[pstn], 'max' if kind == 'highest' else 'min')
    rec = ext.get(d)
    lo, hi = p['bounds']
    match_recon = rec is not None and lo <= rec[1] <= hi
    row = {'kind': kind, 'city': city, 'date': d.isoformat(), 'poly_station': pstn, 'poly_winner': p['winner'], 'unit': p['unit'],
           'recon_metar_c': rec[0] if rec else None, 'recon_metar_f': rec[1] if rec else None, 'recon_matches_poly': match_recon}
    if kind == 'highest':
        kh = cli.get(kstn, {}).get(d, (None, None))[0]
        row['kalshi_station'] = kstn; row['kalshi_cli_high'] = kh
        kk = kal.get((kser, d))
        row['kalshi_local_label'] = kk
        same_bracket = None
        if kh is not None:
            same_bracket = lo <= kh <= hi
        row['kalshi_cli_in_poly_winning_bracket'] = same_bracket
        row['poly_cli_same_station_high'] = cli.get(pstn, {}).get(d, (None, None))[0]
    else:
        row['kalshi_station'] = kstn; row['kalshi_cli_low'] = cli.get(kstn, {}).get(d, (None, None))[1]
        row['kalshi_cli_in_poly_winning_bracket'] = (lo <= row['kalshi_cli_low'] <= hi) if row['kalshi_cli_low'] is not None else None
    report.append(row)

json.dump(report, open('settlement_parity.json', 'w'), indent=1, default=str)
for r in report:
    print(r['kind'][:4], r['city'][:12].ljust(12), r['date'], r['poly_station'], '| poly', r['poly_winner'].ljust(16), '| recon', r['recon_metar_c'], r['recon_metar_f'], 'ok' if r['recon_matches_poly'] else 'MISMATCH',
          '| kalshi', r['kalshi_station'], r.get('kalshi_cli_high', r.get('kalshi_cli_low')), 'same' if r['kalshi_cli_in_poly_winning_bracket'] else 'DIFF', '| local', r.get('kalshi_local_label'))

