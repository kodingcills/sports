"""Track 2: build unified observation streams per station (UTC epoch, temp F, integer F) from IEM pulls."""
import csv, re, datetime as dt, pathlib, numpy as np
OBS = pathlib.Path('/Users/tofuinparis/Projects/sports/data/track2_leadlag/obs')
SERIES = {
 'KXHIGHAUS': ('AUS', -6), 'KXHIGHCHI': ('MDW', -6), 'KXHIGHDEN': ('DEN', -7), 'KXHIGHLAX': ('LAX', -8),
 'KXHIGHMIA': ('MIA', -5), 'KXHIGHNY': ('NYC', -5), 'KXHIGHPHIL': ('PHL', -5), 'KXHIGHTATL': ('ATL', -5),
 'KXHIGHTBOS': ('BOS', -5), 'KXHIGHTDAL': ('DFW', -6), 'KXHIGHTDC': ('DCA', -5), 'KXHIGHTEWR': ('EWR', -5),
 'KXHIGHTHOU': ('HOU', -6), 'KXHIGHTLV': ('LAS', -8), 'KXHIGHTMIN': ('MSP', -6), 'KXHIGHTNOLA': ('MSY', -6),
 'KXHIGHTOKC': ('OKC', -6), 'KXHIGHTPHX': ('PHX', -7), 'KXHIGHTSAN': ('SAN', -8), 'KXHIGHTSATX': ('SAT', -6),
 'KXHIGHTSDF': ('SDF', -5), 'KXHIGHTSEA': ('SEA', -8), 'KXHIGHTSFO': ('SFO', -8), 'KXHIGHTTTN': ('TTN', -5),
}
_T = re.compile(r"\bT([01])(\d{3})")
def epoch(s):
    return dt.datetime.strptime(s, '%Y-%m-%d %H:%M').replace(tzinfo=dt.timezone.utc).timestamp()
def tgroup_f(raw):
    _, _, rmk = raw.partition(' RMK')
    m = _T.search(rmk) if rmk else None
    if not m: return None
    c = (-1 if m.group(1) == '1' else 1) * int(m.group(2)) / 10.0
    return c * 9 / 5 + 32
def rhu(x):  # round half up (NWS convention)
    return int(np.floor(x + 0.5))
def load_1min(st, sample):
    p = OBS / f'{st}_{sample}.csv'
    out = []
    for r in csv.DictReader(open(p)):
        v = r['tmpf']
        if v in ('', 'M', None): continue
        out.append((epoch(r['valid(UTC)']), float(v)))
    return sorted(out)
def load_metar(st, kind):
    out = []
    for r in csv.DictReader(open(OBS / f'{st}_{kind}.csv')):
        raw = r['metar'] or ''
        if kind == 'hfmetar' and 'MADISHF' not in raw: continue
        if kind == 'metar' and 'MADISHF' in raw: continue
        f = tgroup_f(raw)
        if f is None:
            if r['tmpf'] not in ('', 'M'): f = float(r['tmpf'])
            else: continue
        out.append((epoch(r['valid']), f))
    return sorted(out)
def streams(st):
    s = {'hf5': load_metar(st, 'hfmetar'), 'metar': load_metar(st, 'metar'),
         'asos5': load_1min(st, '5min'), 'asos1': load_1min(st, '1min')}
    # NYC has no HFMETAR: use its 1-min ASOS stream (integer F) as the 5-min-equivalent fast feed
    if st == 'NYC':
        s['hf5'] = s['asos5']
    return s
