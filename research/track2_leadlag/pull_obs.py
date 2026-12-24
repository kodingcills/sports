#!/usr/bin/env python3
"""Track 2: pull free IEM ASOS obs (5-min/1-min asos1min + routine METAR + SPECI + HFMETAR) for the
24 KXHIGH stations, 2026-12-20..2026-12-24 UTC. Public IEM only; $0 BQ, zero Kalshi REST.
Writes gitignored data/track2_leadlag/obs/."""
import time, urllib.request, pathlib, sys
OUT = pathlib.Path('/Users/tofuinparis/Projects/sports/data/track2_leadlag/obs')
ST = ['AUS','MDW','DEN','LAX','MIA','NYC','PHL','ATL','BOS','DFW','DCA','EWR','HOU','LAS','MSP','MSY','OKC','PHX','SAN','SAT','SDF','SEA','SFO','TTN']
IEM = 'https://mesonet.agron.iastate.edu/cgi-bin/request/'
def get(url, path):
    if path.exists() and path.stat().st_size > 0:
        return 'cached'
    for i in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                b = r.read()
            path.write_bytes(b); return f'{len(b)}B'
        except Exception as e:
            print('retry', url, e, file=sys.stderr); time.sleep(5*(i+1))
    return 'FAIL'
for s in ST:
    for sample in ['5min', '1min']:
        u = f'{IEM}asos1min.py?station={s}&vars=tmpf&sts=2026-12-20T00:00Z&ets=2026-12-24T08:00Z&sample={sample}&what=download&tz=UTC&delim=comma'
        print(s, sample, get(u, OUT / f'{s}_{sample}.csv'), flush=True); time.sleep(1.0)
    for name, rt in [('metar', 'report_type=3&report_type=4'), ('hfmetar', 'report_type=1')]:
        u = f'{IEM}asos.py?station={s}&data=tmpf&data=metar&year1=2026&month1=12&day1=20&year2=2026&month2=12&day2=25&tz=UTC&format=onlycomma&missing=M&{rt}'
        print(s, name, get(u, OUT / f'{s}_{name}.csv'), flush=True); time.sleep(1.0)
