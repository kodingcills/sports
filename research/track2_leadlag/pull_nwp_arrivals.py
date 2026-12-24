#!/usr/bin/env python3
"""Track 2: public S3 LastModified (HEAD only, no downloads) as arrival-time proxy for NWP runs, Dec 21-23 2026.
HRRR hourly f01 wrfsfc, NBM hourly core f024, GFS 0.25 f024, ECMWF IFS open-data 0p25 oper 24h."""
import json, urllib.request, email.utils, datetime as dt, pathlib, time
OUT = pathlib.Path('/Users/tofuinparis/Projects/sports/data/track2_leadlag/nwp_arrivals.json')
def head(u):
    for i in range(3):
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, method='HEAD'), timeout=30)
            lm = r.headers.get('Last-Modified')
            return email.utils.parsedate_to_datetime(lm).timestamp() if lm else None
        except Exception as e:
            err = str(e); time.sleep(2)
    return None
rows = []
for day in ['20261221', '20261222', '20261223']:
    for h in range(24):
        hh = f'{h:02d}'
        urls = {
            'HRRR': f'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{day}/conus/hrrr.t{hh}z.wrfsfcf01.grib2',
            'NBM': f'https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{day}/{hh}/core/blend.t{hh}z.core.f024.co.grib2',
        }
        if h in (0, 6, 12, 18):
            urls['GFS'] = f'https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{day}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f024'
            urls['ECMWF_IFS'] = f'https://ecmwf-forecasts.s3.amazonaws.com/{day}/{hh}z/ifs/0p25/oper/{day}{hh}0000-24h-oper-fc.grib2'
        init = dt.datetime.strptime(day + hh, '%Y%m%d%H').replace(tzinfo=dt.timezone.utc).timestamp()
        for src, u in urls.items():
            lm = head(u)
            rows.append({'source': src, 'day': day, 'hour': h, 'init_utc': init, 'last_modified': lm,
                         'lag_min': None if lm is None else round((lm - init) / 60, 1), 'url': u})
    print(day, 'done', flush=True)
json.dump(rows, open(OUT, 'w'), indent=1)
for r in rows:
    print(r['source'], r['day'], r['hour'], r['lag_min'])
