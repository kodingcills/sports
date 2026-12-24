#!/usr/bin/env python3
"""Track 2 follow-up: passive, read-only arrival-time logger for live public weather obs.

Measures publication latency (first_seen_utc - valid_ts_utc) for the feeds used in
research/TRACK2_ASOS_L2_LEADLAG.md, for the 24 KXHIGH stations:
  aw_metar     AviationWeather.gov /api/data/metar  (routine METAR + SPECI, all 24 in 1 call)
  iem_hfmetar  IEM asos.py report_type=1            (5-min MADIS HFMETAR, all 24 in 1 call)
  nws_hfm      api.weather.gov station observations (5-min ASOS-HFM, 1 call per station, slow)
  nws_metar    same NWS responses, routine METAR + SPECI rows (provider ASOS)
The IEM 1-min / 5-min ASOS archive (asos1min.py) is NOT polled: it is archive-only and on
2026-12-24 still ended 2026-12-22 ~17:00-21:00 UTC.

Only the first sighting of each (source, station, valid_ts_utc, temp_f) is logged, to
data/track2_leadlag/obs_latency/YYYY-MM-DD.jsonl (UTC day of first_seen). Rows seen on a
source's first successful poll are flagged is_startup_backfill=true (after a restart, rows
older than STARTUP_WINDOW_S at first sight are flagged the same way).

$0 BigQuery, zero Kalshi REST calls, no trading, no src/ imports. Run with nice -n 15.
"""
import argparse, datetime as dt, fcntl, gzip, json, math, os, pathlib, re, shutil, signal
import sys, time, urllib.error, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / 'data' / 'track2_leadlag' / 'obs_latency'
UA = {'User-Agent': 'sports-research-obs-latency-logger/1.0 (passive research; contact tmccormick1104@gmail.com)',
      'Accept-Encoding': 'gzip'}
# station -> LST offset hours (same mapping as obs_build.py)
LST = {'AUS': -6, 'MDW': -6, 'DEN': -7, 'LAX': -8, 'MIA': -5, 'NYC': -5, 'PHL': -5, 'ATL': -5,
       'BOS': -5, 'DFW': -6, 'DCA': -5, 'EWR': -5, 'HOU': -6, 'LAS': -8, 'MSP': -6, 'MSY': -6,
       'OKC': -6, 'PHX': -7, 'SAN': -8, 'SAT': -6, 'SDF': -5, 'SEA': -8, 'SFO': -8, 'TTN': -5}
ST = list(LST)
K2S = {'K' + s: s for s in ST}
STARTUP_WINDOW_S = 900

_T = re.compile(r"\bT([01])(\d{3})")
_BODY = re.compile(r"\s(M?\d{2})/(M?\d{2})?\s")


def utcnow():
    return dt.datetime.now(dt.timezone.utc)


def iso(t):
    return t.astimezone(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z'


def rhu(x):
    return int(math.floor(x + 0.5))


def temp_from_raw(raw):
    """0.1 C T-group if present, else whole-C body temperature. Returns deg F or None."""
    _, _, rmk = raw.partition(' RMK')
    m = _T.search(rmk) if rmk else None
    if m:
        c = (-1 if m.group(1) == '1' else 1) * int(m.group(2)) / 10.0
        return round(c * 9 / 5 + 32, 2)
    body = raw.split(' RMK')[0]
    m = _BODY.search(body + ' ')
    if m:
        s = m.group(1)
        c = -int(s[1:]) if s.startswith('M') else int(s)
        return round(c * 9 / 5 + 32, 2)
    return None


def lst_day(valid, st):
    return (valid + dt.timedelta(hours=LST[st])).date().isoformat()


def http_get(url, timeout=30):
    t0 = time.time()
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        b = r.read()
        if r.headers.get('Content-Encoding') == 'gzip' or b[:2] == b'\x1f\x8b':
            b = gzip.decompress(b)
    return b.decode('utf8', 'replace'), time.time() - t0


# ---------------------------------------------------------------- fetchers
# Each returns a list of dicts: station, valid (aware dt), temp_f, is_speci, raw, extra

def fetch_aw(hours=2):
    ids = ','.join('K' + s for s in ST)
    body, el = http_get(f'https://aviationweather.gov/api/data/metar?ids={ids}&format=json&hours={hours}')
    out = []
    for o in json.loads(body):
        st = K2S.get(o.get('icaoId'))
        if st is None:
            continue
        raw = (o.get('rawOb') or '').strip()
        tf = temp_from_raw(raw)
        if tf is None and o.get('temp') is not None:
            tf = round(float(o['temp']) * 9 / 5 + 32, 2)
        if tf is None:
            continue
        valid = dt.datetime.fromtimestamp(int(o['obsTime']), dt.timezone.utc)
        speci = (o.get('metarType') == 'SPECI') or raw.startswith('SPECI')
        out.append(dict(station=st, valid=valid, temp_f=tf, is_speci=speci, raw=raw,
                        extra={'aw_receipt_utc': o.get('receiptTime')}))
    return out, el, 1


def fetch_iem_hf(hours=2):
    q = '&'.join('station=' + s for s in ST)
    url = ('https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?' + q +
           f'&data=tmpf&data=metar&hours={hours}&tz=UTC&format=onlycomma&report_type=1')
    body, el = http_get(url, timeout=60)
    out = []
    for ln in body.splitlines()[1:]:
        p = ln.split(',', 3)
        if len(p) < 4 or p[0] not in LST:
            continue
        raw = p[3].strip()
        if 'MADISHF' not in raw:
            continue
        tf = temp_from_raw(raw)
        if tf is None:
            if p[2] not in ('M', ''):
                tf = float(p[2])
            else:
                continue
        valid = dt.datetime.strptime(p[1], '%Y-%m-%d %H:%M').replace(tzinfo=dt.timezone.utc)
        out.append(dict(station=p[0], valid=valid, temp_f=tf, is_speci=False, raw=raw, extra={}))
    return out, el, 1


def fetch_nws(hours=2, pause=1.0):
    out, nreq, el_tot, errs = [], 0, 0.0, []
    cutoff = utcnow() - dt.timedelta(hours=hours)
    for s in ST:
        try:
            body, el = http_get(f'https://api.weather.gov/stations/K{s}/observations?limit=12')
            nreq += 1
            el_tot += el
            for f in json.loads(body).get('features', []):
                p = f['properties']
                valid = dt.datetime.fromisoformat(p['timestamp']).astimezone(dt.timezone.utc)
                if valid < cutoff:
                    continue
                t = (p.get('temperature') or {}).get('value')
                raw = (p.get('rawMessage') or '').strip()
                tf = temp_from_raw(raw) if raw else None
                if tf is None and t is not None:
                    tf = round(float(t) * 9 / 5 + 32, 2)
                if tf is None:
                    continue
                prov = p.get('provider') or ''
                src = 'nws_hfm' if prov == 'ASOS-HFM' else 'nws_metar'
                speci = raw.startswith('SPECI')
                out.append(dict(station=s, valid=valid, temp_f=tf, is_speci=speci, raw=raw,
                                extra={'provider': prov}, source=src))
        except Exception as e:  # one station failing must not kill the sweep
            errs.append(f'{s}:{type(e).__name__}:{e}'[:120])
        time.sleep(pause)
    return out, el_tot, nreq, errs


# ---------------------------------------------------------------- logger state
class Logger:
    def __init__(self, args):
        self.args = args
        OUT.mkdir(parents=True, exist_ok=True)
        self.started = utcnow()
        self.seen = set()
        self.first_poll_done = set()
        self.restart = self._load_seen()
        self.runmax = {}   # (source, station, lst_day) -> max integer F
        self.stats = {}
        self.last_poll = {}
        self.backoff_until = {}
        self.fail_count = {}
        self.nws_idx_time = 0
        self.stop = False
        self.rows_written = 0

    def _load_seen(self):
        """Reload dedupe keys from the last 2 daily files so a restart does not re-log."""
        files = sorted(OUT.glob('*.jsonl'))[-2:]
        n = 0
        for fp in files:
            with open(fp) as fh:
                for ln in fh:
                    try:
                        r = json.loads(ln)
                    except Exception:
                        continue
                    self.seen.add((r['source'], r['station'], r['valid_ts_utc'], r['temp_f']))
                    n += 1
        return n > 0

    def log_rows(self, source, rows, poll_started, http_s):
        now = utcnow()
        startup = source not in self.first_poll_done
        self.first_poll_done.add(source)
        new = 0
        rows = sorted(rows, key=lambda r: r['valid'])
        lines = []
        for r in rows:
            key = (source, r['station'], iso(r['valid']).replace('.000Z', 'Z'), r['temp_f'])
            if key in self.seen:
                continue
            self.seen.add(key)
            lag = (now - r['valid']).total_seconds()
            backfill = startup or (self.restart and lag > STARTUP_WINDOW_S and
                                   (now - self.started).total_seconds() < 3600 and
                                   r['valid'] < self.started)
            day = lst_day(r['valid'], r['station'])
            tf_int = rhu(r['temp_f'])
            rk = (source, r['station'], day)
            prev = self.runmax.get(rk)
            self.runmax[rk] = tf_int if prev is None else max(prev, tf_int)
            rec = {
                'source': source, 'station': r['station'],
                'valid_ts_utc': key[2], 'first_seen_utc': iso(now),
                'pub_lag_s': round(lag, 1), 'temp_f': r['temp_f'], 'temp_int_f': tf_int,
                'is_speci': bool(r['is_speci']), 'lst_day': day,
                'running_day_high_f': self.runmax[rk],
                'new_running_high': prev is not None and tf_int > prev,
                'is_startup_backfill': bool(backfill),
                'poll_http_s': round(http_s, 3),
                'raw': r['raw'][:200],
            }
            rec.update(r.get('extra') or {})
            lines.append((now, json.dumps(rec, separators=(',', ':'))))
            new += 1
        for now_, ln in lines:
            fp = OUT / (now_.strftime('%Y-%m-%d') + '.jsonl')
            with open(fp, 'a') as fh:
                fh.write(ln + '\n')
        self.rows_written += new
        return new, startup

    def poll(self, source):
        t = time.time()
        info = {'last_poll_utc': iso(utcnow())}
        try:
            if source == 'aw_metar':
                rows, el, nreq = fetch_aw()
                groups = {'aw_metar': rows}
                errs = []
            elif source == 'iem_hfmetar':
                rows, el, nreq = fetch_iem_hf()
                groups = {'iem_hfmetar': rows}
                errs = []
            elif source == 'nws':
                rows, el, nreq, errs = fetch_nws(pause=self.args.nws_pause)
                groups = {'nws_hfm': [r for r in rows if r['source'] == 'nws_hfm'],
                          'nws_metar': [r for r in rows if r['source'] == 'nws_metar']}
            else:
                return
            info.update(http_s=round(el, 3), n_requests=nreq, n_rows_in_response=sum(len(v) for v in groups.values()))
            newtot = 0
            for src, rr in groups.items():
                new, startup = self.log_rows(src, rr, t, el / max(nreq, 1))
                newtot += new
                live = [r for r in rr]
                if live:
                    latest = max(x['valid'] for x in live)
                    st = self.stats.setdefault(src, {})
                    st['latest_valid_utc'] = iso(latest).replace('.000Z', 'Z')
                    st['latest_valid_age_s'] = round((utcnow() - latest).total_seconds(), 1)
                    st['stations_in_response'] = len({x['station'] for x in live})
            info.update(new_rows=newtot, ok=not errs or newtot >= 0, errors=errs[:5])
            self.fail_count[source] = 0
        except urllib.error.HTTPError as e:
            self.fail_count[source] = self.fail_count.get(source, 0) + 1
            wait = min(900, 60 * 2 ** (self.fail_count[source] - 1)) if e.code == 429 else min(600, 30 * self.fail_count[source])
            self.backoff_until[source] = time.time() + wait
            info.update(ok=False, error=f'HTTP {e.code}', backoff_s=wait)
        except Exception as e:
            self.fail_count[source] = self.fail_count.get(source, 0) + 1
            wait = min(600, 30 * self.fail_count[source])
            self.backoff_until[source] = time.time() + wait
            info.update(ok=False, error=f'{type(e).__name__}: {e}'[:200], backoff_s=wait)
        info['cycle_s'] = round(time.time() - t, 3)
        self.stats.setdefault('_polls', {})[source] = info

    def compress_old(self):
        today = utcnow().strftime('%Y-%m-%d')
        for fp in OUT.glob('*.jsonl'):
            if fp.stem < today:
                with open(fp, 'rb') as fi, gzip.open(str(fp) + '.gz', 'ab') as fo:
                    shutil.copyfileobj(fi, fo)
                fp.unlink()

    def heartbeat(self):
        du = shutil.disk_usage(ROOT)
        size = sum(p.stat().st_size for p in OUT.glob('*') if p.is_file())
        hb = {
            'pid': os.getpid(), 'started_utc': iso(self.started), 'updated_utc': iso(utcnow()),
            'restart_loaded_prior_rows': self.restart, 'rows_written_this_run': self.rows_written,
            'seen_keys': len(self.seen), 'log_dir_bytes': size,
            'free_disk_gib': round(du.free / 2**30, 2),
            'intervals_s': {'aw_metar': self.args.aw_interval, 'iem_hfmetar': self.args.iem_interval,
                            'nws': self.args.nws_interval},
            'sources': {k: v for k, v in self.stats.items() if k != '_polls'},
            'polls': self.stats.get('_polls', {}),
        }
        tmp = OUT / 'status.json.tmp'
        tmp.write_text(json.dumps(hb, indent=1))
        tmp.replace(OUT / 'status.json')

    def run(self):
        intervals = {'aw_metar': self.args.aw_interval, 'iem_hfmetar': self.args.iem_interval,
                     'nws': self.args.nws_interval}
        due = {k: 0.0 for k in intervals}
        last_compress = None
        while not self.stop:
            nowt = time.time()
            for src in intervals:
                if nowt >= due[src] and nowt >= self.backoff_until.get(src, 0):
                    self.poll(src)
                    due[src] = time.time() + intervals[src]
                    self.heartbeat()
                    if self.args.once:
                        continue
            d = utcnow().date()
            if last_compress != d:
                self.compress_old()
                last_compress = d
            if self.args.once and all(s in self.stats.get('_polls', {}) for s in intervals):
                break
            if self.args.max_runtime and (utcnow() - self.started).total_seconds() > self.args.max_runtime:
                break
            time.sleep(1.0)
        self.heartbeat()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--aw-interval', type=float, default=20)
    ap.add_argument('--iem-interval', type=float, default=60)
    ap.add_argument('--nws-interval', type=float, default=240)
    ap.add_argument('--nws-pause', type=float, default=1.0)
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--max-runtime', type=float, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = open(OUT / 'logger.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('another obs_latency_logger is running', file=sys.stderr)
        sys.exit(1)
    lg = Logger(args)

    def _stop(*_):
        lg.stop = True
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    lg.run()


if __name__ == '__main__':
    main()
