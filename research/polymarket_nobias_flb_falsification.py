#!/usr/bin/env python3
"""Polymarket systematic NO-bias ("nothing ever happens") and pre-close tail favorite-longshot bias falsification.

Offline, $0. Inputs (already on disk, data/spl135/):
  catalog_compact_notok.jsonl.gz        resolved binary Yes/No markets, closedTime 2024-01..2026-01, volumeNum >= 10k
  catalog_2026_compact_notok.jsonl.gz   resolved binary Yes/No markets, closedTime 2026-02.., volumeNum >= 10k
  catalog_late2026_compact.jsonl.gz     backward closedTime walk covering 2026-09-15..2026-12-27 (includes Yes token id)
Stages: sample -> tokens -> history -> score. Price histories come from data-api.polymarket.com/v2/prices-history
(clob.polymarket.com/prices-history is retired, HTTP 410). outcomePrices are used ONLY for the final Yes/No label.
"""
import json, gzip, os, sys, time, subprocess, random, math, zlib, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, 'data', 'spl135')
SAMPLE = os.path.join(D, 'sample.jsonl.gz')
HIST = os.path.join(D, 'history_sample.jsonl.gz')
RESULTS = os.path.join(D, 'results.json')
SEED = 135
HORIZONS = {'T-7d': 7 * 86400, 'T-48h': 48 * 3600, 'T-24h': 24 * 3600, 'T-6h': 6 * 3600}
RF = 0.045
HALF_SPREADS = [0.0, 0.01, 0.02, 0.03]
PRIMARY_HS = 0.01
NBOOT = 2000

def parse_ts(s):
    if not s: return None
    s = str(s).strip().replace('Z', '+00:00')
    if s.endswith('+00:00:00'): s = s[:-3]
    if s.endswith('+00'): s += ':00'
    if ' ' in s: s = s.replace(' ', 'T', 1)
    try:
        d = dt.datetime.fromisoformat(s)
    except Exception:
        return None
    if d.tzinfo is None: d = d.replace(tzinfo=dt.timezone.utc)
    return d.timestamp()

def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%Y-%m-%d %H:%M') if t is not None else 'NA'

def load_gz_all(fn):
    """Read every gzip member (files appended by resumed pulls) and tolerate a truncated tail."""
    data = open(fn, 'rb').read(); out = b''; pos = 0
    while pos < len(data):
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            out += d.decompress(data[pos:])
        except Exception:
            break
        if not d.unused_data: break
        pos = len(data) - len(d.unused_data)
    rows = []
    for l in out.decode(errors='ignore').split('\n'):
        if not l.strip(): continue
        try: rows.append(json.loads(l))
        except Exception: pass
    return rows

def curl_json(url, tries=6):
    for i in range(tries):
        p = subprocess.run(['curl', '-s', '--compressed', '--max-time', '40', '-w', '\n%{http_code}', url], capture_output=True)
        body, _, code = p.stdout.decode(errors='ignore').rpartition('\n')
        if code == '429' or code == '503':
            time.sleep(5 + 5 * i); continue
        try:
            return json.loads(body)
        except Exception:
            time.sleep(2 + 3 * i)
    return None

def build_universe():
    rows = {}
    src = {}
    for fn, tag in [('catalog_compact_notok.jsonl.gz', 'A'), ('catalog_2026_compact_notok.jsonl.gz', 'B'), ('catalog_late2026_compact.jsonl.gz', 'L'), ('catalog_novgap_compact.jsonl.gz', 'N')]:
        p = os.path.join(D, fn)
        if not os.path.exists(p): continue
        rr = load_gz_all(p); src[tag] = len(rr)
        for r in rr:
            if r['v'] < 10000: continue
            ct = parse_ts(r['ct'])
            if ct is None: continue
            if not (dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc).timestamp() <= ct < dt.datetime(2026, 12, 28, tzinfo=dt.timezone.utc).timestamp()):
                continue
            m = str(r['m'])
            if m in rows:
                if r.get('tok') and not rows[m].get('tok'): rows[m]['tok'] = r['tok']
                continue
            r = dict(r); r['m'] = m; r['ct_ts'] = ct
            cands = [ct] + [x for x in (parse_ts(r.get('ue')), parse_ts(r.get('ed'))) if x is not None]
            r['tr'] = min(cands)
            rows[m] = r
    return list(rows.values()), src

def year_of(r):
    return dt.datetime.fromtimestamp(r['ct_ts'], dt.timezone.utc).year

def stage_sample():
    uni, src = build_universe()
    rng = random.Random(SEED)
    strata = {}
    for r in uni:
        y = year_of(r)
        key = ('sports' if r['cat'] == 'sports' else 'nonsports', y)
        strata.setdefault(key, []).append(r)
    targets = {('nonsports', 2024): 420, ('nonsports', 2025): 480, ('nonsports', 2026): 560, ('sports', 2024): 60, ('sports', 2025): 110, ('sports', 2026): 130}
    sample = []
    alloc = {}
    for key, pool in sorted(strata.items()):
        tgt = targets.get(key, 0)
        if tgt == 0: continue
        bycat = {}
        for r in pool: bycat.setdefault(r['cat'], []).append(r)
        n_take = min(tgt, len(pool))
        allocs = {c: max(1, int(round(n_take * len(v) / len(pool)))) for c, v in bycat.items()}
        while sum(allocs.values()) > n_take:
            c = max(allocs, key=lambda c: allocs[c]); allocs[c] -= 1
        while sum(allocs.values()) < n_take:
            c = max(bycat, key=lambda c: len(bycat[c]) - allocs[c]); allocs[c] += 1
        for c, v in bycat.items():
            k = min(allocs[c], len(v))
            picks = rng.sample(sorted(v, key=lambda r: r['m']), k)
            for r in picks:
                r = dict(r); r['stratum'] = f'{key[0]}_{key[1]}'; r['cell'] = f'{c}_{key[1]}'
                r['cell_N'] = len(v); r['cell_n'] = k; r['w'] = len(v) / k
                sample.append(r)
            alloc[f'{c}_{key[1]}'] = (len(v), k)
    with gzip.open(SAMPLE, 'wt', compresslevel=9) as f:
        for r in sample:
            f.write(json.dumps(r, separators=(',', ':')) + '\n')
    print('sources', src, 'universe', len(uni), 'sample', len(sample))
    for k, v in sorted(alloc.items()): print('  cell', k, 'N', v[0], 'n', v[1])
    import collections
    print('by month', sorted(collections.Counter(dt.datetime.fromtimestamp(r['ct_ts'], dt.timezone.utc).strftime('%Y-%m') for r in sample).items()))
    print('nonsports by month', sorted(collections.Counter(dt.datetime.fromtimestamp(r['ct_ts'], dt.timezone.utc).strftime('%Y-%m') for r in uni if r['cat'] != 'sports').items()))

def stage_tokens():
    rows = [json.loads(l) for l in gzip.open(SAMPLE, 'rt')]
    meta = {}
    ids = [r['m'] for r in rows]
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        q = '&'.join('id=' + m for m in chunk)
        d = curl_json('https://gamma-api.polymarket.com/markets?closed=true&limit=100&' + q)
        for m in d or []:
            toks = m.get('clobTokenIds')
            try: toks = json.loads(toks) if isinstance(toks, str) else toks
            except Exception: toks = None
            outs = m.get('outcomes')
            try: outs = json.loads(outs) if isinstance(outs, str) else outs
            except Exception: outs = None
            meta[str(m['id'])] = {'tok': toks[0] if toks and outs == ['Yes', 'No'] else None, 'q': m.get('question'), 'outs': outs}
        time.sleep(0.25)
    miss = 0; mismatch = 0
    for r in rows:
        mm = meta.get(r['m'], {})
        if mm.get('tok'):
            if r.get('tok') and r['tok'] != mm['tok']: mismatch += 1
            r['tok'] = mm['tok']
        r['q'] = mm.get('q')
        if not r.get('tok'): miss += 1
    with gzip.open(SAMPLE, 'wt', compresslevel=9) as f:
        for r in rows: f.write(json.dumps(r, separators=(',', ':')) + '\n')
    print('tokens missing', miss, 'of', len(rows), 'token mismatches', mismatch, 'meta', len(meta))

class Rate:
    def __init__(self, per_sec):
        self.gap = 1.0 / per_sec; self.next = 0.0
        import threading; self.lock = threading.Lock()
    def wait(self):
        with self.lock:
            now = time.time()
            t = max(now, self.next); self.next = t + self.gap
        if t > now: time.sleep(t - now)

def stage_history():
    rows = [json.loads(l) for l in gzip.open(SAMPLE, 'rt')]
    done = set()
    if os.path.exists(HIST):
        for l in gzip.open(HIST, 'rt'):
            try:
                x = json.loads(l)
                if not x.get('err'): done.add(x['m'])
            except Exception: pass
    todo = [r for r in rows if r.get('tok') and r['m'] not in done]
    print('history sample', len(rows), 'done', len(done), 'todo', len(todo), flush=True)
    rate = Rate(4.5)
    stats = {'fail': 0}
    def job(r):
        start = int(min(r['tr'], r['ct_ts']) - 10 * 86400)
        # explicit windows cap at 15 days; entries are all <= T_resolve - 6h, so end at T_resolve + 1d
        end = int(min(r['ct_ts'] + 60, r['tr'] + 86400))
        if end <= start: end = start + 3600
        url = f"https://data-api.polymarket.com/v2/prices-history?token_id={r['tok']}&start={start}&end={end}"
        pts = []; err = 0; cursor = None
        for page in range(6):
            rate.wait()
            d = curl_json(url + (f'&cursor={cursor}' if cursor else ''))
            if d is None or 'data' not in d:
                err = 1; break
            pts += d.get('data') or []
            pg = d.get('pagination') or {}
            cursor = pg.get('next_cursor')
            if not pg.get('has_more') or not cursor: break
        if err: stats['fail'] += 1
        b = [[x['timestamp'], x['price'], x.get('resolution_seconds')] for x in pts if x.get('resolution_seconds')]
        tail = [[x['timestamp'], x['price']] for x in pts if not x.get('resolution_seconds')]
        return {'m': r['m'], 'err': err, 'b': b, 'tail': tail, 'qs': start, 'qe': end}
    f = gzip.open(HIST, 'at', compresslevel=9)
    t0 = time.time()
    with ThreadPoolExecutor(5) as ex:
        for i, rec in enumerate(ex.map(job, todo)):
            f.write(json.dumps(rec, separators=(',', ':')) + '\n')
            if (i + 1) % 200 == 0:
                f.flush(); print('progress', i + 1, 'fail', stats['fail'], 'secs', round(time.time() - t0), flush=True)
    f.close()
    print('DONE fail', stats['fail'], 'secs', round(time.time() - t0))

MAX_STALE = 36 * 3600  # a pre-close quote older than 36h before the entry time is treated as missing

def price_at(buckets, E):
    """Last bucket observable at or before E. Bucket timestamps are bucket starts, so a point is treated as
    observable only at timestamp + max(resolution_seconds, median spacing). Settlement points (resolution_seconds == 0)
    are never passed in."""
    if not buckets: return None
    b = sorted(buckets, key=lambda x: x[0])
    ts = [x[0] for x in b]
    diffs = [ts[i + 1] - ts[i] for i in range(len(ts) - 1) if ts[i + 1] > ts[i]]
    spacing = float(np.median(diffs)) if diffs else 0.0
    best = None
    for t, p, rs in b:
        width = max(float(rs or 0), spacing)
        if t + width <= E:
            best = (float(p), float(t), width)
    if best is None: return None
    if E - (best[1] + best[2]) > MAX_STALE: return None
    return best

def wmean(vals, w):
    vals = np.asarray(vals, float); w = np.asarray(w, float)
    return float((vals * w).sum() / w.sum()) if len(vals) and w.sum() > 0 else float('nan')

def cluster_boot(tr, key, field, B=NBOOT, seed=1):
    if len(tr) < 3: return (float('nan'), float('nan'), float('nan'), 0)
    groups = {}
    for t in tr: groups.setdefault(t[key], []).append(t)
    gs = list(groups.values())
    if len(gs) < 2: return (float('nan'), float('nan'), float('nan'), len(gs))
    sw = np.array([sum(t['w'] for t in g) for g in gs])
    sx = np.array([sum(t['w'] * t[field] for t in g) for g in gs])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gs), size=(B, len(gs)))
    bs = sx[idx].sum(1) / sw[idx].sum(1)
    point = sx.sum() / sw.sum()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # one-sided p-value for H0: mean <= 0, from the centered bootstrap distribution
    p = (1 + np.sum((bs - point) >= point)) / (B + 1)
    return float(lo), float(hi), float(p), len(gs)

def bh(ps):
    ps = np.asarray(ps, float); n = len(ps); order = np.argsort(ps); q = np.empty(n); prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        prev = min(prev, ps[i] * n / (rank + 1)); q[i] = prev
    return q

def summarize(tr):
    if not tr: return {'n': 0}
    w = [t['w'] for t in tr]
    s = {'n': len(tr), 'events': len(set(t['e'] for t in tr)),
         'cents': 100 * wmean([t['pnl'] for t in tr], w),
         'cents_unweighted': 100 * float(np.mean([t['pnl'] for t in tr])),
         'roi': wmean([t['roi'] for t in tr], w),
         'hit': wmean([1.0 if t['pnl'] > 0 else 0.0 for t in tr], w),
         'avg_cost': wmean([t['cost'] for t in tr], w),
         'avg_p': wmean([t['p'] for t in tr], w),
         'hold_days': wmean([t['hold'] for t in tr], w)}
    s['ann'] = wmean([t['roi'] * 365.0 / t['hold'] for t in tr], w)
    s['excess_vs_tbill'] = wmean([t['roi'] - RF * t['hold'] / 365.0 for t in tr], w)
    # capital-weighted annualized: total pnl / total capital-days
    cap = sum(t['w'] * t['cost'] for t in tr); capd = sum(t['w'] * t['cost'] * t['hold'] for t in tr)
    s['ann_capw'] = (sum(t['w'] * t['pnl'] for t in tr) / capd * 365.0) if capd > 0 else float('nan')
    lo, hi, p, g = cluster_boot(tr, 'e', 'pnl')
    s['ev_ci_cents'] = [100 * lo, 100 * hi]; s['ev_p'] = p; s['ev_clusters'] = g
    lo, hi, p, g = cluster_boot(tr, 'month', 'pnl', seed=2)
    s['mo_ci_cents'] = [100 * lo, 100 * hi]; s['mo_p'] = p; s['months'] = g
    lo, hi, p, g = cluster_boot(tr, 'e', 'roi', seed=3)
    s['ev_ci_roi'] = [lo, hi]
    return s

def stage_score():
    sample = {}
    for l in gzip.open(SAMPLE, 'rt'):
        x = json.loads(l); sample[x['m']] = x
    hist = {}
    for l in gzip.open(HIST, 'rt'):
        x = json.loads(l)
        if x['m'] not in hist or (hist[x['m']].get('err') and not x.get('err')):
            hist[x['m']] = x
    recs = []
    audit = {'no_hist': 0, 'err': 0, 'empty': 0, 'spacing': {}}
    for m, r in sample.items():
        h = hist.get(m)
        if h is None: audit['no_hist'] += 1; continue
        if h.get('err'): audit['err'] += 1; continue
        b = h['b']
        if not b: audit['empty'] += 1
        ts = sorted(x[0] for x in b)
        diffs = [ts[i + 1] - ts[i] for i in range(len(ts) - 1) if ts[i + 1] > ts[i]]
        sp = int(np.median(diffs)) if diffs else 0
        audit['spacing'][str(sp)] = audit['spacing'].get(str(sp), 0) + 1
        rec = dict(r); rec['p'] = {}; rec['pt'] = {}
        for hn, hs in HORIZONS.items():
            E = r['tr'] - hs
            info = price_at(b, E)
            rec['p'][hn] = None if info is None else info[0]
            rec['pt'][hn] = None if info is None else [info[1], info[2], E]
        rec['tail'] = h.get('tail')
        rec['month'] = dt.datetime.fromtimestamp(r['ct_ts'], dt.timezone.utc).strftime('%Y-%m')
        rec['year'] = year_of(r)
        recs.append(rec)
    print('scored markets', len(recs), 'audit', audit)

    rng = random.Random(7)
    pool = [r for r in recs if sum(r['p'][h] is not None for h in HORIZONS) >= 3]
    pick = rng.sample(pool, min(10, len(pool)))
    sanity = []
    for r in sorted(pick, key=lambda r: r['ct_ts']):
        sanity.append({'q': (r.get('q') or '')[:90], 'm': r['m'], 'closed': iso(r['ct_ts']), 'tr': iso(r['tr']), 'y': r['y'], 'cat': r['cat'],
                       'p': {h: (None if r['p'][h] is None else round(r['p'][h], 4)) for h in HORIZONS},
                       'obs': {h: (None if r['pt'][h] is None else iso(r['pt'][h][0])) for h in HORIZONS},
                       'obs_end': {h: (None if r['pt'][h] is None else iso(r['pt'][h][0] + r['pt'][h][1])) for h in HORIZONS},
                       'tail': r['tail']})
    viol = 0; checked = 0
    for r in recs:
        for h in HORIZONS:
            info = r['pt'][h]
            if info is None: continue
            checked += 1
            if info[0] + info[1] > info[2] + 1e-6 or info[2] >= r['ct_ts']: viol += 1
    print('leakage check: observations', checked, 'violations', viol)
    cov = {}
    for h in HORIZONS:
        cov[h] = {'have': sum(1 for r in recs if r['p'][h] is not None),
                  'decided': sum(1 for r in recs if r['p'][h] is not None and (r['p'][h] < 0.01 or r['p'][h] > 0.99))}
    print('coverage', cov)

    def universe_filter(name):
        return {'all_nonsports': lambda r: r['cat'] != 'sports', 'politics': lambda r: r['cat'] == 'politics',
                'crypto': lambda r: r['cat'] == 'crypto', 'macro': lambda r: r['cat'] == 'macro',
                'sports': lambda r: r['cat'] == 'sports'}[name]
    sleeves = []
    for uni in ['all_nonsports', 'politics', 'crypto', 'macro', 'sports']:
        for band in [(0.05, 0.15), (0.15, 0.30), (0.30, 0.50), (0.05, 0.50)]:
            for h in ['T-7d', 'T-48h', 'T-24h']:
                sleeves.append({'id': f'NOBIAS|{uni}|{band[0]:.2f}-{band[1]:.2f}|{h}', 'fam': 'NOBIAS', 'uni': uni, 'side': 'NO', 'lo': band[0], 'hi': band[1], 'h': h, 'diag': uni == 'sports'})
    for uni in ['all_nonsports', 'sports']:
        for side, lo, hi, lab in [('YES', 0.85, 0.95, 'YES0.85-0.95'), ('YES', 0.90, 0.98, 'YES0.90-0.98'), ('NO', 0.02, 0.10, 'NO@YES0.02-0.10')]:
            for h in ['T-48h', 'T-24h', 'T-6h']:
                sleeves.append({'id': f'FLB|{uni}|{lab}|{h}', 'fam': 'FLB', 'uni': uni, 'side': side, 'lo': lo, 'hi': hi, 'h': h, 'diag': uni == 'sports'})

    def trades(sl, hs):
        uf = universe_filter(sl['uni']); out = []
        for r in recs:
            if not uf(r): continue
            p = r['p'][sl['h']]
            if p is None: continue
            if p < 0.01 or p > 0.99: continue
            if not (sl['lo'] <= p <= sl['hi']): continue
            if sl['side'] == 'NO':
                cost = (1 - p) + hs; payoff = 1.0 - r['y']
            else:
                cost = p + hs; payoff = float(r['y'])
            if cost >= 1.0: continue
            hold = HORIZONS[sl['h']] / 86400.0
            pnl = payoff - cost
            out.append({'m': r['m'], 'e': str(r['e']), 'month': r['month'], 'year': r['year'], 'w': r['w'], 'p': p, 'cost': cost,
                        'pnl': pnl, 'roi': pnl / cost, 'hold': hold, 'v': r['v'], 'cat': r['cat']})
        return out

    results = []
    for sl in sleeves:
        res = dict(sl)
        for hs in HALF_SPREADS:
            tr = trades(sl, hs)
            tag = f'hs{int(round(hs * 100))}'
            res[tag] = {'all': summarize(tr),
                        'IS': summarize([t for t in tr if t['year'] <= 2025]),
                        'OOS': summarize([t for t in tr if t['year'] == 2026])}
        tr0 = trades(sl, 0.0)
        res['breakeven_hs_cents'] = 100 * wmean([t['pnl'] for t in tr0], [t['w'] for t in tr0]) if tr0 else float('nan')
        tr0o = [t for t in tr0 if t['year'] == 2026]
        res['breakeven_hs_cents_OOS'] = 100 * wmean([t['pnl'] for t in tr0o], [t['w'] for t in tr0o]) if tr0o else float('nan')
        trp = [t for t in trades(sl, PRIMARY_HS) if t['year'] == 2026]
        res['OOS_liq100k'] = summarize([t for t in trp if t['v'] >= 100000])
        if trp:
            byev = {}
            for t in trp: byev[t['e']] = byev.get(t['e'], 0) + t['w'] * t['pnl']
            top2 = set(sorted(byev, key=lambda e: -byev[e])[:2])
            res['OOS_ex_top2'] = summarize([t for t in trp if t['e'] not in top2])
            mon = {}
            for t in trp: mon.setdefault(t['month'], []).append(t)
            res['OOS_monthly'] = {k: {'n': len(v), 'cents': round(100 * wmean([t['pnl'] for t in v], [t['w'] for t in v]), 3)} for k, v in sorted(mon.items())}
        results.append(res)

    def clean(p):
        return 1.0 if p is None or (isinstance(p, float) and math.isnan(p)) else p
    qs = bh([clean(r['hs1']['OOS'].get('ev_p')) if r['hs1']['OOS'].get('n', 0) >= 3 else 1.0 for r in results])
    for r, q in zip(results, qs): r['bh_q_OOS'] = float(q)
    qs = bh([clean(r['hs1']['all'].get('ev_p')) if r['hs1']['all'].get('n', 0) >= 3 else 1.0 for r in results])
    for r, q in zip(results, qs): r['bh_q_all'] = float(q)

    import collections
    out = {'n_sample': len(sample), 'n_scored': len(recs), 'audit': audit, 'coverage': cov, 'leak_violations': viol, 'leak_checked': checked,
           'sanity': sanity, 'sleeves': results,
           'sample_by_year_cat': {f'{k[0]}|{k[1]}': v for k, v in collections.Counter((r['year'], r['cat']) for r in recs).items()},
           'sample_by_month': dict(sorted(collections.Counter(r['month'] for r in recs).items()))}
    json.dump(out, open(RESULTS, 'w'), indent=1, default=float)
    print('wrote', RESULTS)
    # compact console table
    for r in results:
        o = r['hs1']['OOS']; a = r['hs1']['all']; z = r['hs0']['OOS']
        if o.get('n', 0) == 0:
            print(r['id'], 'n=0'); continue
        print(f"{r['id']:48s} nOOS {o['n']:4d} ev {o['events']:4d} | 0c {z['cents']:+6.2f}c | 1c {o['cents']:+6.2f}c evCI [{o['ev_ci_cents'][0]:+6.2f},{o['ev_ci_cents'][1]:+6.2f}] moCI [{o['mo_ci_cents'][0]:+6.2f},{o['mo_ci_cents'][1]:+6.2f}] roi {100*o['roi']:+6.2f}% ann {100*o['ann_capw']:+8.1f}% | IS1c {r['hs1']['IS'].get('cents', float('nan')):+6.2f} | BE {r['breakeven_hs_cents_OOS']:+5.2f}c | q {r['bh_q_OOS']:.3f}")

if __name__ == '__main__':
    st = sys.argv[1]
    {'sample': stage_sample, 'tokens': stage_tokens, 'history': stage_history, 'score': stage_score}[st]()
