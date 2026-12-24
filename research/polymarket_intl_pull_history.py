# Hourly CLOB price history for settled international daily high-temperature events (Nov 27 - Dec 23) + US highs Dec 4-23 for comparison.
import json, gzip, subprocess, time, re, sys
from concurrent.futures import ThreadPoolExecutor
US = {'nyc','chicago','miami','los-angeles','austin','denver','houston','atlanta','dallas','seattle','san-francisco'}
ev = json.load(gzip.open('gamma_weather_events_fresh.json.gz'))
out = {}
try:
    out = json.load(gzip.open('intl_price_history.json.gz'))
except Exception: pass
todo = []
for e in ev:
    m = re.match(r'highest-temperature-in-(.+)-on-(november|december)-(\d+)-2026$', e['slug'])
    if not m or not e.get('closed'): continue
    day = int(m.group(3))
    if m.group(2) == 'december' and day > 23: continue
    if m.group(1) in US and (m.group(2) != 'december' or day < 4): continue
    todo.append(e)
print('events', len(todo), flush=True)
n = 0; fail = 0
jobs = []
for e in todo:
    for mk in e['markets']:
        tok = json.loads(mk['clobTokenIds'])[0]
        if tok in out and out[tok].get('history') is not None: continue
        jobs.append((e, mk, tok))
print('todo tokens', len(jobs), flush=True)
def fetch(job):
    e, mk, tok = job
    url = f'https://data-api.polymarket.com/v2/prices-history?token_id={tok}&interval=all&bucket_seconds=3600'
    for i in range(5):
        p = subprocess.run(['curl','-s','--compressed','--max-time','40',url], capture_output=True)
        try:
            dd = json.loads(p.stdout)
            if 'data' not in dd: raise ValueError(str(dd)[:100])
            return tok, {'event': e['slug'], 'market': mk['slug'], 'title': mk['groupItemTitle'],
                'winner': json.loads(mk['outcomePrices'])[0] in ('1','1.0'), 'history': dd.get('data', [])}
        except Exception:
            time.sleep(2 + 3*i)
    return tok, None
with ThreadPoolExecutor(6) as ex:
    for tok, rec in ex.map(fetch, jobs):
        n += 1
        if rec is None: fail += 1
        else: out[tok] = rec
        if n % 550 == 0:
            with gzip.open('intl_price_history.json.gz','wt') as f: json.dump(out, f)
            print('progress', n, 'fail', fail, flush=True)
with gzip.open('intl_price_history.json.gz','wt') as f: json.dump(out, f)
print('done tokens', n, 'fail', fail, 'stored', len(out))
