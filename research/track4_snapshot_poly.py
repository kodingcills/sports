import json, subprocess, time, datetime, gzip, re
from pathlib import Path
def get(url):
    for i in range(3):
        p = subprocess.run(['curl','-s','--compressed','--max-time','40','-w','\\n%{http_code}',url],capture_output=True)
        body, _, code = p.stdout.rpartition(b'\n')
        if code == b'200':
            return json.loads(body)
        print('HTTP', code, url, body[:200]); time.sleep(1.5)
    return None
t0 = datetime.datetime.now().astimezone().isoformat()
evs = []
for slug_city in ['atlanta','austin','chicago','dallas','denver','houston','los-angeles','miami','nyc','san-francisco','seattle']:
    for day in ['december-24','december-25','december-26']:
        for kind in ['highest','lowest']:
            slug = f'{kind}-temperature-in-{slug_city}-on-{day}-2026'
            d = get(f'https://gamma-api.polymarket.com/events?slug={slug}')
            time.sleep(0.3)
            if d: evs.extend(d)
print('events fetched', len(evs), 'snapshot start', t0)
books = {}
n = 0
for e in evs:
    for m in e['markets']:
        toks = json.loads(m['clobTokenIds']) if isinstance(m['clobTokenIds'], str) else m['clobTokenIds']
        for side, tok in zip(['yes','no'], toks):
            b = get(f'https://clob.polymarket.com/book?token_id={tok}')
            books[tok] = {'event': e['slug'], 'market': m['slug'], 'side': side, 'fetched_at': datetime.datetime.now().astimezone().isoformat(), 'book': b}
            n += 1
            time.sleep(0.12)
t1 = datetime.datetime.now().astimezone().isoformat()
stamp = datetime.datetime.now().strftime('%H%M')
with gzip.open(f'poly_snapshot_{stamp}.json.gz','wt') as f:
    json.dump({'start': t0, 'end': t1, 'events': evs, 'books': books}, f)
print('books', n, 'end', t1, 'file', f'poly_snapshot_{stamp}.json.gz')

