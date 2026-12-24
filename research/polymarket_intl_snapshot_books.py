# Live CLOB snapshot of all open international (non-US) daily temperature events. Public, unauthenticated.
import json, subprocess, time, datetime, gzip, re
US = {'nyc','chicago','miami','los-angeles','austin','denver','houston','atlanta','dallas','seattle','san-francisco'}
def get(url):
    for i in range(3):
        p = subprocess.run(['curl','-s','--compressed','--max-time','40','-w','\n%{http_code}',url],capture_output=True)
        body, _, code = p.stdout.rpartition(b'\n')
        if code == b'200':
            return json.loads(body)
        print('HTTP', code, url, body[:200]); time.sleep(1.5)
    return None
ev = json.load(gzip.open('gamma_weather_events_fresh.json.gz'))
slugs = []
for e in ev:
    m = re.match(r'(highest|lowest)-temperature-in-(.+)-on-(november|december)-(\d+)-2026$', e['slug'])
    if m and m.group(2) not in US and not e.get('closed'):
        slugs.append(e['slug'])
t0 = datetime.datetime.now().astimezone().isoformat()
evs = []
for s in sorted(slugs):
    d = get(f'https://gamma-api.polymarket.com/events?slug={s}'); time.sleep(0.25)
    if d: evs.extend(d)
print('open intl events', len(slugs), 'fetched', len(evs), 'start', t0, flush=True)
books = {}; n = 0
for e in evs:
    for mk in e['markets']:
        toks = json.loads(mk['clobTokenIds']) if isinstance(mk['clobTokenIds'], str) else mk['clobTokenIds']
        for side, tok in zip(['yes','no'], toks):
            b = get(f'https://clob.polymarket.com/book?token_id={tok}')
            books[tok] = {'event': e['slug'], 'market': mk['slug'], 'side': side, 'fetched_at': datetime.datetime.now().astimezone().isoformat(), 'book': b}
            n += 1; time.sleep(0.1)
t1 = datetime.datetime.now().astimezone().isoformat()
stamp = datetime.datetime.now().strftime('%H%M')
with gzip.open(f'intl_books_{stamp}.json.gz','wt') as f:
    json.dump({'start': t0, 'end': t1, 'events': evs, 'books': books}, f)
print('books', n, 'end', t1, 'file', f'intl_books_{stamp}.json.gz')
