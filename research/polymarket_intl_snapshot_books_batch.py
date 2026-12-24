# Fast same-time CLOB snapshot (batch POST /books) of open daily-temperature events, international + US.
import json, gzip, re, subprocess, datetime, time
US = {'nyc','chicago','miami','los-angeles','austin','denver','houston','atlanta','dallas','seattle','san-francisco'}
ev = json.load(gzip.open('gamma_weather_events_fresh.json.gz'))
slugs = [e['slug'] for e in ev if re.match(r'(highest|lowest)-temperature-in-.+-on-december-\d+-2026$', e['slug']) and not e.get('closed')]
def curl(args):
    for i in range(3):
        p = subprocess.run(['curl','-s','--compressed','--max-time','40'] + args, capture_output=True)
        try: return json.loads(p.stdout)
        except Exception: time.sleep(2)
    return None
t0 = datetime.datetime.now().astimezone().isoformat()
evs = []
for s in sorted(slugs):
    d = curl([f'https://gamma-api.polymarket.com/events?slug={s}'])
    if d: evs.extend(d)
toks = []
for e in evs:
    for mk in e['markets']:
        t = json.loads(mk['clobTokenIds']) if isinstance(mk['clobTokenIds'], str) else mk['clobTokenIds']
        toks.extend(t)
books = {}
for i in range(0, len(toks), 100):
    chunk = toks[i:i+100]
    res = curl(['-X','POST','-H','Content-Type: application/json','https://clob.polymarket.com/books','-d', json.dumps([{'token_id': t} for t in chunk])])
    ts = datetime.datetime.now().astimezone().isoformat()
    for b in res or []:
        books[b['asset_id']] = {'book': b, 'fetched_at': ts}
    time.sleep(0.3)
t1 = datetime.datetime.now().astimezone().isoformat()
stamp = datetime.datetime.now().strftime('%H%M')
with gzip.open(f'all_books_batch_{stamp}.json.gz', 'wt') as f:
    json.dump({'start': t0, 'end': t1, 'events': evs, 'books': books}, f)
print('events', len(evs), 'tokens', len(toks), 'books', len(books), t0, t1, f'all_books_batch_{stamp}.json.gz')
