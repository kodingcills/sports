# Fresh Gamma catalog pull for international daily-temperature events (public, unauthenticated).
import json, time, subprocess, gzip, collections
def get(url):
    for i in range(4):
        try:
            out = subprocess.run(['curl','-s','--compressed','--max-time','40',url],capture_output=True,check=True).stdout
            return json.loads(out)
        except Exception as e:
            print('retry', url, e); time.sleep(2 + 2*i)
    raise RuntimeError(url)
all_ev = {}
for tag in ['84', '103040', '104615']:
    for closed in ['false', 'true']:
        off = 0
        while True:
            url = f'https://gamma-api.polymarket.com/events?tag_id={tag}&closed={closed}&limit=100&offset={off}&order=endDate&ascending=false'
            d = get(url); time.sleep(0.35)
            if isinstance(d, dict):
                print('dict response at', tag, closed, off, str(d)[:200], flush=True)
                d = d.get('data') or d.get('events') or []
            if not isinstance(d, list): print('bad', type(d)); break
            if not d: break
            for e in d:
                all_ev[e['id']] = e
            if len(d) < 100: break
            off += 100
        print(tag, closed, 'pages done at offset', off, 'total', len(all_ev), flush=True)
with gzip.open('gamma_weather_events_fresh.json.gz','wt') as f:
    json.dump(list(all_ev.values()), f)
print('saved', len(all_ev))
