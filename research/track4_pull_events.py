import json, time, urllib.request, collections
from pathlib import Path
OUT = Path('.')
UA = {'User-Agent': 'curl/8.7.1', 'Accept': '*/*'}
def get(url):
    import subprocess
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
            d = get(url); time.sleep(0.4)
            if not d: break
            for e in d:
                all_ev[e['id']] = e
            if len(d) < 100: break
            off += 100
            if closed == 'true' and off >= 1500: break
        print(tag, closed, 'total so far', len(all_ev), flush=True)
json.dump(list(all_ev.values()), open('polymarket_weather_events.json','w'))
c = collections.Counter()
for e in all_ev.values():
    t = e.get('title','')
    kind = 'high' if t.lower().startswith('highest temperature') else 'low' if t.lower().startswith('lowest temperature') else 'other'
    c[(kind, e.get('closed'))] += 1
print(c)
others = [e['title'] for e in all_ev.values() if not e.get('title','').lower().startswith(('highest temperature','lowest temperature'))]
print(len(others)); print(others[:60])

