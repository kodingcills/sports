import json, gzip, subprocess, time, re, datetime
ev = json.load(gzip.open('polymarket_weather_events.json.gz'))
US = {'nyc','chicago','miami','los angeles','austin','denver','houston','atlanta','dallas','seattle','san francisco'}
MON={m:i for i,m in enumerate(['january','february','march','april','may','june','july','august','september','october','november','december'],1)}
out = {}
n = 0; fail = 0
for e in ev:
    m = re.match(r'(highest|lowest) temperature in (.+?) on ([a-z]+) (\d+)(?:,? (\d{4}))?\??$', e['title'].lower())
    if not m or m.group(2) not in US or not e.get('closed'): continue
    d = datetime.date(2026, MON[m.group(3)], int(m.group(4)))
    if d.month != 12: continue
    for mk in e['markets']:
        tok = json.loads(mk['clobTokenIds'])[0]
        url = f'https://data-api.polymarket.com/v2/prices-history?token_id={tok}&interval=all&bucket_seconds=3600'
        ok = False
        for i in range(3):
            p = subprocess.run(['curl','-s','--compressed','--max-time','40',url], capture_output=True)
            try:
                dd = json.loads(p.stdout); out[tok] = {'event': e['slug'], 'market': mk['slug'], 'title': mk['groupItemTitle'],
                    'winner': json.loads(mk['outcomePrices'])[0] in ('1','1.0'), 'history': dd.get('data', [])}
                ok = True; break
            except Exception:
                time.sleep(2)
        n += 1; fail += (not ok)
        time.sleep(0.15)
    if n % 220 == 0: print('progress', n, 'fail', fail, flush=True)
with gzip.open('poly_price_history_us_dec.json.gz', 'wt') as f:
    json.dump(out, f)
print('done tokens', n, 'fail', fail)

