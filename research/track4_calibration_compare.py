import json, gzip, re, datetime, collections, math
import duckdb
from zoneinfo import ZoneInfo
UTC = datetime.timezone.utc
hist = json.load(gzip.open('poly_price_history_us_dec.json.gz'))
ev = {e['slug']: e for e in json.load(gzip.open('polymarket_weather_events.json.gz'))}
CITY = {'nyc': ('KLGA','KXHIGHNY','KNYC','America/New_York'), 'chicago': ('KORD','KXHIGHCHI','KMDW','America/Chicago'), 'miami': ('KMIA','KXHIGHMIA','KMIA','America/New_York'),
 'los angeles': ('KLAX','KXHIGHLAX','KLAX','America/Los_Angeles'), 'austin': ('KAUS','KXHIGHAUS','KAUS','America/Chicago'), 'denver': ('KDEN','KXHIGHDEN','KDEN','America/Denver'),
 'houston': ('KHOU','KXHIGHTHOU','KHOU','America/Chicago'), 'atlanta': ('KATL','KXHIGHTATL','KATL','America/New_York'), 'dallas': ('KDAL','KXHIGHTDAL','KDFW','America/Chicago'),
 'seattle': ('KSEA','KXHIGHTSEA','KSEA','America/Los_Angeles'), 'san francisco': ('KSFO','KXHIGHTSFO','KSFO','America/Los_Angeles')}
KALSHI5 = {'KXHIGHNY', 'KXHIGHCHI', 'KXHIGHMIA', 'KXHIGHAUS', 'KXHIGHDEN'}
MON={m:i for i,m in enumerate(['january','february','march','april','may','june','july','august','september','october','november','december'],1)}
def bounds(title):
    t = title.replace('\u00b0F', '')
    nums = [int(x) for x in re.findall(r'(?<![0-9])-?[0-9]+', t)]
    if 'below' in t: return (-999, nums[0])
    if 'higher' in t or 'above' in t: return (nums[0], 999)
    return (nums[0], nums[-1])

# group poly histories by event
by_event = collections.defaultdict(list)
for tok, v in hist.items():
    by_event[v['event']].append(v)

def price_asof(history, ts):
    best = None
    for h in history:
        if h['timestamp'] <= ts: best = h['price']
        else: break
    return best

def kalshi_interval(ticker, allt):
    suf = ticker.split('-')[-1]
    if suf.startswith('B'):
        c = float(suf[1:]); return (int(round(c - 0.5)), int(round(c + 0.5)))
    x = int(suf[1:])
    ts = sorted(int(t.split('-')[-1][1:]) for t in allt if t.split('-')[-1].startswith('T'))
    return (-999, x - 1) if x == ts[0] else (x + 1, 999)

con = duckdb.connect('../../data/dev_1y.duckdb', read_only=True)
kc = collections.defaultdict(list)
for t, ts, bid, ask, pc, pp in con.execute("select market_ticker, end_period_ts, yes_bid_close, yes_ask_close, price_close, price_previous from kalshi_candles where period_interval_min=60 and market_ticker like '%-26DEC%'").fetchall():
    kc[t].append((ts.replace(tzinfo=UTC).timestamp() if ts.tzinfo is None else ts.timestamp(), bid, ask, pc, pp))
for t in kc: kc[t].sort()
kres = {}
for t, res in con.execute("select ticker, result from kalshi_markets where ticker like '%-26DEC%'").fetchall():
    kres[t] = res

def k_asof(t, ts):
    best = None
    for row in kc.get(t, []):
        if row[0] <= ts: best = row
        else: break
    if best is None: return None, None
    _, bid, ask, pc, pp = best
    bid = float(bid) if bid is not None else None; ask = float(ask) if ask is not None else None
    mid = (bid + ask) / 2 if bid is not None and ask is not None and ask > 0 else None
    last = float(pc) if pc is not None else (float(pp) if pp is not None else None)
    return mid, last

rows = []
for slug, lst in by_event.items():
    e = ev[slug]
    m = re.match(r'highest temperature in (.+?) on ([a-z]+) ([0-9]+)', e['title'].lower())
    if not m: continue
    city = m.group(1); day = int(m.group(3))
    if city not in CITY: continue
    d = datetime.date(2026, 12, day)
    pstn, kser, kstn, tz = CITY[city]
    if not (datetime.date(2026,12,4) <= d <= datetime.date(2026,12,18)): continue
    brackets = []
    for v in lst:
        lo, hi = bounds(v['title'])
        brackets.append({'title': v['title'], 'lo': lo, 'hi': hi, 'win': v['winner'], 'hist': sorted(v['history'], key=lambda h: h['timestamp'])})
    for hour in [6, 10]:
        tloc = datetime.datetime(2026, 12, day, hour, 0, tzinfo=ZoneInfo(tz))
        ts = tloc.timestamp()
        ps = [price_asof(b['hist'], ts) for b in brackets]
        if any(p is None for p in ps): continue
        s = sum(ps)
        pn = [p / s for p in ps]
        row = {'city': city, 'date': d.isoformat(), 'hour_local': hour, 'poly_sum_raw': round(s, 4),
               'poly_brier': sum((p - (1 if b['win'] else 0)) ** 2 for p, b in zip(pn, brackets)),
               'poly_logloss': -math.log(max(1e-4, sum(p for p, b in zip(pn, brackets) if b['win']))),
               'poly_top_prob': max(pn), 'poly_top_hit': brackets[max(range(len(pn)), key=lambda i: pn[i])]['win'],
               'poly_station': pstn, 'kalshi_station': kstn}
        if kser in KALSHI5:
            dd = d.strftime('%y%b%d').upper()
            kt = sorted(t for t in kc if t.startswith(f'{kser}-{dd}-'))
            if kt:
                mids = []; lasts = []; wins = []; ivs = []
                for t in kt:
                    mid, last = k_asof(t, ts)
                    mids.append(mid if mid is not None else last); lasts.append(last)
                    wins.append(kres.get(t) == 'yes'); ivs.append(kalshi_interval(t, kt))
                if all(x is not None for x in mids) and sum(mids) > 0:
                    s2 = sum(mids); kn = [x / s2 for x in mids]
                    row['kalshi_sum_raw'] = round(s2, 4)
                    row['kalshi_brier'] = sum((p - (1 if w else 0)) ** 2 for p, w in zip(kn, wins))
                    row['kalshi_logloss'] = -math.log(max(1e-4, sum(p for p, w in zip(kn, wins) if w)))
                    row['kalshi_top_prob'] = max(kn); row['kalshi_top_hit'] = wins[max(range(len(kn)), key=lambda i: kn[i])]
                    # cross-mapped: Kalshi bracket probs mapped to poly bracket labels when exact match, and poly's calibration on its own outcome
                    # Evaluate poly prob of the Kalshi-equivalent bracket vs Kalshi outcome for exact-match brackets
                    ex = []
                    for i, (lo, hi) in enumerate(ivs):
                        inside = [j for j, b in enumerate(brackets) if b['lo'] >= lo and b['hi'] <= hi]
                        if len(inside) == 1 and brackets[inside[0]]['lo'] == lo and brackets[inside[0]]['hi'] == hi:
                            j = inside[0]
                            ex.append({'interval': [lo, hi], 'k_prob': kn[i], 'p_prob': pn[j], 'k_win': wins[i], 'p_win': brackets[j]['win']})
                    row['exact'] = ex
        rows.append(row)

def agg(rows, key, cond=lambda r: True):
    xs = [r[key] for r in rows if cond(r) and key in r]
    return (round(sum(xs) / len(xs), 4), len(xs)) if xs else (None, 0)

summary = {}
for hour in [6, 10]:
    rh = [r for r in rows if r['hour_local'] == hour]
    summary[f'poly_all_11_cities_{hour}h'] = {'brier': agg(rh, 'poly_brier'), 'logloss': agg(rh, 'poly_logloss'), 'top_hit': agg(rh, 'poly_top_hit'), 'top_prob': agg(rh, 'poly_top_prob')}
    rk = [r for r in rh if 'kalshi_brier' in r]
    summary[f'poly_5_kalshi_cities_{hour}h'] = {'brier': agg(rk, 'poly_brier'), 'logloss': agg(rk, 'poly_logloss'), 'top_hit': agg(rk, 'poly_top_hit'), 'top_prob': agg(rk, 'poly_top_prob')}
    summary[f'kalshi_5_cities_{hour}h'] = {'brier': agg(rk, 'kalshi_brier'), 'logloss': agg(rk, 'kalshi_logloss'), 'top_hit': agg(rk, 'kalshi_top_hit'), 'top_prob': agg(rk, 'kalshi_top_prob')}
    # paired diff poly - kalshi brier
    diffs = [r['poly_brier'] - r['kalshi_brier'] for r in rk]
    if diffs:
        mu = sum(diffs) / len(diffs); sd = (sum((x - mu) ** 2 for x in diffs) / max(1, len(diffs) - 1)) ** 0.5
        summary[f'paired_brier_poly_minus_kalshi_{hour}h'] = {'mean': round(mu, 4), 'se': round(sd / len(diffs) ** 0.5, 4), 'n': len(diffs)}
    bycity = {}
    for c in sorted(set(r['city'] for r in rh)):
        rc = [r for r in rh if r['city'] == c]
        bycity[c] = {'poly_brier': agg(rc, 'poly_brier'), 'kalshi_brier': agg(rc, 'kalshi_brier')}
    summary[f'by_city_{hour}h'] = bycity
    # exact bracket binary calibration / brier
    ex = [x for r in rk for x in r.get('exact', [])]
    if ex:
        summary[f'exact_bracket_binary_{hour}h'] = {
            'n': len(ex),
            'poly_brier_vs_poly_outcome': round(sum((x['p_prob'] - x['p_win']) ** 2 for x in ex) / len(ex), 4),
            'kalshi_brier_vs_kalshi_outcome': round(sum((x['k_prob'] - x['k_win']) ** 2 for x in ex) / len(ex), 4),
            'poly_brier_vs_kalshi_outcome': round(sum((x['p_prob'] - x['k_win']) ** 2 for x in ex) / len(ex), 4),
            'kalshi_brier_vs_poly_outcome': round(sum((x['k_prob'] - x['p_win']) ** 2 for x in ex) / len(ex), 4),
            'mean_abs_prob_diff': round(sum(abs(x['p_prob'] - x['k_prob']) for x in ex) / len(ex), 4),
            'outcome_disagree_rate': round(sum(x['p_win'] != x['k_win'] for x in ex) / len(ex), 4),
            'contested_n': sum(1 for x in ex if 0.1 <= x['k_prob'] <= 0.9),
            'contested_mean_abs_prob_diff': round(sum(abs(x['p_prob'] - x['k_prob']) for x in ex if 0.1 <= x['k_prob'] <= 0.9) / max(1, sum(1 for x in ex if 0.1 <= x['k_prob'] <= 0.9)), 4),
        }
json.dump({'rows': rows, 'summary': summary}, open('calibration_compare.json', 'w'), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))

