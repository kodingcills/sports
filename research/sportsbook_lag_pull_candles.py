#!/usr/bin/env python3
"""Pull 1-minute Kalshi candles for live-tier settled 2026 NFL/EPL game markets over
[kickoff-26h, kickoff+5m]. Paced via kget (>=1.7s gap, global 75-call cap)."""
import json, sys, datetime as dt
from zoneinfo import ZoneInfo
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "sportsbook_lag"))
from kget import get, calls
D = Path(__file__).resolve().parent
U = dt.timezone.utc
MON = {'JAN':1,'FEB':2,'MAR':3,'APR':4,'MAY':5,'JUN':6,'JUL':7,'AUG':8,'SEP':9,'OCT':10,'NOV':11,'DEC':12}
NFL_MAP = {'JAC': 'JAX', 'LAR': 'LA'}
EPL_MAP = {'ARS':'Arsenal','AVL':'Aston Villa','BOU':'Bournemouth','BRE':'Brentford','BRI':'Brighton','CFC':'Chelsea','COV':'Coventry','CRY':'Crystal Palace','EVE':'Everton','FUL':'Fulham','HUL':'Hull','IPS':'Ipswich','LEE':'Leeds','LFC':'Liverpool','MCI':'Man City','MUN':'Man United','NEW':'Newcastle','NFO':"Nott'm Forest",'SUN':'Sunderland','TOT':'Tottenham'}

def edate(e):
    s = e.split('-')[1]
    return dt.date(2000+int(s[:2]), MON[s[2:5]], int(s[5:7]))

def nfl_games():
    g = pd.read_csv(D/'games.csv')
    g = g[(g.season == 2026) & g.home_score.notna()]
    out = {}
    for _, r in g.iterrows():
        k = dt.datetime.fromisoformat(f"{r.gameday} {r.gametime}").replace(tzinfo=ZoneInfo('America/New_York')).astimezone(U)
        out[(r.gameday, r.away_team, r.home_team)] = k
    return out

def epl_games():
    e = pd.read_csv(D/'E0.csv', encoding='utf-8-sig')
    out = {}
    for _, r in e.iterrows():
        d = dt.datetime.strptime(r.Date, '%d/%m/%Y').date()
        k = dt.datetime.fromisoformat(f"{d} {r.Time}").replace(tzinfo=ZoneInfo('Europe/London')).astimezone(U)
        out[(str(d), r.HomeTeam, r.AwayTeam)] = k
    return out

def split_codes(s, codes):
    hits = [(a, b) for i in range(2, len(s)-1) for a, b in [(s[:i], s[i:])] if a in codes and b in codes]
    return hits

def main():
    series = sys.argv[1]
    live = json.loads((D/f'settled_{series}_live_p0.json').read_text())['markets']
    ev = {}
    for m in live:
        ev.setdefault(m['event_ticker'], []).append(m)
    plan = []
    unmatched = []
    if series == 'KXNFLGAME':
        G = nfl_games()
        codes = set(NFL_MAP.get(c, c) for pair in G for c in pair[1:]) | set()
        kcodes = set()
        for e in ev:
            kcodes |= set()
        for key, k in G.items():
            pass
        allk = set(m['ticker'].split('-')[2] for m in live)
        for e, ms in ev.items():
            d = edate(e); s = e.split('-')[1][7:]
            found = None
            for i in range(2, len(s)-1):
                a, h = s[:i], s[i:]
                if a in allk and h in allk:
                    key = (str(d), NFL_MAP.get(a, a), NFL_MAP.get(h, h))
                    if key in G:
                        found = (key, G[key]); break
            if not found:
                unmatched.append(e); continue
            plan.append((e, found[0], found[1], [m['ticker'] for m in ms]))
    else:
        G = epl_games()
        allk = set(EPL_MAP)
        for e, ms in ev.items():
            d = edate(e); s = e.split('-')[1][7:]
            found = None
            for i in range(2, len(s)-1):
                h, a = s[:i], s[i:]
                if h in allk and a in allk:
                    key = (str(d), EPL_MAP[h], EPL_MAP[a])
                    if key in G:
                        found = (key, G[key]); break
            if not found:
                unmatched.append(e); continue
            plan.append((e, found[0], found[1], [m['ticker'] for m in ms]))
    print(series, 'live events', len(ev), 'matched', len(plan), 'unmatched', unmatched)
    # sanity: occurrence (expected end) minus kickoff
    occ = {m['event_ticker']: m.get('occurrence_datetime') for m in live}
    diffs = []
    for e, key, k, t in plan:
        o = occ.get(e)
        if o:
            diffs.append(round((dt.datetime.fromisoformat(o.replace('Z', '+00:00')) - k).total_seconds()/3600, 2))
    print('occurrence - kickoff hours distribution:', pd.Series(diffs).value_counts().sort_index().to_dict())
    json.dump([{'event': e, 'key': list(key), 'kickoff_utc': k.isoformat(), 'tickers': t} for e, key, k, t in plan], open(D/f'plan_{series}.json', 'w'), indent=0)
    if '--dry' in sys.argv:
        return
    # batch by kickoff proximity
    plan.sort(key=lambda x: x[2])
    out = {}
    batch = []
    def flush(batch):
        if not batch: return
        tks = [t for b in batch for t in b[3]]
        a = min(b[2] for b in batch) - dt.timedelta(hours=26)
        z = max(b[2] for b in batch) + dt.timedelta(minutes=5)
        d = get('/markets/candlesticks', {'market_tickers': ','.join(tks), 'start_ts': int(a.timestamp()), 'end_ts': int(z.timestamp()), 'period_interval': 1})
        got = {m['market_ticker']: m.get('candlesticks', []) for m in d.get('markets', [])}
        for t in tks:
            out[t] = got.get(t)
        print('batch', len(tks), 'tickers window h', round((z-a).total_seconds()/3600, 1), 'missing', sum(1 for t in tks if not got.get(t)), 'calls', calls(), flush=True)
    for b in plan:
        trial = batch + [b]
        a = min(x[2] for x in trial) - dt.timedelta(hours=26)
        z = max(x[2] for x in trial) + dt.timedelta(minutes=5)
        n = sum(len(x[3]) for x in trial)
        if batch and (n > 100 or n * ((z-a).total_seconds()/60 + 1) > 9500):
            flush(batch); batch = [b]
        else:
            batch = trial
    flush(batch)
    (D/f'candles_{series}.json').write_text(json.dumps(out))
    print('saved', len(out), 'tickers; calls', calls())

main()
