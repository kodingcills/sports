#!/usr/bin/env python3
"""In-play Kalshi sports falsification: KXNBAGAME and KXNFLGAME, December 2026.

$0 offline study. Public, unauthenticated Kalshi REST only (series metadata, settled markets,
batch 1-minute candlesticks) plus free ESPN scoreboards and game summaries (play-by-play with
wallclock timestamps and ESPN win probability). No live orders, no BigQuery, no paid APIs.

Stages (run in order; every Kalshi GET goes through the cross-process pacer below):
  pull     - series fee metadata, settled markets, ESPN schedules, 1-minute candles, ESPN PBP
  panel    - home-side in-play minute panel with causally aligned ESPN game state / win prob
  analyze  - tests A-D with game-cluster bootstrap (2,000 resamples), writes results.json

Cache lives under data/spl92/ (gitignored). Usage:
  python research/inplay_sports_falsification.py [pull|panel|analyze|all]

Kalshi pacing: fcntl.flock on data/.kalshi_rest_pace.lock, timestamp in
data/.kalshi_rest_pace.ts, >= 1.25 s between request starts across processes, exponential
backoff on 429/5xx, hard cap 140 calls.
"""
import fcntl
import gzip
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
D = REPO / "data" / "spl92"
LOCK_PATH = REPO / "data" / ".kalshi_rest_pace.lock"
TS_PATH = REPO / "data" / ".kalshi_rest_pace.ts"
LOG_PATH = D / "request_log.jsonl"
BASE = "https://api.elections.kalshi.com/trade-api/v2"
MIN_GAP = 1.25
HARD_CAP = 140
SERIES = {"KXNBAGAME": ("NBA", "basketball/nba"), "KXNFLGAME": ("NFL", "football/nfl")}

TAKER = 0.07    # taker fee = 0.07 * p * (1-p) * fee_multiplier
MAKER = 0.0175  # maker fee on fee_type=quadratic_with_maker_fees: 0.0175 * p * (1-p) * fee_multiplier
B = 2000
RNG = np.random.default_rng(20261227)


def taker_fee(p):
    return TAKER * p * (1 - p)


def maker_fee(p):
    return MAKER * p * (1 - p)


# ----------------------------------------------------------------- Kalshi REST
def count_calls():
    if not LOG_PATH.exists():
        return 0
    with open(LOG_PATH) as fh:
        return sum(1 for _ in fh)


def _slot():
    with open(LOCK_PATH, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            now = time.time()
            last = 0.0
            if TS_PATH.exists():
                try:
                    last = float(TS_PATH.read_text().strip())
                except Exception:
                    last = 0.0
            wait = MIN_GAP - (now - last)
            if wait > 0:
                time.sleep(wait)
            t0 = time.time()
            TS_PATH.write_text(f"{t0:.6f}\n")
            return t0
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def kget(path, params=None, max_retries=6):
    D.mkdir(parents=True, exist_ok=True)
    qs = urllib.parse.urlencode(params) if params else ""
    url = BASE + path + (("?" + qs) if qs else "")
    for attempt in range(max_retries):
        n = count_calls()
        if n >= HARD_CAP:
            raise RuntimeError(f"Hard REST cap {HARD_CAP} reached")
        t0 = _slot()
        status, body, err = 0, None, None
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "sports-research-readonly/1.0"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                status = resp.status
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            status, err = e.code, str(e)
        except Exception as e:
            status, err = -1, str(e)
        with open(LOG_PATH, "a") as logf:
            logf.write(json.dumps({"n": n + 1, "start_unix": round(t0, 4), "path": path, "params": params, "status": status, "attempt": attempt, "err": err}) + "\n")
        if status == 200:
            return body
        if status == 429 or status >= 500 or status == -1:
            time.sleep(min(60.0, 4.0 * (2 ** attempt)))
            continue
        raise RuntimeError(f"HTTP {status} on {path}: {err}")
    raise RuntimeError(f"Retries exhausted on {path}")


def eget(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return json.loads(urllib.request.urlopen(req, timeout=40).read())


def pull():
    import datetime as dt
    D.mkdir(parents=True, exist_ok=True)
    for s in SERIES:
        p = D / f"series_{s}.json"
        if not p.exists():
            p.write_text(json.dumps(kget(f"/series/{s}"), indent=1))
        if not list(D.glob(f"settled_{s}_p*.json.gz")):
            cur, page = None, 0
            while True:
                prm = {"series_ticker": s, "status": "settled", "limit": 1000}
                if cur:
                    prm["cursor"] = cur
                d = kget("/markets", prm)
                (D / f"settled_{s}_p{page}.json.gz").write_bytes(gzip.compress(json.dumps(d).encode()))
                cur = d.get("cursor")
                page += 1
                if not cur or not d.get("markets") or page >= 4:
                    break
    # ESPN schedules (free, not Kalshi)
    if not (D / "espn_games.parquet").exists():
        rows = []
        d0 = dt.date(2026, 11, 30)
        while d0 <= dt.date(2026, 12, 27):
            ds = d0.strftime("%Y%m%d")
            for lg, path in [(v[0], v[1]) for v in SERIES.values()]:
                j = eget(f"https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard?dates={ds}")
                for ev in j.get("events", []):
                    c = ev["competitions"][0]
                    t = {x["homeAway"]: x for x in c["competitors"]}
                    rows.append(dict(league=lg, espn_event_id=ev["id"], date_param=ds, start_utc=ev["date"],
                                     status=ev["status"]["type"]["name"], completed=ev["status"]["type"].get("completed"),
                                     home=t["home"]["team"]["abbreviation"], away=t["away"]["team"]["abbreviation"],
                                     home_score=t["home"].get("score"), away_score=t["away"].get("score")))
                time.sleep(0.3)
            d0 += dt.timedelta(days=1)
        pd.DataFrame(rows).drop_duplicates(["league", "espn_event_id"]).to_parquet(D / "espn_games.parquet", index=False)
    match_markets()
    pull_candles()
    pull_espn_pbp()


MON = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}
E2K = {"UTAH": "UTA", "WSH": "WAS", "NO": "NOP", "GS": "GS", "SA": "SAS", "NY": "NYK", "JAX": "JAC"}
# Kalshi NFL tickers spell the Saints "NO" (e.g. KXNFLGAME-26DEC06GBNO); ESPN spells them "NO" too.
E2K_NFL = {"WSH": "WAS", "JAX": "JAC"}


def match_markets():
    import datetime as dt
    g = pd.read_parquet(D / "espn_games.parquet")
    g = g[g.completed == True].copy()
    g["start"] = pd.to_datetime(g.start_utc)
    out = []
    for s, (lg, _) in SERIES.items():
        ms = []
        for p in sorted(D.glob(f"settled_{s}_p*.json.gz")):
            ms += json.loads(gzip.decompress(p.read_bytes()))["markets"]
        ev = {}
        for m in ms:
            ev.setdefault(m["event_ticker"], []).append(m)
        gg = g[g.league == lg]
        amap = E2K_NFL if lg == "NFL" else E2K
        for e, lst in ev.items():
            part = e.split("-")[1]
            d = dt.date(2000 + int(part[:2]), MON[part[2:5]], int(part[5:7]))
            teams = part[7:]
            cands = []
            for _, r in gg.iterrows():
                if (r.start - pd.Timedelta(hours=5)).date() != d:
                    continue
                h, a = amap.get(r.home, r.home), amap.get(r.away, r.away)
                if teams in (a + h, h + a):
                    cands.append((r, a, h))
            if len(cands) != 1:
                continue
            r, a, h = cands[0]
            for m in lst:
                out.append(dict(series=s, league=lg, event=e, ticker=m["ticker"], side=m["ticker"].split("-")[-1],
                                result=m["result"], settlement_value=float(m["settlement_value_dollars"]),
                                volume=float(m["volume_fp"]), close_time=m["close_time"], espn_event_id=r.espn_event_id,
                                start_utc=r.start_utc, home=h, away=a, home_score=int(r.home_score),
                                away_score=int(r.away_score), date_et=str(d)))
    pd.DataFrame(out).to_parquet(D / "markets_matched.parquet", index=False)


def pull_candles(gap_min=60):
    df = pd.read_parquet(D / "markets_matched.parquet")
    df = df[df.date_et >= "2026-12-01"]
    ev = df.groupby(["series", "event"]).agg(start=("start_utc", "first"), close=("close_time", "first"),
                                             tickers=("ticker", lambda x: sorted(x))).reset_index()
    ev["start"] = pd.to_datetime(ev.start)
    ev["close"] = pd.to_datetime(ev.close)
    outp = D / "candles_1m.json.gz"
    cache = json.loads(gzip.decompress(outp.read_bytes())) if outp.exists() else {}
    for s, g in ev.groupby("series"):
        g = g.sort_values("start")
        clusters, cur = [], []
        for _, r in g.iterrows():
            if cur and (r.start - cur[0].start).total_seconds() / 60 <= gap_min:
                cur.append(r)
            else:
                if cur:
                    clusters.append(cur)
                cur = [r]
        clusters.append(cur)
        for c in clusters:
            a = int((min(x.start for x in c) - pd.Timedelta(minutes=10)).timestamp())
            z = int((max(x.close for x in c) + pd.Timedelta(minutes=2)).timestamp())
            tks = [t for x in c for t in x.tickers if t not in cache]
            if not tks:
                continue
            resp = kget("/markets/candlesticks", {"market_tickers": ",".join(tks), "start_ts": a, "end_ts": z, "period_interval": 1})
            got = {m["market_ticker"]: m.get("candlesticks", []) for m in resp.get("markets", [])}
            for t in tks:
                cache[t] = got.get(t, [])
            outp.write_bytes(gzip.compress(json.dumps(cache).encode()))


def pull_espn_pbp():
    pdir = D / "espn_pbp"
    pdir.mkdir(exist_ok=True)
    df = pd.read_parquet(D / "markets_matched.parquet")
    df = df[df.date_et >= "2026-12-01"]
    for _, r in df.groupby(["league", "espn_event_id"]).size().reset_index().iterrows():
        p = pdir / f"{r.league}_{r.espn_event_id}.json.gz"
        if p.exists():
            continue
        path = "basketball/nba" if r.league == "NBA" else "football/nfl"
        p.write_bytes(gzip.compress(json.dumps(eget(f"https://site.api.espn.com/apis/site/v2/sports/{path}/summary?event={r.espn_event_id}")).encode()))
        time.sleep(0.25)


def build_panel():
    C = json.loads(gzip.decompress((D/"candles_1m.json.gz").read_bytes()))
    M = pd.read_parquet(D/"markets_matched.parquet")
    M = M[M.date_et >= "2026-12-01"].copy()
    def f(x):
        try:
            return float(x)
        except Exception:
            return np.nan
    
    def load_espn(league, eid):
        j = json.loads(gzip.decompress((D/"espn_pbp"/f"{league}_{eid}.json.gz").read_bytes()))
        if league == "NFL":
            plays = []
            for d in j.get("drives", {}).get("previous", []):
                plays += d.get("plays", [])
        else:
            plays = j.get("plays", [])
        wp = {w["playId"]: w for w in j.get("winprobability", [])}
        rows = []
        for p in plays:
            w = p.get("wallclock")
            if not w:
                continue
            t = pd.Timestamp(w).timestamp()
            q = wp.get(p["id"])
            clk = p.get("clock", {}).get("displayValue", "")
            try:
                if ":" in clk:
                    mm, ss = clk.split(":"); secs = int(mm)*60 + float(ss)
                else:
                    secs = float(clk)
            except Exception:
                secs = np.nan
            rows.append(dict(t=t, period=int(p.get("period", {}).get("number", 0) or 0), clock_s=secs,
                             home_score=p.get("homeScore"), away_score=p.get("awayScore"),
                             wp_home=(q["homeWinPercentage"] + 0.5*q.get("tiePercentage", 0.0)) if q else np.nan))
        e = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
        e["wp_home"] = e["wp_home"].ffill()
        # pregame WP: first wp entry not tied to a play (kickoff) if present
        return e, j
    
    panels = []
    ginfo = []
    for ev, g in M.groupby("event"):
        g = g.set_index("side")
        home = g.loc[g.index == g["home"].iloc[0]]
        if len(home) != 1:
            print("no home market", ev); continue
        h = home.iloc[0]
        league = h.league
        start = pd.Timestamp(h.start_utc).timestamp()
        close = pd.Timestamp(h.close_time).timestamp()
        y_home = h.settlement_value if h.result == "scalar" else (1.0 if h.result == "yes" else 0.0)
        cs = C.get(h.ticker, [])
        rows = []
        for c in cs:
            ts = c["end_period_ts"]
            rows.append(dict(ts=ts,
                bid=f(c["yes_bid"].get("close_dollars")), ask=f(c["yes_ask"].get("close_dollars")),
                bid_lo=f(c["yes_bid"].get("low_dollars")), bid_hi=f(c["yes_bid"].get("high_dollars")),
                ask_lo=f(c["yes_ask"].get("low_dollars")), ask_hi=f(c["yes_ask"].get("high_dollars")),
                plo=f(c["price"].get("low_dollars")), phi=f(c["price"].get("high_dollars")),
                vol=f(c.get("volume_fp")) or 0.0))
        k = pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)
        inplay_vol_home = k[(k.ts > start) & (k.ts <= close)].vol.sum()
        other = g[g.index != h.name].iloc[0]
        ov = sum((f(c.get("volume_fp")) or 0.0) for c in C.get(other.ticker, []) if start < c["end_period_ts"] <= close)
        e, j = load_espn(league, h.espn_event_id)
        k = k[(k.ts >= start - 600)].copy()
        # causal state: last play with wallclock <= ts
        idx = np.searchsorted(e.t.values, k.ts.values, side="right") - 1
        for col in ["period", "clock_s", "home_score", "away_score", "wp_home", "t"]:
            vals = e[col].values if len(e) else np.array([])
            k[col if col != "t" else "play_t"] = [vals[i] if i >= 0 else np.nan for i in idx]
        k.loc[idx < 0, "period"] = 0
        # lag sensitivity: state as of ts-60
        idx2 = np.searchsorted(e.t.values, k.ts.values - 60, side="right") - 1
        k["wp_home_lag60"] = [e.wp_home.values[i] if i >= 0 else np.nan for i in idx2]
        # lead check: state as of ts+60 (lookahead, diagnostic only)
        idx3 = np.searchsorted(e.t.values, k.ts.values + 60, side="right") - 1
        k["wp_home_lead60"] = [e.wp_home.values[i] if i >= 0 else np.nan for i in idx3]
        k["event"] = ev; k["series"] = h.series; k["league"] = league; k["start"] = start; k["close"] = close
        k["y"] = y_home; k["date_et"] = h.date_et
        k["inplay"] = (k.ts >= start) & (k.ts <= close) & (k.period >= 1)
        panels.append(k)
        ginfo.append(dict(event=ev, series=h.series, league=league, start=start, close=close, y=y_home,
                          vol_total=float(g.volume.sum()), inplay_vol=float(inplay_vol_home + ov), n_candles=len(cs),
                          espn_plays=len(e), date_et=h.date_et))
    
    P = pd.concat(panels, ignore_index=True)
    G = pd.DataFrame(ginfo)
    P.to_parquet(D/"panel_home.parquet", index=False)
    G.to_parquet(D/"games.parquet", index=False)
    print(G.groupby("series").agg(games=("event","count"), inplay_vol=("inplay_vol","sum"), vol_total=("vol_total","sum")))
    print(P.groupby("series").inplay.sum())
    ip = P[P.inplay]
    print(ip.groupby(["series","period"]).size())
    print("wp nan inplay", ip.wp_home.isna().groupby(ip.series).mean())
    print(ip[["bid","ask","wp_home","clock_s"]].describe())


def cboot(df, col, game="event", B=B):
    """Game-cluster bootstrap of the mean of col (NaN rows dropped)."""
    d = df[[game, col]].dropna()
    if len(d) == 0:
        return dict(n=0, games=0, mean=None, lo=None, hi=None)
    g = d.groupby(game)[col].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    k = len(g)
    idx = RNG.integers(0, k, size=(B, k))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return dict(n=int(len(d)), games=int(k), mean=float(d[col].mean()),
                lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)))

def cboot_ratio(df, num, den, game="event", B=B):
    """Game-cluster bootstrap of sum(num)/sum(den) (e.g. fill-weighted EV)."""
    d = df[[game, num, den]].dropna()
    g = d.groupby(game)[[num, den]].sum()
    s, c = g[num].values, g[den].values
    k = len(g)
    idx = RNG.integers(0, k, size=(B, k))
    bs = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1e-12)
    return dict(n=int(c.sum()), games=int(k), mean=float(s.sum() / max(c.sum(), 1e-12)),
                lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)))

def ll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def calib_slope(p, y):
    x = np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    # Newton logistic regression y ~ a + b x
    a, b = 0.0, 1.0
    X = np.column_stack([np.ones_like(x), x])
    for _ in range(50):
        eta = a + b * x
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu) + 1e-9
        H = X.T @ (X * w[:, None])
        gr = X.T @ (y - mu)
        step = np.linalg.solve(H, gr)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-10:
            break
    return float(a), float(b)

def cboot_stat(df, fn, game="event", B=500):
    games = df[game].unique()
    groups = {g: d for g, d in df.groupby(game)}
    out = []
    for _ in range(B):
        pick = RNG.choice(games, size=len(games), replace=True)
        out.append(fn(pd.concat([groups[g] for g in pick])))
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))
def analyze_home():
    # ---------------- panel ----------------
    P = pd.read_parquet(D / "panel_home.parquet")
    G = pd.read_parquet(D / "games.parquet")
    P = P.sort_values(["event", "ts"]).reset_index(drop=True)
    P["spread"] = P.ask - P.bid
    P["mid"] = (P.bid + P.ask) / 2
    P["valid"] = (P.bid > 0) & (P.ask < 1) & (P.spread > 0) & (P.spread <= 0.10)
    P["mins_to_close"] = (P.close - P.ts) / 60
    P["margin"] = P.home_score - P.away_score
    
    def build_game(g):
        g = g.sort_values("ts").copy()
        ts = g.ts.values
        n = len(g)
        # contiguous minute index check
        mid = g.mid.values; bid = g.bid.values; ask = g.ask.values
        plo = g.plo.values; phi = g.phi.values
        alo = g.ask_lo.values; bhi = g.bid_hi.values
        vol = g.vol.values
        def at(arr, k):
            out = np.full(n, np.nan)
            for i in range(n):
                j = i + k
                if 0 <= j < n and ts[j] - ts[i] == 60 * k:
                    out[i] = arr[j]
            return out
        for k in [1, 3]:
            g[f"mid_lag{k}"] = at(mid, -k)
        for k in [1, 3, 5, 10]:
            g[f"mid_f{k}"] = at(mid, k)
            g[f"bid_f{k}"] = at(bid, k)
            g[f"ask_f{k}"] = at(ask, k)
        # forward windows for fills: next minute, next 5 minutes
        for W in [1, 5]:
            for nm in ["plo", "phi", "alo", "bhi", "vol"]:
                g[f"f{W}_{nm}_min" if nm in ("plo", "alo") else f"f{W}_{nm}_max"] = np.nan
            cols = {nm: np.full(n, np.nan) for nm in ["plo", "alo", "phi", "bhi", "vol"]}
            for i in range(n):
                js = [i + k for k in range(1, W + 1) if i + k < n and ts[i + k] - ts[i] == 60 * k]
                if len(js) < W:
                    continue
                pl = plo[js]; ph = phi[js]; vv = vol[js]
                has = vv > 0
                cols["plo"][i] = np.nanmin(pl[has]) if has.any() else np.inf
                cols["phi"][i] = np.nanmax(ph[has]) if has.any() else -np.inf
                cols["alo"][i] = np.nanmin(alo[js])
                cols["bhi"][i] = np.nanmax(bhi[js])
                cols["vol"][i] = vv.sum()
            g[f"f{W}_plo"] = cols["plo"]; g[f"f{W}_phi"] = cols["phi"]
            g[f"f{W}_alo"] = cols["alo"]; g[f"f{W}_bhi"] = cols["bhi"]
        return g
    
    P = pd.concat([build_game(g) for _, g in P.groupby("event")], ignore_index=True)
    IP = P[P.inplay & P.valid].copy()
    
    res = {"fees": {}, "sample": {}}
    for s in ["KXNBAGAME", "KXNFLGAME"]:
        gs = G[G.series == s]
        res["sample"][s] = dict(games=int(len(gs)), markets=int(2 * len(gs)),
                                date_min=str(gs.date_et.min()), date_max=str(gs.date_et.max()),
                                inplay_volume_contracts=float(gs.inplay_vol.sum()),
                                total_volume_contracts=float(gs.vol_total.sum()),
                                inplay_valid_minutes=int((IP.series == s).sum()),
                                inplay_minutes_all=int((P.inplay & (P.series == s)).sum()),
                                ties=int((gs.y == 0.5).sum()))
    
    # ---------------- Test A ----------------
    def state_label(r):
        if r.margin > 0 and r.mid >= 0.5: return "leader_favored"
        if r.margin < 0 and r.mid >= 0.5: return "trailer_favored"
        if r.margin > 0 and r.mid < 0.5: return "leader_underdog"
        if r.margin < 0 and r.mid < 0.5: return "trailer_underdog"
        return "tied"
    IP["state"] = IP.apply(state_label, axis=1)
    IP["phase"] = np.where(IP.period <= 2, "early_H1", np.where(IP.period <= 4, "late_H2", "OT"))
    IP["clutch"] = np.where((IP.period >= 4) & (IP.mins_to_close <= 20), "clutch_last20m", "non_clutch")
    IP["pb"] = pd.cut(IP.mid, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0], right=False).astype(str)
    IP["calib_err"] = IP.y - IP.mid
    A = {}
    for s in ["KXNBAGAME", "KXNFLGAME"]:
        d = IP[IP.series == s]
        a = {}
        a["overall_mid_minus_outcome"] = cboot(d.assign(x=d.mid - d.y), "x")
        a["brier_mid"] = float(((d.mid - d.y) ** 2).mean())
        a["logloss_mid"] = float(ll(d.mid.values, d.y.values).mean())
        ece = 0.0
        for b, gg in d.groupby("pb"):
            ece += len(gg) / len(d) * abs(gg.mid.mean() - gg.y.mean())
        a["ece"] = float(ece)
        ic, sl = calib_slope(d.mid.values, d.y.values)
        lo, hi = cboot_stat(d, lambda x: calib_slope(x.mid.values, x.y.values)[1])
        a["calib_intercept"], a["calib_slope"], a["calib_slope_ci"] = ic, sl, [lo, hi]
        a["by_price_bucket"] = {b: cboot(gg, "calib_err") for b, gg in d.groupby("pb")}
        a["by_period"] = {str(int(b)): cboot(gg, "calib_err") for b, gg in d.groupby("period")}
        a["by_phase"] = {b: cboot(gg, "calib_err") for b, gg in d.groupby("phase")}
        a["by_clutch"] = {b: cboot(gg, "calib_err") for b, gg in d.groupby("clutch")}
        a["by_state"] = {b: cboot(gg, "calib_err") for b, gg in d.groupby("state")}
        a["by_period_x_state"] = {f"P{int(p)}|{st}": cboot(gg, "calib_err") for (p, st), gg in d.groupby(["period", "state"]) if len(gg) >= 50}
        # FLB: longshots mid<=0.20 and favorites mid>=0.80
        ls = d[d.mid <= 0.20]; fv = d[d.mid >= 0.80]
        a["longshot_le20_outcome_minus_mid"] = cboot(ls, "calib_err")
        a["favorite_ge80_outcome_minus_mid"] = cboot(fv, "calib_err")
        # taker EV buying YES at ask / buying NO at bid, hold to settlement, per minute (equal weight)
        d = d.assign(buy_yes_ask=d.y - d.ask - taker_fee(d.ask), buy_no_bid=(1 - d.y) - (1 - d.bid) - taker_fee(1 - d.bid))
        a["taker_buy_yes_at_ask_all"] = cboot(d, "buy_yes_ask")
        a["taker_buy_no_at_bid_all"] = cboot(d, "buy_no_bid")
        lsl = d[d.mid <= 0.20]; fvl = d[d.mid >= 0.80]
        a["taker_fade_longshot_buy_no"] = cboot(lsl, "buy_no_bid")
        a["taker_buy_longshot_yes"] = cboot(lsl, "buy_yes_ask")
        a["taker_buy_favorite_yes"] = cboot(fvl, "buy_yes_ask")
        a["taker_fade_favorite_buy_no"] = cboot(fvl, "buy_no_bid")
        # per-game: one snapshot per game at fixed minutes after start (removes minute-weighting)
        A[s] = a
    res["test_A"] = A
    
    # ---------------- Test C ----------------
    Cc = {}
    for W in [1, 5]:
        for s in ["KXNBAGAME", "KXNFLGAME"]:
            d = IP[(IP.series == s)].copy()
            d = d[d[f"f{W}_plo"].notna()]
            bid, ask, y = d.bid.values, d.ask.values, d.y.values
            # resting YES bid at bid
            ytouch = (d[f"f{W}_alo"].values <= bid + 1e-9) | (d[f"f{W}_plo"].values <= bid + 1e-9)
            ystrict = (d[f"f{W}_alo"].values < bid - 1e-9) | (d[f"f{W}_plo"].values < bid - 1e-9)
            # resting YES ask (sell YES / buy NO) at ask
            ntouch = (d[f"f{W}_bhi"].values >= ask - 1e-9) | (d[f"f{W}_phi"].values >= ask - 1e-9)
            nstrict = (d[f"f{W}_bhi"].values > ask + 1e-9) | (d[f"f{W}_phi"].values > ask + 1e-9)
            d["half_spread"] = d.spread / 2
            d["yes_bid_ev"] = y - bid - maker_fee(bid)
            d["yes_ask_ev"] = ask - y - maker_fee(ask)
            d["fy_t"] = ytouch.astype(float); d["fy_s"] = ystrict.astype(float)
            d["fn_t"] = ntouch.astype(float); d["fn_s"] = nstrict.astype(float)
            for k in ["fy_t", "fy_s", "fn_t", "fn_s"]:
                d[k + "_ev"] = d[k] * (d["yes_bid_ev"] if k.startswith("fy") else d["yes_ask_ev"])
            # markout: mid 5 min later minus fill price for bid fills; fill price minus mid for ask fills
            d["yes_bid_mo5"] = d.mid_f5 - d.bid
            d["yes_ask_mo5"] = d.ask - d.mid_f5
            out = dict(quotes=int(len(d)),
                       median_spread=float(d.spread.median()), mean_half_spread=float(d.half_spread.mean()),
                       maker_fee_at_50=float(maker_fee(0.5)),
                       naive_yes_bid=cboot(d, "yes_bid_ev"), naive_yes_ask=cboot(d, "yes_ask_ev"))
            d["naive_2s"] = (d.yes_bid_ev + d.yes_ask_ev) / 2
            out["naive_two_sided"] = cboot(d, "naive_2s")
            for tag, fk, ek, mk in [("yes_bid_touch", "fy_t", "yes_bid_ev", "yes_bid_mo5"), ("yes_bid_strict", "fy_s", "yes_bid_ev", "yes_bid_mo5"),
                                    ("yes_ask_touch", "fn_t", "yes_ask_ev", "yes_ask_mo5"), ("yes_ask_strict", "fn_s", "yes_ask_ev", "yes_ask_mo5")]:
                out[tag] = dict(fill_rate=float(d[fk].mean()), ev_per_fill=cboot_ratio(d, fk + "_ev", fk),
                                markout5_per_fill=cboot_ratio(d.assign(m=d[fk] * d[mk]), "m", fk),
                                ev_per_quote=cboot(d, fk + "_ev"))
            d["two_t_ev"] = (d.fy_t_ev + d.fn_t_ev) / 2; d["two_t_n"] = (d.fy_t + d.fn_t) / 2
            d["two_s_ev"] = (d.fy_s_ev + d.fn_s_ev) / 2; d["two_s_n"] = (d.fy_s + d.fn_s) / 2
            out["two_sided_touch_ev_per_fill"] = cboot_ratio(d, "two_t_ev", "two_t_n")
            out["two_sided_strict_ev_per_fill"] = cboot_ratio(d, "two_s_ev", "two_s_n")
            out["two_sided_touch_ev_per_quote"] = cboot(d, "two_t_ev")
            out["two_sided_strict_ev_per_quote"] = cboot(d, "two_s_ev")
            # by phase
            out["strict_two_sided_by_phase"] = {ph: cboot_ratio(gg, "two_s_ev", "two_s_n") for ph, gg in d.groupby("phase")}
            out["strict_two_sided_by_price"] = {("mid<0.2_or>0.8" if False else b): None for b in []}
            d["tail"] = np.where((d.mid <= 0.2) | (d.mid >= 0.8), "tail", "middle")
            out["strict_two_sided_by_tail"] = {ph: cboot_ratio(gg, "two_s_ev", "two_s_n") for ph, gg in d.groupby("tail")}
            Cc[f"{s}_W{W}"] = out
    res["test_C"] = Cc
    
    # ---------------- Test B ----------------
    Bb = {}
    for L in [1, 3]:
        IP[f"jump{L}"] = IP.mid - IP[f"mid_lag{L}"]
    for s in ["KXNBAGAME", "KXNFLGAME"]:
        base = IP[IP.series == s]
        for L in [1, 3]:
            for th in [0.05, 0.08, 0.12]:
                d = base[base[f"jump{L}"].abs() >= th - 1e-9].copy()
                # non-overlapping events: keep event if >= 10 min after previous kept event in same game
                keep = []
                for ev, gg in d.groupby("event"):
                    last = -1e18
                    for i, t in zip(gg.index, gg.ts.values):
                        if t - last >= 600:
                            keep.append(i); last = t
                d = d.loc[keep]
                if len(d) == 0:
                    continue
                sgn = np.sign(d[f"jump{L}"].values)
                d["sgn"] = sgn
                r = dict(events=int(len(d)), games=int(d.event.nunique()), up=int((sgn > 0).sum()), down=int((sgn < 0).sum()),
                         mean_abs_jump=float(d[f"jump{L}"].abs().mean()))
                # signed forward mid change in jump direction: negative = reversion
                for k in [1, 3, 5, 10]:
                    d[f"cont{k}"] = sgn * (d[f"mid_f{k}"] - d.mid)
                    r[f"continuation_{k}m"] = cboot(d, f"cont{k}")
                d["cont_settle"] = sgn * (d.y - d.mid)
                r["continuation_to_settlement"] = cboot(d, "cont_settle")
                # taker momentum: follow the jump, hold to settlement
                mom = np.where(sgn > 0, d.y - d.ask - taker_fee(d.ask), (1 - d.y) - (1 - d.bid) - taker_fee(1 - d.bid))
                fade = np.where(sgn > 0, (1 - d.y) - (1 - d.bid) - taker_fee(1 - d.bid), d.y - d.ask - taker_fee(d.ask))
                d["taker_mom_settle"] = mom; d["taker_fade_settle"] = fade
                r["taker_momentum_to_settlement"] = cboot(d, "taker_mom_settle")
                r["taker_fade_to_settlement"] = cboot(d, "taker_fade_settle")
                # taker fade, exit after 5m by crossing back (entry fee + exit fee)
                ex_fade = np.where(sgn > 0,
                                   d.bid_f5 - d.ask * 0 - (1 - d.bid) * 0,  # placeholder replaced below
                                   0)
                # fade up-jump: buy NO at (1-bid) now, exit selling NO at (1-ask_f5): pnl = (1-ask_f5) - (1-bid) - fees
                # fade down-jump: buy YES at ask now, exit selling YES at bid_f5
                fade5 = np.where(sgn > 0,
                                 (d.bid - d.ask_f5) - taker_fee(1 - d.bid) - taker_fee(1 - d.ask_f5),
                                 (d.bid_f5 - d.ask) - taker_fee(d.ask) - taker_fee(d.bid_f5))
                mom5 = np.where(sgn > 0,
                                (d.bid_f5 - d.ask) - taker_fee(d.ask) - taker_fee(d.bid_f5),
                                (d.bid - d.ask_f5) - taker_fee(1 - d.bid) - taker_fee(1 - d.ask_f5))
                d["taker_fade_5m"] = fade5; d["taker_mom_5m"] = mom5
                r["taker_fade_exit_5m"] = cboot(d, "taker_fade_5m")
                r["taker_momentum_exit_5m"] = cboot(d, "taker_mom_5m")
                # passive maker fade: up-jump -> rest YES ask at current ask (sell into the jump);
                # down-jump -> rest YES bid at current bid. Fill within next 5 minutes, strict cross-through.
                W = 5
                bid, ask, y = d.bid.values, d.ask.values, d.y.values
                ystrict = (d[f"f{W}_alo"].values < bid - 1e-9) | (d[f"f{W}_plo"].values < bid - 1e-9)
                nstrict = (d[f"f{W}_bhi"].values > ask + 1e-9) | (d[f"f{W}_phi"].values > ask + 1e-9)
                ytouch = (d[f"f{W}_alo"].values <= bid + 1e-9) | (d[f"f{W}_plo"].values <= bid + 1e-9)
                ntouch = (d[f"f{W}_bhi"].values >= ask - 1e-9) | (d[f"f{W}_phi"].values >= ask - 1e-9)
                fill_s = np.where(sgn > 0, nstrict, ystrict).astype(float)
                fill_t = np.where(sgn > 0, ntouch, ytouch).astype(float)
                ev_fade = np.where(sgn > 0, ask - y - maker_fee(ask), y - bid - maker_fee(bid))
                # maker momentum: join the move (up-jump -> rest bid; down-jump -> rest ask)
                fill_ms = np.where(sgn > 0, ystrict, nstrict).astype(float)
                ev_mom = np.where(sgn > 0, y - bid - maker_fee(bid), ask - y - maker_fee(ask))
                d["fm_s"] = fill_s; d["fm_s_ev"] = fill_s * ev_fade
                d["fm_t"] = fill_t; d["fm_t_ev"] = fill_t * ev_fade
                d["mm_s"] = fill_ms; d["mm_s_ev"] = fill_ms * ev_mom
                d["fade_ev_if_filled"] = ev_fade
                r["maker_fade_strict"] = dict(fill_rate=float(fill_s.mean()), ev_per_fill=cboot_ratio(d, "fm_s_ev", "fm_s"))
                r["maker_fade_touch"] = dict(fill_rate=float(fill_t.mean()), ev_per_fill=cboot_ratio(d, "fm_t_ev", "fm_t"))
                r["maker_momentum_strict"] = dict(fill_rate=float(fill_ms.mean()), ev_per_fill=cboot_ratio(d, "mm_s_ev", "mm_s"))
                Bb[f"{s}_L{L}_th{int(th*100)}"] = r
    res["test_B"] = Bb
    
    # ---------------- Test D ----------------
    Dd = {}
    IPD = IP[IP.wp_home.notna()].copy()
    for s in ["KXNBAGAME", "KXNFLGAME"]:
        d = IPD[IPD.series == s].copy()
        d["ll_mid"] = ll(d.mid.values, d.y.values)
        d["ll_wp"] = ll(d.wp_home.values, d.y.values)
        d["dll"] = d.ll_wp - d.ll_mid  # negative => ESPN WP better than Kalshi mid
        r = dict(minutes=int(len(d)), games=int(d.event.nunique()),
                 logloss_mid=float(d.ll_mid.mean()), logloss_wp=float(d.ll_wp.mean()),
                 brier_mid=float(((d.mid - d.y) ** 2).mean()), brier_wp=float(((d.wp_home - d.y) ** 2).mean()),
                 dll_wp_minus_mid=cboot(d, "dll"))
        dl = d[d.wp_home_lag60.notna()].copy()
        dl["dll_lag60"] = ll(dl.wp_home_lag60.values, dl.y.values) - ll(dl.mid.values, dl.y.values)
        r["dll_wp_lag60_minus_mid"] = cboot(dl, "dll_lag60")
        r["by_phase_dll"] = {ph: cboot(gg, "dll") for ph, gg in d.groupby("phase")}
        # walk-forward blend by date: logit(y) = a + b logit(mid) + c logit(wp), trained on earlier dates
        def lg(p):
            p = np.clip(p, 1e-3, 1 - 1e-3); return np.log(p / (1 - p))
        def fit(X, y):
            w0 = np.zeros(X.shape[1])
            for _ in range(100):
                mu = 1 / (1 + np.exp(-X @ w0))
                ww = mu * (1 - mu) + 1e-9
                H = X.T @ (X * ww[:, None]) + 1e-6 * np.eye(X.shape[1])
                step = np.linalg.solve(H, X.T @ (y - mu))
                w0 = w0 + step
                if np.abs(step).max() < 1e-10: break
            return w0
        d = d.sort_values("date_et")
        dates = sorted(d.date_et.unique())
        preds = []
        for i, dte in enumerate(dates):
            if i < 5: continue
            tr = d[d.date_et < dte]; te = d[d.date_et == dte].copy()
            Xtr = np.column_stack([np.ones(len(tr)), lg(tr.mid.values), lg(tr.wp_home.values)])
            w = fit(Xtr, tr.y.values)
            Xte = np.column_stack([np.ones(len(te)), lg(te.mid.values), lg(te.wp_home.values)])
            te["p_blend"] = 1 / (1 + np.exp(-Xte @ w))
            # recalibrated mid alone
            Xtr2 = np.column_stack([np.ones(len(tr)), lg(tr.mid.values)])
            w2 = fit(Xtr2, tr.y.values)
            te["p_midcal"] = 1 / (1 + np.exp(-(w2[0] + w2[1] * lg(te.mid.values))))
            te["coef_wp"] = w[2]; te["coef_mid"] = w[1]
            preds.append(te)
        pr = pd.concat(preds)
        pr["dll_blend_vs_mid"] = ll(pr.p_blend.values, pr.y.values) - ll(pr.mid.values, pr.y.values)
        pr["dll_blend_vs_midcal"] = ll(pr.p_blend.values, pr.y.values) - ll(pr.p_midcal.values, pr.y.values)
        r["walkforward_blend"] = dict(minutes=int(len(pr)), games=int(pr.event.nunique()),
                                      dll_blend_minus_mid=cboot(pr, "dll_blend_vs_mid"),
                                      dll_blend_minus_recalibrated_mid=cboot(pr, "dll_blend_vs_midcal"),
                                      mean_coef_wp=float(pr.groupby("date_et").coef_wp.first().mean()),
                                      mean_coef_mid=float(pr.groupby("date_et").coef_mid.first().mean()))
        # taker using blend edge
        pr["edge_yes"] = pr.p_blend - pr.ask - taker_fee(pr.ask)
        pr["edge_no"] = (1 - pr.p_blend) - (1 - pr.bid) - taker_fee(1 - pr.bid)
        for thr in [0.02, 0.03, 0.05]:
            t = pr[(pr.edge_yes >= thr) | (pr.edge_no >= thr)].copy()
            # one trade per game per 10 minutes max to reduce overlap
            keep = []; 
            for ev, gg in t.groupby("event"):
                last = -1e18
                for i, tt in zip(gg.index, gg.ts.values):
                    if tt - last >= 600:
                        keep.append(i); last = tt
            t = t.loc[keep]
            t["pnl"] = np.where(t.edge_yes >= t.edge_no, t.y - t.ask - taker_fee(t.ask), (1 - t.y) - (1 - t.bid) - taker_fee(1 - t.bid))
            r[f"blend_taker_edge_ge_{int(thr*100)}c"] = cboot(t, "pnl")
        # raw ESPN WP taker: trade when ESPN WP disagrees with Kalshi by >= threshold
        for thr in [0.05, 0.10]:
            t = d.copy()
            ey = t.wp_home - t.ask - taker_fee(t.ask)
            en = (1 - t.wp_home) - (1 - t.bid) - taker_fee(1 - t.bid)
            t["pnl"] = np.where(ey >= en, t.y - t.ask - taker_fee(t.ask), (1 - t.y) - (1 - t.bid) - taker_fee(1 - t.bid))
            t = t[(ey >= thr) | (en >= thr)]
            keep = []
            for ev, gg in t.groupby("event"):
                last = -1e18
                for i, tt in zip(gg.index, gg.ts.values):
                    if tt - last >= 600:
                        keep.append(i); last = tt
            t = t.loc[keep]
            r[f"espn_wp_taker_edge_ge_{int(thr*100)}c"] = cboot(t, "pnl")
        # lag: corr of ESPN WP change over prior k minutes with Kalshi future mid change
        lag = {}
        dd = P[(P.series == s) & P.inplay & P.valid].sort_values(["event", "ts"]).copy()
        for k in [1, 2, 3, 5]:
            dd[f"wp_chg{k}"] = dd.groupby("event").wp_home.diff(k)
            dd[f"mid_chg{k}"] = dd.groupby("event").mid.diff(k)
            dd[f"mid_fut{k}"] = dd.groupby("event").mid.shift(-k) - dd.mid
            dd[f"wp_fut{k}"] = dd.groupby("event").wp_home.shift(-k) - dd.wp_home
        for k in [1, 2, 3, 5]:
            x = dd[[f"wp_chg{k}", f"mid_fut{k}"]].dropna()
            z = dd[[f"mid_chg{k}", f"wp_fut{k}"]].dropna()
            lag[f"k{k}"] = dict(corr_wp_change_then_future_kalshi_change=float(np.corrcoef(x.iloc[:, 0], x.iloc[:, 1])[0, 1]),
                                corr_kalshi_change_then_future_wp_change=float(np.corrcoef(z.iloc[:, 0], z.iloc[:, 1])[0, 1]),
                                corr_contemporaneous=float(np.corrcoef(*dd[[f"wp_chg{k}", f"mid_chg{k}"]].dropna().values.T)[0, 1]),
                                n=int(len(x)))
        # big ESPN WP moves (>=8c over 1 min): subsequent Kalshi move in same direction over next 1/3/5 min
        big = dd[dd.wp_chg1.abs() >= 0.08].copy()
        sg = np.sign(big.wp_chg1)
        for k in [1, 3, 5]:
            big[f"kfollow{k}"] = sg * big[f"mid_fut{k}"]
        big["kalshi_same_minute"] = sg * big.mid_chg1
        lag["espn_wp_jump_ge8c"] = dict(events=int(len(big)),
                                        kalshi_move_same_minute=cboot(big, "kalshi_same_minute"),
                                        **{f"kalshi_follow_{k}m": cboot(big, f"kfollow{k}") for k in [1, 3, 5]})
        # trade: after ESPN WP jump >= 8c, taker in direction of ESPN move at current Kalshi quote, hold to settlement,
        # only when Kalshi has not yet moved (same-minute Kalshi move < half the ESPN move)
        r["lag"] = lag
        Dd[s] = r
    res["test_D"] = Dd
    
    return res, IP



def build_both_sides():
    """Both team markets per game, with ESPN period/score aligned causally (from the home panel)."""
    M = pd.read_parquet(D / "markets_matched.parquet")
    M = M[M.date_et >= "2026-12-01"]
    C = json.loads(gzip.decompress((D / "candles_1m.json.gz").read_bytes()))

    def f(x):
        try:
            return float(x)
        except Exception:
            return np.nan
    rows = []
    for _, m in M.iterrows():
        start = pd.Timestamp(m.start_utc).timestamp()
        close = pd.Timestamp(m.close_time).timestamp()
        y = m.settlement_value if m.result == "scalar" else (1.0 if m.result == "yes" else 0.0)
        for c in C[m.ticker]:
            rows.append(dict(event=m.event, series=m.series, ticker=m.ticker, side_home=(m.side == m.home),
                             ts=c["end_period_ts"], bid=f(c["yes_bid"]["close_dollars"]),
                             ask=f(c["yes_ask"]["close_dollars"]), y=y, start=start, close=close))
    A = pd.DataFrame(rows)
    H = pd.read_parquet(D / "panel_home.parquet")[["event", "ts", "period", "home_score", "away_score", "inplay"]]
    A = A.merge(H, on=["event", "ts"], how="left")
    A["spread"] = A.ask - A.bid
    A["mid"] = (A.bid + A.ask) / 2
    A["valid"] = (A.bid > 0) & (A.ask < 1) & (A.spread > 0) & (A.spread <= 0.10)
    A = A[(A.inplay == True) & A.valid].copy()
    A["margin_side"] = np.where(A.side_home, A.home_score - A.away_score, A.away_score - A.home_score)
    A.to_parquet(D / "both_sides_panel.parquet", index=False)
    return A


def side_state(r):
    if r.margin_side > 0 and r.mid >= 0.5:
        return "leader_favored"
    if r.margin_side < 0 and r.mid >= 0.5:
        return "trailer_favored"
    if r.margin_side > 0 and r.mid < 0.5:
        return "leader_underdog"
    if r.margin_side < 0 and r.mid < 0.5:
        return "trailer_underdog"
    return "tied"


def analyze_both_sides(A):
    """Test A on both sides of every game. Pooling both sides cancels the home/away outcome
    imbalance that biases a home-only calibration (NBA home teams won 47.2% in this sample)."""
    A = A.copy()
    A["calib_err"] = A.y - A.mid
    A["pb"] = pd.cut(A.mid, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0], right=False).astype(str)
    A["phase"] = np.where(A.period <= 2, "early_H1", np.where(A.period <= 4, "late_H2", "OT"))
    A["clutch"] = np.where((A.period >= 4) & ((A.close - A.ts) / 60 <= 20), "clutch_last20m", "non_clutch")
    A["state"] = A.apply(side_state, axis=1)
    A["buy_yes"] = A.y - A.ask - taker_fee(A.ask)
    A["buy_no"] = (1 - A.y) - (1 - A.bid) - taker_fee(1 - A.bid)
    out = {}
    for s in ["KXNBAGAME", "KXNFLGAME"]:
        d = A[A.series == s]
        o = {}
        ic, sl = calib_slope(d.mid.values, d.y.values)
        lo, hi = cboot_stat(d, lambda x: calib_slope(x.mid.values, x.y.values)[1])
        o.update(slope=sl, slope_ci=[lo, hi], intercept=ic, n=int(len(d)),
                 ece=float(sum(len(g) / len(d) * abs(g.mid.mean() - g.y.mean()) for _, g in d.groupby("pb"))),
                 logloss=float(ll(d.mid.values, d.y.values).mean()))
        o["by_price_bucket"] = {b: cboot(g, "calib_err") for b, g in d.groupby("pb")}
        o["by_period"] = {str(int(b)): cboot(g, "calib_err") for b, g in d.groupby("period")}
        o["by_phase"] = {b: cboot(g, "calib_err") for b, g in d.groupby("phase")}
        o["by_clutch"] = {b: cboot(g, "calib_err") for b, g in d.groupby("clutch")}
        o["by_state"] = {b: cboot(g, "calib_err") for b, g in d.groupby("state")}
        o["by_period_x_state"] = {f"P{int(p)}|{st}": cboot(g, "calib_err") for (p, st), g in d.groupby(["period", "state"]) if len(g) >= 80}
        ls, fv = d[d.mid <= 0.2], d[d.mid >= 0.8]
        o["longshot_le20_outcome_minus_mid"] = cboot(ls, "calib_err")
        o["favorite_ge80_outcome_minus_mid"] = cboot(fv, "calib_err")
        o["taker_buy_longshot"] = cboot(ls, "buy_yes")
        o["taker_fade_longshot"] = cboot(ls, "buy_no")
        o["taker_buy_favorite"] = cboot(fv, "buy_yes")
        o["taker_fade_favorite"] = cboot(fv, "buy_no")
        o["taker_buy_yes_all"] = cboot(d, "buy_yes")
        o["state_taker_buy_yes"] = {b: cboot(g, "buy_yes") for b, g in d.groupby("state")}
        # minute-weighted state cells vs one entry per game (first qualifying minute)
        cells = {}
        for (p, st), g in d.groupby(["period", "state"]):
            if len(g) < 80 or st == "tied":
                continue
            first = g.sort_values("ts").groupby("event").head(1).copy()
            first["err"] = first.y - first.mid
            first["mk"] = first.y - first.bid - maker_fee(first.bid)
            cells[f"P{int(p)}|{st}"] = dict(minute_weighted_err=cboot(g.assign(e=g.y - g.mid), "e"),
                                            minute_weighted_taker_buy=cboot(g, "buy_yes"),
                                            first_per_game_err=cboot(first, "err"),
                                            first_per_game_taker_buy=cboot(first, "buy_yes"),
                                            first_per_game_maker_assume_fill=cboot(first, "mk"))
        o["period_x_state_first_per_game"] = cells
        out[s] = o
    return out


def analyze_lag_trades(IP):
    """Test D follow-up: after an ESPN win-probability move >= threshold within one minute,
    trade in the direction of the ESPN move at the Kalshi quote observed at that minute close."""
    out = {}
    P = IP.sort_values(["event", "ts"])
    for s in ["KXNBAGAME", "KXNFLGAME"]:
        d = P[P.series == s].copy()
        g = d.groupby("event")
        d["wp_chg1"] = g.wp_home.diff(1)
        d["dts"] = g.ts.diff(1)
        d = d[d.dts == 60]
        for thr in [0.05, 0.08, 0.12]:
            b = d[d.wp_chg1.abs() >= thr].copy()
            keep = []
            for ev, gg in b.groupby("event"):
                last = -1e18
                for i, t in zip(gg.index, gg.ts.values):
                    if t - last >= 300:
                        keep.append(i)
                        last = t
            b = b.loc[keep].copy()
            sg = np.sign(b.wp_chg1.values)
            b["taker_exit1"] = np.where(sg > 0, b.bid_f1 - b.ask - taker_fee(b.ask) - taker_fee(b.bid_f1),
                                        b.bid - b.ask_f1 - taker_fee(1 - b.bid) - taker_fee(1 - b.ask_f1))
            b["taker_settle"] = np.where(sg > 0, b.y - b.ask - taker_fee(b.ask), (1 - b.y) - (1 - b.bid) - taker_fee(1 - b.bid))
            b["follow1_mid"] = sg * (b.mid_f1 - b.mid)
            bb = b[b.f1_plo.notna()].copy()
            s2 = np.sign(bb.wp_chg1.values)
            ystrict = ((bb.f1_alo < bb.bid - 1e-9) | (bb.f1_plo < bb.bid - 1e-9)).values
            nstrict = ((bb.f1_bhi > bb.ask + 1e-9) | (bb.f1_phi > bb.ask + 1e-9)).values
            bb["fill"] = np.where(s2 > 0, ystrict, nstrict).astype(float)
            bb["ev"] = np.where(s2 > 0, bb.y - bb.bid - maker_fee(bb.bid), bb.ask - bb.y - maker_fee(bb.ask))
            bb["fill_ev"] = bb.fill * bb.ev
            out[f"{s}_wpjump{int(thr * 100)}"] = dict(
                events=int(len(b)), games=int(b.event.nunique()),
                kalshi_follow_1m_mid=cboot(b, "follow1_mid"),
                taker_follow_exit_1m=cboot(b, "taker_exit1"),
                taker_follow_settlement=cboot(b, "taker_settle"),
                maker_follow_strict_fill_rate=float(bb.fill.mean()),
                maker_follow_strict_ev_per_fill=cboot_ratio(bb, "fill_ev", "fill"))
    return out


def rnd(o):
    if isinstance(o, dict):
        return {k: rnd(v) for k, v in o.items()}
    if isinstance(o, list):
        return [rnd(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o


def analyze():
    res, IP = analyze_home()
    A = build_both_sides()
    res["test_A_both_sides"] = analyze_both_sides(A)
    res["test_D_lag_trades"] = analyze_lag_trades(IP)
    logs = [json.loads(l) for l in open(LOG_PATH)] if LOG_PATH.exists() else []
    res["rest"] = dict(kalshi_calls=len(logs), status_counts={str(k): int(v) for k, v in pd.Series([x["status"] for x in logs]).value_counts().items()} if logs else {})
    fees = {}
    for s in SERIES:
        sj = json.loads((D / f"series_{s}.json").read_text())["series"]
        fees[s] = dict(fee_type=sj.get("fee_type"), fee_multiplier=sj.get("fee_multiplier"))
    res["fees"] = fees
    (D / "results.json").write_text(json.dumps(rnd(res), indent=1))
    print(json.dumps(rnd(res["sample"]), indent=1))
    print("rest", res["rest"], "fees", fees)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    if stage in ("pull", "all"):
        pull()
    if stage in ("panel", "all"):
        build_panel()
    if stage in ("analyze", "all"):
        analyze()
