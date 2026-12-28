#!/usr/bin/env python3
"""Kalshi tail favorite-longshot bias falsification (non-sports categories), 2024-2026.

$0 offline study on public unauthenticated Kalshi REST only. No orders, no paid APIs.
Every Kalshi GET goes through the cross-process pacer: fcntl.flock on
data/.kalshi_rest_pace.lock, timestamp in data/.kalshi_rest_pace.ts, >= 1.25 s between
request starts, exponential backoff on 429/5xx. Raw pulls are cached compactly (gzip,
selected fields only) under data/spl118/ (gitignored).

Stages:
  universe - series metadata + settled markets (live tier /markets?status=settled and
             historical tier /historical/markets) for the top series by lifetime volume in
             Economics, Financials, Politics+Elections, Entertainment, Crypto,
             Science and Technology, Companies; hourly crypto ladders are sampled by
             constructed event tickers across 2024-2026 because the historical listing is
             newest-first and ignores time filters.
  candles  - hourly candlesticks from T-26h to close for a stratified sample of liquid
             markets, reduced to per-market horizon snapshots (T-24h, T-6h, T-1h) with
             bid/ask and post-snapshot trade ranges for maker fill checks.
  analyze  - calibration, last_price bias, taker/maker economics, T-bill lockup hurdle,
             event-clustered bootstrap CIs, splits, drawdowns; writes results.json.
Usage: .venv/bin/python research/kalshi_tail_flb_falsification.py [universe|candles|analyze|all]
"""
import fcntl
import gzip
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
D = REPO / "data" / "spl118"
LOCK_PATH = REPO / "data" / ".kalshi_rest_pace.lock"
TS_PATH = REPO / "data" / ".kalshi_rest_pace.ts"
LOG_PATH = D / "request_log.jsonl"
BASE = "https://api.elections.kalshi.com/trade-api/v2"
MIN_GAP = 1.25
SERIES_CACHE = REPO / "data" / "nonweather_scout" / "series.json"

CATMAP = {
    "Economics": "Economics", "Financials": "Financials", "Politics": "Politics", "Elections": "Politics",
    "Entertainment": "Culture/Entertainment", "Culture": "Culture/Entertainment", "Crypto": "Crypto",
    "Science and Technology": "Science/Tech", "Companies": "Companies",
}
TOP_N = {"Economics": 40, "Financials": 40, "Politics": 60, "Culture/Entertainment": 35,
         "Crypto": 30, "Science/Tech": 25, "Companies": 25}
HF = {"hourly", "fifteen_min"}
KEEP = ["ticker", "event_ticker", "result", "volume_fp", "last_price_dollars", "open_time", "close_time",
        "settlement_ts", "expected_expiration_time", "market_type", "status"]


# ----------------------------------------------------------------- Kalshi REST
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
    qs = urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None})
    url = BASE + path + (("?" + qs) if qs else "")
    for attempt in range(max_retries):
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
            logf.write(json.dumps({"start_unix": round(t0, 4), "path": path, "params": params, "status": status,
                                   "attempt": attempt, "err": err}) + "\n")
        if status == 200:
            return body
        if status == 429 or status >= 500 or status == -1:
            time.sleep(min(60.0, 4.0 * (2 ** attempt)))
            continue
        return {"_error": status}
    return {"_error": "retries"}


def slim(m, series, tier):
    r = {k: m.get(k) for k in KEEP}
    r["series"] = series
    r["tier"] = tier
    return r


def paged(path, params, series, tier, max_pages, sink):
    cur, pages, n = None, 0, 0
    while pages < max_pages:
        p = dict(params)
        if cur:
            p["cursor"] = cur
        d = kget(path, p)
        if "_error" in d:
            return pages, n, f"error {d['_error']}"
        ms = d.get("markets", [])
        for m in ms:
            sink.append(slim(m, series, tier))
        pages += 1
        n += len(ms)
        cur = d.get("cursor")
        if not cur or not ms:
            return pages, n, "end"
        if ms and min(m.get("close_time") or "9" for m in ms) < "2023-12-01":
            return pages, n, "pre2024"
    return pages, n, "cap"


MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def crypto_hourly_events():
    """Sampled hourly BTC/ETH events: 17:00 ET close, every 4th day, 2024-01-01 .. 2026-12-26."""
    out = []
    d0 = datetime(2024, 1, 2)
    while d0 <= datetime(2026, 12, 26):
        yy = d0.strftime("%y")
        tag = f"{yy}{MON[d0.month - 1]}{d0.strftime('%d')}17"
        for base, old in (("KXBTCD", "BTCD"), ("KXETHD", "ETHD")):
            cands = [f"{base}-{tag}"] + ([f"{old}-{tag}"] if d0.year == 2024 else [])
            out.append((base, cands))
        d0 += timedelta(days=4)
    return out


def universe():
    D.mkdir(parents=True, exist_ok=True)
    # /series has no volume field; rank by lifetime volume from the cached Dec 25 snapshot,
    # and take fee_type / category from the live listing when available.
    cached = {s["ticker"]: s for s in json.load(open(SERIES_CACHE))["series"]}
    ser_raw = kget("/series", {})
    live = {s["ticker"]: s for s in ser_raw.get("series", [])} if "_error" not in ser_raw else {}
    series = []
    for t in set(cached) | set(live):
        m = dict(cached.get(t, {}))
        m.update({k: v for k, v in live.get(t, {}).items() if v is not None})
        m["ticker"] = t
        m["volume_fp"] = cached.get(t, {}).get("volume_fp") or 0
        series.append(m)
    src = f"live /series ({len(live)}) + cached volume ({len(cached)})"
    smeta = {}
    for s in series:
        c = CATMAP.get(s.get("category"))
        if c is None or s["ticker"].startswith("KXHIGH"):
            continue
        smeta[s["ticker"]] = {"category": c, "fee_type": s.get("fee_type"), "fee_multiplier": s.get("fee_multiplier"),
                              "frequency": s.get("frequency"), "volume": float(s.get("volume_fp") or 0),
                              "title": s.get("title")}
    chosen = []
    for c, n in TOP_N.items():
        ss = [t for t, m in smeta.items() if m["category"] == c and m["frequency"] not in HF and m["volume"] > 0]
        ss.sort(key=lambda t: -smeta[t]["volume"])
        chosen += ss[:n]
    for t in ("KXINXU", "KXNASDAQ100U"):
        if t in smeta:
            chosen.append(t)
    chosen = list(dict.fromkeys(chosen))
    print(f"series metadata: {src}; chosen series: {len(chosen)}", flush=True)
    rows, log = [], []
    for i, s in enumerate(chosen):
        before = len(rows)
        cap_live = 2
        cap_hist = 3 if smeta[s]["frequency"] in HF else 12
        pl, nl, sl = paged("/markets", {"series_ticker": s, "status": "settled", "limit": 1000},
                           s, "live", cap_live, rows)
        ph, nh, sh = paged("/historical/markets", {"series_ticker": s, "limit": 1000},
                           s, "historical", cap_hist, rows)
        log.append({"series": s, "live_pages": pl, "live_n": nl, "live_stop": sl, "hist_pages": ph, "hist_n": nh,
                    "hist_stop": sh})
        print(f"[{i+1}/{len(chosen)}] {s} {smeta[s]['category']} live={nl}({sl}) hist={nh}({sh}) kept={len(rows)-before}",
              flush=True)
    ev_log = Counter()
    for base, cands in crypto_hourly_events():
        got = 0
        for ev in cands:
            for path, tier in (("/historical/markets", "historical"), ("/markets", "live")):
                d = kget(path, {"event_ticker": ev, "limit": 1000})
                ms = d.get("markets", []) if "_error" not in d else []
                if ms:
                    for m in ms:
                        rows.append(slim(m, base, tier))
                    got += len(ms)
            if got:
                break
        ev_log[f"{base}_{'hit' if got else 'miss'}"] += 1
    print("crypto hourly event sampling:", dict(ev_log), flush=True)
    # dedupe by ticker, prefer live tier
    by = {}
    for r in rows:
        t = r["ticker"]
        if t not in by or r["tier"] == "live":
            by[t] = r
    out = list(by.values())
    with gzip.open(D / "universe.json.gz", "wt") as f:
        json.dump({"series_meta_source": src, "series": {s: smeta[s] for s in set(chosen) | {"KXBTCD", "KXETHD"} if s in smeta},
                   "pull_log": log, "crypto_event_sampling": dict(ev_log), "markets": out}, f)
    print("universe markets (deduped):", len(out), "raw rows", len(rows), flush=True)




# ----------------------------------------------------------------- candles
HORIZONS = (24, 6, 1)
SAMPLE_TARGET = 450
CUTOFF_TS = datetime(2026, 11, 17, tzinfo=timezone.utc).timestamp()


def fnum(v):
    if v is None or v == "":
        return None
    try:
        return float(v)
    except Exception:
        return None


def to_ts(s):
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def pick(d, k):
    if not d:
        return None
    v = d.get(f"{k}_dollars")
    if v is None:
        v = d.get(k)
    return fnum(v)


def parse_candle(c):
    return {"ts": int(c["end_period_ts"]), "bid": pick(c.get("yes_bid"), "close"), "ask": pick(c.get("yes_ask"), "close"),
            "plo": pick(c.get("price"), "low"), "phi": pick(c.get("price"), "high"),
            "pclose": pick(c.get("price"), "close"), "pprev": pick(c.get("price"), "previous"),
            "vol": fnum(c.get("volume_fp") if c.get("volume_fp") is not None else c.get("volume")) or 0.0}


def load_universe():
    with gzip.open(D / "universe.json.gz", "rt") as f:
        return json.load(f)


def eligible_frame(U):
    smeta = U["series"]
    rows = []
    for m in U["markets"]:
        s = m["series"]
        meta = smeta.get(s)
        if meta is None or s.startswith("KXHIGH"):
            continue
        if m.get("result") not in ("yes", "no"):
            continue
        vol = fnum(m.get("volume_fp")) or 0.0
        ct = m.get("close_time")
        if not ct or ct < "2024-01-01":
            continue
        rows.append({"ticker": m["ticker"], "event": m["event_ticker"], "series": s, "category": meta["category"],
                     "fee_type": meta["fee_type"], "fee_multiplier": float(meta["fee_multiplier"] or 0),
                     "frequency": meta["frequency"], "tier": m["tier"], "y": 1 if m["result"] == "yes" else 0,
                     "volume": vol, "last": fnum(m.get("last_price_dollars")), "open_time": m.get("open_time"),
                     "close_time": ct, "settlement_ts": m.get("settlement_ts")})
    return pd.DataFrame(rows)


def candles():
    U = load_universe()
    df = eligible_frame(U)
    liq = df[df.volume >= 100].copy()
    liq["year"] = liq.close_time.str[:4]
    rng = np.random.default_rng(118)
    # stratify by category x year, proportional with a floor, cap per series to keep diversity
    # stratify by category x last_price region (low tail / middle / high tail) so the horizon
    # calibration curve has coverage in the middle as well as the tails; last_price is used only
    # to stratify the sample, never as an entry price.
    lp = liq["last"].fillna(0.5)
    liq["region"] = np.where(lp < 0.15, "low", np.where(lp > 0.85, "high", "mid"))
    strata = list(liq.groupby(["category", "region"]))
    picks = []
    for (c, y), g in strata:
        k = min(len(g), max(12, SAMPLE_TARGET // 21))
        # cap per series within stratum: sample events first, then markets within events
        g = g.sample(frac=1.0, random_state=int(rng.integers(1e9)))
        g = g.groupby("series", group_keys=False).head(max(6, k // 2))
        g = g.groupby("year", group_keys=False).head(max(6, int(np.ceil(k * 0.6))))
        ev = g.event.drop_duplicates().sample(frac=1.0, random_state=int(rng.integers(1e9)))
        chosen, n = [], 0
        by_ev = {e: gg for e, gg in g.groupby("event")}
        for e in ev:
            gg = by_ev[e].head(4)
            chosen.append(gg)
            n += len(gg)
            if n >= k:
                break
        picks.append(pd.concat(chosen))
    samp = pd.concat(picks).drop_duplicates("ticker")
    print("eligible liquid", len(liq), "sampled", len(samp), flush=True)
    print(samp.groupby(["category", "year"]).size(), flush=True)
    cache_p = D / "candle_raw.json.gz"
    cache = json.loads(gzip.decompress(cache_p.read_bytes())) if cache_p.exists() else {}
    samp = samp.copy()
    samp["close_ts"] = samp.close_time.map(to_ts)
    # live-tier batch: group by event (shared close), only markets settled after the historical cutoff
    live = samp[(samp.tier == "live")]
    hist = samp[(samp.tier != "live")]
    nreq = 0
    for ev, g in live.groupby("event"):
        todo = [t for t in g.ticker if t not in cache]
        if not todo:
            continue
        c = int(g.close_ts.max())
        r = kget("/markets/candlesticks", {"market_tickers": ",".join(todo), "start_ts": c - 27 * 3600, "end_ts": c + 60,
                                           "period_interval": 60})
        nreq += 1
        got = {m["market_ticker"]: m.get("candlesticks", []) for m in r.get("markets", [])} if "_error" not in r else {}
        for t in todo:
            cache[t] = {"src": "batch", "cs": got.get(t, [])}
        if nreq % 20 == 0:
            cache_p.write_bytes(gzip.compress(json.dumps(cache).encode()))
            print(f"batch {nreq} cached {len(cache)}", flush=True)
    cache_p.write_bytes(gzip.compress(json.dumps(cache).encode()))
    for i, row in enumerate(hist.itertuples()):
        t = row.ticker
        if t in cache and cache[t].get("cs"):
            continue
        c = int(row.close_ts)
        r = kget(f"/historical/markets/{t}/candlesticks", {"start_ts": c - 27 * 3600, "end_ts": c + 60, "period_interval": 60})
        cs = r.get("candlesticks") or [] if "_error" not in r else []
        src = "historical"
        if not cs and "_error" in r:
            r2 = kget(f"/series/{row.series}/markets/{t}/candlesticks", {"start_ts": c - 27 * 3600, "end_ts": c + 60,
                                                                        "period_interval": 60})
            cs = r2.get("candlesticks") or [] if "_error" not in r2 else []
            src = "series_fallback"
        cache[t] = {"src": src, "cs": cs}
        if i % 25 == 0:
            cache_p.write_bytes(gzip.compress(json.dumps(cache).encode()))
            print(f"hist {i}/{len(hist)} cached {len(cache)}", flush=True)
    cache_p.write_bytes(gzip.compress(json.dumps(cache).encode()))
    # reduce to horizon snapshots
    out = {}
    for row in samp.itertuples():
        ent = cache.get(row.ticker)
        if not ent:
            continue
        cs = sorted((parse_candle(c) for c in ent["cs"]), key=lambda c: c["ts"])
        c = row.close_ts
        o = to_ts(row.open_time)
        snap = {"src": ent["src"], "n_candles": len(cs)}
        for h in HORIZONS:
            tgt = c - h * 3600
            key = f"h{h}"
            if o is not None and o > tgt:
                snap[key] = None
                continue
            prev = [x for x in cs if x["ts"] <= tgt]
            if not prev:
                snap[key] = None
                continue
            q = prev[-1]
            after = [x for x in cs if x["ts"] > tgt and x["ts"] <= c + 60]
            los = [x["plo"] for x in after if x["plo"] is not None and x["vol"] > 0]
            his = [x["phi"] for x in after if x["phi"] is not None and x["vol"] > 0]
            # trades strictly after the snapshot hour: exclude trades inside the snapshot candle itself
            snap[key] = {"bid": q["bid"], "ask": q["ask"], "trade": q["pclose"] if q["pclose"] is not None else q["pprev"],
                         "age_h": round((tgt - q["ts"]) / 3600, 2),
                         "fut_lo": min(los) if los else None, "fut_hi": max(his) if his else None,
                         "fut_vol": sum(x["vol"] for x in after)}
        out[row.ticker] = snap
    with gzip.open(D / "snapshots.json.gz", "wt") as f:
        json.dump({"sample": samp.drop(columns=["close_ts"]).to_dict("records"), "snapshots": out}, f)
    print("snapshots", len(out), "with candles", sum(1 for v in out.values() if v["n_candles"] > 0), flush=True)


# ----------------------------------------------------------------- analyze
B = 2000
RNG = np.random.default_rng(20261228)
BUCKETS = [(0.01, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 0.50), (0.50, 0.65),
           (0.65, 0.75), (0.75, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 0.9901)]
TBILL_FALLBACK = 0.0445


def ceil_cent(x):
    return math.ceil(round(x * 100, 6)) / 100.0


def taker_fee(p, mult=1.0):
    return ceil_cent(0.07 * mult * p * (1 - p))


def maker_fee(p, fee_type, mult=1.0):
    if fee_type and "maker_fees" in fee_type:
        return ceil_cent(0.0175 * mult * p * (1 - p))
    return 0.0


def load_tbill():
    p = REPO / "data" / "spl117" / "DGS3MO.csv.gz"
    if not p.exists():
        return None
    import io
    t = pd.read_csv(io.BytesIO(gzip.decompress(p.read_bytes())))
    t.columns = ["date", "rate"]
    t["rate"] = pd.to_numeric(t["rate"], errors="coerce")
    return t.dropna().sort_values("date")


def cboot(events, vals, weights=None, n_boot=B):
    """Event-clustered bootstrap of the (weighted) mean."""
    events = np.asarray(events)
    vals = np.asarray(vals, dtype=float)
    w = np.ones(len(vals)) if weights is None else np.asarray(weights, dtype=float)
    if len(vals) == 0:
        return {"n": 0, "events": 0, "mean": None, "lo": None, "hi": None}
    dfb = pd.DataFrame({"e": events, "wv": w * vals, "w": w})
    g = dfb.groupby("e")[["wv", "w"]].sum()
    point = float(g.wv.sum() / g.w.sum())
    ne = len(g)
    if ne < 2:
        return {"n": int(len(vals)), "events": int(ne), "mean": point, "lo": None, "hi": None}
    idx = RNG.integers(0, ne, size=(n_boot, ne))
    wv = g.wv.values[idx].sum(axis=1)
    ww = g.w.values[idx].sum(axis=1)
    bs = wv / ww
    return {"n": int(len(vals)), "events": int(ne), "mean": point, "lo": float(np.quantile(bs, 0.025)),
            "hi": float(np.quantile(bs, 0.975))}


def fmt_ci(c, scale=100, nd=2):
    if not c or c.get("mean") is None:
        return "n/a"
    if c.get("lo") is None:
        return f"{c['mean']*scale:+.{nd}f} (n={c['n']}, ev={c['events']})"
    return f"{c['mean']*scale:+.{nd}f} [{c['lo']*scale:+.{nd}f}, {c['hi']*scale:+.{nd}f}] (n={c['n']}, ev={c['events']})"


def build_panel():
    U = load_universe()
    df = eligible_frame(U)
    with gzip.open(D / "snapshots.json.gz", "rt") as f:
        S = json.load(f)
    samp = pd.DataFrame(S["sample"])
    tb = load_tbill()
    recs = []
    base = df.set_index("ticker")
    for t, snap in S["snapshots"].items():
        if t not in base.index:
            continue
        m = base.loc[t]
        c = to_ts(m.close_time)
        st = to_ts(m.settlement_ts) or c
        for h in HORIZONS:
            q = snap.get(f"h{h}")
            if not q:
                continue
            entry = c - h * 3600
            days = max((st - entry) / 86400.0, 1 / 24)
            rf = TBILL_FALLBACK
            if tb is not None:
                dstr = datetime.fromtimestamp(entry, timezone.utc).strftime("%Y-%m-%d")
                sub = tb[tb.date <= dstr]
                if len(sub):
                    rf = float(sub.rate.iloc[-1]) / 100.0
            recs.append({"ticker": t, "event": m.event, "series": m.series, "category": m.category, "fee_type": m.fee_type,
                         "fee_multiplier": m.fee_multiplier, "frequency": m.frequency, "y": int(m.y), "volume": m.volume,
                         "last": m.last, "close_time": m.close_time, "h": h, "bid": q["bid"], "ask": q["ask"],
                         "trade": q["trade"], "age_h": q["age_h"], "fut_lo": q["fut_lo"], "fut_hi": q["fut_hi"],
                         "fut_vol": q["fut_vol"], "days": days, "rf": rf, "n_candles": snap["n_candles"]})
    panel = pd.DataFrame(recs)
    return U, df, samp, panel


MAX_SPREAD = 0.05  # a quote wider than 5c (e.g. 1c bid / 99c ask empty book) is not a tradable tail price


def _ok(x):
    return x is not None and not pd.isna(x)


def tight(bid, ask, max_spread=MAX_SPREAD):
    return _ok(bid) and _ok(ask) and bid > 0 and ask < 1 and ask >= bid and (ask - bid) <= max_spread + 1e-9


def mid_of(bid, ask):
    if not tight(bid, ask, 0.10):
        return None
    return 0.5 * (bid + ask)


def horizon_price(bid, ask, trade):
    """Calibration price: mid of a <=10c two-sided quote, else last trade if it sits inside the quote."""
    m = mid_of(bid, ask)
    if m is not None:
        return m
    if _ok(trade) and 0 < trade < 1:
        if _ok(bid) and _ok(ask) and bid - 1e-9 <= trade <= ask + 1e-9:
            return trade
        if not (_ok(bid) and _ok(ask)):
            return trade
    return None


def bucket_label(p):
    for lo, hi in BUCKETS:
        if lo <= p < hi:
            return f"{int(round(lo*100))}-{int(round(min(hi, 0.99)*100))}c"
    return None


def calib_table(rows, price_col, label):
    out = []
    rows = rows.dropna(subset=[price_col]).copy()
    rows["bucket"] = rows[price_col].map(bucket_label)
    for lo, hi in BUCKETS:
        b = f"{int(round(lo*100))}-{int(round(min(hi, 0.99)*100))}c"
        g = rows[rows.bucket == b]
        if len(g) == 0:
            out.append({"bucket": b, "n": 0})
            continue
        # event-equal-weighted calibration as well as market-weighted
        yes = cboot(g.event, g.y)
        pm = float(g[price_col].mean())
        # favorite side return per $1 collateral, gross: buy the favorite side at its price
        out.append({"bucket": b, "n": int(len(g)), "events": int(g.event.nunique()), "mean_price": pm,
                    "yes_rate": yes["mean"], "yes_lo": yes["lo"], "yes_hi": yes["hi"],
                    "gap_yes_minus_price": yes["mean"] - pm})
    return {"label": label, "rows": out}


def tail_trades(panel, h, mode, max_spread=MAX_SPREAD):
    """mode: taker | maker_opt | maker_touch | maker_strict. Returns trades on favorite side in the tails."""
    g = panel[panel.h == h]
    tr = []
    for r in g.itertuples():
        mult = r.fee_multiplier
        bid, ask = r.bid, r.ask
        # YES favorite: YES priced 85-99c
        if mode == "taker":
            if tight(bid, ask, max_spread) and 0.85 <= ask <= 0.99:
                px = ask
                fee = taker_fee(px, mult)
                pnl = r.y - px - fee
                tr.append(dict(event=r.event, series=r.series, category=r.category, ticker=r.ticker, side="YES_fav",
                               px=px, cost=px + fee, pnl=pnl, y=r.y, days=r.days, rf=r.rf, close_time=r.close_time,
                               volume=r.volume, filled=True, fee=fee))
            if tight(bid, ask, max_spread) and 0.01 <= bid <= 0.15:
                px = 1 - bid  # NO ask
                fee = taker_fee(px, mult)
                pnl = (1 - r.y) - px - fee
                tr.append(dict(event=r.event, series=r.series, category=r.category, ticker=r.ticker, side="NO_vs_longshot",
                               px=px, cost=px + fee, pnl=pnl, y=r.y, days=r.days, rf=r.rf, close_time=r.close_time,
                               volume=r.volume, filled=True, fee=fee))
        else:
            # passive: rest YES bid at bid when bid in 85-99; rest YES ask at ask (buy NO) when ask in 1-15
            if tight(bid, ask, max_spread) and 0.85 <= bid <= 0.99:
                px = bid
                fee = maker_fee(px, r.fee_type, mult)
                filled = True
                if mode == "maker_touch":
                    filled = r.fut_lo is not None and not pd.isna(r.fut_lo) and r.fut_lo <= px + 1e-9
                elif mode == "maker_strict":
                    filled = r.fut_lo is not None and not pd.isna(r.fut_lo) and r.fut_lo <= px - 0.01 + 1e-9
                tr.append(dict(event=r.event, series=r.series, category=r.category, ticker=r.ticker, side="YES_fav",
                               px=px, cost=px + fee, pnl=r.y - px - fee, y=r.y, days=r.days, rf=r.rf,
                               close_time=r.close_time, volume=r.volume, filled=filled, fee=fee))
            if tight(bid, ask, max_spread) and 0.01 <= ask <= 0.15:
                px = 1 - ask
                fee = maker_fee(px, r.fee_type, mult)
                filled = True
                if mode == "maker_touch":
                    filled = r.fut_hi is not None and not pd.isna(r.fut_hi) and r.fut_hi >= ask - 1e-9
                elif mode == "maker_strict":
                    filled = r.fut_hi is not None and not pd.isna(r.fut_hi) and r.fut_hi >= ask + 0.01 - 1e-9
                tr.append(dict(event=r.event, series=r.series, category=r.category, ticker=r.ticker, side="NO_vs_longshot",
                               px=px, cost=px + fee, pnl=(1 - r.y) - px - fee, y=r.y, days=r.days, rf=r.rf,
                               close_time=r.close_time, volume=r.volume, filled=filled, fee=fee))
    return pd.DataFrame(tr)


def summarize_trades(t, filled_only=True):
    if t is None or len(t) == 0:
        return {"n": 0}
    posted = len(t)
    if filled_only:
        t = t[t.filled]
    if len(t) == 0:
        return {"n": 0, "posted": posted, "fill_rate": 0.0}
    roi = t.pnl / t.cost
    hurdle = t.rf * t.days / 365.0
    ex = roi - hurdle
    ann = ex * 365.0 / t.days
    wins = ((t.side == "YES_fav") & (t.y == 1)) | ((t.side == "NO_vs_longshot") & (t.y == 0))
    ev = t.groupby("event").pnl.sum().sort_values()
    return {
        "posted": int(posted), "n": int(len(t)), "events": int(t.event.nunique()),
        "fill_rate": float(len(t) / posted),
        "win_rate": float(wins.mean()),
        "mean_cost": float(t.cost.mean()),
        "mean_pnl_c": cboot(t.event, t.pnl),
        "roi_on_cost": cboot(t.event, roi),
        "excess_roi_vs_tbill": cboot(t.event, ex),
        "annualized_excess": cboot(t.event, ann),
        "mean_days_locked": float(t.days.mean()),
        "capital_sum_per_1lot": float(t.cost.sum()),
        "pnl_sum_per_1lot": float(t.pnl.sum()),
        "worst_events": [{"event": e, "pnl_per_1lot": float(v), "n": int((t.event == e).sum())} for e, v in ev.head(5).items()],
        "losing_trades": int((t.pnl < 0).sum()),
    }


def analyze():
    U, df, samp, panel = build_panel()
    res = {"created_local": datetime.now().astimezone().isoformat(timespec="seconds")}
    liq = df[df.volume >= 100]
    res["universe"] = {
        "series_meta_source": U["series_meta_source"],
        "series_pulled": len(U["pull_log"]) + 2,
        "markets_raw_dedup": int(len(df)),
        "markets_vol_ge_100": int(len(liq)),
        "events_vol_ge_100": int(liq.event.nunique()),
        "series_vol_ge_100": int(liq.series.nunique()),
        "close_range": [liq.close_time.min(), liq.close_time.max()],
        "by_category": {c: {"markets": int(len(g)), "events": int(g.event.nunique()), "series": int(g.series.nunique()),
                            "yes_rate": float(g.y.mean())} for c, g in liq.groupby("category")},
        "by_year": {y: int(n) for y, n in liq.close_time.str[:4].value_counts().sort_index().items()},
        "crypto_event_sampling": U.get("crypto_event_sampling"),
        "series_capped": [x["series"] for x in U["pull_log"] if x["hist_stop"] == "cap" or x["live_stop"] == "cap"],
    }
    # last_price calibration on the full liquid universe
    lp = liq.dropna(subset=["last"]).copy()
    res["last_price_calibration_full"] = calib_table(lp, "last", "last_price, all liquid settled markets")
    res["last_price_distribution"] = {"share_0_or_1": float(((lp["last"] <= 0.0) | (lp["last"] >= 1.0)).mean()),
                                      "share_le_1c_or_ge_99c": float(((lp["last"] <= 0.01) | (lp["last"] >= 0.99)).mean())}
    # candle sample coverage
    res["candle_sample"] = {"sampled_markets": int(len(samp)),
                            "markets_with_any_horizon": int(panel.ticker.nunique()) if len(panel) else 0,
                            "by_horizon": {int(h): int(n) for h, n in panel.groupby("h").size().items()} if len(panel) else {},
                            "by_category": {c: int(g.ticker.nunique()) for c, g in panel.groupby("category")} if len(panel) else {}}
    # last_price vs horizon price on the same sampled markets
    bias = {}
    for h in HORIZONS:
        g = panel[panel.h == h].copy()
        g["px"] = [horizon_price(b, a, t) for b, a, t in zip(g.bid, g.ask, g.trade)]
        g["spread"] = g.ask - g.bid
        both = g.dropna(subset=["px"])
        bias[int(h)] = {
            "n": int(len(both)),
            "last_price_calib": calib_table(both, "last", f"last_price on candle sample, h={h}"),
            "horizon_price_calib": calib_table(both, "px", f"T-{h}h mid/trade on candle sample"),
            "mean_abs_last_minus_horizon": float((both["last"] - both["px"]).abs().mean()) if len(both) else None,
        }
        # tail realized rates
        for nm, col in (("last", "last"), ("horizon", "px")):
            fav = both[(both[col] >= 0.85) & (both[col] <= 0.99)]
            lng = both[(both[col] >= 0.01) & (both[col] <= 0.15)]
            bias[int(h)][f"{nm}_fav_85_99"] = {"n": int(len(fav)), "events": int(fav.event.nunique()),
                                              "mean_price": float(fav[col].mean()) if len(fav) else None,
                                              "yes_rate": cboot(fav.event, fav.y) if len(fav) else None}
            bias[int(h)][f"{nm}_long_1_15"] = {"n": int(len(lng)), "events": int(lng.event.nunique()),
                                              "mean_price": float(lng[col].mean()) if len(lng) else None,
                                              "yes_rate": cboot(lng.event, lng.y) if len(lng) else None}
    res["last_price_bias"] = bias
    # strategies
    strat = {}
    for h in HORIZONS:
        strat[int(h)] = {}
        for mode in ("taker", "maker_opt", "maker_touch", "maker_strict"):
            t = tail_trades(panel, h, mode)
            fo = mode != "maker_opt"
            d = {"all": summarize_trades(t, filled_only=mode in ("maker_touch", "maker_strict"))}
            if len(t):
                tt = t[t.filled] if mode in ("maker_touch", "maker_strict") else t
                d["by_side"] = {s: summarize_trades(gg, filled_only=False) for s, gg in tt.groupby("side")}
                d["IS_pre2026"] = summarize_trades(tt[tt.close_time < "2026-01-01"], filled_only=False)
                d["OOS_2026"] = summarize_trades(tt[tt.close_time >= "2026-01-01"], filled_only=False)
                d["by_category"] = {c: summarize_trades(gg, filled_only=False) for c, gg in tt.groupby("category")}
                d["by_year"] = {y: summarize_trades(gg, filled_only=False) for y, gg in tt.groupby(tt.close_time.str[:4])}
                d["by_volume"] = {f"vol>={v}": summarize_trades(tt[tt.volume >= v], filled_only=False) for v in (100, 1000, 10000)}
                d["maker_fee_series_share"] = None
            strat[int(h)][mode] = d
    res["strategies"] = strat
    # request stats
    L = [json.loads(l) for l in open(LOG_PATH)]
    res["requests"] = {"total": len(L), "status_counts": {str(k): int(v) for k, v in Counter(x["status"] for x in L).items()},
                       "http_429": int(sum(1 for x in L if x["status"] == 429))}
    # robustness: undo last_price-region stratification by weighting each sampled market by its
    # category x region population share / sample share; last_price "strategy" (not tradable);
    # spread sensitivity; maker adverse selection (filled vs unfilled win rates).
    liq2 = liq.copy()
    lp2 = liq2["last"].fillna(0.5)
    liq2["region"] = np.where(lp2 < 0.15, "low", np.where(lp2 > 0.85, "high", "mid"))
    smp = samp.copy()
    lps = smp["last"].fillna(0.5)
    smp["region"] = np.where(lps < 0.15, "low", np.where(lps > 0.85, "high", "mid"))
    wts = (liq2.groupby(["category", "region"]).size() / smp.groupby(["category", "region"]).size()).rename("w").reset_index()
    pan = panel.merge(smp[["ticker", "region"]], on="ticker", how="left").merge(wts, on=["category", "region"], how="left")
    pan["w"] = pan["w"].fillna(1.0)
    res["sample_regions"] = {f"{c}|{r}": int(n) for (c, r), n in smp.groupby(["category", "region"]).size().items()}
    L = liq2.dropna(subset=["last"])
    fav = L[(L["last"] >= 0.85) & (L["last"] <= 0.99)].copy()
    fav["pnl"] = fav.y - fav["last"] - [taker_fee(x, m) for x, m in zip(fav["last"], fav.fee_multiplier)]
    lng = L[(L["last"] >= 0.01) & (L["last"] <= 0.15)].copy()
    lng["px"] = 1 - lng["last"]
    lng["pnl"] = (1 - lng.y) - lng.px - [taker_fee(x, m) for x, m in zip(lng.px, lng.fee_multiplier)]
    res["last_price_strategy_not_tradable"] = {
        "buy_yes_fav_85_99_at_last": {"n": int(len(fav)), "events": int(fav.event.nunique()), "win": float(fav.y.mean()),
                                     "mean_px": float(fav["last"].mean()), "pnl_c": cboot(fav.event, fav.pnl)},
        "sell_yes_longshot_1_15_at_last": {"n": int(len(lng)), "events": int(lng.event.nunique()), "win": float((1 - lng.y).mean()),
                                          "mean_no_px": float(lng.px.mean()), "pnl_c": cboot(lng.event, lng.pnl)},
    }
    rob = {}
    for h in HORIZONS:
        for mode in ("taker", "maker_opt", "maker_touch", "maker_strict"):
            t = tail_trades(pan, h, mode)
            if mode in ("maker_touch", "maker_strict") and len(t):
                t = t[t.filled]
            if not len(t):
                continue
            t = t.merge(pan[["ticker", "w", "region"]].drop_duplicates("ticker"), on="ticker", how="left")
            ex = t.pnl / t.cost - t.rf * t.days / 365.0
            rob[f"h{h}_{mode}"] = {
                "n": int(len(t)),
                "unweighted_pnl_c": cboot(t.event, t.pnl),
                "reweighted_pnl_c": cboot(t.event, t.pnl, weights=t.w),
                "reweighted_excess_roi": cboot(t.event, ex, weights=t.w),
                "event_equal_pnl_c": float(t.groupby("event").pnl.mean().mean()),
                "by_region": {rg: {"n": int(len(g)), "pnl_c": float(g.pnl.mean())} for rg, g in t.groupby("region")},
            }
        for ms in (0.03, 0.10):
            t = tail_trades(pan, h, "taker", max_spread=ms)
            rob[f"h{h}_taker_spread{int(ms * 100)}c"] = {"n": int(len(t)), "pnl_c": cboot(t.event, t.pnl) if len(t) else None}
        t = tail_trades(pan, h, "maker_touch")
        adv = {}
        for side, g in t.groupby("side"):
            f_, u_ = g[g.filled], g[~g.filled]
            win = lambda x: float(((((x.side == "YES_fav") & (x.y == 1)) | ((x.side == "NO_vs_longshot") & (x.y == 0)))).mean()) if len(x) else None
            adv[side] = {"posted": int(len(g)), "filled": int(len(f_)), "fill_rate": float(len(f_) / len(g)),
                         "win_filled": win(f_), "win_unfilled": win(u_),
                         "pnl_filled_c": float(f_.pnl.mean()) if len(f_) else None,
                         "pnl_unfilled_hypothetical_c": float(u_.pnl.mean()) if len(u_) else None}
        rob[f"h{h}_maker_adverse_selection"] = adv
        gh = pan[pan.h == h]
        rob[f"h{h}_days_locked"] = {"p10": float(gh.days.quantile(0.1)), "median": float(gh.days.median()),
                                   "p90": float(gh.days.quantile(0.9)), "share_gt_7d": float((gh.days > 7).mean())}
        rob[f"h{h}_spread"] = {"median": float((gh.ask - gh.bid).median()), "share_gt_5c": float(((gh.ask - gh.bid) > 0.05).mean())}
    res["robustness"] = rob
    res["fee_types_in_sample"] = {str(a): int(b) for a, b in samp.fee_type.value_counts().items()}
    (D / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["universe"], indent=1, default=float))
    print("requests", res["requests"])
    return res


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("universe", "all"):
        universe()
    if stage in ("candles", "all"):
        candles()
    if stage in ("analyze", "all"):
        analyze()
