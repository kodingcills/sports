#!/usr/bin/env python3
"""Multi-category causal IS/OOS falsification of Prediction Market Favorite-Longshot Bias (FLB)
and Tail-Selling across settled Kalshi and Polymarket markets (2024-2026).

Standing rules:
- $0 live capital, $0 paid APIs, $0 BigQuery. Read-only public REST + existing compact caches.
- All Kalshi public REST calls paced >= 1.25s globally via fcntl.flock on
  data/.kalshi_rest_pace.lock and data/.kalshi_rest_pace.ts.
- Compact outputs under data/spl161/ (< 3 MB total, gitignored).

Usage:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/prediction_market_flb_falsification.py [pull|analyze|all]
"""
from __future__ import annotations

import datetime as dt
import fcntl
import gzip
import json
import math
import random
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "spl161"
OUT.mkdir(parents=True, exist_ok=True)

LOCK_PATH = REPO / "data" / ".kalshi_rest_pace.lock"
TS_PATH = REPO / "data" / ".kalshi_rest_pace.ts"
BASE_KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
BASE_GAMMA = "https://gamma-api.polymarket.com"
MIN_GAP = 1.25
TBILL_ANNUAL = 0.04  # 4.0% annualized T-bill carry hurdle

BINS = [
    (0.01, 0.05, "01-05c"),
    (0.05, 0.10, "05-10c"),
    (0.10, 0.20, "10-20c"),
    (0.20, 0.35, "20-35c"),
    (0.35, 0.50, "35-50c"),
    (0.50, 0.65, "50-65c"),
    (0.65, 0.80, "65-80c"),
    (0.80, 0.90, "80-90c"),
    (0.90, 0.95, "90-95c"),
    (0.95, 0.9901, "95-99c"),
]

# Fresh Kalshi series to pull (Sports + Mentions + recent live-tier Econ/Crypto)
KALSHI_FRESH_SERIES = [
    ("KXNBAGAME", "Sports"),
    ("KXNFLGAME", "Sports"),
    ("KXNHLGAME", "Sports"),
    ("KXMLBGAME", "Sports"),
    ("KXNCAAFGAME", "Sports"),
    ("KXEPLGAME", "Sports"),
    ("KXATPMATCH", "Sports"),
    ("KXUFCFIGHT", "Sports"),
    ("KXTRUMPMENTION", "Culture/Mentions"),
    ("KXPOWELLMENTION", "Culture/Mentions"),
    ("KXFEDMENTION", "Culture/Mentions"),
    ("KXEARNINGSMENTIONNVDA", "Culture/Mentions"),
    ("KXEARNINGSMENTIONTSLA", "Culture/Mentions"),
    ("KXEARNINGSMENTIONAAPL", "Culture/Mentions"),
    ("KXCPI", "Econ/Finance"),
    ("KXFED", "Econ/Finance"),
    ("KXBTC", "Crypto"),
    ("KXETH", "Crypto"),
]

KALSHI_CAT_UNIFY = {
    "Economics": "Econ/Finance",
    "Financials": "Econ/Finance",
    "Econ/Finance": "Econ/Finance",
    "Politics": "Politics",
    "Elections": "Politics",
    "Crypto": "Crypto",
    "Sports": "Sports",
    "Culture/Entertainment": "Culture/Mentions",
    "Culture/Mentions": "Culture/Mentions",
    "Entertainment": "Culture/Mentions",
    "Mentions": "Culture/Mentions",
    "Science/Tech": "Tech/Companies",
    "Companies": "Tech/Companies",
    "Tech/Companies": "Tech/Companies",
}

POLY_CAT_UNIFY = {
    "politics": "Politics",
    "crypto": "Crypto",
    "sports": "Sports",
    "macro": "Econ/Finance",
    "culture_tech": "Culture/Mentions",
    "other": "Culture/Mentions",
}

# Polymarket live feeSchedule rates by unified category (verified via live Gamma probe)
# Formula from live Gamma feeSchedule: rate * ((p * (1 - p)) ** exponent), maker = 0.0
POLY_FEE_RATE = {
    "Econ/Finance": 0.01,
    "Politics": 0.05,
    "Sports": 0.05,
    "Crypto": 0.05,
    "Culture/Mentions": 0.05,
}

K_REQ_COUNT = 0


def parse_ts(s: Any) -> float | None:
    if not s:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    st = str(s).strip()
    if not st:
        return None
    try:
        st = st.replace("Z", "+00:00")
        if " " in st and "T" not in st:
            st = st.replace(" ", "T", 1)
        if st.endswith("+00"):
            st = st + ":00"
        d = dt.datetime.fromisoformat(st)
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return d.timestamp()
    except Exception:
        return None


def kget(path: str, params: dict[str, Any] | None = None, tries: int = 4) -> dict[str, Any]:
    global K_REQ_COUNT
    qs = ("?" + urllib.parse.urlencode(params)) if params else ""
    url = f"{BASE_KALSHI}{path}{qs}"
    for attempt in range(tries):
        with open(LOCK_PATH, "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                last = float(TS_PATH.read_text().strip()) if TS_PATH.exists() and TS_PATH.read_text().strip() else 0.0
            except Exception:
                last = 0.0
            wait = MIN_GAP - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            TS_PATH.write_text(f"{time.time():.6f}")
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        K_REQ_COUNT += 1
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8", errors="ignore"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2.5 * (attempt + 1))
                continue
            return {"_error": e.code}
        except Exception as e:
            time.sleep(2.0 * (attempt + 1))
            if attempt == tries - 1:
                return {"_error": str(e)}
    return {"_error": "max_tries"}


def to_float(x: Any) -> float | None:
    if x is None or x == "":
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def parse_candle_price(c: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    yb = c.get("yes_bid") or {}
    ya = c.get("yes_ask") or {}
    pr = c.get("price") or {}
    bid = to_float(yb.get("close_dollars"))
    if bid is None and yb.get("close") is not None:
        bid = to_float(yb.get("close"))
        if bid is not None and bid > 1.0:
            bid /= 100.0
    ask = to_float(ya.get("close_dollars"))
    if ask is None and ya.get("close") is not None:
        ask = to_float(ya.get("close"))
        if ask is not None and ask > 1.0:
            ask /= 100.0
    tr = to_float(pr.get("close_dollars"))
    if tr is None and pr.get("close") is not None:
        tr = to_float(pr.get("close"))
        if tr is not None and tr > 1.0:
            tr /= 100.0
    return bid, ask, tr


def extract_kalshi_horizons(candles: list[dict[str, Any]], close_ts: float) -> dict[str, dict[str, float | None]]:
    parsed = []
    for c in candles:
        ets = to_float(c.get("end_period_ts"))
        if ets is None:
            continue
        bid, ask, tr = parse_candle_price(c)
        parsed.append((ets, bid, ask, tr))
    parsed.sort(key=lambda x: x[0])

    out: dict[str, dict[str, float | None]] = {}
    for label, hrs in [("h72", 72), ("h24", 24), ("h6", 6), ("h1", 1)]:
        target = close_ts - hrs * 3600.0
        cands = [x for x in parsed if x[0] <= target + 60.0 and (x[1] is not None or x[2] is not None or x[3] is not None)]
        if not cands:
            out[label] = {"bid": None, "ask": None, "trade": None, "mid": None, "age_h": None}
            continue
        ets, bid, ask, tr = cands[-1]
        age_h = (target - ets) / 3600.0
        if age_h > 48.0:
            out[label] = {"bid": None, "ask": None, "trade": None, "mid": None, "age_h": age_h}
            continue
        mid = None
        if bid is not None and ask is not None and 0.0 < bid <= ask < 1.0:
            mid = 0.5 * (bid + ask)
        elif tr is not None and 0.0 < tr < 1.0:
            mid = tr
        elif bid is not None and ask is not None and 0.0 <= bid <= ask <= 1.0:
            mid = 0.5 * (bid + ask)
        out[label] = {"bid": bid, "ask": ask, "trade": tr, "mid": mid, "age_h": round(age_h, 2)}
    return out


def pull_kalshi() -> pd.DataFrame:
    t0 = time.time()
    series_fee: dict[str, tuple[str, float]] = {}
    sp = REPO / "data" / "nonweather_scout" / "series.json"
    if sp.exists():
        raw_s = json.loads(sp.read_text())
        ss = raw_s.get("series", raw_s) if isinstance(raw_s, dict) else raw_s
        for s in ss:
            t = s.get("ticker")
            if t:
                series_fee[t] = (str(s.get("fee_type") or "quadratic"), float(s.get("fee_multiplier") or 1.0))

    rows: dict[str, dict[str, Any]] = {}

    p118 = REPO / "data" / "spl118" / "snapshots.json.gz"
    if p118.exists():
        d118 = json.loads(gzip.decompress(p118.read_bytes()))
        snaps118 = d118["snapshots"]
        for m in d118["sample"]:
            tk = m["ticker"]
            if tk.startswith("KXHIGH"):
                continue
            vol = float(m.get("volume") or 0.0)
            if vol < 500.0:
                continue
            ct = parse_ts(m.get("close_time"))
            ot = parse_ts(m.get("open_time"))
            if ct is None:
                continue
            sn = snaps118.get(tk) or {}
            rec: dict[str, Any] = {
                "venue": "Kalshi",
                "market_id": tk,
                "event_id": m.get("event") or tk.rsplit("-", 1)[0],
                "series": m.get("series") or tk.split("-")[0],
                "category": KALSHI_CAT_UNIFY.get(m.get("category", ""), "Tech/Companies"),
                "y": int(m["y"]),
                "volume": vol,
                "fee_type": m.get("fee_type") or "quadratic",
                "fee_mult": float(m.get("fee_multiplier") or 1.0),
                "open_ts": ot,
                "close_ts": ct,
                "settle_date": dt.datetime.fromtimestamp(ct, tz=dt.timezone.utc).strftime("%Y-%m-%d"),
                "last_price": to_float(m.get("last")),
                "early_resolved": 0,
                "source": "spl118_cache",
            }
            for h in ("h72", "h24", "h6", "h1"):
                sh = sn.get(h) or {}
                bid = to_float(sh.get("bid"))
                ask = to_float(sh.get("ask"))
                tr = to_float(sh.get("trade"))
                mid = None
                if bid is not None and ask is not None and 0.0 < bid <= ask < 1.0:
                    mid = 0.5 * (bid + ask)
                elif tr is not None and 0.0 < tr < 1.0:
                    mid = tr
                elif bid is not None and ask is not None and 0.0 <= bid <= ask <= 1.0:
                    mid = 0.5 * (bid + ask)
                rec[f"{h}_mid"] = mid
                rec[f"{h}_bid"] = bid
                rec[f"{h}_ask"] = ask
                rec[f"{h}_spread"] = (ask - bid) if (bid is not None and ask is not None and ask >= bid) else None
            rows[tk] = rec
    print(f"[kalshi] loaded {len(rows)} cached non-sports markets (vol>=500) from spl118", flush=True)

    fresh_cands: list[dict[str, Any]] = []
    for ser, ucat in KALSHI_FRESH_SERIES:
        r = kget("/markets", {"status": "settled", "series_ticker": ser, "limit": 1000})
        if "_error" in r:
            print(f"  [kalshi] series {ser} err={r['_error']}", flush=True)
            continue
        ms = r.get("markets") or []
        kept = 0
        for m in ms:
            tk = m.get("ticker")
            if not tk or tk in rows:
                continue
            res = (m.get("result") or "").lower()
            if res not in ("yes", "no"):
                continue
            vol = to_float(m.get("volume_fp") or m.get("volume")) or 0.0
            if vol < 500.0:
                continue
            ct = parse_ts(m.get("close_time"))
            ot = parse_ts(m.get("open_time"))
            et = parse_ts(m.get("expected_expiration_time"))
            if ct is None or ct < dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc).timestamp():
                continue
            lp = to_float(m.get("last_price_dollars"))
            if lp is None and m.get("last_price") is not None:
                lp = (to_float(m.get("last_price")) or 0.0) / 100.0
            ft, fm = series_fee.get(ser, ("quadratic", 1.0))
            early = 1 if (et is not None and (et - ct) > 24 * 3600) else 0
            fresh_cands.append({
                "ticker": tk,
                "event_id": m.get("event_ticker") or tk.rsplit("-", 1)[0],
                "series": ser,
                "category": ucat,
                "y": 1 if res == "yes" else 0,
                "volume": vol,
                "fee_type": ft,
                "fee_mult": fm,
                "open_ts": ot,
                "close_ts": ct,
                "settle_date": dt.datetime.fromtimestamp(ct, tz=dt.timezone.utc).strftime("%Y-%m-%d"),
                "last_price": lp,
                "early_resolved": early,
            })
            kept += 1
        print(f"  [kalshi] {ser} ({ucat}): raw={len(ms)} kept(vol>=500)={kept}", flush=True)

    rng = random.Random(161)
    by_ser: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in fresh_cands:
        by_ser[c["series"]].append(c)

    selected: list[dict[str, Any]] = []
    for ser, lst in sorted(by_ser.items()):
        cap = 65 if ser in ("KXNBAGAME", "KXNFLGAME", "KXNHLGAME", "KXMLBGAME", "KXNCAAFGAME", "KXEPLGAME") else 45
        if len(lst) <= cap:
            selected.extend(lst)
        else:
            lst.sort(key=lambda x: x["close_ts"])
            step = len(lst) / cap
            for i in range(cap):
                chunk = lst[int(i * step): max(int((i + 1) * step), int(i * step) + 1)]
                chunk.sort(key=lambda x: x["volume"], reverse=True)
                selected.append(chunk[0])
    print(f"[kalshi] selected {len(selected)} fresh live-tier markets for batch candlesticks", flush=True)

    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in selected:
        by_day[s["settle_date"]].append(s)

    batches: list[list[dict[str, Any]]] = []
    for day, lst in sorted(by_day.items()):
        for i in range(0, len(lst), 35):
            batches.append(lst[i:i + 35])
    if len(batches) > 95:
        rng.shuffle(batches)
        batches.sort(key=lambda b: len(b), reverse=True)
        batches = batches[:95]
    print(f"[kalshi] fetching {len(batches)} paced batch candlestick calls (~{len(batches)*1.35:.0f}s)...", flush=True)

    got_candles = 0
    for bi, batch in enumerate(batches):
        tks = [b["ticker"] for b in batch]
        min_c = int(min(b["close_ts"] for b in batch))
        max_c = int(max(b["close_ts"] for b in batch))
        r = kget("/markets/candlesticks", {
            "market_tickers": ",".join(tks),
            "start_ts": min_c - 74 * 3600,
            "end_ts": max_c + 60,
            "period_interval": 60,
        })
        cmap = {m["market_ticker"]: (m.get("candlesticks") or []) for m in (r.get("markets") or [])} if "_error" not in r else {}
        for b in batch:
            cs = cmap.get(b["ticker"], [])
            hz = extract_kalshi_horizons(cs, b["close_ts"])
            if hz["h24"]["mid"] is not None or hz["h6"]["mid"] is not None:
                got_candles += 1
            rec = {
                "venue": "Kalshi",
                "market_id": b["ticker"],
                "event_id": b["event_id"],
                "series": b["series"],
                "category": b["category"],
                "y": b["y"],
                "volume": b["volume"],
                "fee_type": b["fee_type"],
                "fee_mult": b["fee_mult"],
                "open_ts": b["open_ts"],
                "close_ts": b["close_ts"],
                "settle_date": b["settle_date"],
                "last_price": b["last_price"],
                "early_resolved": b["early_resolved"],
                "source": "fresh_live",
            }
            for h in ("h72", "h24", "h6", "h1"):
                bid = hz[h]["bid"]
                ask = hz[h]["ask"]
                rec[f"{h}_mid"] = hz[h]["mid"]
                rec[f"{h}_bid"] = bid
                rec[f"{h}_ask"] = ask
                rec[f"{h}_spread"] = (ask - bid) if (bid is not None and ask is not None and ask >= bid) else None
            rows[b["ticker"]] = rec
        if (bi + 1) % 20 == 0 or bi == len(batches) - 1:
            print(f"  [kalshi] batch {bi+1}/{len(batches)} done | fresh_with_mid={got_candles} | total_req={K_REQ_COUNT}", flush=True)

    df = pd.DataFrame(list(rows.values()))
    df.to_parquet(OUT / "kalshi_panel.parquet", index=False)
    print(f"[kalshi] saved {len(df)} markets ({df['h24_mid'].notna().sum()} with h24_mid) in {time.time()-t0:.1f}s (K_REQ={K_REQ_COUNT})", flush=True)
    return df


def extract_poly_horizon(bars: list[list[float]], ref_ts: float, hrs: float) -> float | None:
    target = ref_ts - hrs * 3600.0
    best_ts = -1.0
    best_p = None
    for b in bars:
        if len(b) < 2:
            continue
        ts, p = float(b[0]), float(b[1])
        if ts <= target + 60.0 and ts > best_ts:
            best_ts = ts
            best_p = p
    if best_p is None:
        return None
    if (target - best_ts) > 48.0 * 3600.0:
        return None
    return best_p


def pull_polymarket() -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    t0 = time.time()
    fee_audit: list[dict[str, Any]] = []
    try:
        req = urllib.request.Request(
            f"{BASE_GAMMA}/markets?active=true&closed=false&limit=100&order=volumeNum&ascending=false",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            live_ms = json.loads(resp.read().decode("utf-8", errors="ignore"))
        seen = Counter()
        for m in live_ms:
            fs = m.get("feeSchedule")
            key = json.dumps(fs, sort_keys=True) if fs else "None"
            seen[key] += 1
        fee_audit = [{"feeSchedule": k, "count": v} for k, v in seen.most_common()]
        print(f"[poly] live feeSchedule audit (top 100 active): {fee_audit}", flush=True)
    except Exception as e:
        print(f"[poly] live feeSchedule audit failed: {e}", flush=True)

    p_samp = REPO / "data" / "spl135" / "sample.jsonl.gz"
    p_hist = REPO / "data" / "spl135" / "history_sample.jsonl.gz"
    hist_map: dict[str, list[list[float]]] = {}
    with gzip.open(p_hist, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("err", 0) == 0 and o.get("b"):
                hist_map[str(o["m"])] = o["b"]

    rows: list[dict[str, Any]] = []
    with gzip.open(p_samp, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            mid = str(r["m"])
            vol = float(r.get("v") or 0.0)
            if vol < 10000.0:
                continue
            bars = hist_map.get(mid)
            if not bars:
                continue
            ct_ts = float(r.get("ct_ts") or parse_ts(r.get("ct")) or 0.0)
            ed_ts = parse_ts(r.get("ed"))
            tr_ts = float(r.get("tr") or ct_ts)
            if ct_ts <= 0:
                continue
            early = 1 if (ed_ts is not None and (ed_ts - ct_ts) > 24.0 * 3600.0) else 0
            ucat = POLY_CAT_UNIFY.get(str(r.get("cat") or "other"), "Culture/Mentions")
            rec: dict[str, Any] = {
                "venue": "Polymarket",
                "market_id": mid,
                "event_id": str(r.get("e") or mid),
                "series": ucat,
                "category": ucat,
                "y": int(r["y"]),
                "volume": vol,
                "fee_rate": POLY_FEE_RATE.get(ucat, 0.05),
                "close_ts": ct_ts,
                "tr_ts": tr_ts,
                "end_ts": ed_ts,
                "settle_date": dt.datetime.fromtimestamp(ct_ts, tz=dt.timezone.utc).strftime("%Y-%m-%d"),
                "early_resolved": early,
                "updown": int(r.get("updown") or 0),
                "question": str(r.get("q") or "")[:120],
            }
            for label, hrs in [("h72", 72.0), ("h24", 24.0), ("h6", 6.0), ("h1", 1.0)]:
                rec[f"{label}_mid"] = extract_poly_horizon(bars, tr_ts, hrs)
                lock_days = max((ct_ts - (tr_ts - hrs * 3600.0)) / 86400.0, hrs / 24.0)
                rec[f"{label}_lock_days"] = round(min(lock_days, 365.0), 3)
            rec["last_price"] = float(bars[-1][1]) if bars else None
            rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "polymarket_panel.parquet", index=False)
    (OUT / "poly_fee_audit.json").write_text(json.dumps(fee_audit, indent=2))
    print(f"[poly] saved {len(df)} markets ({df['h24_mid'].notna().sum()} with h24_mid) in {time.time()-t0:.1f}s", flush=True)
    return df, fee_audit


def kalshi_taker_fee(p: float, mult: float = 1.0) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return math.ceil(round(0.07 * mult * p * (1.0 - p) * 100.0, 6)) / 100.0


def kalshi_maker_fee(p: float, fee_type: str, mult: float = 1.0, force_maker: bool = False) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    if force_maker or (fee_type and "maker_fees" in fee_type):
        return math.ceil(round(0.0175 * mult * p * (1.0 - p) * 100.0, 6)) / 100.0
    return 0.0


def poly_taker_fee(p: float, rate: float, alt_min: bool = False) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    if alt_min:
        return rate * min(p, 1.0 - p)
    return rate * p * (1.0 - p)


def date_cluster_boot(
    df: pd.DataFrame,
    col: str,
    n_boot: int = 2000,
    seed: int = 161,
) -> dict[str, Any]:
    if len(df) == 0:
        return {"mean": None, "lo": None, "hi": None, "p": 1.0, "n": 0, "n_dates": 0}
    g = df.groupby("settle_date")[col].agg(["sum", "count"])
    sums = g["sum"].to_numpy(dtype=np.float64)
    cnts = g["count"].to_numpy(dtype=np.float64)
    k = len(sums)
    mean = float(sums.sum() / cnts.sum())
    if k < 2:
        return {"mean": mean, "lo": mean, "hi": mean, "p": 1.0, "n": int(cnts.sum()), "n_dates": k}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    b_means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    p_le = float(np.mean(b_means <= 0.0))
    p_ge = float(np.mean(b_means >= 0.0))
    pval = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean": mean,
        "lo": float(lo),
        "hi": float(hi),
        "p": pval,
        "n": int(cnts.sum()),
        "n_dates": k,
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.ones(m, dtype=np.float64)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def compute_trade_frame(
    df: pd.DataFrame,
    venue: str,
    horizon: str,
    side_mode: str,
    spread_half: float = 0.01,
    alt_poly_min_fee: bool = False,
) -> pd.DataFrame:
    pcol = f"{horizon}_mid"
    sub = df[df[pcol].notna()].copy()
    sub = sub[(sub[pcol] >= 0.01) & (sub[pcol] <= 0.99)].copy()
    if len(sub) == 0:
        return sub

    p_yes = sub[pcol].to_numpy(dtype=np.float64)
    y = sub["y"].to_numpy(dtype=np.float64)

    if side_mode == "buy_no":
        buy_yes = np.zeros(len(sub), dtype=bool)
    elif side_mode == "buy_yes":
        buy_yes = np.ones(len(sub), dtype=bool)
    else:
        buy_yes = p_yes >= 0.50

    c = np.where(buy_yes, p_yes, 1.0 - p_yes)
    payoff = np.where(buy_yes, y, 1.0 - y)

    hrs_map = {"h72": 72.0, "h24": 24.0, "h6": 6.0, "h1": 1.0}
    if f"{horizon}_lock_days" in sub.columns:
        lock_days = sub[f"{horizon}_lock_days"].to_numpy(dtype=np.float64)
    else:
        lock_days = np.full(len(sub), hrs_map[horizon] / 24.0, dtype=np.float64)
    carry_drag = TBILL_ANNUAL * (lock_days / 365.0)

    maker_f = np.zeros(len(sub), dtype=np.float64)
    maker_all_f = np.zeros(len(sub), dtype=np.float64)
    taker_f = np.zeros(len(sub), dtype=np.float64)

    if venue == "Kalshi":
        fts = sub["fee_type"].astype(str).tolist()
        fms = sub["fee_mult"].to_numpy(dtype=np.float64)
        for i in range(len(sub)):
            maker_f[i] = kalshi_maker_fee(p_yes[i], fts[i], fms[i], force_maker=False)
            maker_all_f[i] = kalshi_maker_fee(p_yes[i], fts[i], fms[i], force_maker=True)
            taker_f[i] = kalshi_taker_fee(p_yes[i], fms[i])
        bid_arr = sub[f"{horizon}_bid"].to_numpy(dtype=np.float64)
        ask_arr = sub[f"{horizon}_ask"].to_numpy(dtype=np.float64)
        c_ask_book = np.where(
            buy_yes,
            np.where(np.isfinite(ask_arr) & (ask_arr > 0) & (ask_arr < 1), ask_arr, np.minimum(c + spread_half, 0.995)),
            np.where(np.isfinite(bid_arr) & (bid_arr > 0) & (bid_arr < 1), 1.0 - bid_arr, np.minimum(c + spread_half, 0.995)),
        )
    else:
        rates = sub["fee_rate"].to_numpy(dtype=np.float64)
        for i in range(len(sub)):
            taker_f[i] = poly_taker_fee(p_yes[i], rates[i], alt_min=alt_poly_min_fee)
        c_ask_book = np.minimum(c + spread_half, 0.995)

    c_taker = np.minimum(c + spread_half, 0.995)

    gross_roi = (payoff - c) / c
    maker0_roi = gross_roi.copy()
    maker_roi = (payoff - (c + maker_f)) / (c + maker_f)
    maker_all_roi = (payoff - (c + maker_all_f)) / (c + maker_all_f)
    taker_roi = (payoff - (c_taker + taker_f)) / (c_taker + taker_f)
    taker_book_roi = (payoff - (c_ask_book + taker_f)) / (c_ask_book + taker_f)

    sub["p_yes"] = p_yes
    sub["buy_yes"] = buy_yes
    sub["entry_c"] = c
    sub["payoff"] = payoff
    sub["lock_days"] = lock_days
    sub["carry_drag"] = carry_drag
    sub["edge_cents"] = (payoff - c) * 100.0
    sub["gross_roi"] = gross_roi
    sub["maker0_roi"] = maker0_roi
    sub["maker_roi"] = maker_roi
    sub["maker_all_roi"] = maker_all_roi
    sub["taker_roi"] = taker_roi
    sub["taker_book_roi"] = taker_book_roi
    sub["maker_carry_roi"] = maker_roi - carry_drag
    sub["maker0_carry_roi"] = maker0_roi - carry_drag
    sub["taker_carry_roi"] = taker_roi - carry_drag
    sub["taker_book_carry_roi"] = taker_book_roi - carry_drag
    return sub


def worst_day_stats(df: pd.DataFrame, col: str = "maker_carry_roi") -> dict[str, Any]:
    if len(df) == 0:
        return {"worst_day_roi": None, "worst_date": None, "worst_day_n": 0, "multi_market_worst_roi": None, "multi_market_worst_date": None, "multi_market_worst_n": 0}
    g = df.groupby("settle_date")[col].agg(["mean", "count"])
    w_idx = g["mean"].idxmin()
    multi = g[g["count"] >= 3]
    if len(multi) > 0:
        mw_idx = multi["mean"].idxmin()
        mw_roi = float(multi.loc[mw_idx, "mean"])
        mw_n = int(multi.loc[mw_idx, "count"])
    else:
        mw_idx, mw_roi, mw_n = None, None, 0
    return {
        "worst_day_roi": float(g.loc[w_idx, "mean"]),
        "worst_date": str(w_idx),
        "worst_day_n": int(g.loc[w_idx, "count"]),
        "multi_market_worst_roi": mw_roi,
        "multi_market_worst_date": str(mw_idx) if mw_idx is not None else None,
        "multi_market_worst_n": mw_n,
    }


def summarize_subset(df: pd.DataFrame, seed: int = 161) -> dict[str, Any]:
    if len(df) == 0:
        return {"n": 0, "n_dates": 0}
    b_gross = date_cluster_boot(df, "gross_roi", seed=seed)
    b_maker = date_cluster_boot(df, "maker_roi", seed=seed + 1)
    b_maker_carry = date_cluster_boot(df, "maker_carry_roi", seed=seed + 2)
    b_taker = date_cluster_boot(df, "taker_roi", seed=seed + 3)
    b_taker_carry = date_cluster_boot(df, "taker_carry_roi", seed=seed + 4)
    b_book_carry = date_cluster_boot(df, "taker_book_carry_roi", seed=seed + 5)
    b_maker0_carry = date_cluster_boot(df, "maker0_carry_roi", seed=seed + 6)
    wd = worst_day_stats(df, "maker_carry_roi")
    return {
        "n": int(len(df)),
        "n_dates": int(df["settle_date"].nunique()),
        "mean_implied_yes": float(df["p_yes"].mean()),
        "realized_yes": float(df["y"].mean()),
        "cal_gap": float(df["y"].mean() - df["p_yes"].mean()),
        "mean_entry_c": float(df["entry_c"].mean()),
        "mean_lock_days": float(df["lock_days"].mean()),
        "mean_carry_bps": float(df["carry_drag"].mean() * 10000.0),
        "edge_cents": float(df["edge_cents"].mean()),
        "gross": b_gross,
        "maker": b_maker,
        "maker_carry": b_maker_carry,
        "maker0_carry": b_maker0_carry,
        "taker": b_taker,
        "taker_carry": b_taker_carry,
        "taker_book_carry": b_book_carry,
        "worst_day": wd,
    }


def split_is_oos(df: pd.DataFrame, is_frac: float = 0.40) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    dates = sorted(df["settle_date"].unique())
    if len(dates) < 5:
        return df.iloc[:0], df, ""
    cut_idx = max(1, int(len(dates) * is_frac))
    cut_date = dates[cut_idx]
    return df[df["settle_date"] < cut_date].copy(), df[df["settle_date"] >= cut_date].copy(), cut_date


def analyze() -> dict[str, Any]:
    kdf = pd.read_parquet(OUT / "kalshi_panel.parquet")
    pdf = pd.read_parquet(OUT / "polymarket_panel.parquet")
    results: dict[str, Any] = {"meta": {}, "venues": {}, "fdr_table": []}

    all_fdr_entries: list[dict[str, Any]] = []

    for venue, raw_df in [("Polymarket", pdf), ("Kalshi", kdf)]:
        v_res: dict[str, Any] = {
            "total_markets": int(len(raw_df)),
            "h24_valid": int(raw_df["h24_mid"].notna().sum()),
            "h6_valid": int(raw_df["h6_mid"].notna().sum()),
            "h72_valid": int(raw_df["h72_mid"].notna().sum()),
            "h1_valid": int(raw_df["h1_mid"].notna().sum()),
            "early_resolved_n": int(raw_df["early_resolved"].sum()),
            "date_min": str(raw_df["settle_date"].min()),
            "date_max": str(raw_df["settle_date"].max()),
            "cat_counts": {str(k): int(v) for k, v in raw_df["category"].value_counts().items()},
            "bins_h24_full": [],
            "bins_h24_is": [],
            "bins_h24_oos": [],
            "strategies_h24": {},
            "horizons": {},
            "categories_oos": {},
            "robustness": {},
        }

        tf24 = compute_trade_frame(raw_df, venue, "h24", "fav")
        is_df, oos_df, cut_date = split_is_oos(tf24, 0.40)
        v_res["split_cut_date"] = cut_date
        v_res["is_n"] = int(len(is_df))
        v_res["oos_n"] = int(len(oos_df))
        v_res["is_dates"] = int(is_df["settle_date"].nunique())
        v_res["oos_dates"] = int(oos_df["settle_date"].nunique())

        for bi, (lo, hi, label) in enumerate(BINS):
            for tag, dsub in [("bins_h24_full", tf24), ("bins_h24_is", is_df), ("bins_h24_oos", oos_df)]:
                bsub = dsub[(dsub["p_yes"] >= lo) & (dsub["p_yes"] < hi)]
                s = summarize_subset(bsub, seed=1000 + bi * 17)
                s["bin"] = label
                s["lo"] = lo
                s["hi"] = hi
                v_res[tag].append(s)
                if tag == "bins_h24_oos" and s["n"] >= 5:
                    all_fdr_entries.append({
                        "venue": venue,
                        "group": "bin_oos",
                        "name": label,
                        "n": s["n"],
                        "maker_carry_mean": s["maker_carry"]["mean"],
                        "maker_carry_p": s["maker_carry"]["p"],
                        "taker_carry_mean": s["taker_carry"]["mean"],
                        "taker_carry_p": s["taker_carry"]["p"],
                    })

        strat_defs = {
            "SELL_YES_LONGSHOT_1_20": lambda d: d[(d["p_yes"] >= 0.01) & (d["p_yes"] < 0.20)],
            "BUY_YES_FAVORITE_80_99": lambda d: d[(d["p_yes"] >= 0.80) & (d["p_yes"] <= 0.99)],
            "BOTH_TAILS_FAV": lambda d: d[(d["p_yes"] < 0.20) | (d["p_yes"] >= 0.80)],
            "EXTREME_YES_LONGSHOT_1_10": lambda d: d[(d["p_yes"] >= 0.01) & (d["p_yes"] < 0.10)],
            "EXTREME_YES_FAV_90_99": lambda d: d[(d["p_yes"] >= 0.90) & (d["p_yes"] <= 0.99)],
            "MID_NO_20_50": lambda d: d[(d["p_yes"] >= 0.20) & (d["p_yes"] < 0.50)],
        }
        for si, (sname, sfn) in enumerate(strat_defs.items()):
            s_is = summarize_subset(sfn(is_df), seed=2000 + si * 23)
            s_oos = summarize_subset(sfn(oos_df), seed=2500 + si * 23)
            s_full = summarize_subset(sfn(tf24), seed=2800 + si * 23)
            v_res["strategies_h24"][sname] = {"is": s_is, "oos": s_oos, "full": s_full}
            if s_oos["n"] >= 5:
                all_fdr_entries.append({
                    "venue": venue,
                    "group": "strategy_oos",
                    "name": sname,
                    "n": s_oos["n"],
                    "maker_carry_mean": s_oos["maker_carry"]["mean"],
                    "maker_carry_p": s_oos["maker_carry"]["p"],
                    "taker_carry_mean": s_oos["taker_carry"]["mean"],
                    "taker_carry_p": s_oos["taker_carry"]["p"],
                })

        for hi_idx, h in enumerate(["h72", "h24", "h6", "h1"]):
            tfh = compute_trade_frame(raw_df, venue, h, "fav")
            tfh_oos = tfh[tfh["settle_date"] >= cut_date] if cut_date else tfh
            v_res["horizons"][h] = {
                "n_valid_oos": int(len(tfh_oos)),
                "SELL_YES_LONGSHOT_1_20": summarize_subset(tfh_oos[(tfh_oos["p_yes"] >= 0.01) & (tfh_oos["p_yes"] < 0.20)], seed=3000 + hi_idx * 31),
                "BUY_YES_FAVORITE_80_99": summarize_subset(tfh_oos[(tfh_oos["p_yes"] >= 0.80) & (tfh_oos["p_yes"] <= 0.99)], seed=3100 + hi_idx * 31),
                "BOTH_TAILS_FAV": summarize_subset(tfh_oos[(tfh_oos["p_yes"] < 0.20) | (tfh_oos["p_yes"] >= 0.80)], seed=3200 + hi_idx * 31),
            }

        for ci, cat in enumerate(sorted(oos_df["category"].unique())):
            csub = oos_df[oos_df["category"] == cat]
            v_res["categories_oos"][cat] = {
                "all_n": int(len(csub)),
                "SELL_YES_LONGSHOT_1_20": summarize_subset(csub[(csub["p_yes"] >= 0.01) & (csub["p_yes"] < 0.20)], seed=4000 + ci * 29),
                "BUY_YES_FAVORITE_80_99": summarize_subset(csub[(csub["p_yes"] >= 0.80) & (csub["p_yes"] <= 0.99)], seed=4100 + ci * 29),
                "BOTH_TAILS_FAV": summarize_subset(csub[(csub["p_yes"] < 0.20) | (csub["p_yes"] >= 0.80)], seed=4200 + ci * 29),
            }
            for sname in ("SELL_YES_LONGSHOT_1_20", "BUY_YES_FAVORITE_80_99", "BOTH_TAILS_FAV"):
                sc = v_res["categories_oos"][cat][sname]
                if sc["n"] >= 5:
                    all_fdr_entries.append({
                        "venue": venue,
                        "group": "cat_oos",
                        "name": f"{cat}:{sname}",
                        "n": sc["n"],
                        "maker_carry_mean": sc["maker_carry"]["mean"],
                        "maker_carry_p": sc["maker_carry"]["p"],
                        "taker_carry_mean": sc["taker_carry"]["mean"],
                        "taker_carry_p": sc["taker_carry"]["p"],
                    })

        rob: dict[str, Any] = {}
        tails_oos = oos_df[(oos_df["p_yes"] < 0.20) | (oos_df["p_yes"] >= 0.80)].copy()
        yes_ls_oos = oos_df[(oos_df["p_yes"] >= 0.01) & (oos_df["p_yes"] < 0.20)].copy()

        rob["excl_early_resolved_BOTH_TAILS"] = summarize_subset(tails_oos[tails_oos["early_resolved"] == 0], seed=5001)
        rob["only_early_resolved_BOTH_TAILS"] = summarize_subset(tails_oos[tails_oos["early_resolved"] == 1], seed=5002)
        rob["excl_early_resolved_YES_LONGSHOT"] = summarize_subset(yes_ls_oos[yes_ls_oos["early_resolved"] == 0], seed=5003)

        if venue == "Kalshi":
            tight = tails_oos[tails_oos["h24_spread"].notna() & (tails_oos["h24_spread"] <= 0.05) & (tails_oos["h24_bid"] > 0) & (tails_oos["h24_ask"] < 1)]
            rob["kalshi_tight_book_le5c_BOTH_TAILS"] = summarize_subset(tight, seed=5010)
            rob["kalshi_high_vol_ge5k_BOTH_TAILS"] = summarize_subset(tails_oos[tails_oos["volume"] >= 5000], seed=5011)
        else:
            rob["poly_vol_ge50k_BOTH_TAILS"] = summarize_subset(tails_oos[tails_oos["volume"] >= 50000], seed=5010)
            rob["poly_vol_ge100k_BOTH_TAILS"] = summarize_subset(tails_oos[tails_oos["volume"] >= 100000], seed=5011)
            tf24_alt = compute_trade_frame(raw_df, venue, "h24", "fav", spread_half=0.01, alt_poly_min_fee=True)
            tf24_alt_oos = tf24_alt[tf24_alt["settle_date"] >= cut_date]
            rob["poly_alt_min_fee_BOTH_TAILS"] = summarize_subset(tf24_alt_oos[(tf24_alt_oos["p_yes"] < 0.20) | (tf24_alt_oos["p_yes"] >= 0.80)], seed=5012)
            tf24_2c = compute_trade_frame(raw_df, venue, "h24", "fav", spread_half=0.02, alt_poly_min_fee=False)
            tf24_2c_oos = tf24_2c[tf24_2c["settle_date"] >= cut_date]
            rob["poly_2c_spread_BOTH_TAILS"] = summarize_subset(tf24_2c_oos[(tf24_2c_oos["p_yes"] < 0.20) | (tf24_2c_oos["p_yes"] >= 0.80)], seed=5013)

        if len(tails_oos) > 0:
            tails_oos["ym"] = tails_oos["settle_date"].str.slice(0, 7)
            m_means = tails_oos.groupby("ym")["maker_carry_roi"].agg(["mean", "count"])
            m_valid = m_means[m_means["count"] >= 3]
            if len(m_valid) > 1:
                best_m = str(m_valid["mean"].idxmax())
                rob["drop_best_month_name"] = best_m
                rob["drop_best_month_BOTH_TAILS"] = summarize_subset(tails_oos[tails_oos["ym"] != best_m], seed=5020)
            c_means = tails_oos.groupby("category")["maker_carry_roi"].agg(["mean", "count"])
            c_valid = c_means[c_means["count"] >= 5]
            if len(c_valid) > 1:
                best_c = str(c_valid["mean"].idxmax())
                rob["drop_best_cat_name"] = best_c
                rob["drop_best_cat_BOTH_TAILS"] = summarize_subset(tails_oos[tails_oos["category"] != best_c], seed=5021)

        lp_df = raw_df[raw_df["last_price"].notna() & (raw_df["last_price"] >= 0.01) & (raw_df["last_price"] <= 0.99)].copy()
        if len(lp_df) > 0:
            lp_df["h24_mid"] = lp_df["last_price"]
            tf_lp = compute_trade_frame(lp_df, venue, "h24", "fav")
            tf_lp_oos = tf_lp[tf_lp["settle_date"] >= cut_date] if cut_date else tf_lp
            rob["naive_last_price_lookahead_BOTH_TAILS"] = summarize_subset(
                tf_lp_oos[(tf_lp_oos["p_yes"] < 0.20) | (tf_lp_oos["p_yes"] >= 0.80)], seed=5030
            )

        v_res["robustness"] = rob
        results["venues"][venue] = v_res

    mk_q = bh_fdr([e["maker_carry_p"] for e in all_fdr_entries])
    tk_q = bh_fdr([e["taker_carry_p"] for e in all_fdr_entries])
    for e, qm, qt in zip(all_fdr_entries, mk_q, tk_q):
        e["maker_carry_q"] = qm
        e["taker_carry_q"] = qt
    results["fdr_table"] = all_fdr_entries

    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print_summary(results)
    return results


def pct(x: float | None) -> str:
    if x is None:
        return "n/a"
    return f"{x*100:+.2f}%"


def print_summary(res: dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print("PREDICTION MARKET FLB / TAIL-SELLING FALSIFICATION SUMMARY (24h PRE-RESOLUTION PRIMARY)")
    print("=" * 88)
    for venue, v in res["venues"].items():
        print(f"\n### {venue}: total={v['total_markets']}, h24_valid={v['h24_valid']}, IS={v['is_n']} ({v['is_dates']}d) | OOS={v['oos_n']} ({v['oos_dates']}d) | cut={v['split_cut_date']}")
        print(f"    cats={v['cat_counts']} | early_resolved={v['early_resolved_n']}")
        print("  --- OOS 10-BIN CALIBRATION & ROI (Buy Favorite / Sell Longshot) ---")
        print(f"  {'Bin':<8} {'n':>4} {'Impl':>6} {'Real':>6} {'Gap':>7} {'Gross':>8} {'Mk+Cry':>9} {'[95% CI]':>21} {'Tk+Cry':>9} {'WorstD':>8}")
        for b in v["bins_h24_oos"]:
            if b["n"] == 0:
                continue
            mc = b["maker_carry"]
            tc = b["taker_carry"]
            wd = b["worst_day"]["worst_day_roi"]
            print(
                f"  {b['bin']:<8} {b['n']:>4} {b['mean_implied_yes']*100:>5.1f}% {b['realized_yes']*100:>5.1f}% "
                f"{b['cal_gap']*100:>+6.1f}pp {pct(b['gross']['mean']):>8} {pct(mc['mean']):>9} "
                f"[{pct(mc['lo']):>8}, {pct(mc['hi']):>8}] {pct(tc['mean']):>9} {pct(wd):>8}"
            )
        print("  --- COMPOSITE TAIL STRATEGIES (IS vs OOS) ---")
        for sname, sd in v["strategies_h24"].items():
            si, so = sd["is"], sd["oos"]
            if so["n"] == 0:
                continue
            mc = so["maker_carry"]
            tc = so["taker_carry"]
            wd = so["worst_day"]
            print(
                f"  {sname:<26} IS({si['n']:>3}): MkCry={pct(si['maker_carry']['mean']) if si['n'] else 'n/a':>8} | "
                f"OOS({so['n']:>3},{so['n_dates']:>3}d): Gross={pct(so['gross']['mean']):>8} "
                f"MkCry={pct(mc['mean']):>8} [{pct(mc['lo'])},{pct(mc['hi'])}] "
                f"TkCry={pct(tc['mean']):>8} WorstD={pct(wd['worst_day_roi'])}({wd['worst_date']},n={wd['worst_day_n']})"
            )
        print("  --- OOS CATEGORY BREAKDOWN (BOTH_TAILS_FAV / YES_LONGSHOT / YES_FAV) ---")
        for cat, cd in v["categories_oos"].items():
            bt = cd["BOTH_TAILS_FAV"]
            yl = cd["SELL_YES_LONGSHOT_1_20"]
            yf = cd["BUY_YES_FAVORITE_80_99"]
            print(
                f"  {cat:<18} BOTH({bt['n']:>3}): MkCry={pct(bt['maker_carry']['mean']) if bt['n'] else 'n/a':>8} TkCry={pct(bt['taker_carry']['mean']) if bt['n'] else 'n/a':>8} | "
                f"YES_LS({yl['n']:>3}): {pct(yl['maker_carry']['mean']) if yl['n'] else 'n/a':>8} | "
                f"YES_FAV({yf['n']:>3}): {pct(yf['maker_carry']['mean']) if yf['n'] else 'n/a':>8}"
            )
        print("  --- ROBUSTNESS (OOS BOTH_TAILS_FAV) ---")
        for rk, rv in v["robustness"].items():
            if isinstance(rv, dict) and rv.get("n", 0) > 0:
                mc = rv["maker_carry"]
                tc = rv["taker_carry"]
                print(f"  {rk:<42} n={rv['n']:>4} MkCry={pct(mc['mean']):>8} [{pct(mc['lo'])},{pct(mc['hi'])}] TkCry={pct(tc['mean']):>8}")

    print("\n--- BH-FDR SURVIVORS (q < 0.10, positive mean) ---")
    surv_m = [e for e in res["fdr_table"] if e["maker_carry_q"] < 0.10 and (e["maker_carry_mean"] or 0) > 0]
    surv_t = [e for e in res["fdr_table"] if e["taker_carry_q"] < 0.10 and (e["taker_carry_mean"] or 0) > 0]
    print(f"Maker+Carry FDR<0.10 positive: {len(surv_m)} / {len(res['fdr_table'])}")
    for e in sorted(surv_m, key=lambda x: x["maker_carry_q"])[:12]:
        print(f"  [MK] {e['venue']:<10} {e['group']:<12} {e['name']:<32} n={e['n']:>4} mean={pct(e['maker_carry_mean'])} p={e['maker_carry_p']:.4f} q={e['maker_carry_q']:.4f}")
    print(f"Taker+Carry FDR<0.10 positive: {len(surv_t)} / {len(res['fdr_table'])}")
    for e in sorted(surv_t, key=lambda x: x["taker_carry_q"])[:12]:
        print(f"  [TK] {e['venue']:<10} {e['group']:<12} {e['name']:<32} n={e['n']:>4} mean={pct(e['taker_carry_mean'])} p={e['taker_carry_p']:.4f} q={e['taker_carry_q']:.4f}")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("pull", "all"):
        pull_kalshi()
        pull_polymarket()
    if mode in ("analyze", "all"):
        analyze()


if __name__ == "__main__":
    main()
