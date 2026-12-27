#!/usr/bin/env python3
"""Post-KXHIGH pivot screen: 0c-maker universe ranking, ladder monotonicity, passive-maker screen.

Offline. Reads the cached Dec 25 scout snapshot (data/nonweather_scout/) and the fresh
Dec 27 targeted open-market snapshots (data/post_kxhigh_pivot/open_*.json.gz) pulled by
data/post_kxhigh_pivot/kget.py. Makes no network calls. Writes
data/post_kxhigh_pivot/screen_results.json.

Usage: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/post_kxhigh_pivot_screen.py
"""
from __future__ import annotations

import collections
import glob
import gzip
import json
import os
import statistics as st

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCOUT = os.path.join(REPO, "data", "nonweather_scout")
FRESH = os.path.join(REPO, "data", "post_kxhigh_pivot")

WEATHER_PREFIXES = ("KXHIGH", "KXLOW", "KXRAIN", "KXSNOW")


def f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def load_series() -> dict:
    return {s["ticker"]: s for s in json.load(open(os.path.join(SCOUT, "series.json")))["series"]}


def quotes(m: dict):
    yb, ya = f(m.get("yes_bid_dollars")), f(m.get("yes_ask_dollars"))
    return yb, ya


def contested(m: dict) -> bool:
    yb, ya = quotes(m)
    if not (yb > 0 and 0 < ya < 1):
        return False
    return 0.10 <= (yb + ya) / 2 <= 0.90


def series_stats(ms: list[dict]) -> dict:
    cont = []
    two = 0
    crossed = 0
    for m in ms:
        yb, ya = quotes(m)
        if yb > 0 and 0 < ya < 1:
            two += 1
            if yb >= ya:
                crossed += 1
        if contested(m):
            cont.append((round((ya - yb) * 100, 1), f(m.get("yes_bid_size_fp")), f(m.get("yes_ask_size_fp"))))
    spr = [c[0] for c in cont]
    return {
        "markets": len(ms),
        "events": len({m["event_ticker"] for m in ms}),
        "vol24": round(sum(f(m.get("volume_24h_fp")) for m in ms)),
        "open_interest": round(sum(f(m.get("open_interest_fp")) for m in ms)),
        "two_sided": two,
        "contested": len(cont),
        "median_contested_spread_c": st.median(spr) if spr else None,
        "mean_contested_spread_c": round(st.mean(spr), 2) if spr else None,
        "share_contested_spread_ge3c": round(sum(s >= 3 for s in spr) / len(spr), 3) if spr else None,
        "share_contested_spread_ge5c": round(sum(s >= 5 for s in spr) / len(spr), 3) if spr else None,
        "median_bid_touch_ct": round(st.median([c[1] for c in cont])) if cont else None,
        "median_ask_touch_ct": round(st.median([c[2] for c in cont])) if cont else None,
        "crossed_books": crossed,
    }


def cached_universe(series: dict) -> list[dict]:
    mk = {}
    files = sorted(glob.glob(os.path.join(SCOUT, "open_markets_p*.json"))) + sorted(
        glob.glob(os.path.join(SCOUT, "series_open_KX*.json")))
    for p in files:
        for m in json.load(open(p)).get("markets", []):
            mk[m["ticker"]] = m
    by = collections.defaultdict(list)
    for t, m in mk.items():
        by[t.split("-")[0]].append(m)
    rows = []
    for s, ms in by.items():
        meta = series.get(s, {})
        if meta.get("fee_type") != "quadratic" or meta.get("fee_multiplier") == 0:
            continue
        r = {"series": s, "category": meta.get("category"), "title": meta.get("title"),
             "fee_type": meta.get("fee_type"), "weather": s.startswith(WEATHER_PREFIXES)}
        r.update(series_stats(ms))
        rows.append(r)
    rows.sort(key=lambda r: -r["vol24"])
    return rows


def fresh_snapshots() -> dict[str, list[dict]]:
    out = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(FRESH, "open_*.json.gz"))):
        name = os.path.basename(p)[5:-8]
        s = name.split("_p")[0]
        out[s].extend(json.loads(gzip.decompress(open(p, "rb").read()))["markets"])
    return out


def ladder_key(series: str, m: dict) -> str | None:
    """Group markets that form one monotone threshold ladder."""
    t = m["ticker"]
    if m.get("strike_type") not in ("greater", "greater_or_equal"):
        return None
    if m.get("floor_strike") is None:
        return None
    parts = t.split("-")
    if series == "KXNFL1HSPREAD":
        # suffix like NO5 / CAR2: team prefix letters, then line. Same team only.
        suf = parts[-1]
        team = "".join(ch for ch in suf if ch.isalpha())
        return "-".join(parts[:-1]) + "-" + team
    return "-".join(parts[:-1])


def ladder_checks(series: str, ms: list[dict]) -> dict:
    ladders = collections.defaultdict(list)
    for m in ms:
        k = ladder_key(series, m)
        if k:
            ladders[k].append(m)
    n_ladders = 0
    n_pairs = 0
    exec_viol = []
    mid_viol = []
    locked_ge1 = 0
    for k, lad in ladders.items():
        if len(lad) < 2:
            continue
        n_ladders += 1
        lad.sort(key=lambda m: f(m.get("floor_strike")))
        for i in range(len(lad)):
            for j in range(i + 1, len(lad)):
                lo, hi = lad[i], lad[j]  # lo threshold easier => P(lo) >= P(hi)
                if f(lo.get("floor_strike")) == f(hi.get("floor_strike")):
                    continue
                n_pairs += 1
                blo, alo = quotes(lo)
                bhi, ahi = quotes(hi)
                # Buy YES on easier strike at ask_lo, sell YES on harder strike at bid_hi.
                if bhi > 0 and 0 < alo < 1 and bhi > alo + 1e-9:
                    edge = round((bhi - alo) * 100, 2)
                    size = min(f(lo.get("yes_ask_size_fp")), f(hi.get("yes_bid_size_fp")))
                    exec_viol.append({"ladder": k, "buy_yes": lo["ticker"], "ask": alo,
                                      "sell_yes": hi["ticker"], "bid": bhi, "locked_c": edge,
                                      "touch_size_ct": round(size, 1)})
                    if edge >= 1:
                        locked_ge1 += 1
                if blo > 0 and alo < 1 and bhi > 0 and ahi < 1:
                    mlo, mhi = (blo + alo) / 2, (bhi + ahi) / 2
                    if mhi > mlo + 1e-9:
                        mid_viol.append({"ladder": k, "lower": lo["ticker"], "mid_lower": round(mlo, 4),
                                         "higher": hi["ticker"], "mid_higher": round(mhi, 4),
                                         "gap_c": round((mhi - mlo) * 100, 2)})
    exec_viol.sort(key=lambda v: -v["locked_c"])
    mid_viol.sort(key=lambda v: -v["gap_c"])
    return {
        "ladders_with_2plus": n_ladders,
        "ordered_pairs": n_pairs,
        "executable_violations": len(exec_viol),
        "executable_violations_locked_ge1c": locked_ge1,
        "max_locked_c": exec_viol[0]["locked_c"] if exec_viol else 0,
        "executable_examples": exec_viol[:5],
        "mid_inversions": len(mid_viol),
        "mid_inversion_examples": mid_viol[:5],
    }


def bracket_checks(series: str, ms: list[dict]) -> dict:
    """Mutually exclusive range events: sum of YES asks < 1 (buy all) or sum of YES bids > 1 (sell all)."""
    ev = collections.defaultdict(list)
    for m in ms:
        ev[m["event_ticker"]].append(m)
    res = []
    for e, g in ev.items():
        if len(g) < 3 or not any(m.get("strike_type") == "between" for m in g):
            continue
        asks = [f(m.get("yes_ask_dollars")) for m in g]
        bids = [f(m.get("yes_bid_dollars")) for m in g]
        # An ask of 0 / missing means no offer; treat as 1 (cannot buy).
        sum_ask = sum(a if a > 0 else 1.0 for a in asks)
        sum_bid = sum(bids)
        res.append({"event": e, "legs": len(g), "sum_yes_ask": round(sum_ask, 4), "sum_yes_bid": round(sum_bid, 4),
                    "buy_all_locked_c": round((1 - sum_ask) * 100, 2) if sum_ask < 1 else 0,
                    "sell_all_locked_c": round((sum_bid - 1) * 100, 2) if sum_bid > 1 else 0})
    return {"range_events": len(res), "events": res}


def categorical_checks(ms: list[dict]) -> dict:
    ev = collections.defaultdict(list)
    for m in ms:
        ev[m["event_ticker"]].append(m)
    res = []
    for e, g in ev.items():
        asks = [f(m.get("yes_ask_dollars")) for m in g]
        bids = [f(m.get("yes_bid_dollars")) for m in g]
        sum_ask = sum(a if a > 0 else 1.0 for a in asks)
        sum_bid = sum(bids)
        res.append({"event": e, "legs": len(g), "sum_yes_ask": round(sum_ask, 4), "sum_yes_bid": round(sum_bid, 4)})
    return {"events": res}


def main() -> None:
    series = load_series()
    cached = cached_universe(series)
    fresh = fresh_snapshots()
    out = {
        "cached_snapshot": "2026-12-25 ~09:21 ET scout",
        "cached_0c_maker_series_count": len(cached),
        "cached_top_0c_maker_nonweather": [r for r in cached if not r["weather"]][:45],
        "fresh": {},
    }
    for s, ms in sorted(fresh.items()):
        meta = series.get(s, {})
        r = {"category": meta.get("category"), "title": meta.get("title"),
             "fee_type": meta.get("fee_type"), "fee_multiplier": meta.get("fee_multiplier")}
        r.update(series_stats(ms))
        if s == "KXFEDDECISION":
            r["categorical"] = categorical_checks(ms)
        elif any(m.get("strike_type") == "between" for m in ms):
            r["brackets"] = bracket_checks(s, ms)
            r["ladder"] = ladder_checks(s, [m for m in ms if m.get("strike_type") != "between"])
        else:
            r["ladder"] = ladder_checks(s, ms)
        out["fresh"][s] = r
    log = os.path.join(FRESH, "request_log.jsonl")
    if os.path.exists(log):
        L = [json.loads(x) for x in open(log)]
        ts = [x["start_unix"] for x in L]
        gaps = [b - a for a, b in zip(ts, ts[1:])]
        out["rest"] = {"requests": len(L), "statuses": dict(collections.Counter(x["status"] for x in L)),
                       "min_start_gap_s": round(min(gaps), 3) if gaps else None}
    dst = os.path.join(FRESH, "screen_results.json")
    json.dump(out, open(dst, "w"), indent=1)
    print("wrote", dst)
    for s, r in out["fresh"].items():
        lad = r.get("ladder", {})
        print(f"{s:14s} fee={r['fee_type']} n={r['markets']} vol24={r['vol24']} cont={r['contested']} "
              f"medspr={r['median_contested_spread_c']} ge3={r['share_contested_spread_ge3c']} "
              f"bidtouch={r['median_bid_touch_ct']} asktouch={r['median_ask_touch_ct']} crossed={r['crossed_books']} "
              f"ladders={lad.get('ladders_with_2plus')} pairs={lad.get('ordered_pairs')} "
              f"execviol={lad.get('executable_violations')} maxlock={lad.get('max_locked_c')} midinv={lad.get('mid_inversions')}")
        if "brackets" in r:
            for e in r["brackets"]["events"]:
                print("    bracket", e)
        if "categorical" in r:
            for e in r["categorical"]["events"]:
                print("    cat", e)
    print(out.get("rest"))


if __name__ == "__main__":
    main()
