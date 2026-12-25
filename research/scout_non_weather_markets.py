#!/usr/bin/env python3
"""Aggregate the cached Kalshi universe snapshot for the non-weather scout.

Reads only local files written by research/scout_kalshi_pull.py under
data/nonweather_scout/ (not committed). Makes no network calls.

Outputs data/nonweather_scout/summary.json with:
  * category table: open markets, 24h contract volume, approx $ volume
    (contracts x last price), open interest, median contested spread
  * series table for the top series by 24h volume
  * sampled orderbook touch / depth / fee hurdle
"""
from __future__ import annotations

import glob
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "nonweather_scout"
SUPPLEMENT = ["KXSB", "KXFEDDECISION", "KXNBA"]  # created before the scan window


def f(x) -> float:
    try:
        return float(x or 0)
    except (TypeError, ValueError):
        return 0.0


def contested(m) -> bool:
    b, a = f(m["yes_bid_dollars"]), f(m["yes_ask_dollars"])
    mid = (a + b) / 2
    return b > 0 and a < 1 and a > b and 0.10 <= mid <= 0.90


def family(s: str) -> str:
    if s.startswith("KXNFL") or s == "KXSB":
        return "NFL"
    if s.startswith("KXNBA"):
        return "NBA"
    if s.startswith("KXNHL"):
        return "NHL"
    if s.startswith("KXNCAAF"):
        return "NCAAF"
    if s.startswith("KXNCAAMB"):
        return "NCAAMB"
    if any(k in s for k in ["EPL", "LALIGA", "SERIEA", "BUNDES", "LIGUE1", "MLS", "UCL", "UAEPL", "LIGAMX", "SOCCER"]):
        return "soccer"
    if any(k in s for k in ["ATP", "WTA", "ITF"]):
        return "tennis"
    return "other sports"


def taker_fee_c(p: float, mult: float = 1.0) -> float:
    return 0.07 * mult * p * (1 - p) * 100


def main() -> None:
    series = {s["ticker"]: s for s in json.load(open(D / "series.json"))["series"]}
    mk = []
    for p in sorted(glob.glob(str(D / "open_markets_p*.json"))):
        mk += json.load(open(p))["markets"]
    scanned = len(mk)
    for s in SUPPLEMENT:
        mk += json.load(open(D / f"series_open_{s}.json"))["markets"]
    seen = set()
    mk = [m for m in mk if not (m["ticker"] in seen or seen.add(m["ticker"]))]

    cat = defaultdict(lambda: {"markets": 0, "vol24": 0.0, "usd24": 0.0, "oi": 0.0, "spreads": [], "series": set()})
    ser = defaultdict(lambda: {"markets": 0, "vol24": 0.0, "usd24": 0.0, "oi": 0.0, "spreads": [], "touch": [], "events": set()})
    fam = defaultdict(float)
    for m in mk:
        s = m["event_ticker"].split("-")[0]
        meta = series.get(s, {})
        c = meta.get("category", "UNK")
        v = f(m["volume_24h_fp"])
        cc = cat[c]
        cc["markets"] += 1
        cc["vol24"] += v
        cc["usd24"] += v * f(m["last_price_dollars"])
        cc["oi"] += f(m["open_interest_fp"])
        cc["series"].add(s)
        a = ser[s]
        a["markets"] += 1
        a["vol24"] += v
        a["usd24"] += v * f(m["last_price_dollars"])
        a["oi"] += f(m["open_interest_fp"])
        a["events"].add(m["event_ticker"])
        if c == "Sports":
            fam[family(s)] += v
        if contested(m):
            sp = (f(m["yes_ask_dollars"]) - f(m["yes_bid_dollars"])) * 100
            cc["spreads"].append(sp)
            a["spreads"].append(sp)
            a["touch"].append(min(f(m.get("yes_bid_size_fp")), f(m.get("yes_ask_size_fp"))))

    total = sum(v["vol24"] for v in cat.values())
    out = {"scanned_markets": scanned, "markets_with_supplement": len(mk), "total_vol24": total}
    out["categories"] = [
        {
            "category": c,
            "series": len(v["series"]),
            "markets": v["markets"],
            "vol24": round(v["vol24"]),
            "share": round(v["vol24"] / total, 4),
            "usd24_approx": round(v["usd24"]),
            "open_interest": round(v["oi"]),
            "median_contested_spread_c": round(st.median(v["spreads"]), 1) if v["spreads"] else None,
            "n_contested": len(v["spreads"]),
        }
        for c, v in sorted(cat.items(), key=lambda kv: -kv[1]["vol24"])
    ]
    out["sports_families"] = {k: round(v) for k, v in sorted(fam.items(), key=lambda kv: -kv[1])}
    out["kxhigh_vol24"] = round(sum(a["vol24"] for s, a in ser.items() if s.startswith("KXHIGH")))
    rows = []
    for s, a in sorted(ser.items(), key=lambda kv: -kv[1]["vol24"])[:70]:
        meta = series.get(s, {})
        rows.append(
            {
                "series": s,
                "category": meta.get("category"),
                "title": meta.get("title"),
                "fee_type": meta.get("fee_type"),
                "fee_multiplier": meta.get("fee_multiplier"),
                "markets": a["markets"],
                "events": len(a["events"]),
                "vol24": round(a["vol24"]),
                "usd24_approx": round(a["usd24"]),
                "open_interest": round(a["oi"]),
                "n_contested": len(a["spreads"]),
                "median_contested_spread_c": round(st.median(a["spreads"]), 1) if a["spreads"] else None,
                "median_min_touch_ct": round(st.median(a["touch"])) if a["touch"] else None,
            }
        )
    out["top_series"] = rows

    books = []
    ob_path = D / "orderbooks.json"
    if ob_path.exists():
        for t, v in json.load(open(ob_path)).items():
            ob = v["book"].get("orderbook_fp") or {}
            yes = sorted((f(p), f(q)) for p, q in (ob.get("yes_dollars") or []))
            no = sorted((f(p), f(q)) for p, q in (ob.get("no_dollars") or []))
            if not yes or not no:
                books.append({"ticker": t, "note": "one-sided"})
                continue
            bid, bid_sz = yes[-1]
            ask, ask_sz = round(1 - no[-1][0], 4), no[-1][1]
            mid = (bid + ask) / 2
            s = t.split("-")[0]
            meta = series.get(s, {})
            fee = taker_fee_c(mid, f(meta.get("fee_multiplier", 1)))
            books.append(
                {
                    "ticker": t,
                    "series": s,
                    "fee_type": meta.get("fee_type"),
                    "yes_bid": bid,
                    "yes_bid_ct": round(bid_sz),
                    "yes_ask": ask,
                    "yes_ask_ct": round(ask_sz),
                    "spread_c": round((ask - bid) * 100, 1),
                    "bid_depth_within_2c_ct": round(sum(q for p, q in yes if p >= bid - 0.0201)),
                    "ask_depth_within_2c_ct": round(sum(q for p, q in no if p >= no[-1][0] - 0.0201)),
                    "taker_fee_at_mid_c": round(fee, 2),
                    "maker_fee_at_mid_c": round(fee * 0.25, 2) if meta.get("fee_type") == "quadratic_with_maker_fees" else 0.0,
                    "taker_hurdle_c": round((ask - bid) * 100 / 2 + fee, 2),
                }
            )
    out["orderbooks"] = books

    log = [json.loads(l) for l in open(D / "request_log.jsonl")]
    ts = [x["t"] for x in log]
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    out["requests"] = {
        "total": len(log),
        "statuses": {str(k): sum(1 for x in log if x["status"] == k) for k in {x["status"] for x in log}},
        "min_gap_s": round(min(gaps), 3),
        "gaps_under_1s": sum(1 for g in gaps if g < 1.0),
    }
    (D / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ["scanned_markets", "markets_with_supplement", "total_vol24", "sports_families", "kxhigh_vol24", "requests"]}, indent=1))
    for b in books:
        print(b)


if __name__ == "__main__":
    main()
