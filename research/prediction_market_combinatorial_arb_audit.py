#!/usr/bin/env python3
"""Intra-venue structural arbitrage audit: Kalshi & Polymarket.

Checks, on live public books:
  1. Mutually exclusive multi-outcome events (Polymarket NegRisk, Kalshi
     mutually_exclusive): buy-all-YES dutch book (sum YES asks < 1) and
     buy-all-NO dutch book (sum NO asks < N-1), with explicit
     complete-partition verification (an incomplete candidate list is never
     treated as a buy-all-YES arb).
  2. Threshold / date ladders: riskless monotonicity locks
     (buy YES on the looser leg + buy NO on the stricter leg, payoff >= 1)
     and the non-riskless "strict cheaper than loose" quote inversions.
  3. Exact L2 depth-walked executable size, venue taker fees
     (Kalshi ceil(0.07*p*(1-p)) per contract; Polymarket live feeSchedule
     rate*(p*(1-p))**exp, taker only) and 4% annualized T-bill carry.
  4. Persistence: L2 re-fetch of every candidate ~2.5 minutes later.
  5. Historical Polymarket price-history check (hourly + 15m) of mid/last
     price sum-to-1 and monotonicity deviations.

$0 capital, public read-only endpoints. Kalshi REST is globally paced with
fcntl.flock on data/.kalshi_rest_pace.lock / .ts (>= 1.25 s spacing).
"""
import fcntl
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data" / "spl164"
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOCK_PATH = REPO / "data" / ".kalshi_rest_pace.lock"
TS_PATH = REPO / "data" / ".kalshi_rest_pace.ts"
POLY_CACHE = Path("/tmp/spl164_poly_events.json")

BASE_KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
BASE_GAMMA = "https://gamma-api.polymarket.com"
BASE_CLOB = "https://clob.polymarket.com"
BASE_DATA = "https://data-api.polymarket.com"

MIN_KALSHI_GAP = 1.25
RF = 0.04
PERSIST_GAP_S = 150.0
NEAR = 0.03  # screen candidates within 3c of a violation

STATS = Counter()
SESS = requests.Session()
SESS.headers.update({"User-Agent": "Mozilla/5.0"})


def kalshi_get(path, params=None, max_retries=5):
    url = BASE_KALSHI + path
    for attempt in range(max_retries):
        with open(LOCK_PATH, "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                now = time.time()
                last = float(TS_PATH.read_text().strip()) if TS_PATH.exists() else 0.0
                wait = MIN_KALSHI_GAP - (now - last)
                if wait > 0:
                    time.sleep(wait)
                TS_PATH.write_text(f"{time.time():.6f}\n")
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        try:
            r = SESS.get(url, params=params, timeout=30)
            STATS["kalshi_calls"] += 1
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                STATS["kalshi_429"] += 1
                time.sleep(3.0 * (attempt + 1))
                continue
            if r.status_code >= 500:
                time.sleep(2.0 * (attempt + 1))
                continue
            STATS["kalshi_other_err"] += 1
            return None
        except Exception:
            time.sleep(2.0 * (attempt + 1))
    return None


def poly_get(url, params=None, max_retries=4):
    for attempt in range(max_retries):
        try:
            time.sleep(0.06)
            r = SESS.get(url, params=params, timeout=30)
            STATS["poly_calls"] += 1
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                time.sleep(2.5 * (attempt + 1))
                continue
            if r.status_code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            STATS["poly_err"] += 1
            return None
        except Exception:
            STATS["poly_err"] += 1
            time.sleep(1.5 * (attempt + 1))
    return None


def poly_books(token_ids, chunk=100):
    out = {}
    ids = [t for t in dict.fromkeys(token_ids) if t]
    for i in range(0, len(ids), chunk):
        part = ids[i:i + chunk]
        for attempt in range(4):
            try:
                time.sleep(0.1)
                r = SESS.post(BASE_CLOB + "/books", json=[{"token_id": t} for t in part], timeout=40)
                STATS["poly_book_posts"] += 1
                if r.status_code == 200:
                    for b in r.json():
                        out[str(b.get("asset_id"))] = b
                    break
                time.sleep(2.0 * (attempt + 1))
            except Exception:
                time.sleep(2.0 * (attempt + 1))
    return out


# ---------------------------------------------------------------- fees
def k_taker_fee(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return math.ceil(round(0.07 * p * (1.0 - p) * 100.0, 9)) / 100.0


def k_maker_fee(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return 0.0175 * p * (1.0 - p)


def p_fee(p, fs):
    if not fs or not fs.get("enabled"):
        return 0.0
    if p <= 0.0 or p >= 1.0:
        return 0.0
    rate = float(fs.get("rate") or 0.0)
    exp = float(fs.get("exponent") or 1.0)
    return rate * ((p * (1.0 - p)) ** exp)


def parse_dt(s):
    if not s:
        return None
    try:
        s = str(s).replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def years_until(dt):
    if dt is None:
        return 1.0
    return max((dt - datetime.now(timezone.utc)).total_seconds() / (365.25 * 86400.0), 1.0 / 365.25)


def fnum(x):
    try:
        if x is None or x == "":
            return None
        return float(x)
    except Exception:
        return None


# ---------------------------------------------------------------- ladders
def poly_yes_ladders(book_yes, book_no):
    """Return YES ask ladder and YES bid ladder [(price, size)] from CLOB books.
    Uses the NO token book mirrored (YES ask = 1 - NO bid) merged with direct YES asks."""
    asks = {}
    bids = {}
    if book_yes:
        for a in book_yes.get("asks", []) or []:
            p, s = float(a["price"]), float(a["size"])
            if s > 0:
                asks[round(p, 4)] = asks.get(round(p, 4), 0.0) + s
        for b in book_yes.get("bids", []) or []:
            p, s = float(b["price"]), float(b["size"])
            if s > 0:
                bids[round(p, 4)] = bids.get(round(p, 4), 0.0) + s
    if book_no:
        for b in book_no.get("bids", []) or []:
            p, s = float(b["price"]), float(b["size"])
            if s > 0:
                q = round(1.0 - p, 4)
                asks[q] = max(asks.get(q, 0.0), s)
        for a in book_no.get("asks", []) or []:
            p, s = float(a["price"]), float(a["size"])
            if s > 0:
                q = round(1.0 - p, 4)
                bids[q] = max(bids.get(q, 0.0), s)
    al = sorted(asks.items())
    bl = sorted(bids.items(), key=lambda x: -x[0])
    return al, bl


def kalshi_yes_ladders(raw):
    ob = (raw or {}).get("orderbook_fp") or (raw or {}).get("orderbook") or {}
    yes = ob.get("yes_dollars") or ob.get("yes") or []
    no = ob.get("no_dollars") or ob.get("no") or []
    bids = sorted([(round(float(p), 4), float(s)) for p, s in yes if float(s) > 0], key=lambda x: -x[0])
    asks = sorted([(round(1.0 - float(p), 4), float(s)) for p, s in no if float(s) > 0])
    return asks, bids


def no_ask_ladder(yes_bids):
    """Buying NO = hitting YES bids: NO ask price = 1 - YES bid."""
    return sorted([(round(1.0 - p, 4), s) for p, s in yes_bids])


def walk_cost(legs, q, fee_fn):
    """Cost (incl. fees) of buying q contracts on every leg. legs: list of ask ladders.
    Returns None if any leg lacks depth."""
    total = 0.0
    for lad in legs:
        rem = q
        for p, s in lad:
            take = min(rem, s)
            if take > 0:
                total += take * (p + fee_fn(p, lad))
                rem -= take
            if rem <= 1e-9:
                break
        if rem > 1e-9:
            return None
    return total


def depth_of(lad):
    return sum(s for _, s in lad)


def optimize_basket(legs, payoff_per_set, fee_fn, carry_years):
    """Find contract count q maximizing locked profit. Returns dict."""
    if not legs or any(len(l) == 0 for l in legs):
        return {"executable": False, "reason": "missing_side"}
    qmax = min(depth_of(l) for l in legs)
    if qmax <= 0:
        return {"executable": False, "reason": "no_depth"}
    # candidate q values: cumulative depth breakpoints of each leg
    qs = set([qmax])
    for l in legs:
        c = 0.0
        for _, s in l:
            c += s
            if c < qmax:
                qs.add(c)
    qs = sorted(q for q in qs if q > 0)
    best = None
    top_cost = walk_cost(legs, qs[0], fee_fn)
    for q in qs:
        cost = walk_cost(legs, q, fee_fn)
        if cost is None:
            continue
        payoff = payoff_per_set * q
        carry = RF * carry_years * cost
        prof_fee = payoff - cost
        prof_carry = payoff - cost - carry
        if best is None or prof_carry > best["profit_after_carry"]:
            best = {"q": q, "cost": cost, "payoff": payoff, "profit_after_fees": prof_fee,
                    "profit_after_carry": prof_carry}
    # top-of-book unit economics
    unit_cost_top = sum(l[0][0] for l in legs)
    unit_fee_top = sum(fee_fn(l[0][0], l) for l in legs)
    top_q = min(l[0][1] for l in legs)
    return {
        "executable": True,
        "unit_cost_top": unit_cost_top,
        "unit_fee_top": unit_fee_top,
        "unit_edge_gross_top": payoff_per_set - unit_cost_top,
        "unit_edge_net_fee_top": payoff_per_set - unit_cost_top - unit_fee_top,
        "unit_edge_net_carry_top": payoff_per_set - unit_cost_top - unit_fee_top - RF * carry_years * (unit_cost_top + unit_fee_top),
        "top_q": top_q,
        "top_cost_usd": top_q * (unit_cost_top + unit_fee_top),
        "best": best,
    }


# ---------------------------------------------------------------- Polymarket catalog
KEEP_E = ["id", "slug", "title", "enableNegRisk", "negRiskAugmented", "endDate", "volume", "volume24hr", "liquidity"]
KEEP_M = ["id", "question", "groupItemTitle", "active", "closed", "acceptingOrders", "bestBid", "bestAsk",
          "outcomes", "clobTokenIds", "negRisk", "negRiskOther", "feesEnabled", "feeSchedule", "feeType",
          "endDate", "volume"]


def load_poly_events(refresh=False):
    if POLY_CACHE.exists() and not refresh:
        return json.load(open(POLY_CACHE))
    evs, cur, seen = [], None, set()
    for _ in range(400):
        p = {"closed": "false", "active": "true", "limit": 100}
        if cur:
            p["after_cursor"] = cur
        j = poly_get(BASE_GAMMA + "/events/keyset", p)
        if not j:
            break
        new = 0
        for e in j.get("events", []):
            if e["id"] in seen:
                continue
            seen.add(e["id"])
            new += 1
            d = {k: e.get(k) for k in KEEP_E}
            d["markets"] = [{k: m.get(k) for k in KEEP_M} for m in e.get("markets", [])]
            evs.append(d)
        cur = j.get("next_cursor")
        if not cur or not j.get("events") or new == 0:
            break
    json.dump(evs, open(POLY_CACHE, "w"))
    return evs


def toks(m):
    try:
        t = json.loads(m.get("clobTokenIds") or "[]")
        outs = json.loads(m.get("outcomes") or "[]")
        if len(t) == 2 and outs and outs[0].lower() == "no":
            t = [t[1], t[0]]
        return (t[0], t[1]) if len(t) == 2 else (None, None)
    except Exception:
        return (None, None)


def fee_sched(m):
    fs = m.get("feeSchedule") or {}
    return {"enabled": bool(m.get("feesEnabled")), "rate": fs.get("rate"), "exponent": fs.get("exponent"),
            "feeType": m.get("feeType")}


PLACEHOLDER = re.compile(r"^(person|candidate|team|player|option|party|company|movie|film|song|artist|nominee|fighter|driver|placeholder)\s+[a-z]{1,2}$|^[a-z]{1,2}$", re.I)
RESIDUAL = re.compile(r"\b(other|none|no one|nobody|neither|draw|tie|field|someone else|another|any other|no ipo|not |no winner|no change|unlisted)\b|^no\b", re.I)


def is_placeholder(m):
    t = (m.get("groupItemTitle") or "").strip()
    return (not m.get("active")) and bool(PLACEHOLDER.match(t))


def poly_partition_status(e, legs):
    """complete-partition classification for buy-all-YES."""
    ms = e["markets"]
    others = [m for m in ms if m.get("negRiskOther")]
    unresolved_closed = [m for m in ms if m.get("closed") and m.get("active")]
    inactive_nonplaceholder = [m for m in ms if not m.get("active") and not m.get("closed")
                               and not m.get("negRiskOther") and not is_placeholder(m)]
    titles = [(m.get("groupItemTitle") or m.get("question") or "") for m in legs]
    has_residual_label = any(RESIDUAL.search(t) for t in titles)
    numeric = sum(bool(re.search(r"\d", t)) for t in titles)
    bracket_like = numeric >= max(2, 0.6 * len(titles))
    if others and not (others[0].get("active") and not others[0].get("closed") and others[0].get("acceptingOrders")):
        status = "incomplete_other_inactive"
        if unresolved_closed:
            status += "+closed_leg_present"
        return status, {"other_present": True, "closed_active_legs": len(unresolved_closed),
                        "inactive_nonplaceholder": len(inactive_nonplaceholder),
                        "residual_label": has_residual_label, "bracket_like": bracket_like}
    if others:
        o = others[0]
        if o.get("active") and not o.get("closed") and o.get("acceptingOrders"):
            status = "complete_other_active"
        else:
            status = "incomplete_other_inactive"
    elif has_residual_label:
        status = "complete_residual_label"
    elif bracket_like:
        status = "complete_bracket_assumed"
    elif len(legs) == 2:
        status = "two_way_unverified"
    else:
        status = "no_other_unverified"
    if unresolved_closed:
        status += "+closed_leg_present"
    return status, {"other_present": bool(others), "closed_active_legs": len(unresolved_closed),
                    "inactive_nonplaceholder": len(inactive_nonplaceholder),
                    "residual_label": has_residual_label, "bracket_like": bracket_like}


def complete_for_yes(status):
    return status.startswith("complete_") and "closed_leg_present" not in status


# ---------------------------------------------------------------- ladder parsing
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}
for k, v in list(MONTHS.items()):
    MONTHS[k[:3]] = v
MONTHS["sept"] = 9


def parse_date_label(t, default_year=None):
    t = (t or "").strip().lower().replace("?", "")
    m = re.match(r"^(?:by\s+)?(?:end of\s+)?([a-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?$", t)
    if m and m.group(1) in MONTHS:
        y = int(m.group(3)) if m.group(3) else default_year
        if y is None:
            return None
        return (y, MONTHS[m.group(1)], int(m.group(2)))
    m = re.match(r"^(?:by\s+)?(?:end of\s+)?([a-z]+)\.?\s+(\d{4})$", t)
    if m and m.group(1) in MONTHS:
        return (int(m.group(2)), MONTHS[m.group(1)], 28)
    m = re.match(r"^(?:by\s+)?(?:end of\s+)?(\d{4})$", t)
    if m and 2020 <= int(m.group(1)) <= 2100:
        return (int(m.group(1)), 12, 31)
    m = re.match(r"^(?:by\s+)?q([1-4])\s+(\d{4})$", t)
    if m:
        return (int(m.group(2)), int(m.group(1)) * 3, 28)
    return None


def parse_num(s):
    s = s.replace(",", "").strip()
    mult = 1.0
    m = re.match(r"^\$?\s*(-?\d+(?:\.\d+)?)\s*([kKmMbBtT%]?)", s)
    if not m:
        return None
    v = float(m.group(1))
    suf = m.group(2).lower()
    if suf == "k":
        mult = 1e3
    elif suf == "m":
        mult = 1e6
    elif suf == "b":
        mult = 1e9
    elif suf == "t":
        mult = 1e12
    return v * mult


def parse_threshold_label(t):
    """Return (direction, value) where direction 'up' means YES iff metric >= value
    (nested: higher value = stricter) and 'down' means YES iff metric <= value."""
    s = (t or "").strip().lower()
    if not s:
        return None
    if s.startswith("↑") or s.startswith(">"):
        v = parse_num(s.lstrip("↑>").replace("=", "").strip())
        return ("up", v) if v is not None else None
    if s.startswith("↓") or s.startswith("<"):
        v = parse_num(s.lstrip("↓<").replace("=", "").strip())
        return ("down", v) if v is not None else None
    m = re.match(r"^(?:above|over|more than|at least|higher than)\s+(.+)$", s)
    if m:
        v = parse_num(m.group(1))
        return ("up", v) if v is not None else None
    m = re.match(r"^(?:below|under|less than|lower than)\s+(.+)$", s)
    if m:
        v = parse_num(m.group(1))
        return ("down", v) if v is not None else None
    m = re.match(r"^\$?\s*-?\d[\d,]*(?:\.\d+)?\s*[kmbt%]?\+?(?:\s+[a-z\".]+)?$", s)
    if m:
        v = parse_num(s)
        return ("up", v) if v is not None else None
    m = re.match(r"^o/u\s*(\d+(?:\.\d+)?)", s)
    if m:
        return ("up", float(m.group(1)))
    return None


def ou_prefix(m):
    q = (m.get("question") or "")
    t = (m.get("groupItemTitle") or "")
    mm = re.search(r"^(.*?O/U)\s*\d", t)
    if mm:
        return mm.group(1).strip()
    return None


# ---------------------------------------------------------------- screening
def poly_screen(evs):
    res = {"negrisk": [], "ladders": []}
    counts = Counter()
    for e in evs:
        ms = e.get("markets", [])
        live = [m for m in ms if m.get("active") and not m.get("closed") and m.get("acceptingOrders")]
        if e.get("enableNegRisk"):
            legs = [m for m in live if not (m.get("negRiskOther") and not m.get("active"))]
            if len(legs) >= 2:
                counts["negrisk_events"] += 1
                counts["negrisk_legs"] += len(legs)
                asks = [fnum(m.get("bestAsk")) for m in legs]
                bids = [fnum(m.get("bestBid")) for m in legs]
                missing_ask = sum(1 for a in asks if a is None or a >= 1.0)
                sum_yes_ask = sum(a for a in asks if a is not None)
                # NO ask = 1 - YES bid; no bid -> NO ask = 1
                no_asks = [(1.0 - b) if (b is not None and b > 0) else 1.0 for b in bids]
                sum_no_ask = sum(no_asks)
                N = len(legs)
                mids = []
                for b, a in zip(bids, asks):
                    if b is not None and a is not None and b > 0:
                        mids.append(0.5 * (b + a))
                    elif a is not None:
                        mids.append(0.5 * a)
                    elif b is not None:
                        mids.append(0.5 * (b + 1.0))
                status, info = poly_partition_status(e, legs)
                end = parse_dt(e.get("endDate")) or max([d for d in (parse_dt(m.get("endDate")) for m in legs) if d], default=None)
                res["negrisk"].append({
                    "id": e["id"], "title": e["title"], "N": N, "missing_ask": missing_ask,
                    "sum_yes_ask": sum_yes_ask, "sum_no_ask": sum_no_ask, "no_gap": sum_no_ask - (N - 1),
                    "sum_mid": sum(mids), "partition": status, "pinfo": info,
                    "augmented": bool(e.get("negRiskAugmented")), "end": end.isoformat() if end else None,
                    "years": years_until(end), "vol": fnum(e.get("volume")) or 0.0,
                    "legs": [{"t": m.get("groupItemTitle") or m.get("question"), "yes": toks(m)[0], "no": toks(m)[1],
                              "bid": fnum(m.get("bestBid")), "ask": fnum(m.get("bestAsk")), "fee": fee_sched(m),
                              "other": bool(m.get("negRiskOther"))} for m in legs],
                })
        # ladders: group live markets by ladder family
        fams = defaultdict(list)
        end_dt = parse_dt(e.get("endDate")) or datetime.now(timezone.utc)
        end_year = end_dt.year
        through = bool(re.search(r"\b(through|until)\b", e.get("title") or "", re.I))
        low_q = bool(re.search(r"how low|\bdip\b|fall below|drop below|below", e.get("title") or "", re.I))
        dated = []
        for m in live:
            t = m.get("groupItemTitle") or ""
            d = parse_date_label(t, default_year=None)
            if d is not None:
                dated.append((d, True, m))
            elif not re.search(r"\d{4}", t):
                d = parse_date_label(t, default_year=0)
                if d is not None:
                    q = m.get("question") or ""
                    qy = re.search(r"\b(20\d\d)\b", q)
                    if qy and re.search(r"before\s+(20\d\d)", q, re.I):
                        dated.append(((int(qy.group(1)) - 1, d[1], d[2]), True, m))
                    elif qy:
                        dated.append(((int(qy.group(1)), d[1], d[2]), True, m))
                    else:
                        med = parse_dt(m.get("endDate"))
                        if med is not None:
                            # deadline is the latest (month, day) occurrence on/before the market end date
                            y = med.year
                            if (d[1], d[2]) > (med.month, med.day):
                                y -= 1
                            dated.append(((y, d[1], d[2]), True, m))
                        else:
                            dated.append((d, False, m))
        daily_on = bool(re.search(r"\bon\s*(\?|\.\.\.|…)", e.get("title") or "", re.I))
        if len(dated) >= 2 and not e.get("enableNegRisk") and not daily_on:
            # year-less labels ("December 31"): choose the year making the date the latest
            # occurrence not after the event end (dates in a by-ladder precede resolution).
            fixed = []
            for d, has_year, m in dated:
                if has_year:
                    fixed.append((d, m))
                    continue
                now_ = datetime.now(timezone.utc)
                y = now_.year
                if (d[1], d[2]) < (now_.month, now_.day):
                    y += 1
                fixed.append(((y, d[1], d[2]), m))
            fams[("date", "through" if through else "by")] = fixed
        for m in live:
            if any(m is x[2] for x in dated):
                continue
            if e.get("enableNegRisk"):
                continue
            t = m.get("groupItemTitle") or ""
            th = parse_threshold_label(t)
            mp = re.search(r"\(\s*\$([\d,.]+)\s*\)", t or "")
            if mp and th is not None:
                th = ("down", parse_num(mp.group(1)))
            if th is not None and th[1] is not None:
                pref = ou_prefix(m) or ""
                dirn = th[0]
                if low_q or re.search(r"\btop\b", e.get("title") or "", re.I):
                    dirn = "down"
                fams[("thr", dirn, pref)].append((th[1], m))
        for fam, items in list(fams.items()):
            pass
        for fam, items in fams.items():
            # dedupe identical keys
            keys = [k for k, _ in items]
            if len(items) < 2 or len(set(keys)) < 2:
                continue
            counts["ladder_families"] += 1
            items = sorted(items, key=lambda x: x[0])
            pairs = []
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    (ka, ma), (kb, mb) = items[i], items[j]
                    if ka == kb:
                        continue
                    # determine looser vs stricter
                    if fam[0] == "date" and fam[1] == "by":
                        loose, strict = items[j][1], items[i][1]  # later deadline is looser
                    elif fam[0] == "date":
                        loose, strict = items[i][1], items[j][1]  # "continues through": earlier date is looser
                    elif fam[1] == "up":
                        loose, strict = items[i][1], items[j][1]  # lower threshold looser
                    else:
                        loose, strict = items[j][1], items[i][1]  # down: higher threshold looser
                    la, lb = fnum(loose.get("bestAsk")), fnum(loose.get("bestBid"))
                    sa, sb = fnum(strict.get("bestAsk")), fnum(strict.get("bestBid"))
                    # riskless lock: buy YES loose + buy NO strict; cost = ask_loose + (1 - bid_strict)
                    lock_cost = (la + (1.0 - sb)) if (la is not None and sb is not None and sb > 0) else None
                    # non-riskless inversion: strict ask < loose bid
                    # monotonicity violation (non-riskless unless crossed): strict mid above loose mid
                    def _mid(b, a):
                        if a is not None and a >= 1.0:
                            a = None
                        if b is not None and b <= 0.0:
                            b = None
                        if a is None and b is None:
                            return None
                        if a is None:
                            return b
                        if b is None:
                            return a
                        return 0.5 * (a + b)
                    two = all(x is not None and 0.0 < x < 1.0 for x in (lb, la, sb, sa)) and (la - lb) <= 0.10 and (sa - sb) <= 0.10
                    ml, mst = _mid(lb, la), _mid(sb, sa)
                    inv = (mst - ml) if (two and ml is not None and mst is not None) else None
                    pairs.append({
                        "loose": loose.get("groupItemTitle"), "strict": strict.get("groupItemTitle"),
                        "loose_q": loose.get("question"), "strict_q": strict.get("question"),
                        "loose_ask": la, "loose_bid": lb, "strict_ask": sa, "strict_bid": sb,
                        "lock_cost": lock_cost, "inv_gap": inv,
                        "loose_tok": toks(loose), "strict_tok": toks(strict),
                        "fee_loose": fee_sched(loose), "fee_strict": fee_sched(strict),
                        "end": loose.get("endDate"),
                    })
            if pairs:
                counts["ladder_pairs"] += len(pairs)
                res["ladders"].append({"id": e["id"], "title": e["title"], "family": list(fam),
                                       "n": len(items), "pairs": pairs,
                                       "end": e.get("endDate"), "vol": fnum(e.get("volume")) or 0.0})
    return res, counts


# ---------------------------------------------------------------- Kalshi
KALSHI_CACHE = Path("/tmp/spl164_kalshi_events.json")


def load_kalshi_events():
    if KALSHI_CACHE.exists() and "--refresh-kalshi" not in sys.argv:
        evs = json.load(open(KALSHI_CACHE))
        STATS["kalshi_catalog_from_cache"] = 1
        return evs, 0
    evs, cur = [], None
    pages = 0
    while pages < 80:
        p = {"status": "open", "with_nested_markets": "true", "limit": 200}
        if cur:
            p["cursor"] = cur
        j = kalshi_get("/events", p)
        pages += 1
        if not j:
            break
        evs.extend(j.get("events", []))
        cur = j.get("cursor")
        if not cur or not j.get("events"):
            break
    json.dump(evs, open(KALSHI_CACHE, "w"))
    return evs, pages


def k_leg(m):
    return {
        "ticker": m["ticker"], "sub": m.get("yes_sub_title") or m.get("title"),
        "yb": fnum(m.get("yes_bid_dollars")), "ya": fnum(m.get("yes_ask_dollars")),
        "nb": fnum(m.get("no_bid_dollars")), "na": fnum(m.get("no_ask_dollars")),
        "ya_sz": fnum(m.get("yes_ask_size_fp")), "yb_sz": fnum(m.get("yes_bid_size_fp")),
        "strike_type": m.get("strike_type"), "floor": fnum(m.get("floor_strike")), "cap": fnum(m.get("cap_strike")),
        "close": m.get("close_time"), "exp": m.get("expected_expiration_time"), "status": m.get("status"),
    }


def parse_kalshi_date_sub(sub):
    s = re.sub(r"^(by|before)\s+", "", sub.strip(), flags=re.I).strip()
    m = re.match(r"^(?:the\s+)?(20\d\d)$", s)
    if m:
        # "Before 2027" = before Jan 1 2027; "By 2027"/"In 2027" = end of 2027
        if re.match(r"^before\b", sub.strip(), re.I):
            return (int(m.group(1)), 1, 1)
        return (int(m.group(1)), 12, 31)
    d = parse_date_label(s, default_year=None)
    if d:
        return d
    m = re.match(r"^([a-z]+)\.?\s+(20\d\d)$", s, re.I)
    if m and m.group(1).lower() in MONTHS:
        return (int(m.group(2)), MONTHS[m.group(1).lower()], 1)
    return None


def kalshi_screen(evs):
    res = {"me": [], "ladders": [], "brackets": []}
    counts = Counter()
    for e in evs:
        ms = [m for m in e.get("markets", []) if m.get("status") in ("active", "open")]
        if len(ms) < 2:
            continue
        legs = [k_leg(m) for m in ms]
        counts["events_multi"] += 1
        counts["markets_multi"] += len(legs)
        exp = None
        for l in legs:
            d = parse_dt(l["exp"]) or parse_dt(l["close"])
            if d and (exp is None or d > exp):
                exp = d
        if e.get("mutually_exclusive"):
            counts["me_events"] += 1
            N = len(legs)
            yas = [l["ya"] if (l["ya"] is not None and l["ya"] < 1.0) else None for l in legs]
            missing_ask = sum(1 for a in yas if a is None)
            sum_yes_ask = sum(a for a in yas if a is not None)
            no_asks = [l["na"] if l["na"] is not None else ((1.0 - l["yb"]) if l["yb"] else 1.0) for l in legs]
            sum_no_ask = sum(no_asks)
            mids = []
            for l in legs:
                b, a = l["yb"] or 0.0, l["ya"] if l["ya"] is not None else 1.0
                mids.append(0.5 * (b + a))
            subs = [(l["sub"] or "") for l in legs]
            residual = any(RESIDUAL.search(s) for s in subs)
            bracket = all(l["strike_type"] in ("between", "less", "greater", "less_or_equal", "greater_or_equal") for l in legs)
            if residual:
                part = "complete_residual_label"
            elif bracket:
                part = "bracket_partition_unverified"
            else:
                part = "candidate_list_unverified"
            res["me"].append({"event": e["event_ticker"], "title": e["title"], "category": e.get("category"),
                              "N": N, "missing_ask": missing_ask, "sum_yes_ask": sum_yes_ask,
                              "sum_no_ask": sum_no_ask, "no_gap": sum_no_ask - (N - 1), "sum_mid": sum(mids),
                              "partition": part, "years": years_until(exp), "exp": exp.isoformat() if exp else None,
                              "legs": legs})
            if bracket:
                res["brackets"].append(e["event_ticker"])
        else:
            # threshold ladder: greater/less strikes
            # date ladders ("By Jan 2027" / "Before 2030") share one strike but differ by deadline
            date_legs = []
            for l in legs:
                sub = (l["sub"] or "").strip()
                if re.match(r"^(by|before)\b", sub, re.I):
                    dk = parse_kalshi_date_sub(sub)
                    if dk:
                        date_legs.append((dk, l))
            groups = []
            if len(date_legs) >= 2:
                groups.append((date_legs, "date"))
            else:
                by_ent = defaultdict(list)
                for l in legs:
                    sub = l["sub"] or ""
                    if ":" in sub:
                        ent = sub.split(":")[0].strip()
                    else:
                        mw = re.match(r"^(.+?)\s+(wins|to win|scores|over|under)\b", sub, re.I)
                        ent = mw.group(1).strip() if mw else ""
                    by_ent[ent].append(l)
                for ent, ls in by_ent.items():
                    ups = [(l["floor"], l) for l in ls if l["strike_type"] in ("greater", "greater_or_equal") and l["floor"] is not None]
                    downs = [(l["cap"], l) for l in ls if l["strike_type"] in ("less", "less_or_equal") and l["cap"] is not None]
                    if len(ups) >= 2:
                        groups.append((ups, "up"))
                    if len(downs) >= 2:
                        groups.append((downs, "down"))
            pairs = []
            for group, direction in groups:
                if len(group) < 2:
                    continue
                g = sorted(group, key=lambda x: x[0])
                for i in range(len(g)):
                    for j in range(i + 1, len(g)):
                        (ka, a), (kb, b) = g[i], g[j]
                        if ka == kb:
                            continue
                        if direction in ("up", "date"):
                            # up: lower threshold looser; date: earlier deadline stricter, later looser
                            loose, strict = (a, b) if direction == "up" else (b, a)
                        else:
                            loose, strict = b, a
                        la, lb = loose["ya"], loose["yb"]
                        sa, sb = strict["ya"], strict["yb"]
                        lock_cost = (la + (1.0 - sb)) if (la is not None and 0.0 < la < 1.0 and sb is not None and sb > 0) else None
                        def _mid(b, a):
                            if a is not None and a >= 1.0:
                                a = None
                            if b is not None and b <= 0.0:
                                b = None
                            if a is None and b is None:
                                return None
                            if a is None:
                                return b
                            if b is None:
                                return a
                            return 0.5 * (a + b)
                        two = all(x is not None and 0.0 < x < 1.0 for x in (lb, la, sb, sa)) and (la - lb) <= 0.10 and (sa - sb) <= 0.10 and (la - lb) <= 0.10 and (sa - sb) <= 0.10
                        ml, mst = _mid(lb, la), _mid(sb, sa)
                        inv = (mst - ml) if (two and ml is not None and mst is not None) else None
                        pairs.append({"loose": loose["sub"], "strict": strict["sub"],
                                      "loose_ticker": loose["ticker"], "strict_ticker": strict["ticker"],
                                      "loose_ask": la, "loose_bid": lb, "strict_ask": sa, "strict_bid": sb,
                                      "lock_cost": lock_cost, "inv_gap": inv})
            if pairs:
                counts["ladder_events"] += 1
                counts["ladder_pairs"] += len(pairs)
                res["ladders"].append({"event": e["event_ticker"], "title": e["title"], "category": e.get("category"),
                                       "coll": e.get("collateral_return_type"), "pairs": pairs,
                                       "years": years_until(exp), "exp": exp.isoformat() if exp else None})
    return res, counts


# ---------------------------------------------------------------- L2 evaluation
def summarize_opt(o):
    if not o.get("executable"):
        return {"executable": False, "reason": o.get("reason")}
    b = o["best"]
    return {
        "executable": True,
        "unit_cost_top": round(o["unit_cost_top"], 4),
        "unit_fee_top": round(o["unit_fee_top"], 4),
        "edge_gross_top": round(o["unit_edge_gross_top"], 4),
        "edge_net_fee_top": round(o["unit_edge_net_fee_top"], 4),
        "edge_net_carry_top": round(o["unit_edge_net_carry_top"], 4),
        "top_q": round(o["top_q"], 2),
        "best_q": round(b["q"], 2),
        "best_cost_usd": round(b["cost"], 2),
        "profit_after_fees_usd": round(b["profit_after_fees"], 2),
        "profit_after_carry_usd": round(b["profit_after_carry"], 2),
    }


def eval_poly_negrisk(ev, books):
    legs = ev["legs"]
    yes_asks, no_asks, missing = [], [], []
    fee_by_lad = {}
    for l in legs:
        al, bl = poly_yes_ladders(books.get(str(l["yes"])), books.get(str(l["no"])))
        nal = no_ask_ladder(bl)
        yes_asks.append(al)
        no_asks.append(nal)
        fs = l["fee"]
        fee_by_lad[id(al)] = fs
        fee_by_lad[id(nal)] = fs
    fee_fn = lambda p, lad: p_fee(p, fee_by_lad.get(id(lad)))
    yrs = ev["years"]
    out = {"missing_yes_ask_legs": sum(1 for a in yes_asks if not a),
           "missing_no_ask_legs": sum(1 for a in no_asks if not a)}
    if all(yes_asks):
        out["buy_all_yes"] = summarize_opt(optimize_basket(yes_asks, 1.0, fee_fn, yrs))
        out["sum_yes_ask_l2"] = round(sum(a[0][0] for a in yes_asks), 4)
    else:
        out["buy_all_yes"] = {"executable": False, "reason": "missing_yes_ask"}
        out["sum_yes_ask_l2"] = round(sum(a[0][0] for a in yes_asks if a), 4)
    if all(no_asks):
        out["buy_all_no"] = summarize_opt(optimize_basket(no_asks, float(ev["N"] - 1), fee_fn, yrs))
        out["sum_no_ask_l2"] = round(sum(a[0][0] for a in no_asks), 4)
    else:
        out["buy_all_no"] = {"executable": False, "reason": "missing_no_ask"}
    out["years"] = round(yrs, 3)
    return out


def eval_poly_pair(p, books):
    # loose YES ask ladder; strict NO ask ladder = 1 - strict YES bids
    la, _ = poly_yes_ladders(books.get(str(p["loose_tok"][0])), books.get(str(p["loose_tok"][1])))
    _, sb = poly_yes_ladders(books.get(str(p["strict_tok"][0])), books.get(str(p["strict_tok"][1])))
    nal = no_ask_ladder(sb)
    fmap = {id(la): p["fee_loose"], id(nal): p["fee_strict"]}
    fee_fn = lambda pr, lad: p_fee(pr, fmap.get(id(lad)))
    end = parse_dt(p.get("end"))
    yrs = years_until(end)
    if not la or not nal:
        return {"executable": False, "reason": "missing_side", "years": round(yrs, 3)}
    o = summarize_opt(optimize_basket([la, nal], 1.0, fee_fn, yrs))
    o["years"] = round(yrs, 3)
    o["loose_ask_l2"] = la[0][0]
    o["strict_bid_l2"] = sb[0][0]
    return o


def eval_kalshi_me(ev, obs):
    legs = ev["legs"]
    yes_asks, no_asks = [], []
    for l in legs:
        raw = obs.get(l["ticker"])
        al, bl = kalshi_yes_ladders(raw)
        yes_asks.append(al)
        no_asks.append(no_ask_ladder(bl))
    fee_t = lambda p, lad: k_taker_fee(p)
    fee_m = lambda p, lad: k_maker_fee(p)
    yrs = ev["years"]
    out = {"missing_yes_ask_legs": sum(1 for a in yes_asks if not a),
           "missing_no_ask_legs": sum(1 for a in no_asks if not a), "years": round(yrs, 3)}
    if all(yes_asks):
        out["buy_all_yes"] = summarize_opt(optimize_basket(yes_asks, 1.0, fee_t, yrs))
        out["buy_all_yes_makerfee"] = summarize_opt(optimize_basket(yes_asks, 1.0, fee_m, yrs))
        out["sum_yes_ask_l2"] = round(sum(a[0][0] for a in yes_asks), 4)
    else:
        out["buy_all_yes"] = {"executable": False, "reason": "missing_yes_ask"}
        out["sum_yes_ask_l2"] = round(sum(a[0][0] for a in yes_asks if a), 4)
    if all(no_asks):
        out["buy_all_no"] = summarize_opt(optimize_basket(no_asks, float(ev["N"] - 1), fee_t, yrs))
        out["buy_all_no_makerfee"] = summarize_opt(optimize_basket(no_asks, float(ev["N"] - 1), fee_m, yrs))
        out["sum_no_ask_l2"] = round(sum(a[0][0] for a in no_asks), 4)
    else:
        out["buy_all_no"] = {"executable": False, "reason": "missing_no_ask"}
    # compare cached top-of-book vs L2
    cached = ev["sum_yes_ask"]
    out["cached_sum_yes_ask"] = round(cached, 4)
    return out


def eval_kalshi_pair(p, obs, yrs):
    la, _ = kalshi_yes_ladders(obs.get(p["loose_ticker"]))
    _, sb = kalshi_yes_ladders(obs.get(p["strict_ticker"]))
    nal = no_ask_ladder(sb)
    if not la or not nal:
        return {"executable": False, "reason": "missing_side"}
    o = summarize_opt(optimize_basket([la, nal], 1.0, lambda pr, lad: k_taker_fee(pr), yrs))
    o["makerfee"] = summarize_opt(optimize_basket([la, nal], 1.0, lambda pr, lad: k_maker_fee(pr), yrs))
    o["loose_ask_l2"] = la[0][0]
    o["strict_bid_l2"] = sb[0][0]
    o["years"] = round(yrs, 3)
    return o


def fetch_kalshi_obs(tickers):
    obs = {}
    for t in dict.fromkeys(tickers):
        obs[t] = kalshi_get(f"/markets/{t}/orderbook")
    return obs


def pos(d, key="edge_net_fee_top"):
    return bool(d) and d.get("executable") and d.get(key, -1) > 0


# ---------------------------------------------------------------- historical
def hist_check(poly_nr, poly_ladders, n_events=22):
    now = int(time.time())
    start = now - 7 * 86400
    out = {"negrisk": [], "ladders": []}
    # choose high volume negRisk with complete partition and moderate N, plus some incomplete
    comp = [e for e in poly_nr if complete_for_yes(e["partition"]) and 3 <= e["N"] <= 30]
    comp.sort(key=lambda e: -e["vol"])
    incomp = [e for e in poly_nr if not complete_for_yes(e["partition"]) and 3 <= e["N"] <= 40]
    incomp.sort(key=lambda e: -e["vol"])
    chosen = comp[:8] + incomp[:4]
    for e in chosen:
        for bucket, bsec in (("1h", 3600), ("15m", 900)):
            series = []
            for l in e["legs"]:
                j = poly_get(BASE_DATA + "/v2/prices-history", {"token_id": l["yes"], "start": start, "end": now,
                                                                 "bucket_seconds": bsec})
                d = {}
                for pt in ((j or {}).get("data") or []):
                    d[int(pt["timestamp"])] = float(pt["price"])
                series.append(d)
            if not all(series):
                continue
            common = set(series[0])
            for s in series[1:]:
                common &= set(s)
            sums = [sum(s[t] for s in series) for t in sorted(common)]
            if not sums:
                continue
            ss = sorted(sums)
            out["negrisk"].append({
                "title": e["title"], "N": e["N"], "partition": e["partition"], "bucket": bucket,
                "n_ts": len(sums), "min_sum": round(min(sums), 4), "median_sum": round(ss[len(ss) // 2], 4),
                "max_sum": round(max(sums), 4),
                "frac_sum_lt_1": round(sum(1 for s in sums if s < 1.0) / len(sums), 4),
                "frac_sum_lt_0p98": round(sum(1 for s in sums if s < 0.98) / len(sums), 4),
                "frac_sum_gt_N_minus_1_equiv": None,
            })
    # ladders: high volume families
    fams = sorted(poly_ladders, key=lambda f: -f["vol"])[:10]
    for f in fams:
        # tokens per leg
        legs = {}
        for p in f["pairs"]:
            legs[p["loose"]] = (p["loose_tok"], p)
            legs[p["strict"]] = (p["strict_tok"], p)
        for bucket, bsec in (("1h", 3600), ("15m", 900)):
            hist = {}
            for name, (tk, _) in legs.items():
                j = poly_get(BASE_DATA + "/v2/prices-history", {"token_id": tk[0], "start": start, "end": now,
                                                                 "bucket_seconds": bsec})
                hist[name] = {int(pt["timestamp"]): float(pt["price"]) for pt in ((j or {}).get("data") or [])}
            n_obs = 0
            n_viol = 0
            worst = 0.0
            for p in f["pairs"]:
                a, b = hist.get(p["loose"], {}), hist.get(p["strict"], {})
                for t in set(a) & set(b):
                    n_obs += 1
                    gap = b[t] - a[t]  # strict price above loose price => violation
                    if gap > 0.005:
                        n_viol += 1
                        worst = max(worst, gap)
            if n_obs:
                out["ladders"].append({"title": f["title"], "family": f["family"], "pairs": len(f["pairs"]),
                                       "bucket": bucket, "pair_obs": n_obs, "viol_gt_0p5c": n_viol,
                                       "frac_viol": round(n_viol / n_obs, 4), "worst_gap": round(worst, 4)})
    return out


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    refresh = "--refresh-poly" in sys.argv
    print("[1] Polymarket catalog", flush=True)
    pev = load_poly_events(refresh=refresh)
    ps, pc = poly_screen(pev)
    nr = ps["negrisk"]
    lad = ps["ladders"]
    print(f"  poly events {len(pev)} negrisk multi {len(nr)} ladder families {len(lad)} pairs {pc['ladder_pairs']}", flush=True)

    print("[2] Kalshi catalog (paced)", flush=True)
    kev, kpages = load_kalshi_events()
    ks, kc = kalshi_screen(kev)
    print(f"  kalshi events {len(kev)} pages {kpages} ME {len(ks['me'])} ladders {len(ks['ladders'])} calls {STATS['kalshi_calls']}", flush=True)

    # ---------------- screen summaries
    part_counts = Counter(e["partition"] for e in nr)
    gross_yes = [e for e in nr if e["missing_ask"] == 0 and e["sum_yes_ask"] < 1.0]
    gross_yes_complete = [e for e in gross_yes if complete_for_yes(e["partition"])]
    near_yes = [e for e in nr if e["sum_yes_ask"] < 1.0 + NEAR]
    gross_no = [e for e in nr if e["no_gap"] < 0.0]
    near_no = [e for e in nr if e["no_gap"] < NEAR]
    mid_yes = [e for e in nr if e["sum_mid"] < 1.0]

    k_gross_yes = [e for e in ks["me"] if e["missing_ask"] == 0 and e["sum_yes_ask"] < 1.0]
    k_gross_no = [e for e in ks["me"] if e["no_gap"] < 0.0]
    k_near_yes = [e for e in ks["me"] if e["sum_yes_ask"] < 1.0 + NEAR]
    k_near_no = [e for e in ks["me"] if e["no_gap"] < NEAR]

    lad_pairs = [(f, p) for f in lad for p in f["pairs"]]
    lad_lock = [(f, p) for f, p in lad_pairs if p["lock_cost"] is not None and p["lock_cost"] < 1.0]
    lad_near = [(f, p) for f, p in lad_pairs if p["lock_cost"] is not None and p["lock_cost"] < 1.0 + 0.02]
    lad_inv = [(f, p) for f, p in lad_pairs if p["inv_gap"] is not None and p["inv_gap"] > 0.005]
    klad_pairs = [(f, p) for f in ks["ladders"] for p in f["pairs"]]
    klad_lock = [(f, p) for f, p in klad_pairs if p["lock_cost"] is not None and p["lock_cost"] < 1.0]
    klad_near = [(f, p) for f, p in klad_pairs if p["lock_cost"] is not None and p["lock_cost"] < 1.0 + 0.02]
    klad_inv = [(f, p) for f, p in klad_pairs if p["inv_gap"] is not None and p["inv_gap"] > 0.005]

    screen = {
        "poly_events_open": len(pev),
        "poly_negrisk_multi_events": len(nr),
        "poly_negrisk_legs": pc["negrisk_legs"],
        "poly_partition_counts": dict(part_counts),
        "poly_gross_yes_underround": len(gross_yes),
        "poly_gross_yes_underround_complete_partition": len(gross_yes_complete),
        "poly_mid_sum_lt_1": len(mid_yes),
        "poly_gross_no_underround": len(gross_no),
        "poly_near_yes": len(near_yes),
        "poly_near_no": len(near_no),
        "poly_ladder_families": len(lad),
        "poly_ladder_pairs": len(lad_pairs),
        "poly_ladder_lock_gross": len(lad_lock),
        "poly_ladder_lock_near": len(lad_near),
        "poly_ladder_inversion_nonstrict": len(lad_inv),
        "kalshi_events_open": len(kev),
        "kalshi_pages": kpages,
        "kalshi_events_multi": kc["events_multi"],
        "kalshi_markets_multi": kc["markets_multi"],
        "kalshi_me_events": len(ks["me"]),
        "kalshi_me_partition_counts": dict(Counter(e["partition"] for e in ks["me"])),
        "kalshi_gross_yes_underround": len(k_gross_yes),
        "kalshi_gross_no_underround": len(k_gross_no),
        "kalshi_ladder_events": len(ks["ladders"]),
        "kalshi_ladder_pairs": len(klad_pairs),
        "kalshi_ladder_lock_gross": len(klad_lock),
        "kalshi_ladder_lock_near": len(klad_near),
        "kalshi_ladder_inversion_nonstrict": len(klad_inv),
    }
    print(json.dumps(screen, indent=1), flush=True)

    # ---------------- candidate selection
    # Polymarket: all gross violations + nearest within NEAR, cap token count
    cand_nr = {}
    for e in gross_yes + gross_no:
        cand_nr[e["id"]] = e
    for e in sorted(nr, key=lambda e: e["sum_yes_ask"])[:15]:
        cand_nr[e["id"]] = e
    for e in sorted(nr, key=lambda e: e["no_gap"])[:25]:
        cand_nr[e["id"]] = e
    for e in sorted([e for e in nr if complete_for_yes(e["partition"])], key=lambda e: e["sum_yes_ask"])[:15]:
        cand_nr[e["id"]] = e
    cand_lad = {}
    for f, p in lad_lock + lad_inv:
        cand_lad[(f["id"], p["loose"], p["strict"])] = (f, p)
    for f, p in sorted([fp for fp in lad_pairs if fp[1]["lock_cost"] is not None], key=lambda fp: fp[1]["lock_cost"])[:25]:
        cand_lad[(f["id"], p["loose"], p["strict"])] = (f, p)

    token_ids = []
    for e in cand_nr.values():
        for l in e["legs"]:
            token_ids += [l["yes"], l["no"]]
    for f, p in cand_lad.values():
        token_ids += list(p["loose_tok"]) + list(p["strict_tok"])
    print(f"[3] Polymarket L2 snapshot 1: {len(cand_nr)} negRisk events, {len(cand_lad)} ladder pairs, {len(set(token_ids))} tokens", flush=True)
    t_snap1 = time.time()
    books1 = poly_books(token_ids)

    poly_l2 = []
    for e in cand_nr.values():
        r = eval_poly_negrisk(e, books1)
        r.update({"id": e["id"], "title": e["title"], "N": e["N"], "partition": e["partition"],
                  "complete_yes": complete_for_yes(e["partition"]), "screen_sum_yes_ask": round(e["sum_yes_ask"], 4),
                  "screen_no_gap": round(e["no_gap"], 4), "screen_sum_mid": round(e["sum_mid"], 4)})
        poly_l2.append(r)
    poly_lad_l2 = []
    for f, p in cand_lad.values():
        r = eval_poly_pair(p, books1)
        r.update({"id": f["id"], "title": f["title"], "family": f["family"], "loose": p["loose"], "strict": p["strict"],
                  "screen_lock_cost": p["lock_cost"], "screen_inv_gap": p["inv_gap"]})
        poly_lad_l2.append(r)

    # Kalshi candidates: budget
    kc_me = {}
    for e in sorted(k_gross_no, key=lambda e: e["no_gap"])[:8]:
        kc_me[e["event"]] = e
    for e in sorted([e for e in k_gross_yes if e["partition"] == "complete_residual_label"], key=lambda e: e["sum_yes_ask"])[:4]:
        kc_me[e["event"]] = e
    for e in sorted(ks["me"], key=lambda e: e["no_gap"])[:10]:
        kc_me[e["event"]] = e
    for e in sorted([e for e in ks["me"] if e["partition"] == "complete_residual_label" and e["missing_ask"] == 0],
                    key=lambda e: e["sum_yes_ask"])[:6]:
        kc_me[e["event"]] = e
    kc_lad = {}
    for f, p in sorted(klad_lock, key=lambda fp: fp[1]["lock_cost"])[:10]:
        kc_lad[(f["event"], p["loose_ticker"], p["strict_ticker"])] = (f, p)
    for f, p in sorted([fp for fp in klad_pairs if fp[1]["lock_cost"] is not None], key=lambda fp: fp[1]["lock_cost"])[:14]:
        kc_lad[(f["event"], p["loose_ticker"], p["strict_ticker"])] = (f, p)
    ktick = []
    for e in kc_me.values():
        ktick += [l["ticker"] for l in e["legs"]]
    for f, p in kc_lad.values():
        ktick += [p["loose_ticker"], p["strict_ticker"]]
    ktick = list(dict.fromkeys(ktick))
    # budget guard: total kalshi calls <= 115 including persistence
    budget_left = 118 - STATS["kalshi_calls"]
    if 2 * len(ktick) > budget_left:
        ktick = ktick[: max(0, budget_left // 2)]
    print(f"[4] Kalshi L2 snapshot 1: {len(kc_me)} ME events, {len(kc_lad)} ladder pairs, {len(ktick)} orderbooks", flush=True)
    kobs1 = fetch_kalshi_obs(ktick)
    t_ksnap1 = time.time()
    kal_l2 = []
    for e in kc_me.values():
        if not all(l["ticker"] in kobs1 for l in e["legs"]):
            continue
        r = eval_kalshi_me(e, kobs1)
        r.update({"event": e["event"], "title": e["title"], "N": e["N"], "partition": e["partition"],
                  "screen_sum_yes_ask": round(e["sum_yes_ask"], 4), "screen_no_gap": round(e["no_gap"], 4),
                  "missing_ask_screen": e["missing_ask"]})
        kal_l2.append(r)
    kal_lad_l2 = []
    for f, p in kc_lad.values():
        if p["loose_ticker"] not in kobs1 or p["strict_ticker"] not in kobs1:
            continue
        r = eval_kalshi_pair(p, kobs1, f["years"])
        r.update({"event": f["event"], "title": f["title"], "loose": p["loose"], "strict": p["strict"],
                  "loose_ticker": p["loose_ticker"], "strict_ticker": p["strict_ticker"],
                  "screen_lock_cost": p["lock_cost"], "screen_inv_gap": p["inv_gap"]})
        kal_lad_l2.append(r)

    # ---------------- historical (runs during the persistence wait)
    print("[5] Historical Polymarket price-history check", flush=True)
    hist = hist_check(nr, lad)

    # ---------------- persistence snapshot 2
    wait = PERSIST_GAP_S - (time.time() - t_snap1)
    if wait > 0:
        print(f"[6] waiting {wait:.0f}s for persistence re-check", flush=True)
        time.sleep(wait)
    gap_poly = time.time() - t_snap1
    books2 = poly_books(token_ids)
    gap_k = time.time() - t_ksnap1
    kobs2 = fetch_kalshi_obs(ktick)

    poly_l2_2 = {}
    for e in cand_nr.values():
        poly_l2_2[e["id"]] = eval_poly_negrisk(e, books2)
    for r in poly_l2:
        r["snap2"] = poly_l2_2[r["id"]]
    poly_lad_l2_2 = {}
    for f, p in cand_lad.values():
        poly_lad_l2_2[(f["id"], p["loose"], p["strict"])] = eval_poly_pair(p, books2)
    for r in poly_lad_l2:
        r["snap2"] = poly_lad_l2_2[(r["id"], r["loose"], r["strict"])]
    for e in kc_me.values():
        for r in kal_l2:
            if r["event"] == e["event"]:
                r["snap2"] = eval_kalshi_me(e, kobs2)
    for r in kal_lad_l2:
        f = next(f for f in ks["ladders"] if f["event"] == r["event"])
        p = {"loose_ticker": r["loose_ticker"], "strict_ticker": r["strict_ticker"]}
        r["snap2"] = eval_kalshi_pair(p, kobs2, f["years"])

    results = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "screen": screen,
        "persistence_gap_poly_s": round(gap_poly, 1),
        "persistence_gap_kalshi_s": round(gap_k, 1),
        "poly_negrisk_l2": poly_l2,
        "poly_ladder_l2": poly_lad_l2,
        "kalshi_me_l2": kal_l2,
        "kalshi_ladder_l2": kal_lad_l2,
        "historical": hist,
        "stats": dict(STATS),
        "screen_lists": {
            "poly_gross_yes": [{"title": e["title"], "N": e["N"], "sum_yes_ask": round(e["sum_yes_ask"], 4),
                                "partition": e["partition"], "sum_mid": round(e["sum_mid"], 4)} for e in sorted(gross_yes, key=lambda e: e["sum_yes_ask"])],
            "poly_gross_no": [{"title": e["title"], "N": e["N"], "no_gap": round(e["no_gap"], 4),
                               "sum_no_ask": round(e["sum_no_ask"], 4), "partition": e["partition"]} for e in sorted(gross_no, key=lambda e: e["no_gap"])],
            "kalshi_gross_yes": [{"event": e["event"], "title": e["title"], "N": e["N"], "sum_yes_ask": round(e["sum_yes_ask"], 4),
                                  "partition": e["partition"], "missing_ask": e["missing_ask"]} for e in k_gross_yes],
            "kalshi_gross_no": [{"event": e["event"], "title": e["title"], "N": e["N"], "no_gap": round(e["no_gap"], 4),
                                 "partition": e["partition"]} for e in k_gross_no],
            "poly_ladder_lock": [{"title": f["title"], "loose": p["loose"], "strict": p["strict"], "lock_cost": p["lock_cost"]} for f, p in lad_lock],
            "poly_ladder_inv": [{"title": f["title"], "loose": p["loose"], "strict": p["strict"], "inv_gap": p["inv_gap"]} for f, p in lad_inv][:50],
            "kalshi_ladder_lock": [{"event": f["event"], "loose": p["loose"], "strict": p["strict"], "lock_cost": p["lock_cost"]} for f, p in sorted(klad_lock, key=lambda fp: fp[1]["lock_cost"])[:60]],
            "kalshi_ladder_inv": [{"event": f["event"], "loose": p["loose"], "strict": p["strict"], "inv_gap": p["inv_gap"]} for f, p in klad_inv][:50],
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(results, open(DATA_DIR / "results.json", "w"), indent=1, default=str)
    print("done", json.dumps(dict(STATS)), "elapsed", results["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
