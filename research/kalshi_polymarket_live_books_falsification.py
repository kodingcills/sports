#!/usr/bin/env python3
"""Live orderbook & trade-tape falsification of two prediction-market hypotheses:

1. Cross-venue live orderbook discrepancies (Kalshi vs Polymarket) across 28 strictly
   audited equivalent binary markets (Fed Jan 2027 FOMC, 2028 US Presidential Election,
   2028 Dem & Rep Nominations, 2027 NFL Super Bowl, 2027 NBA Finals) over 3 paced
   orderbook snapshots spaced ~2.5 minutes apart.
2. Passive maker spread vs realized adverse-selection economics on stratified active
   non-sports markets (Thin / Medium / Liquid, 30 Kalshi + 30 Polymarket = 60 markets)
   using live L2 top-of-book spreads and public trade tapes / 5-minute price histories.

Standing constraints:
- $0 live capital, $0 paid APIs, $0 BigQuery.
- Kalshi public REST paced globally via fcntl.flock on data/.kalshi_rest_pace.lock
  and data/.kalshi_rest_pace.ts with >= 1.25 s minimum spacing.
- Compact gzipped artifacts stored under data/spl146/ (< 5 MB, gitignored).
"""

import fcntl
import gzip
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data" / "spl146"
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOCK_PATH = REPO / "data" / ".kalshi_rest_pace.lock"
TS_PATH = REPO / "data" / ".kalshi_rest_pace.ts"

BASE_KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
BASE_GAMMA = "https://gamma-api.polymarket.com"
BASE_CLOB = "https://clob.polymarket.com"
BASE_DATA = "https://data-api.polymarket.com"

MIN_KALSHI_GAP = 1.25
RISK_FREE_RATE = 0.04  # 4.0% annual T-bill lockup hurdle

# ---------------------------------------------------------------------------
# Strictly audited cross-venue equivalent binary pairs (28 verified pairs)
# Polarity: +1 means Kalshi YES == Polymarket YES (outcomes[0] == "Yes")
# ---------------------------------------------------------------------------
VERIFIED_PAIRS = [
    # Fed Jan 2027 FOMC (Jan 27, 2027 upper-bound target fed funds rate change)
    ("FED_JAN27", "KXFEDDECISION-27JAN-H25", "3215013", "Fed Jan 2027: Hike 25 bps", "2027-01-27"),
    ("FED_JAN27", "KXFEDDECISION-27JAN-H0",  "3215012", "Fed Jan 2027: No change (0 bps)", "2027-01-27"),
    ("FED_JAN27", "KXFEDDECISION-27JAN-C25", "3215011", "Fed Jan 2027: Cut 25 bps", "2027-01-27"),
    # 2028 US Presidential Election (Nov 7, 2028)
    ("PRES_2028", "KXPRESPERSON-28-JOSS",  "561261", "2028 US Pres: Jon Ossoff", "2028-11-07"),
    ("PRES_2028", "KXPRESPERSON-28-MRUB",  "561234", "2028 US Pres: Marco Rubio", "2028-11-07"),
    ("PRES_2028", "KXPRESPERSON-28-GNEWS", "561230", "2028 US Pres: Gavin Newsom", "2028-11-07"),
    ("PRES_2028", "KXPRESPERSON-28-KHAR",  "561239", "2028 US Pres: Kamala Harris", "2028-11-07"),
    ("PRES_2028", "KXPRESPERSON-28-JMCE",  "561289", "2028 US Pres: John McEntee", "2028-11-07"),
    ("PRES_2028", "KXPRESPERSON-28-RDES",  "561246", "2028 US Pres: Ron DeSantis", "2028-11-07"),
    # 2028 Democratic Presidential Nomination
    ("DEM_NOM_28", "KXPRESNOMD-28-JOSS", "559661", "2028 Dem Nom: Jon Ossoff", "2028-08-31"),
    ("DEM_NOM_28", "KXPRESNOMD-28-GN",   "559652", "2028 Dem Nom: Gavin Newsom", "2028-08-31"),
    ("DEM_NOM_28", "KXPRESNOMD-28-PB",   "559654", "2028 Dem Nom: Pete Buttigieg", "2028-08-31"),
    ("DEM_NOM_28", "KXPRESNOMD-28-JS",   "559655", "2028 Dem Nom: Josh Shapiro", "2028-08-31"),
    ("DEM_NOM_28", "KXPRESNOMD-28-MK",   "559668", "2028 Dem Nom: Mark Kelly", "2028-08-31"),
    # 2028 Republican Presidential Nomination
    ("REP_NOM_28", "KXPRESNOMR-28-JDV",  "561974", "2028 Rep Nom: J.D. Vance", "2028-08-31"),
    ("REP_NOM_28", "KXPRESNOMR-28-MR",   "561975", "2028 Rep Nom: Marco Rubio", "2028-08-31"),
    ("REP_NOM_28", "KXPRESNOMR-28-JMCE", "562016", "2028 Rep Nom: John McEntee", "2028-08-31"),
    ("REP_NOM_28", "KXPRESNOMR-28-TMAS", "562005", "2028 Rep Nom: Thomas Massie", "2028-08-31"),
    ("REP_NOM_28", "KXPRESNOMR-28-GY",   "561977", "2028 Rep Nom: Glenn Youngkin", "2028-08-31"),
    # 2027 NFL Super Bowl / Pro Football Championship (Feb 14, 2027)
    ("SUPERBOWL_27", "KXSB-27-SF",  "1357398", "2027 Super Bowl: San Francisco 49ers", "2027-02-14"),
    ("SUPERBOWL_27", "KXSB-27-BUF", "1357374", "2027 Super Bowl: Buffalo Bills", "2027-02-14"),
    ("SUPERBOWL_27", "KXSB-27-JAC", "1357385", "2027 Super Bowl: Jacksonville Jaguars", "2027-02-14"),
    ("SUPERBOWL_27", "KXSB-27-KC",  "1357386", "2027 Super Bowl: Kansas City Chiefs", "2027-02-14"),
    ("SUPERBOWL_27", "KXSB-27-SEA", "1357399", "2027 Super Bowl: Seattle Seahawks", "2027-02-14"),
    ("SUPERBOWL_27", "KXSB-27-DET", "1357381", "2027 Super Bowl: Detroit Lions", "2027-02-14"),
    # 2027 NBA Finals (June 2027)
    ("NBA_27", "KXNBA-27-BOS", "2243297", "2027 NBA Finals: Boston Celtics", "2027-06-30"),
    ("NBA_27", "KXNBA-27-DEN", "2243312", "2027 NBA Finals: Denver Nuggets", "2027-06-30"),
    ("NBA_27", "KXNBA-27-PHI", "2243308", "2027 NBA Finals: Philadelphia 76ers", "2027-06-30"),
]

REJECTED_CANDIDATES = [
    {
        "kalshi": "KXFEDDECISION-27JAN-H26",
        "poly": "3215014",
        "label": "Fed Jan 2027: >25 bps vs 50+ bps hike",
        "reason": "Threshold boundary mismatch: Kalshi resolves YES on >25 bps hike (e.g., 30-49 bps), while Polymarket requires >=50 bps.",
    },
    {
        "kalshi": "KXBTCMAXY-26DEC31-109999.99",
        "poly": "BTC $110,000 by Dec 31, 2026",
        "label": "Bitcoin 2026 max threshold",
        "reason": "Oracle & threshold mismatch: Kalshi uses CF Bitcoin Real-Time Index (> $109,999.99 from Jan 2 18:00 ET), Polymarket uses Binance BTC/USDT 1m candle high (>= $110,000).",
    },
    {
        "kalshi": "KXRECSSNBER-27",
        "poly": "N/A",
        "label": "2027 US Recession",
        "reason": "No active equivalent contract in top 1,490 Polymarket markets; also BEA 2-consecutive-quarter GDP rule vs NBER dating risk.",
    },
    {
        "kalshi": "KXCPI-26DEC-T0.0",
        "poly": "N/A",
        "label": "Dec 2026 US CPI MoM > 0.0%",
        "reason": "No active equivalent contract in top 1,490 Polymarket markets.",
    },
]

STATS = {"kalshi_calls": 0, "kalshi_429": 0, "poly_calls": 0, "poly_err": 0}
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
            r = SESS.get(url, params=params, timeout=25)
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
            return None
        except Exception:
            time.sleep(2.0 * (attempt + 1))
    return None


def poly_get(url, params=None, max_retries=4):
    for attempt in range(max_retries):
        try:
            time.sleep(0.08)
            r = SESS.get(url, params=params, timeout=25)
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


# ---------------------------------------------------------------------------
# Fee & orderbook math
# ---------------------------------------------------------------------------
def kalshi_taker_fee(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return math.ceil(0.07 * p * (1.0 - p) * 100.0) / 100.0


def kalshi_maker_fee(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return 0.0175 * p * (1.0 - p)


def poly_taker_fee(p, fee_sched):
    if not fee_sched or not fee_sched.get("enabled"):
        return 0.0
    if p <= 0.0 or p >= 1.0:
        return 0.0
    rate = float(fee_sched.get("rate") or 0.0)
    exp = float(fee_sched.get("exponent") or 1.0)
    return rate * ((p * (1.0 - p)) ** exp)


def parse_kalshi_ob(raw):
    ob = (raw or {}).get("orderbook_fp") or {}
    yes_bids = [(float(p), float(s)) for p, s in (ob.get("yes_dollars") or []) if float(s) > 0]
    no_bids = [(float(p), float(s)) for p, s in (ob.get("no_dollars") or []) if float(s) > 0]
    yb, ybsz = max(yes_bids, key=lambda x: x[0]) if yes_bids else (None, 0.0)
    nb, nbsz = max(no_bids, key=lambda x: x[0]) if no_bids else (None, 0.0)
    ya, yasz = (round(1.0 - nb, 4), nbsz) if nb is not None else (None, 0.0)
    na, nasz = (round(1.0 - yb, 4), ybsz) if yb is not None else (None, 0.0)
    mid = round(0.5 * (yb + ya), 4) if (yb is not None and ya is not None) else None
    spread = round(ya - yb, 4) if (yb is not None and ya is not None) else None
    return {
        "yes_bid": yb, "yes_bid_sz": ybsz,
        "yes_ask": ya, "yes_ask_sz": yasz,
        "no_bid": nb, "no_bid_sz": nbsz,
        "no_ask": na, "no_ask_sz": nasz,
        "mid": mid, "spread": spread,
    }


def parse_poly_book(raw):
    bids = [(float(x["price"]), float(x["size"])) for x in (raw or {}).get("bids", []) if float(x["size"]) > 0]
    asks = [(float(x["price"]), float(x["size"])) for x in (raw or {}).get("asks", []) if float(x["size"]) > 0]
    bb, bsz = max(bids, key=lambda x: x[0]) if bids else (None, 0.0)
    ba, asz = min(asks, key=lambda x: x[0]) if asks else (None, 0.0)
    mid = round(0.5 * (bb + ba), 4) if (bb is not None and ba is not None) else None
    spread = round(ba - bb, 4) if (bb is not None and ba is not None) else None
    return {"bid": bb, "bid_sz": bsz, "ask": ba, "ask_sz": asz, "mid": mid, "spread": spread}


def years_to_date(date_str):
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    return max((dt - now).total_seconds() / (365.25 * 86400.0), 1.0 / 365.25)


def evaluate_pair_arb(k_ob, p_yes_ob, p_no_ob, p_fee_sched, exp_date):
    yrs = years_to_date(exp_date)
    out = {"years_to_expiry": round(yrs, 3)}
    # Mid discrepancy
    if k_ob["mid"] is not None and p_yes_ob["mid"] is not None:
        out["mid_diff_k_minus_p"] = round(k_ob["mid"] - p_yes_ob["mid"], 4)
        out["abs_mid_diff"] = round(abs(k_ob["mid"] - p_yes_ob["mid"]), 4)
    else:
        out["mid_diff_k_minus_p"] = None
        out["abs_mid_diff"] = None

    # Direction A: Buy YES on Kalshi + Buy NO on Polymarket
    if k_ob["yes_ask"] is not None and p_no_ob["ask"] is not None:
        pk, pp = k_ob["yes_ask"], p_no_ob["ask"]
        cost = pk + pp
        gross = 1.0 - cost
        fk_t = kalshi_taker_fee(pk)
        fk_m = kalshi_maker_fee(pk)
        fp_t = poly_taker_fee(pp, p_fee_sched)
        net_tt = gross - fk_t - fp_t
        net_km_pt = gross - fk_m - fp_t
        net_kt_pm = gross - fk_t  # Poly maker fee = 0
        net_mm = gross - fk_m
        cap_ct = min(k_ob["yes_ask_sz"], p_no_ob["ask_sz"])
        cap_usd = cap_ct * cost
        ann_roi_tt = (net_tt / cost) / yrs if cost > 0 else 0.0
        net_after_rf = net_tt - cost * (math.exp(RISK_FREE_RATE * yrs) - 1.0)
        out["dir_kYES_pNO"] = {
            "k_ask": pk, "p_ask": pp, "cost": round(cost, 4),
            "gross": round(gross, 4), "fk_taker": round(fk_t, 4), "fp_taker": round(fp_t, 4),
            "net_tt": round(net_tt, 4), "net_km_pt": round(net_km_pt, 4),
            "net_kt_pm": round(net_kt_pm, 4), "net_mm": round(net_mm, 4),
            "cap_contracts": round(cap_ct, 2), "cap_usd": round(cap_usd, 2),
            "ann_roi_tt": round(ann_roi_tt, 4), "net_tt_after_rf": round(net_after_rf, 4),
        }
    else:
        out["dir_kYES_pNO"] = None

    # Direction B: Buy NO on Kalshi + Buy YES on Polymarket
    if k_ob["no_ask"] is not None and p_yes_ob["ask"] is not None:
        pk, pp = k_ob["no_ask"], p_yes_ob["ask"]
        cost = pk + pp
        gross = 1.0 - cost
        fk_t = kalshi_taker_fee(pk)
        fk_m = kalshi_maker_fee(pk)
        fp_t = poly_taker_fee(pp, p_fee_sched)
        net_tt = gross - fk_t - fp_t
        net_km_pt = gross - fk_m - fp_t
        net_kt_pm = gross - fk_t
        net_mm = gross - fk_m
        cap_ct = min(k_ob["no_ask_sz"], p_yes_ob["ask_sz"])
        cap_usd = cap_ct * cost
        ann_roi_tt = (net_tt / cost) / yrs if cost > 0 else 0.0
        net_after_rf = net_tt - cost * (math.exp(RISK_FREE_RATE * yrs) - 1.0)
        out["dir_kNO_pYES"] = {
            "k_ask": pk, "p_ask": pp, "cost": round(cost, 4),
            "gross": round(gross, 4), "fk_taker": round(fk_t, 4), "fp_taker": round(fp_t, 4),
            "net_tt": round(net_tt, 4), "net_km_pt": round(net_km_pt, 4),
            "net_kt_pm": round(net_kt_pm, 4), "net_mm": round(net_mm, 4),
            "cap_contracts": round(cap_ct, 2), "cap_usd": round(cap_usd, 2),
            "ann_roi_tt": round(ann_roi_tt, 4), "net_tt_after_rf": round(net_after_rf, 4),
        }
    else:
        out["dir_kNO_pYES"] = None

    # Best direction
    dirs = [d for d in (out["dir_kYES_pNO"], out["dir_kNO_pYES"]) if d is not None]
    if dirs:
        best = max(dirs, key=lambda d: d["net_tt"])
        out["best_gross"] = best["gross"]
        out["best_net_tt"] = best["net_tt"]
        out["best_net_mm"] = max(d["net_mm"] for d in dirs)
        out["best_cap_usd"] = best["cap_usd"]
        out["best_ann_roi_tt"] = best["ann_roi_tt"]
        out["best_net_tt_after_rf"] = best["net_tt_after_rf"]
    else:
        out["best_gross"] = out["best_net_tt"] = out["best_net_mm"] = None
        out["best_cap_usd"] = out["best_ann_roi_tt"] = out["best_net_tt_after_rf"] = None
    return out


# ---------------------------------------------------------------------------
# Bootstrap CI helper (clustered by market)
# ---------------------------------------------------------------------------
def cluster_bootstrap_ci(market_vals, n_boot=2000, seed=42):
    """market_vals: list of (sum_val, sum_weight) per market."""
    if not market_vals:
        return (None, None, None)
    rng = np.random.default_rng(seed)
    arr = np.array(market_vals, dtype=float)
    n = len(arr)
    tot_w = arr[:, 1].sum()
    if tot_w <= 0:
        return (None, None, None)
    point = arr[:, 0].sum() / tot_w
    if n < 2:
        return (float(point), float(point), float(point))
    idx = rng.integers(0, n, size=(n_boot, n))
    num = arr[idx, 0].sum(axis=1)
    den = arr[idx, 1].sum(axis=1)
    valid = den > 0
    boots = num[valid] / den[valid]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return (float(point), float(lo), float(hi))


# ---------------------------------------------------------------------------
# Non-sports stratification for Part 2
# ---------------------------------------------------------------------------
SPORTS_RE = re.compile(
    r"\b(nba|nfl|nhl|mlb|ncaa|ufc|pga|atp|wta|fifa|soccer|premier league|champions league|"
    r"super bowl|world series|stanley cup|dota|counter-strike|cs2|valorant|league of legends|"
    r"esports|bo3|bo5|game [1-5] winner|fc |vs\.|spread:|o/u [0-9]|moneyline|playoffs|finals|"
    r"championship|basketball|football|hockey|baseball|tennis|boxing|f1|grand prix|tigers|lions|"
    r"chiefs|49ers|celtics|nuggets|lakers|yankees|dodgers|kirin|leopards|pioneers)\b",
    re.I,
)


def select_stratified_nonsports(km, pm):
    # Kalshi non-sports
    k_clean = []
    for m in km:
        if m.get("category") == "Sports":
            continue
        yb, ya = m.get("yes_bid", 0.0), m.get("yes_ask", 0.0)
        if yb <= 0.02 or ya >= 0.98 or ya <= yb:
            continue
        mid = 0.5 * (yb + ya)
        if not (0.05 <= mid <= 0.95):
            continue
        v24 = float(m.get("vol24") or 0.0)
        if v24 < 20:
            continue
        k_clean.append(m)

    # Dedupe by event_ticker (at most 2 markets per event) so we get diverse markets
    def pick_tier(rows, lo, hi, n_want, key_field="event_ticker", max_per_ev=2):
        cand = [r for r in rows if lo <= r["vol24"] < hi]
        # sort deterministically by vol24 descending (or mid-range)
        cand.sort(key=lambda x: x["vol24"], reverse=True)
        chosen, ev_cnt = [], defaultdict(int)
        for r in cand:
            ek = r.get(key_field) or r.get("ticker") or r.get("id")
            if ev_cnt[ek] >= max_per_ev:
                continue
            ev_cnt[ek] += 1
            chosen.append(r)
            if len(chosen) >= n_want:
                break
        return chosen

    k_thin = pick_tier(k_clean, 20, 500, 10)
    k_med = pick_tier(k_clean, 500, 5000, 10)
    k_liq = pick_tier(k_clean, 5000, 1e12, 10)

    # Polymarket non-sports
    p_clean = []
    for p in pm:
        blob = (p.get("question") or "") + " " + (p.get("event_title") or "")
        if SPORTS_RE.search(blob):
            continue
        bb, ba = float(p.get("bestBid") or 0.0), float(p.get("bestAsk") or 0.0)
        if bb <= 0.02 or ba >= 0.98 or ba <= bb:
            continue
        mid = 0.5 * (bb + ba)
        if not (0.05 <= mid <= 0.95):
            continue
        if float(p.get("vol24") or 0.0) < 500:
            continue
        p_clean.append(p)

    p_thin = pick_tier(p_clean, 500, 10000, 10, key_field="event_title", max_per_ev=1)
    p_med = pick_tier(p_clean, 10000, 100000, 10, key_field="event_title", max_per_ev=1)
    p_liq = pick_tier(p_clean, 100000, 1e12, 10, key_field="event_title", max_per_ev=1)

    return (
        [("Thin", m) for m in k_thin] + [("Medium", m) for m in k_med] + [("Liquid", m) for m in k_liq],
        [("Thin", p) for p in p_thin] + [("Medium", p) for p in p_med] + [("Liquid", p) for p in p_liq],
    )


def parse_iso_ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def analyze_kalshi_adverse_selection(sample_records):
    """Estimate maker mark-to-market PnL at +1h, +6h, +24h from Kalshi trade tape + live mid."""
    horizons = [3600, 6 * 3600, 24 * 3600]
    by_tier = {t: {h: {"uw": [], "sw": [], "n_trades": 0, "n_mkts": 0} for h in horizons}
               for t in ("Thin", "Medium", "Liquid", "ALL")}

    for rec in sample_records:
        tier = rec["tier"]
        trades = rec.get("trades") or []
        live_mid = rec["ob"].get("mid")
        snap_ts = rec["snap_ts"]
        if not trades:
            continue
        # Sort trades ascending by timestamp
        pts = []
        for tr in trades:
            try:
                ts = parse_iso_ts(tr["created_time"])
                yp = float(tr["yes_price_dollars"])
                cnt = float(tr["count_fp"])
                tside = tr.get("taker_side")
                if tside not in ("yes", "no") or cnt <= 0:
                    continue
                pts.append((ts, yp, cnt, tside))
            except Exception:
                continue
        pts.sort(key=lambda x: x[0])
        if len(pts) < 2:
            continue
        ts_arr = np.array([x[0] for x in pts])
        pr_arr = np.array([x[1] for x in pts])

        for h in horizons:
            uw_sum, uw_n = 0.0, 0.0
            sw_sum, sw_w = 0.0, 0.0
            for i, (t0, p0, cnt, tside) in enumerate(pts):
                target = t0 + h
                # Need future price within [target, target + max(h, 6h)] or snap_ts if target <= snap_ts
                idx = np.searchsorted(ts_arr, target, side="left")
                p_fut = None
                if idx < len(ts_arr) and (ts_arr[idx] - target) <= max(h, 6 * 3600):
                    p_fut = pr_arr[idx]
                elif live_mid is not None and snap_ts >= target and (snap_ts - target) <= max(h, 12 * 3600):
                    p_fut = live_mid
                if p_fut is None:
                    continue
                # Verified: taker_side=='yes' => maker SHORT YES (-1); taker_side=='no' => maker LONG YES (+1)
                sign_maker = -1.0 if tside == "yes" else 1.0
                gross_pnl = sign_maker * (p_fut - p0)
                net_pnl = gross_pnl - kalshi_maker_fee(p0)
                uw_sum += net_pnl
                uw_n += 1.0
                sw_sum += net_pnl * cnt
                sw_w += cnt
            if uw_n > 0:
                for key in (tier, "ALL"):
                    by_tier[key][h]["uw"].append((uw_sum, uw_n))
                    by_tier[key][h]["sw"].append((sw_sum, sw_w))
                    by_tier[key][h]["n_trades"] += int(uw_n)
                    by_tier[key][h]["n_mkts"] += 1

    out = {}
    for tier, hmap in by_tier.items():
        out[tier] = {}
        for h, d in hmap.items():
            uw_pt, uw_lo, uw_hi = cluster_bootstrap_ci(d["uw"])
            sw_pt, sw_lo, sw_hi = cluster_bootstrap_ci(d["sw"])
            out[tier][f"{h//3600}h"] = {
                "n_mkts": d["n_mkts"], "n_trades": d["n_trades"],
                "uw_net_cents": round(uw_pt * 100, 3) if uw_pt is not None else None,
                "uw_ci95_cents": [round(uw_lo * 100, 3), round(uw_hi * 100, 3)] if uw_lo is not None else None,
                "sw_net_cents": round(sw_pt * 100, 3) if sw_pt is not None else None,
                "sw_ci95_cents": [round(sw_lo * 100, 3), round(sw_hi * 100, 3)] if sw_lo is not None else None,
            }
    return out


def analyze_poly_adverse_selection(sample_records):
    """Estimate maker mark-to-market PnL at +1h, +6h, +24h from Polymarket v2 trades + v2 prices-history."""
    horizons = [3600, 6 * 3600, 24 * 3600]
    by_tier = {t: {h: {"uw": [], "sw": [], "n_trades": 0, "n_mkts": 0} for h in horizons}
               for t in ("Thin", "Medium", "Liquid", "ALL")}

    for rec in sample_records:
        tier = rec["tier"]
        trades = rec.get("trades") or []
        hist = rec.get("price_history") or []
        yes_tid = str(rec["token_ids"][0])
        no_tid = str(rec["token_ids"][1])
        live_mid = rec["ob"].get("mid")
        snap_ts = rec["snap_ts"]
        if not trades or not hist:
            continue

        h_pts = sorted([(float(x["timestamp"]), float(x["price"])) for x in hist if "timestamp" in x and "price" in x])
        if live_mid is not None:
            h_pts.append((snap_ts, live_mid))
        h_ts = np.array([x[0] for x in h_pts])
        h_pr = np.array([x[1] for x in h_pts])

        for h in horizons:
            uw_sum, uw_n = 0.0, 0.0
            sw_sum, sw_w = 0.0, 0.0
            for tr in trades:
                try:
                    t0 = float(tr["timestamp"])
                    pr = float(tr["price"])
                    sz = float(tr["size"])
                    side = str(tr.get("side") or "").upper()
                    tid = str(tr.get("token_id") or "")
                    if sz <= 0 or side not in ("BUY", "SELL"):
                        continue
                    if tid == yes_tid:
                        p0 = pr
                        # Taker BUY YES => maker SHORT YES (-1); Taker SELL YES => maker LONG YES (+1)
                        sign_maker = -1.0 if side == "BUY" else 1.0
                    elif tid == no_tid:
                        p0 = 1.0 - pr
                        # Taker BUY NO => maker sold NO = LONG YES (+1); Taker SELL NO => SHORT YES (-1)
                        sign_maker = 1.0 if side == "BUY" else -1.0
                    else:
                        continue
                except Exception:
                    continue
                target = t0 + h
                idx = np.searchsorted(h_ts, target, side="left")
                if idx >= len(h_ts):
                    continue
                if (h_ts[idx] - target) > 3600:  # within 1h of target grid point
                    continue
                p_fut = h_pr[idx]
                # Polymarket maker fee = 0 (takerOnly: true)
                net_pnl = sign_maker * (p_fut - p0)
                uw_sum += net_pnl
                uw_n += 1.0
                sw_sum += net_pnl * sz
                sw_w += sz
            if uw_n > 0:
                for key in (tier, "ALL"):
                    by_tier[key][h]["uw"].append((uw_sum, uw_n))
                    by_tier[key][h]["sw"].append((sw_sum, sw_w))
                    by_tier[key][h]["n_trades"] += int(uw_n)
                    by_tier[key][h]["n_mkts"] += 1

    out = {}
    for tier, hmap in by_tier.items():
        out[tier] = {}
        for h, d in hmap.items():
            uw_pt, uw_lo, uw_hi = cluster_bootstrap_ci(d["uw"])
            sw_pt, sw_lo, sw_hi = cluster_bootstrap_ci(d["sw"])
            out[tier][f"{h//3600}h"] = {
                "n_mkts": d["n_mkts"], "n_trades": d["n_trades"],
                "uw_net_cents": round(uw_pt * 100, 3) if uw_pt is not None else None,
                "uw_ci95_cents": [round(uw_lo * 100, 3), round(uw_hi * 100, 3)] if uw_lo is not None else None,
                "sw_net_cents": round(sw_pt * 100, 3) if sw_pt is not None else None,
                "sw_ci95_cents": [round(sw_lo * 100, 3), round(sw_hi * 100, 3)] if sw_lo is not None else None,
            }
    return out


def main():
    t_start = time.time()
    print(f"=== Kalshi vs Polymarket Live Books & Maker Economics Falsification ===")
    print(f"Started UTC: {datetime.now(timezone.utc).isoformat()}")

    # Load catalogs
    km = json.loads(gzip.open(DATA_DIR / "catalog_kalshi.json.gz", "rt").read())
    pm = json.loads(gzip.open(DATA_DIR / "catalog_poly.json.gz", "rt").read())
    kby = {m["ticker"]: m for m in km}
    pby = {p["id"]: p for p in pm}

    # Fetch live Polymarket fee schedules & token_ids for the 28 verified pairs
    print(f"\n[1/5] Fetching Polymarket live fee schedules for {len(VERIFIED_PAIRS)} verified pairs...")
    pair_meta = []
    for fam, ktk, pid, label, exp_date in VERIFIED_PAIRS:
        g = poly_get(f"{BASE_GAMMA}/markets/{pid}")
        if not g:
            print(f"  WARN: could not fetch Polymarket {pid}")
            continue
        tids = json.loads(g["clobTokenIds"]) if isinstance(g.get("clobTokenIds"), str) else g.get("clobTokenIds")
        outs = json.loads(g["outcomes"]) if isinstance(g.get("outcomes"), str) else g.get("outcomes")
        assert outs[0].lower() == "yes" and outs[1].lower() == "no", f"Unexpected outcomes {outs} for {pid}"
        fs = g.get("feeSchedule") or {}
        fee_info = {
            "enabled": bool(g.get("feesEnabled")),
            "feeType": g.get("feeType"),
            "rate": float(fs.get("rate") or 0.0),
            "exponent": float(fs.get("exponent") or 1.0),
            "takerOnly": bool(fs.get("takerOnly", True)),
        }
        pair_meta.append({
            "family": fam, "k_ticker": ktk, "p_id": pid, "label": label, "exp_date": exp_date,
            "p_yes_tid": tids[0], "p_no_tid": tids[1], "p_fee": fee_info,
            "k_title": (kby.get(ktk) or {}).get("title", ""),
            "p_question": g.get("question", ""),
        })
    print(f"  Verified pair metadata loaded: {len(pair_meta)} pairs")

    def take_cross_venue_snapshot(snap_idx):
        ts0 = time.time()
        print(f"\n[Snapshot {snap_idx}] Pulling live L2 books for {len(pair_meta)} pairs...")
        rows = []
        for pm_item in pair_meta:
            k_raw = kalshi_get(f"/markets/{pm_item['k_ticker']}/orderbook")
            p_yes_raw = poly_get(f"{BASE_CLOB}/book", {"token_id": pm_item["p_yes_tid"]})
            p_no_raw = poly_get(f"{BASE_CLOB}/book", {"token_id": pm_item["p_no_tid"]})
            k_ob = parse_kalshi_ob(k_raw)
            py_ob = parse_poly_book(p_yes_raw)
            pn_ob = parse_poly_book(p_no_raw)
            arb = evaluate_pair_arb(k_ob, py_ob, pn_ob, pm_item["p_fee"], pm_item["exp_date"])
            rows.append({
                "snap_idx": snap_idx,
                "ts": time.time(),
                "family": pm_item["family"],
                "k_ticker": pm_item["k_ticker"],
                "p_id": pm_item["p_id"],
                "label": pm_item["label"],
                "p_fee": pm_item["p_fee"],
                "k_ob": k_ob,
                "p_yes_ob": py_ob,
                "p_no_ob": pn_ob,
                "arb": arb,
            })
        print(f"  Snapshot {snap_idx} done in {time.time() - ts0:.1f}s")
        return rows

    # Snapshot 0
    t_snap0 = time.time()
    snap0 = take_cross_venue_snapshot(0)

    # Interleave Part 2 Polymarket pulls between Snapshot 0 and Snapshot 1 (0 Kalshi calls!)
    k_sample, p_sample = select_stratified_nonsports(km, pm)
    print(f"\n[2/5] Part 2 stratified non-sports sample: Kalshi={len(k_sample)}, Polymarket={len(p_sample)}")
    print("  Pulling Polymarket live books, v2 trades, and 7d 5m price histories during snapshot spacing...")
    now_sec = int(time.time())
    poly_maker_records = []
    for tier, p in p_sample:
        yes_tid = p["token_ids"][0]
        book = parse_poly_book(poly_get(f"{BASE_CLOB}/book", {"token_id": yes_tid}))
        tr_raw = poly_get(f"{BASE_DATA}/v2/trades", {"condition_id": p["condition_id"], "limit": 100})
        ph_raw = poly_get(f"{BASE_DATA}/v2/prices-history", {
            "token_id": yes_tid, "start": now_sec - 7 * 86400, "end": now_sec
        })
        poly_maker_records.append({
            "tier": tier, "id": p["id"], "condition_id": p["condition_id"],
            "question": p["question"], "vol24": p["vol24"], "liq": p["liq"],
            "token_ids": p["token_ids"], "snap_ts": time.time(),
            "ob": book,
            "trades": (tr_raw or {}).get("data") or [],
            "price_history": (ph_raw or {}).get("data") or [],
        })
    print(f"  Polymarket Part 2 pulls done ({len(poly_maker_records)} markets)")

    # Ensure >= 150s spacing between Snapshot 0 and Snapshot 1
    wait1 = 150.0 - (time.time() - t_snap0)
    if wait1 > 0:
        print(f"  Waiting {wait1:.1f}s before Snapshot 1...")
        time.sleep(wait1)

    t_snap1 = time.time()
    snap1 = take_cross_venue_snapshot(1)

    # Interleave Part 2 Kalshi books + trades between Snapshot 1 and Snapshot 2
    print(f"\n[3/5] Pulling Kalshi Part 2 live books & recent trades for {len(k_sample)} non-sports markets...")
    kalshi_maker_records = []
    for tier, m in k_sample:
        ob = parse_kalshi_ob(kalshi_get(f"/markets/{m['ticker']}/orderbook"))
        tr_raw = kalshi_get("/markets/trades", {"ticker": m["ticker"], "limit": 100})
        kalshi_maker_records.append({
            "tier": tier, "ticker": m["ticker"], "category": m["category"],
            "title": m["title"], "vol24": m["vol24"], "oi": m["oi"],
            "snap_ts": time.time(),
            "ob": ob,
            "trades": (tr_raw or {}).get("trades") or [],
        })
    print(f"  Kalshi Part 2 pulls done ({len(kalshi_maker_records)} markets)")

    # Ensure >= 150s spacing between Snapshot 1 and Snapshot 2
    wait2 = 150.0 - (time.time() - t_snap1)
    if wait2 > 0:
        print(f"  Waiting {wait2:.1f}s before Snapshot 2...")
        time.sleep(wait2)

    snap2 = take_cross_venue_snapshot(2)

    # Save raw compact gzipped snapshots and maker data
    all_snaps = [snap0, snap1, snap2]
    with gzip.open(DATA_DIR / "cross_venue_snapshots.json.gz", "wt") as f:
        json.dump({"pair_meta": pair_meta, "rejected": REJECTED_CANDIDATES, "snapshots": all_snaps}, f)
    with gzip.open(DATA_DIR / "maker_sample_books_trades.json.gz", "wt") as f:
        json.dump({"kalshi": kalshi_maker_records, "poly": poly_maker_records}, f)

    # -----------------------------------------------------------------------
    # [4/5] Analyze Part 1: Cross-venue arb & persistence across 3 snapshots
    # -----------------------------------------------------------------------
    print("\n[4/5] Analyzing Part 1 (Cross-Venue Arb) and Part 2 (Passive Maker Economics)...")
    pair_summary = []
    for idx_p, pm_item in enumerate(pair_meta):
        s_rows = [s[idx_p] for s in all_snaps]
        gross_vals = [r["arb"]["best_gross"] for r in s_rows if r["arb"]["best_gross"] is not None]
        net_tt_vals = [r["arb"]["best_net_tt"] for r in s_rows if r["arb"]["best_net_tt"] is not None]
        net_mm_vals = [r["arb"]["best_net_mm"] for r in s_rows if r["arb"]["best_net_mm"] is not None]
        net_rf_vals = [r["arb"]["best_net_tt_after_rf"] for r in s_rows if r["arb"]["best_net_tt_after_rf"] is not None]
        cap_vals = [r["arb"]["best_cap_usd"] for r in s_rows if r["arb"]["best_cap_usd"] is not None]
        md_vals = [r["arb"]["mid_diff_k_minus_p"] for r in s_rows if r["arb"]["mid_diff_k_minus_p"] is not None]
        pair_summary.append({
            "family": pm_item["family"],
            "k_ticker": pm_item["k_ticker"],
            "p_id": pm_item["p_id"],
            "label": pm_item["label"],
            "exp_date": pm_item["exp_date"],
            "years": s_rows[0]["arb"]["years_to_expiry"],
            "p_fee_rate": pm_item["p_fee"]["rate"] if pm_item["p_fee"]["enabled"] else 0.0,
            "k_bid_ask_s0": [s_rows[0]["k_ob"]["yes_bid"], s_rows[0]["k_ob"]["yes_ask"]],
            "p_bid_ask_s0": [s_rows[0]["p_yes_ob"]["bid"], s_rows[0]["p_yes_ob"]["ask"]],
            "mid_diffs": md_vals,
            "mean_abs_mid_diff_c": round(float(np.mean(np.abs(md_vals))) * 100, 2) if md_vals else None,
            "max_gross_c": round(max(gross_vals) * 100, 2) if gross_vals else None,
            "mean_gross_c": round(float(np.mean(gross_vals)) * 100, 2) if gross_vals else None,
            "max_net_tt_c": round(max(net_tt_vals) * 100, 2) if net_tt_vals else None,
            "mean_net_tt_c": round(float(np.mean(net_tt_vals)) * 100, 2) if net_tt_vals else None,
            "max_net_mm_c": round(max(net_mm_vals) * 100, 2) if net_mm_vals else None,
            "max_net_tt_after_rf_c": round(max(net_rf_vals) * 100, 2) if net_rf_vals else None,
            "mean_cap_usd": round(float(np.mean(cap_vals)), 2) if cap_vals else 0.0,
            "n_pos_gross": sum(1 for x in gross_vals if x > 0),
            "n_pos_net_tt": sum(1 for x in net_tt_vals if x > 0),
            "n_pos_net_rf": sum(1 for x in net_rf_vals if x > 0),
            "n_gt2c_mid": sum(1 for x in md_vals if abs(x) >= 0.02),
        })

    # Snapshot-to-snapshot mean reversion check on |mid_diff| >= 2c
    gt2c_pairs = [p for p in pair_summary if p["n_gt2c_mid"] > 0]
    snap_changes = []
    for p in gt2c_pairs:
        mds = p["mid_diffs"]
        if len(mds) >= 2:
            snap_changes.append(round((abs(mds[-1]) - abs(mds[0])) * 100, 3))

    # -----------------------------------------------------------------------
    # [5/5] Analyze Part 2: Top-of-book spreads + Adverse selection
    # -----------------------------------------------------------------------
    def summarize_books(recs, venue):
        out = {}
        for tier in ("Thin", "Medium", "Liquid", "ALL"):
            sub = recs if tier == "ALL" else [r for r in recs if r["tier"] == tier]
            spreads, halfs, fees, net_halfs, bid_usd, ask_usd = [], [], [], [], [], []
            for r in sub:
                ob = r["ob"]
                if venue == "kalshi":
                    bb, ba, bsz, asz = ob["yes_bid"], ob["yes_ask"], ob["yes_bid_sz"], ob["yes_ask_sz"]
                else:
                    bb, ba, bsz, asz = ob["bid"], ob["ask"], ob["bid_sz"], ob["ask_sz"]
                if bb is None or ba is None or ba <= bb:
                    continue
                sp = ba - bb
                mid = 0.5 * (bb + ba)
                hf = 0.5 * sp
                mf = kalshi_maker_fee(mid) if venue == "kalshi" else 0.0
                spreads.append(sp * 100)
                halfs.append(hf * 100)
                fees.append(mf * 100)
                net_halfs.append((hf - mf) * 100)
                bid_usd.append(bsz * bb)
                ask_usd.append(asz * ba)
            out[tier] = {
                "n": len(spreads),
                "median_spread_c": round(float(np.median(spreads)), 2) if spreads else None,
                "mean_spread_c": round(float(np.mean(spreads)), 2) if spreads else None,
                "median_half_spread_c": round(float(np.median(halfs)), 2) if halfs else None,
                "median_maker_fee_c": round(float(np.median(fees)), 3) if fees else None,
                "median_net_half_before_as_c": round(float(np.median(net_halfs)), 2) if net_halfs else None,
                "median_best_bid_usd": round(float(np.median(bid_usd)), 1) if bid_usd else None,
                "median_best_ask_usd": round(float(np.median(ask_usd)), 1) if ask_usd else None,
            }
        return out

    k_book_stats = summarize_books(kalshi_maker_records, "kalshi")
    p_book_stats = summarize_books(poly_maker_records, "poly")
    k_as_stats = analyze_kalshi_adverse_selection(kalshi_maker_records)
    p_as_stats = analyze_poly_adverse_selection(poly_maker_records)

    # Disk usage check
    disk_bytes = sum(f.stat().st_size for f in DATA_DIR.glob("*") if f.is_file())

    results = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t_start, 1),
        "api_stats": STATS,
        "disk_bytes": disk_bytes,
        "snapshot_times_utc": [
            datetime.fromtimestamp(s[0]["ts"], timezone.utc).isoformat() for s in all_snaps
        ],
        "part1_pairs": pair_summary,
        "part1_rejected": REJECTED_CANDIDATES,
        "part1_gt2c_changes_c": snap_changes,
        "part2_kalshi_books": k_book_stats,
        "part2_poly_books": p_book_stats,
        "part2_kalshi_adverse_selection": k_as_stats,
        "part2_poly_adverse_selection": p_as_stats,
    }
    (DATA_DIR / "results.json").write_text(json.dumps(results, indent=2))

    # Print crisp summary to stdout
    print("\n================ PART 1: CROSS-VENUE LIVE ORDERBOOKS ================")
    print(f"Pairs audited & live-scanned: {len(pair_summary)} x 3 snapshots = {len(pair_summary)*3} pair-snapshots")
    print(f"Snapshot times (UTC): {results['snapshot_times_utc']}")
    n_tot = len(pair_summary) * 3
    n_pos_gross = sum(p["n_pos_gross"] for p in pair_summary)
    n_pos_tt = sum(p["n_pos_net_tt"] for p in pair_summary)
    n_pos_rf = sum(p["n_pos_net_rf"] for p in pair_summary)
    print(f"Gross arb > 0: {n_pos_gross}/{n_tot} | Net taker-taker > 0: {n_pos_tt}/{n_tot} | Net after 4% RF lockup > 0: {n_pos_rf}/{n_tot}")
    print(f"Pairs with |mid_diff| >= 2c in any snapshot: {len(gt2c_pairs)}/{len(pair_summary)} | S0->S2 |diff| changes (c): {snap_changes}")
    print("\nTop pairs by max_gross_c:")
    for p in sorted(pair_summary, key=lambda x: (x["max_gross_c"] if x["max_gross_c"] is not None else -999), reverse=True)[:15]:
        print(f"  {p['label']:34s} | yrs={p['years']:.2f} | K={p['k_bid_ask_s0']} P={p['p_bid_ask_s0']} | "
              f"gross={p['max_gross_c']:+.2f}c | netTT={p['max_net_tt_c']:+.2f}c | netRF={p['max_net_tt_after_rf_c']:+.2f}c | "
              f"netMM={p['max_net_mm_c']:+.2f}c | cap=${p['mean_cap_usd']:.0f}")

    print("\n================ PART 2: PASSIVE MAKER SPREADS & ADVERSE SELECTION ================")
    print("Kalshi non-sports live books:")
    for t in ("Thin", "Medium", "Liquid", "ALL"):
        print(f"  {t:7s}: {k_book_stats[t]}")
    print("Polymarket non-sports live books:")
    for t in ("Thin", "Medium", "Liquid", "ALL"):
        print(f"  {t:7s}: {p_book_stats[t]}")
    print("\nKalshi realized maker PnL (cents/contract, net of maker fee):")
    for t in ("Thin", "Medium", "Liquid", "ALL"):
        print(f"  {t:7s}: {k_as_stats[t]}")
    print("\nPolymarket realized maker PnL (cents/contract, 0 maker fee):")
    for t in ("Thin", "Medium", "Liquid", "ALL"):
        print(f"  {t:7s}: {p_as_stats[t]}")

    print(f"\nAPI stats: {STATS} | Disk data/spl146/: {disk_bytes/1024:.1f} KB | Elapsed: {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()

