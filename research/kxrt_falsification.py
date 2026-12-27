#!/usr/bin/env python3
"""
KXRT (Rotten Tomatoes) 0c-Maker Series Falsification Suite.

Evaluates:
1. Universe, settlement rule integrity, and contract volume across all settled & open KXRT markets.
2. Primary unbiased full-ladder evaluation (257 markets, 14 live-tier movies, 69.2M contracts):
   calibration, favorite-longshot bias, taker EV net of 0.07*p*(1-p), and passive 0c-maker EV
   (naive vs adverse-selection-discounted touch & strict-cross fills + post-fill markouts)
   with event-clustered bootstrap 95% CIs.
3. Full-year breadth check (98 near-strike markets across all 88 historical movies, Jan-Nov 2026):
   explicitly audits exact-tie selection bias and reports y-invariant two-sided maker markout
   and adverse selection.
4. Historical public Tomatometer lead-lag test using 97 Wayback Machine timestamped RT snapshots
   aligned to Kalshi 1-hour candlesticks across 7 live-tier settled movies.
5. Live open Dec 28, 2026 (T-~20h) comparison: live public RT score + review count vs live Kalshi.

Uses cached $0 public data under data/spl91/. Zero live capital, zero paid APIs.
"""

import json
import os
import re
from collections import defaultdict
from datetime import datetime

import numpy as np

REPO = "/Users/tofuinparis/Projects/sports"
DATA_DIR = os.path.join(REPO, "data", "spl91")
RNG = np.random.default_rng(42)


def to_ts(iso_s):
    return int(datetime.fromisoformat(iso_s.replace("Z", "+00:00")).timestamp())


def fnum(val):
    if val is None or val == "":
        return None
    try:
        return float(val)
    except Exception:
        return None


def parse_exp_val(val):
    if val is None:
        return None
    s = str(val).strip()
    if s.endswith("%"):
        s = s[:-1].strip()
    if s.isdigit():
        return int(s)
    return None


def parse_candle(c):
    """Normalize both live-tier (*_dollars) and historical-tier candlestick schemas."""
    ts = int(c["end_period_ts"])
    yb = c.get("yes_bid") or {}
    ya = c.get("yes_ask") or {}
    pr = c.get("price") or {}

    def pick(d, k):
        v = d.get(f"{k}_dollars")
        if v is None:
            v = d.get(k)
        return fnum(v)

    bid_c = pick(yb, "close")
    bid_h = pick(yb, "high")
    bid_l = pick(yb, "low")
    ask_c = pick(ya, "close")
    ask_h = pick(ya, "high")
    ask_l = pick(ya, "low")
    px_c = pick(pr, "close")
    px_h = pick(pr, "high")
    px_l = pick(pr, "low")
    px_prev = pick(pr, "previous")
    vol = fnum(c.get("volume_fp") if c.get("volume_fp") is not None else c.get("volume")) or 0.0

    mid = None
    if bid_c is not None and ask_c is not None:
        mid = 0.5 * (bid_c + ask_c)
    elif px_c is not None:
        mid = px_c
    elif px_prev is not None:
        mid = px_prev

    return {
        "ts": ts,
        "bid_c": bid_c,
        "bid_h": bid_h,
        "bid_l": bid_l,
        "ask_c": ask_c,
        "ask_h": ask_h,
        "ask_l": ask_l,
        "px_c": px_c,
        "px_h": px_h,
        "px_l": px_l,
        "px_prev": px_prev,
        "mid": mid,
        "vol": vol,
    }


def taker_fee(p):
    return 0.07 * p * (1.0 - p)


def cluster_bootstrap_ci(rows, val_fn, n_boot=2000, alpha=0.05):
    """Event-clustered bootstrap 95% CI (resamples movies/events with replacement)."""
    if not rows:
        return (float("nan"), float("nan"), float("nan"))
    by_ev = defaultdict(list)
    for r in rows:
        by_ev[r["event"]].append(val_fn(r))
    evs = list(by_ev.keys())
    n_ev = len(evs)
    all_vals = [v for vs in by_ev.values() for v in vs]
    point = float(np.mean(all_vals))
    if n_ev < 2:
        return (point, float("nan"), float("nan"))
    ev_sums = np.array([sum(by_ev[e]) for e in evs], dtype=float)
    ev_cnts = np.array([len(by_ev[e]) for e in evs], dtype=float)
    idx = RNG.integers(0, n_ev, size=(n_boot, n_ev))
    boot_means = ev_sums[idx].sum(axis=1) / ev_cnts[idx].sum(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return (point, lo, hi)


def load_universe():
    live = json.load(open(os.path.join(DATA_DIR, "live_markets.json")))
    hist = json.load(open(os.path.join(DATA_DIR, "hist_markets.json")))
    all_m = {}
    for m in hist:
        m["_tier"] = "historical"
        all_m[m["ticker"]] = m
    for m in live:
        m["_tier"] = "live"
        all_m[m["ticker"]] = m

    live_c = json.load(open(os.path.join(DATA_DIR, "live_settled_candles_60m.json")))
    hist_c = json.load(open(os.path.join(DATA_DIR, "hist_settled_candles_60m.json")))
    candles = {}
    for tk, cs in hist_c.items():
        candles[tk] = sorted([parse_candle(c) for c in cs], key=lambda x: x["ts"])
    for tk, cs in live_c.items():
        candles[tk] = sorted([parse_candle(c) for c in cs], key=lambda x: x["ts"])
    return all_m, candles


def candle_at_or_before(cs, target_ts, max_stale_sec=14400):
    best = None
    for c in cs:
        if c["ts"] <= target_ts:
            best = c
        else:
            break
    if best is None or (target_ts - best["ts"]) > max_stale_sec:
        return None
    return best


def implied_score_from_ladder(ladder_points):
    """Linearly interpolate strike where P(score > K) == 0.50."""
    pts = sorted([(k, p) for k, p in ladder_points if p is not None], key=lambda x: x[0])
    if len(pts) < 2:
        return None
    for i in range(len(pts) - 1):
        k1, p1 = pts[i]
        k2, p2 = pts[i + 1]
        if p1 >= 0.5 >= p2 and p1 != p2:
            frac = (p1 - 0.5) / (p1 - p2)
            return k1 + frac * (k2 - k1)
    k_best, p_best = min(pts, key=lambda x: abs(x[1] - 0.5))
    if 0.15 <= p_best <= 0.85:
        return k_best
    return None


def run_maker_sim(mkts, candles, label_prefix):
    """Simulate 6h resting 0c-maker quotes across T-72h..T-2h on contested quotes (0.05..0.95)."""
    print(f"\n--- Passive 0c-Maker Adverse-Selection Sim: {label_prefix} ---")
    for mode in ["touch", "strict_cross"]:
        yes_all, yes_f, no_all, no_f = [], [], [], []
        both_all, both_f = [], []
        for m in mkts:
            ev = m["event_ticker"]
            y = 1.0 if m["result"] == "yes" else 0.0
            t_close = to_ts(m["close_time"])
            cs = candles[m["ticker"]]
            n_c = len(cs)
            for i, c in enumerate(cs):
                hrs = (t_close - c["ts"]) / 3600.0
                if not (2.0 <= hrs <= 72.0):
                    continue
                if c["mid"] is None or c["bid_c"] is None or c["ask_c"] is None:
                    continue
                if not (0.05 <= c["mid"] <= 0.95):
                    continue
                spr = c["ask_c"] - c["bid_c"]
                if spr < 0.009 or spr > 0.25:
                    continue
                qb, qa = c["bid_c"], c["ask_c"]
                yes_all.append({"event": ev, "pnl": y - qb})
                no_all.append({"event": ev, "pnl": qa - y})
                both_all.append({"event": ev, "pnl": 0.5 * ((y - qb) + (qa - y))})

                yf = nf = None
                for j in range(i + 1, n_c):
                    if (cs[j]["ts"] - c["ts"]) / 3600.0 > 6.0:
                        break
                    cj = cs[j]
                    if yf is None:
                        ls = [v for v in (cj["px_l"], cj["ask_l"]) if v is not None]
                        if ls and ((min(ls) <= qb + 1e-9) if mode == "touch" else (min(ls) < qb - 1e-9)):
                            yf = j
                    if nf is None:
                        hs = [v for v in (cj["px_h"], cj["bid_h"]) if v is not None]
                        if hs and ((max(hs) >= qa - 1e-9) if mode == "touch" else (max(hs) > qa + 1e-9)):
                            nf = j

                def mk(fi, ha, side):
                    tgt = cs[fi]["ts"] + ha * 3600
                    for k in range(fi + 1, n_c):
                        if cs[k]["ts"] >= tgt:
                            if cs[k]["ts"] - tgt <= 7200 and cs[k]["mid"] is not None:
                                return (cs[k]["mid"] - qb) if side == "yb" else (qa - cs[k]["mid"])
                            break
                    return None

                if yf is not None:
                    rec = {"event": ev, "pnl": y - qb, "m1": mk(yf, 1, "yb"), "m6": mk(yf, 6, "yb"), "m24": mk(yf, 24, "yb")}
                    yes_f.append(rec)
                    both_f.append(rec)
                if nf is not None:
                    rec = {"event": ev, "pnl": qa - y, "m1": mk(nf, 1, "ya"), "m6": mk(nf, 6, "ya"), "m24": mk(nf, 24, "ya")}
                    no_f.append(rec)
                    both_f.append(rec)

        for lbl, al, fl in [("YES_bid", yes_all, yes_f), ("NO_bid(YES_ask)", no_all, no_f), ("2-SIDED_POOLED", both_all, both_f)]:
            nm, _, _ = cluster_bootstrap_ci(al, lambda r: r["pnl"])
            rm, rl, rh = cluster_bootstrap_ci(fl, lambda r: r["pnl"])
            m1_vals = [r["m1"] for r in fl if r["m1"] is not None]
            m6_vals = [r["m6"] for r in fl if r["m6"] is not None]
            m24_vals = [r["m24"] for r in fl if r["m24"] is not None]
            m1 = float(np.mean(m1_vals)) * 100 if m1_vals else float("nan")
            m6 = float(np.mean(m6_vals)) * 100 if m6_vals else float("nan")
            m24 = float(np.mean(m24_vals)) * 100 if m24_vals else float("nan")
            fr = (len(fl) / (2 * len(al) if lbl == "2-SIDED_POOLED" else len(al))) if al else 0.0
            print(
                f"  [{mode:12s}] {lbl:15s} | fills={len(fl):5d} ({fr*100:4.1f}%) | "
                f"Naive={nm*100:+.2f}c -> Filled={rm*100:+.2f}c [{rl*100:+.2f},{rh*100:+.2f}] | "
                f"AdvSel={(rm-nm)*100:+.2f}c | Mkt +1h={m1:+.2f}c, +6h={m6:+.2f}c, +24h={m24:+.2f}c"
            )


def main():
    all_m, candles = load_universe()
    settled = [m for m in all_m.values() if m.get("result") in ("yes", "no")]
    open_m = [m for m in all_m.values() if m.get("status") in ("open", "active")]

    close_times = sorted(m["close_time"] for m in settled if m.get("close_time"))
    tot_vol = sum(fnum(m.get("volume_fp") or m.get("volume")) or 0.0 for m in settled)
    live_settled = [m for m in settled if m["_tier"] == "live"]
    hist_settled = [m for m in settled if m["_tier"] == "historical"]
    live_vol = sum(fnum(m.get("volume_fp") or m.get("volume")) or 0.0 for m in live_settled)

    num_checked = num_ok = 0
    non_num = 0
    for m in settled:
        ev_v = parse_exp_val(m.get("expiration_value"))
        fs = fnum(m.get("floor_strike"))
        if ev_v is not None and fs is not None:
            num_checked += 1
            if m["result"] == ("yes" if ev_v > fs else "no"):
                num_ok += 1
        else:
            non_num += 1

    print("=== 1. UNIVERSE & SETTLEMENT RULE AUDIT ===")
    print(f"Settled movies: {len(set(m['event_ticker'] for m in settled))} | Settled markets: {len(settled)} | Total volume: {tot_vol:,.0f} contracts")
    print(f"  Live tier (Nov 9-Dec 21, 2026): 14 movies, {len(live_settled)} markets (full ladders), {live_vol:,.0f} contracts ({live_vol/tot_vol*100:.1f}% of lifetime volume)")
    print(f"  Historical tier (Jan 26-Nov 2, 2026): 88 movies, {len(hist_settled)} markets, {tot_vol-live_vol:,.0f} contracts")
    print(f"Date range (close_time): {close_times[0]} to {close_times[-1]}")
    print(f"Rule check (result=='yes' iff int(expiration_value) > floor_strike): {num_ok}/{num_checked} exact matches ({non_num} legacy non-numeric strings)")
    print(f"Open events: {len(set(m['event_ticker'] for m in open_m))} ({len(open_m)} markets; 4 movies settling Mon Dec 28, 2026 10:00 AM ET)")

    cov_live = [m for m in live_settled if m["ticker"] in candles and candles[m["ticker"]]]
    cov_hist = [m for m in hist_settled if m["ticker"] in candles and candles[m["ticker"]]]
    print(f"Candlestick dataset: {len(cov_live)+len(cov_hist)} markets across 102/102 movies (unbiased live full-ladder={len(cov_live)}, stratified hist near-strike={len(cov_hist)})")

    # 2. PRIMARY UNBIASED FULL-LADDER EVALUATION (Live tier: 257 markets, 14 movies)
    print("\n=== 2. PRIMARY UNBIASED FULL-LADDER EVALUATION (257 MKTS, 14 MOVIES, 69.2M CONTRACTS) ===")
    windows = [72, 24, 6, 1]
    live_win_rows = {}
    for h in windows:
        rows = []
        for m in cov_live:
            t_close = to_ts(m["close_time"])
            c = candle_at_or_before(candles[m["ticker"]], t_close - h * 3600, max_stale_sec=6 * 3600)
            if c is None or c["mid"] is None or c["bid_c"] is None or c["ask_c"] is None:
                continue
            if c["ask_c"] - c["bid_c"] >= 0.90:
                continue
            y = 1.0 if m["result"] == "yes" else 0.0
            p, bid, ask = c["mid"], c["bid_c"], c["ask_c"]
            no_ask = 1.0 - bid
            rows.append({
                "event": m["event_ticker"], "y": y, "mid": p, "bid": bid, "ask": ask, "spread": ask - bid,
                "brier": (y - p) ** 2, "err": y - p,
                "yt": (y - ask - taker_fee(ask)) if 0.01 <= ask <= 0.99 else None,
                "nt": ((1.0 - y) - no_ask - taker_fee(no_ask)) if 0.01 <= no_ask <= 0.99 else None,
            })
        live_win_rows[h] = rows
        b_m, b_lo, b_hi = cluster_bootstrap_ci(rows, lambda r: r["brier"])
        e_m, e_lo, e_hi = cluster_bootstrap_ci(rows, lambda r: r["err"])
        cont = [r for r in rows if 0.05 <= r["mid"] <= 0.95]
        yt_m, yt_lo, yt_hi = cluster_bootstrap_ci([r for r in cont if r["yt"] is not None], lambda r: r["yt"])
        nt_m, nt_lo, nt_hi = cluster_bootstrap_ci([r for r in cont if r["nt"] is not None], lambda r: r["nt"])
        med_spr = float(np.median([r["spread"] for r in cont])) * 100 if cont else float("nan")
        print(
            f"T-{h:2d}h | All N={len(rows):3d} | Brier={b_m:.4f} [{b_lo:.4f},{b_hi:.4f}] | "
            f"Bias(y-p)={e_m:+.4f} [{e_lo:+.4f},{e_hi:+.4f}] | "
            f"Contested(N={len(cont):2d}, med_spr={med_spr:.1f}c): "
            f"YES_tkr={yt_m*100:+.2f}c [{yt_lo*100:+.2f},{yt_hi*100:+.2f}] | "
            f"NO_tkr={nt_m*100:+.2f}c [{nt_lo*100:+.2f},{nt_hi*100:+.2f}]"
        )

    # Favorite-longshot bias buckets at T-72h and T-24h on unbiased full-ladder live tier
    buckets = [(0.00, 0.10), (0.10, 0.30), (0.30, 0.70), (0.70, 0.90), (0.90, 1.01)]
    for h in [72, 24]:
        print(f"\n--- Unbiased Live-Tier Calibration Buckets at T-{h}h ---")
        for lo_b, hi_b in buckets:
            sub = [r for r in live_win_rows[h] if lo_b <= r["mid"] < hi_b]
            if not sub:
                continue
            p_bar = float(np.mean([r["mid"] for r in sub]))
            y_bar = float(np.mean([r["y"] for r in sub]))
            d_m, d_lo, d_hi = cluster_bootstrap_ci(sub, lambda r: r["y"] - r["mid"])
            yt_sub = [r for r in sub if r["yt"] is not None]
            nt_sub = [r for r in sub if r["nt"] is not None]
            yt_m = float(np.mean([r["yt"] for r in yt_sub])) * 100 if yt_sub else float("nan")
            nt_m = float(np.mean([r["nt"] for r in nt_sub])) * 100 if nt_sub else float("nan")
            print(
                f"  [{lo_b:.2f},{min(hi_b,1.0):.2f}) | N={len(sub):3d} ({len(set(r['event'] for r in sub)):2d} evs) | "
                f"mean_p={p_bar:.3f} | win={y_bar:.3f} | y-p={d_m:+.3f} [{d_lo:+.3f},{d_hi:+.3f}] | "
                f"YES_tkr={yt_m:+.2f}c | NO_tkr={nt_m:+.2f}c"
            )

    # Naive snapshot maker EV on unbiased live tier
    print("\n--- Naive Snapshot 0c-Maker EV (Unbiased Live Tier, Contested 0.05..0.95) ---")
    for h in windows:
        sub = [r for r in live_win_rows[h] if 0.05 <= r["mid"] <= 0.95 and 0.01 <= r["bid"] < r["ask"] <= 0.99]
        yb_m, yb_lo, yb_hi = cluster_bootstrap_ci(sub, lambda r: r["y"] - r["bid"])
        ya_m, ya_lo, ya_hi = cluster_bootstrap_ci(sub, lambda r: r["ask"] - r["y"])
        hspr = float(np.mean([r["spread"] for r in sub])) * 50 if sub else float("nan")
        print(f"  T-{h:2d}h | N={len(sub):2d} | YES_bid_naive={yb_m*100:+.2f}c [{yb_lo*100:+.2f},{yb_hi*100:+.2f}] | NO_bid_naive={ya_m*100:+.2f}c [{ya_lo*100:+.2f},{ya_hi*100:+.2f}] | 2-sided_naive={hspr:+.2f}c")

    # 3. Passive 0c-Maker Adverse-Selection Sim (Unbiased Live Tier + Full-Year Historical Breadth)
    print("\n=== 3. PASSIVE 0c-MAKER ADVERSE-SELECTION & MARKOUT SIMULATION ===")
    run_maker_sim(cov_live, candles, "UNBIASED LIVE FULL-LADDER (257 mkts, 14 movies)")
    run_maker_sim(cov_hist, candles, "HISTORICAL NEAR-STRIKE BREADTH (98 mkts, 88 movies; note 43/98 exact-tie directional skew -> use 2-SIDED_POOLED & markouts)")

    # 4. Historical Public Tomatometer Lead-Lag Test (Wayback Machine vs Kalshi Candles)
    print("\n=== 4. HISTORICAL PUBLIC TOMATOMETER LEAD-LAG TEST (WAYBACK VS KALSHI) ===")
    wb = json.load(open(os.path.join(DATA_DIR, "wayback_rt_trajectories.json")))
    by_ev_mkts = defaultdict(list)
    for m in cov_live:
        by_ev_mkts[m["event_ticker"]].append(m)

    gap_rows = []
    lead_lag_changes = []
    for ev, info in wb.items():
        snaps = [s for s in info.get("snaps", []) if s["hours_to_close"] >= 0.5]
        if not snaps:
            continue
        ms = by_ev_mkts.get(ev, [])
        if not ms:
            continue
        settled_score = parse_exp_val(ms[0]["expiration_value"])
        snaps.sort(key=lambda s: s["utc_ts"])
        ev_pts = []
        for s in snaps:
            t = s["utc_ts"]
            def k_score_at(ts_q):
                pts = []
                for m in ms:
                    c = candle_at_or_before(candles[m["ticker"]], ts_q, max_stale_sec=3 * 3600)
                    if c is not None and c["mid"] is not None:
                        pts.append((float(m["floor_strike"]), c["mid"]))
                return implied_score_from_ladder(pts)
            ks_0 = k_score_at(t)
            ks_p2 = k_score_at(t + 2 * 3600)
            ks_p6 = k_score_at(t + 6 * 3600)
            ev_pts.append((s, ks_0, ks_p2, ks_p6))
            if ks_0 is not None:
                gap_rows.append({
                    "event": ev, "hrs": s["hours_to_close"], "rt": s["rt_score"],
                    "reviews": s["review_count"] or 0, "k0": ks_0, "kp2": ks_p2, "kp6": ks_p6,
                    "settled": settled_score, "rt_minus_k": s["rt_score"] - ks_0,
                    "rt_err": settled_score - s["rt_score"], "k_err": settled_score - ks_0,
                })
        for idx in range(1, len(ev_pts)):
            s_prev, k0_prev, _, _ = ev_pts[idx - 1]
            s_cur, k0_cur, kp2_cur, kp6_cur = ev_pts[idx]
            d_rt = s_cur["rt_score"] - s_prev["rt_score"]
            if abs(d_rt) >= 1 and k0_prev is not None and k0_cur is not None:
                lead_lag_changes.append({
                    "event": ev, "d_rt": d_rt, "d_k_before": k0_cur - k0_prev,
                    "d_k_after_2h": (kp2_cur - k0_cur) if kp2_cur is not None else None,
                    "d_k_after_6h": (kp6_cur - k0_cur) if kp6_cur is not None else None,
                })
        ev_gaps = [g for g in gap_rows if g["event"] == ev]
        print(
            f"  {ev:10s} | settled={settled_score:2d}% | snaps={len(snaps):2d} | "
            f"RT: {snaps[0]['rt_score']}%({snaps[0]['review_count']}r @T-{snaps[0]['hours_to_close']:.0f}h) -> "
            f"{snaps[-1]['rt_score']}%({snaps[-1]['review_count']}r @T-{snaps[-1]['hours_to_close']:.0f}h) | "
            f"mean(RT-K)={np.mean([g['rt_minus_k'] for g in ev_gaps]):+.2f}pts | "
            f"MAE: RT={np.mean([abs(g['rt_err']) for g in ev_gaps]):.2f} vs Kalshi={np.mean([abs(g['k_err']) for g in ev_gaps]):.2f}"
        )

    g6 = [g for g in gap_rows if g["kp6"] is not None]
    corr_gap_next6 = float(np.corrcoef([g["rt_minus_k"] for g in g6], [g["kp6"] - g["k0"] for g in g6])[0, 1])
    print(f"  POOLED ({len(gap_rows)} snapshots across 7 movies):")
    print(f"    Settled - RT_live = {np.mean([g['rt_err'] for g in gap_rows]):+.2f} pts (MAE = {np.mean([abs(g['rt_err']) for g in gap_rows]):.2f} pts)")
    print(f"    Settled - Kalshi  = {np.mean([g['k_err'] for g in gap_rows]):+.2f} pts (MAE = {np.mean([abs(g['k_err']) for g in gap_rows]):.2f} pts)")
    print(f"    Mean(RT_live - Kalshi) = {np.mean([g['rt_minus_k'] for g in gap_rows]):+.2f} pts | Corr(RT_t - K_t, K_{{t+6h}} - K_t) = {corr_gap_next6:+.3f}")
    c2 = [x for x in lead_lag_changes if x["d_k_after_2h"] is not None]
    c6 = [x for x in lead_lag_changes if x["d_k_after_6h"] is not None]
    print(f"  SCORE-CHANGE LEAD-LAG (N={len(lead_lag_changes)} RT moves >= 1pt):")
    print(f"    Corr(dRT, dKalshi_contemp/before) = {np.corrcoef([x['d_rt'] for x in lead_lag_changes], [x['d_k_before'] for x in lead_lag_changes])[0,1]:+.3f}")
    print(f"    Corr(dRT, dKalshi_after_+2h)      = {np.corrcoef([x['d_rt'] for x in c2], [x['d_k_after_2h'] for x in c2])[0,1]:+.3f}")
    print(f"    Corr(dRT, dKalshi_after_+6h)      = {np.corrcoef([x['d_rt'] for x in c6], [x['d_k_after_6h'] for x in c6])[0,1]:+.3f}")

    # 5. Live Open KXRT Check (Dec 28, 2026 10:00 AM ET)
    print("\n=== 5. LIVE OPEN KXRT MOVIES (SETTLING MON DEC 28, 2026 10:00 AM ET) ===")
    open_snap = json.load(open(os.path.join(DATA_DIR, "open_dec28_snapshot.json")))
    live_rt = json.load(open(os.path.join(DATA_DIR, "live_rt_dec28.json")))
    print(f"Kalshi UTC: {open_snap['fetched_utc']} | RT UTC: {live_rt['fetched_utc']}")
    for ev in ["KXRT-WER", "KXRT-MRI", "KXRT-JUM", "KXRT-ANG"]:
        rt_info = live_rt["movies"].get(ev, {})
        rt_sc, rt_rc = rt_info.get("score"), rt_info.get("review_count")
        ms = open_snap["events"].get(ev, [])
        pts = [(fnum(m.get("floor_strike")), 0.5 * (fnum(m.get("yes_bid_dollars")) + fnum(m.get("yes_ask_dollars"))))
               for m in ms if fnum(m.get("floor_strike")) is not None and fnum(m.get("yes_bid_dollars")) is not None and fnum(m.get("yes_ask_dollars")) is not None]
        k_imp = implied_score_from_ladder(pts)
        print(f"  {ev:9s} ({rt_info.get('name'):23s}): Live RT={rt_sc}% ({rt_rc:3d} rev) | Kalshi={k_imp:.2f}% | Gap(RT-K)={rt_sc-k_imp:+.2f} pts")


if __name__ == "__main__":
    main()

