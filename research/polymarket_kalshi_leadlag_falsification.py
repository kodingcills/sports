#!/usr/bin/env python3
"""
Polymarket -> Kalshi Non-Weather Cross-Venue Lead-Lag Falsification Suite.

Evaluates whether free public Polymarket prices (Gamma + Data API v2 prices-history)
lead Kalshi prices enough to generate positive net-of-fee trading EV on Kalshi alone
(no Polymarket execution) across verified rule-parity non-weather markets:
  - NBA Game Winners (KXNBAGAME)
  - NFL Game Winners (KXNFLGAME)
  - NHL Game Winners (KXNHLGAME)
  - EPL Soccer 3-Way (KXEPLGAME)
  - Fed Rate Decisions (KXFEDDECISION: Dec 2026 settled, Jan/Mar 2027 open)

Analyses (all CIs via event-clustered bootstrap, B=2000):
  1. Settlement-rule parity audit & aligned bar coverage (1-min panel + 60-min Fed panel).
  2. Cross-venue divergence distribution |P_poly - P_kalshi_mid| & fee-clearing frequency.
  3. Cross-correlation across lags [-5..+5] bars (including timestamp-alignment check),
     conditional catch-up after >= 2c/3c/5c moves in either venue, and Granger OLS.
  4. Kalshi-only tradeable EV (Taker at contemporaneous t vs strictly causal t+1, and
     Passive Maker under strict cross-through and touch-or-cross fill discipline),
     strictly net of Kalshi fees (taker 0.07*p*(1-p), maker 0.0175*p*(1-p)),
     scored to short-horizon markouts (+5m, +15m, +60m) and final settlement.
  5. Explicit regime splits: Sports Pregame vs Sports In-Play vs Macro/FED, plus per-category.

Reads cached $0 public data under data/spl93/. Zero live capital, zero paid APIs.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

REPO = "/Users/tofuinparis/Projects/sports"
DATA_DIR = os.path.join(REPO, "data", "spl93")
SERIES_DIR = os.path.join(DATA_DIR, "series")
RNG = np.random.default_rng(42)

# All 5 matched Kalshi series have fee_type="quadratic_with_maker_fees", fee_multiplier=1
def taker_fee(p: float) -> float:
    return 0.07 * p * (1.0 - p)

def maker_fee(p: float) -> float:
    return 0.0175 * p * (1.0 - p)

def fnum(val):
    if val is None or val == "":
        return None
    try:
        return float(val)
    except Exception:
        return None

def to_ts(iso_s: str) -> int:
    return int(datetime.fromisoformat(iso_s.replace("Z", "+00:00")).timestamp())

def parse_scheduled_start_ts(desc: str, close_ts: int, cat: str) -> int:
    m = re.search(
        r"originally scheduled for [A-Za-z]+,\s+([A-Za-z]+\s+\d{1,2},\s+\d{4})\s+at\s+(\d{1,2}:\d{2}\s+[AP]M)\s+ET",
        desc or "",
    )
    if m:
        dt_str = f"{m.group(1)} {m.group(2)}"
        try:
            dt = datetime.strptime(dt_str, "%B %d, %Y %I:%M %p").replace(tzinfo=ZoneInfo("America/New_York"))
            return int(dt.timestamp())
        except Exception:
            pass
    dur = {"NBA": 2.75 * 3600, "NHL": 2.75 * 3600, "NFL": 3.5 * 3600, "EPL": 2.25 * 3600}.get(cat, 3.0 * 3600)
    return int(close_ts - dur)

def parse_kalshi_candle(c: dict) -> dict:
    ts = int(c["end_period_ts"])
    yb = c.get("yes_bid") or {}
    ya = c.get("yes_ask") or {}
    pr = c.get("price") or {}

    def pick(d, k):
        v = d.get(f"{k}_dollars")
        if v is None:
            v = d.get(k)
        return fnum(v)

    bid_c, bid_h, bid_l = pick(yb, "close"), pick(yb, "high"), pick(yb, "low")
    ask_c, ask_h, ask_l = pick(ya, "close"), pick(ya, "high"), pick(ya, "low")
    px_c, px_h, px_l = pick(pr, "close"), pick(pr, "high"), pick(pr, "low")
    vol = fnum(c.get("volume_fp") if c.get("volume_fp") is not None else c.get("volume")) or 0.0

    mid = None
    if bid_c is not None and ask_c is not None and 0.0 < bid_c < ask_c < 1.0:
        mid = 0.5 * (bid_c + ask_c)
    return {
        "ts": ts,
        "bid_c": bid_c, "bid_h": bid_h, "bid_l": bid_l,
        "ask_c": ask_c, "ask_h": ask_h, "ask_l": ask_l,
        "px_c": px_c, "px_h": px_h, "px_l": px_l,
        "mid": mid,
        "vol": vol,
    }

def cluster_boot_mean_ci(rows: list[dict], key: str = "val", n_boot: int = 2000) -> dict:
    if not rows:
        return {"n": 0, "n_events": 0, "mean": None, "lo": None, "hi": None}
    by_ev = defaultdict(list)
    for r in rows:
        v = r[key]
        if v is not None and not math.isnan(v):
            by_ev[r["event_id"]].append(v)
    evs = list(by_ev.keys())
    if not evs:
        return {"n": 0, "n_events": 0, "mean": None, "lo": None, "hi": None}
    sums = np.array([sum(by_ev[e]) for e in evs], dtype=float)
    cnts = np.array([len(by_ev[e]) for e in evs], dtype=float)
    n_ev = len(evs)
    tot_n = int(cnts.sum())
    pt = float(sums.sum() / tot_n)
    if n_ev == 1:
        return {"n": tot_n, "n_events": 1, "mean": pt, "lo": pt, "hi": pt}
    idx = RNG.integers(0, n_ev, size=(n_boot, n_ev))
    boot_means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {"n": tot_n, "n_events": n_ev, "mean": pt, "lo": float(lo), "hi": float(hi)}

def build_aligned_bars(panel, k_raw, p_raw, step_sec=60):
    aligned_by_mkt = {}
    for m in panel:
        tk = m["kalshi_ticker"]
        kc_list = k_raw.get(tk, [])
        pc_list = p_raw.get(tk, [])
        if len(kc_list) < 30 or len(pc_list) < 30:
            continue
        k_map = {}
        for c in kc_list:
            pc = parse_kalshi_candle(c)
            k_map[pc["ts"]] = pc
        p_map = {}
        for pt in pc_list:
            ts = int(pt["timestamp"])
            if ts % step_sec == 0:
                p_map[ts] = float(pt["price"])
        common_ts = sorted(set(k_map.keys()) & set(p_map.keys()))
        if len(common_ts) < 30:
            continue
        close_ts = to_ts(m["kalshi_close_time"]) if m.get("kalshi_close_time") else common_ts[-1]
        start_ts = parse_scheduled_start_ts(m.get("poly_desc_sample", ""), close_ts, m["category"]) if m["category"] != "FED" else None
        y = 1.0 if m.get("kalshi_result") == "yes" else (0.0 if m.get("kalshi_result") == "no" else None)

        bars = []
        for ts in common_ts:
            kc = k_map[ts]
            pp = p_map[ts]
            if kc["mid"] is None:
                continue
            spread = kc["ask_c"] - kc["bid_c"]
            contested = (0.05 <= kc["mid"] <= 0.95) and (0.0 < spread <= 0.15)
            if m["category"] == "FED":
                regime = "FED"
            else:
                regime = "PREGAME" if ts < start_ts else "INPLAY"
            bars.append({
                "ts": ts,
                "k_bid": kc["bid_c"], "k_ask": kc["ask_c"], "k_mid": kc["mid"],
                "k_bid_h": kc["bid_h"], "k_bid_l": kc["bid_l"],
                "k_ask_h": kc["ask_h"], "k_ask_l": kc["ask_l"],
                "k_px_h": kc["px_h"], "k_px_l": kc["px_l"],
                "k_spread": spread, "k_vol": kc["vol"],
                "p_mid": pp,
                "contested": contested,
                "regime": regime,
                "event_id": m["event_id"],
                "category": m["category"],
                "ticker": tk,
                "y": y,
                "status": m["status"],
            })
        if len(bars) >= 20:
            aligned_by_mkt[tk] = {"meta": m, "bars": bars, "start_ts": start_ts}
    return aligned_by_mkt

def analyze_divergence(aligned_by_mkt, regime_filter=None, cat_filter=None):
    abs_diffs, signed_diffs, spreads = [], [], []
    clear_taker_rows, ge2_rows, ge3_rows, ge5_rows = [], [], [], []
    n_mkts = 0
    ev_set = set()
    for tk, obj in aligned_by_mkt.items():
        if cat_filter and obj["meta"]["category"] != cat_filter:
            continue
        bars = [b for b in obj["bars"] if b["contested"] and (regime_filter is None or b["regime"] == regime_filter)]
        if not bars:
            continue
        n_mkts += 1
        ev_set.add(obj["meta"]["event_id"])
        for b in bars:
            d = b["p_mid"] - b["k_mid"]
            ad = abs(d)
            abs_diffs.append(ad)
            signed_diffs.append(d)
            spreads.append(b["k_spread"])
            clear_yes = b["p_mid"] > (b["k_ask"] + taker_fee(b["k_ask"]))
            clear_no = (1.0 - b["p_mid"]) > ((1.0 - b["k_bid"]) + taker_fee(1.0 - b["k_bid"]))
            ev = b["event_id"]
            clear_taker_rows.append({"event_id": ev, "val": 1.0 if (clear_yes or clear_no) else 0.0})
            ge2_rows.append({"event_id": ev, "val": 1.0 if ad >= 0.02 else 0.0})
            ge3_rows.append({"event_id": ev, "val": 1.0 if ad >= 0.03 else 0.0})
            ge5_rows.append({"event_id": ev, "val": 1.0 if ad >= 0.05 else 0.0})
    if not abs_diffs:
        return None
    arr = np.array(abs_diffs)
    sarr = np.array(spreads)
    return {
        "n_markets": n_mkts,
        "n_events": len(ev_set),
        "n_bars": len(abs_diffs),
        "mean_abs_c": round(float(arr.mean() * 100), 3),
        "median_abs_c": round(float(np.median(arr) * 100), 3),
        "p75_abs_c": round(float(np.percentile(arr, 75) * 100), 3),
        "p90_abs_c": round(float(np.percentile(arr, 90) * 100), 3),
        "p95_abs_c": round(float(np.percentile(arr, 95) * 100), 3),
        "p99_abs_c": round(float(np.percentile(arr, 99) * 100), 3),
        "mean_signed_c": round(float(np.mean(signed_diffs) * 100), 3),
        "median_k_spread_c": round(float(np.median(sarr) * 100), 2),
        "mean_k_spread_c": round(float(sarr.mean() * 100), 2),
        "pct_ge2c": cluster_boot_mean_ci(ge2_rows),
        "pct_ge3c": cluster_boot_mean_ci(ge3_rows),
        "pct_ge5c": cluster_boot_mean_ci(ge5_rows),
        "pct_clear_taker_fee": cluster_boot_mean_ci(clear_taker_rows),
    }

def analyze_lead_lag(aligned_by_mkt, step_sec=60, regime_filter=None, cat_filter=None):
    lags = [-5, -3, -2, -1, 0, 1, 2, 3, 5]
    pairs_by_lag = {L: ([], []) for L in lags}
    horizons = [1, 2, 5, 15]
    thresh_list = [0.02, 0.03, 0.05]
    poly_leads_k = {(th, h): [] for th in thresh_list for h in horizons}
    k_leads_poly = {(th, h): [] for th in thresh_list for h in horizons}
    g_y_k, g_y_p, g_X = [], [], []

    for tk, obj in aligned_by_mkt.items():
        if cat_filter and obj["meta"]["category"] != cat_filter:
            continue
        bars = obj["bars"]
        ts_to_idx = {b["ts"]: i for i, b in enumerate(bars)}
        for i, b in enumerate(bars):
            if not b["contested"]:
                continue
            if regime_filter and b["regime"] != regime_filter:
                continue
            ts = b["ts"]
            i_prev = ts_to_idx.get(ts - step_sec)
            if i_prev is None or not bars[i_prev]["contested"]:
                continue
            dp = b["p_mid"] - bars[i_prev]["p_mid"]
            dk = b["k_mid"] - bars[i_prev]["k_mid"]
            for L in lags:
                j_end = ts_to_idx.get(ts + L * step_sec)
                j_beg = ts_to_idx.get(ts + (L - 1) * step_sec)
                if j_end is not None and j_beg is not None and bars[j_end]["contested"] and bars[j_beg]["contested"]:
                    dk_L = bars[j_end]["k_mid"] - bars[j_beg]["k_mid"]
                    pairs_by_lag[L][0].append(dp)
                    pairs_by_lag[L][1].append(dk_L)
            i_next = ts_to_idx.get(ts + step_sec)
            if i_next is not None and bars[i_next]["contested"]:
                g_y_k.append(bars[i_next]["k_mid"] - b["k_mid"])
                g_y_p.append(bars[i_next]["p_mid"] - b["p_mid"])
                g_X.append([1.0, dp, dk, b["p_mid"] - b["k_mid"]])
            for th in thresh_list:
                if abs(dp) >= th:
                    sgn = 1.0 if dp > 0 else -1.0
                    for h in horizons:
                        jh = ts_to_idx.get(ts + h * step_sec)
                        if jh is not None and bars[jh]["contested"]:
                            poly_leads_k[(th, h)].append({"event_id": b["event_id"], "val": sgn * (bars[jh]["k_mid"] - b["k_mid"]) * 100.0})
                if abs(dk) >= th:
                    sgn = 1.0 if dk > 0 else -1.0
                    for h in horizons:
                        jh = ts_to_idx.get(ts + h * step_sec)
                        if jh is not None and bars[jh]["contested"]:
                            k_leads_poly[(th, h)].append({"event_id": b["event_id"], "val": sgn * (bars[jh]["p_mid"] - b["p_mid"]) * 100.0})

    xcorr = {}
    for L in lags:
        xs, ys = np.array(pairs_by_lag[L][0]), np.array(pairs_by_lag[L][1])
        if len(xs) > 10 and xs.std() > 0 and ys.std() > 0:
            xcorr[str(L)] = {"n": len(xs), "r": round(float(np.corrcoef(xs, ys)[0, 1]), 4)}
        else:
            xcorr[str(L)] = {"n": len(xs), "r": None}

    granger = {}
    if len(g_X) > 30:
        X = np.array(g_X)
        for label, y_arr in [("dK_next", np.array(g_y_k)), ("dP_next", np.array(g_y_p))]:
            beta, _, _, _ = np.linalg.lstsq(X, y_arr, rcond=None)
            resid = y_arr - X @ beta
            s2 = float((resid @ resid) / max(1, len(y_arr) - X.shape[1]))
            cov = s2 * np.linalg.pinv(X.T @ X)
            se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
            tstat = beta / se
            r2 = 1.0 - float((resid @ resid) / max(1e-12, ((y_arr - y_arr.mean()) ** 2).sum()))
            granger[label] = {
                "n": len(y_arr),
                "r2": round(r2, 4),
                "coefs": {k: {"b": round(float(beta[j]), 4), "t": round(float(tstat[j]), 2)} for j, k in enumerate(["const", "dP_t", "dK_t", "P_minus_K_t"])},
            }
    cond_p2k = {f"{int(th*100)}c_+{h}": cluster_boot_mean_ci(poly_leads_k[(th, h)]) for th in thresh_list for h in horizons}
    cond_k2p = {f"{int(th*100)}c_+{h}": cluster_boot_mean_ci(k_leads_poly[(th, h)]) for th in thresh_list for h in horizons}
    return {"xcorr": xcorr, "granger": granger, "poly_leads_k_c": cond_p2k, "k_leads_poly_c": cond_k2p}

def analyze_kalshi_trading_ev(aligned_by_mkt, step_sec=60, regime_filter=None, cat_filter=None, cooldown_bars=15):
    thresh_list = [0.02, 0.03, 0.05]
    out = {}
    for th in thresh_list:
        taker_t0_settle, taker_t1_settle, taker_t1_gross_settle = [], [], []
        taker_t0_m5, taker_t0_m15, taker_t0_m60 = [], [], []
        taker_t1_m5, taker_t1_m15, taker_t1_m60 = [], [], []
        maker_strict_filled_settle, maker_strict_uncond_settle, maker_strict_filled_m15 = [], [], []
        maker_touch_filled_settle, maker_touch_uncond_settle = [], []
        maker_strict_fills, maker_touch_fills, maker_signals = 0, 0, 0

        for tk, obj in aligned_by_mkt.items():
            if cat_filter and obj["meta"]["category"] != cat_filter:
                continue
            bars = obj["bars"]
            ts_to_idx = {b["ts"]: i for i, b in enumerate(bars)}
            last_sig_ts = -10**12
            for i, b in enumerate(bars):
                if not b["contested"]:
                    continue
                if regime_filter and b["regime"] != regime_filter:
                    continue
                ts = b["ts"]
                if ts - last_sig_ts < cooldown_bars * step_sec:
                    continue
                diff = b["p_mid"] - b["k_mid"]
                if abs(diff) < th:
                    continue
                side = "YES" if diff > 0 else "NO"
                last_sig_ts = ts
                ev = b["event_id"]
                y = b["y"]

                p0 = b["k_ask"] if side == "YES" else (1.0 - b["k_bid"])
                fee0 = taker_fee(p0)
                if y is not None:
                    pay = y if side == "YES" else (1.0 - y)
                    taker_t0_settle.append({"event_id": ev, "val": (pay - p0 - fee0) * 100.0})
                for h, bucket in [(5, taker_t0_m5), (15, taker_t0_m15), (60, taker_t0_m60)]:
                    jh = ts_to_idx.get(ts + h * step_sec)
                    if jh is not None:
                        m_exit = bars[jh]["k_mid"] if side == "YES" else (1.0 - bars[jh]["k_mid"])
                        bucket.append({"event_id": ev, "val": (m_exit - p0 - fee0) * 100.0})

                j1 = ts_to_idx.get(ts + step_sec)
                if j1 is not None and bars[j1]["contested"]:
                    b1 = bars[j1]
                    p1 = b1["k_ask"] if side == "YES" else (1.0 - b1["k_bid"])
                    fee1 = taker_fee(p1)
                    if y is not None:
                        pay = y if side == "YES" else (1.0 - y)
                        taker_t1_settle.append({"event_id": ev, "val": (pay - p1 - fee1) * 100.0})
                        taker_t1_gross_settle.append({"event_id": ev, "val": (pay - p1) * 100.0})
                    for h, bucket in [(5, taker_t1_m5), (15, taker_t1_m15), (60, taker_t1_m60)]:
                        jh = ts_to_idx.get(ts + (1 + h) * step_sec)
                        if jh is not None:
                            m_exit = bars[jh]["k_mid"] if side == "YES" else (1.0 - bars[jh]["k_mid"])
                            bucket.append({"event_id": ev, "val": (m_exit - p1 - fee1) * 100.0})

                maker_signals += 1
                q_yes = b["k_bid"] if side == "YES" else b["k_ask"]
                p_maker = q_yes if side == "YES" else (1.0 - q_yes)
                mfee = maker_fee(p_maker)
                strict_fill_ts, touch_fill_ts = None, None
                for k_off in range(1, 16):
                    jk = ts_to_idx.get(ts + k_off * step_sec)
                    if jk is None:
                        continue
                    bk = bars[jk]
                    if side == "YES":
                        lows = [x for x in (bk["k_ask_l"], bk["k_px_l"]) if x is not None]
                        if lows:
                            if touch_fill_ts is None and min(lows) <= q_yes + 1e-9:
                                touch_fill_ts = bk["ts"]
                            if strict_fill_ts is None and min(lows) < q_yes - 1e-9:
                                strict_fill_ts = bk["ts"]
                                break
                    else:
                        highs = [x for x in (bk["k_bid_h"], bk["k_px_h"]) if x is not None]
                        if highs:
                            if touch_fill_ts is None and max(highs) >= q_yes - 1e-9:
                                touch_fill_ts = bk["ts"]
                            if strict_fill_ts is None and max(highs) > q_yes + 1e-9:
                                strict_fill_ts = bk["ts"]
                                break

                if strict_fill_ts is not None:
                    maker_strict_fills += 1
                    if y is not None:
                        pay = y if side == "YES" else (1.0 - y)
                        pnl = (pay - p_maker - mfee) * 100.0
                        maker_strict_filled_settle.append({"event_id": ev, "val": pnl})
                        maker_strict_uncond_settle.append({"event_id": ev, "val": pnl})
                    jm = ts_to_idx.get(strict_fill_ts + 15 * step_sec)
                    if jm is not None:
                        m_exit = bars[jm]["k_mid"] if side == "YES" else (1.0 - bars[jm]["k_mid"])
                        maker_strict_filled_m15.append({"event_id": ev, "val": (m_exit - p_maker - mfee) * 100.0})
                else:
                    if y is not None:
                        maker_strict_uncond_settle.append({"event_id": ev, "val": 0.0})

                if touch_fill_ts is not None:
                    maker_touch_fills += 1
                    if y is not None:
                        pay = y if side == "YES" else (1.0 - y)
                        pnl = (pay - p_maker - mfee) * 100.0
                        maker_touch_filled_settle.append({"event_id": ev, "val": pnl})
                        maker_touch_uncond_settle.append({"event_id": ev, "val": pnl})
                else:
                    if y is not None:
                        maker_touch_uncond_settle.append({"event_id": ev, "val": 0.0})

        out[f"{int(th*100)}c"] = {
            "taker_t0_settle_c": cluster_boot_mean_ci(taker_t0_settle),
            "taker_t0_m5_c": cluster_boot_mean_ci(taker_t0_m5),
            "taker_t0_m15_c": cluster_boot_mean_ci(taker_t0_m15),
            "taker_t0_m60_c": cluster_boot_mean_ci(taker_t0_m60),
            "taker_t1_settle_c": cluster_boot_mean_ci(taker_t1_settle),
            "taker_t1_gross_settle_c": cluster_boot_mean_ci(taker_t1_gross_settle),
            "taker_t1_m5_c": cluster_boot_mean_ci(taker_t1_m5),
            "taker_t1_m15_c": cluster_boot_mean_ci(taker_t1_m15),
            "taker_t1_m60_c": cluster_boot_mean_ci(taker_t1_m60),
            "maker_signals": maker_signals,
            "maker_strict_fill_rate": round(maker_strict_fills / maker_signals, 4) if maker_signals else None,
            "maker_strict_filled_settle_c": cluster_boot_mean_ci(maker_strict_filled_settle),
            "maker_strict_uncond_settle_c": cluster_boot_mean_ci(maker_strict_uncond_settle),
            "maker_strict_filled_m15_c": cluster_boot_mean_ci(maker_strict_filled_m15),
            "maker_touch_fill_rate": round(maker_touch_fills / maker_signals, 4) if maker_signals else None,
            "maker_touch_filled_settle_c": cluster_boot_mean_ci(maker_touch_filled_settle),
            "maker_touch_uncond_settle_c": cluster_boot_mean_ci(maker_touch_uncond_settle),
        }
    return out

def fmt_ci(d, mult=1.0, unit="c"):
    if not d or d["mean"] is None:
        return "n/a"
    return f"{d['mean']*mult:+.2f}{unit} [{d['lo']*mult:+.2f}, {d['hi']*mult:+.2f}] (n={d['n']}, ev={d['n_events']})"

def main():
    panel = json.load(open(os.path.join(DATA_DIR, "selected_panel.json")))
    k_1m = json.load(open(os.path.join(SERIES_DIR, "kalshi_1m.json")))
    p_1m = json.load(open(os.path.join(SERIES_DIR, "poly_1m.json")))
    k_60m = json.load(open(os.path.join(SERIES_DIR, "kalshi_fed_60m.json")))
    p_60m = json.load(open(os.path.join(SERIES_DIR, "poly_fed_60m.json")))

    aligned_1m = build_aligned_bars(panel, k_1m, p_1m, step_sec=60)
    aligned_fed_60m = build_aligned_bars([m for m in panel if m["category"] == "FED"], k_60m, p_60m, step_sec=3600)

    print(f"Aligned 1m markets: {len(aligned_1m)} across {len({v['meta']['event_id'] for v in aligned_1m.values()})} events")
    print(f"Aligned FED 60m markets: {len(aligned_fed_60m)} across {len({v['meta']['event_id'] for v in aligned_fed_60m.values()})} events")

    results = {"panel_1m": {}, "by_category_1m": {}, "fed_60m": {}}
    for label, reg in [("ALL_1M", None), ("SPORTS_PREGAME", "PREGAME"), ("SPORTS_INPLAY", "INPLAY"), ("FED_1M", "FED")]:
        results["panel_1m"][label] = {
            "divergence": analyze_divergence(aligned_1m, regime_filter=reg),
            "lead_lag": analyze_lead_lag(aligned_1m, step_sec=60, regime_filter=reg),
            "trading_ev": analyze_kalshi_trading_ev(aligned_1m, step_sec=60, regime_filter=reg, cooldown_bars=15),
        }
    for cat in ["NBA", "NFL", "NHL", "EPL", "FED"]:
        results["by_category_1m"][cat] = {
            "divergence": analyze_divergence(aligned_1m, cat_filter=cat),
            "lead_lag": analyze_lead_lag(aligned_1m, step_sec=60, cat_filter=cat),
            "trading_ev": analyze_kalshi_trading_ev(aligned_1m, step_sec=60, cat_filter=cat, cooldown_bars=15),
        }
    results["fed_60m"] = {
        "divergence": analyze_divergence(aligned_fed_60m),
        "lead_lag": analyze_lead_lag(aligned_fed_60m, step_sec=3600),
        "trading_ev": analyze_kalshi_trading_ev(aligned_fed_60m, step_sec=3600, cooldown_bars=4),
    }

    with open(os.path.join(DATA_DIR, "falsification_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== 1. DIVERGENCE DISTRIBUTION (CONTESTED BARS) ===")
    for label in ["ALL_1M", "SPORTS_PREGAME", "SPORTS_INPLAY", "FED_1M"]:
        d = results["panel_1m"][label]["divergence"]
        if not d: continue
        print(f"{label:15s} | mkts={d['n_markets']:2d} ev={d['n_events']:2d} bars={d['n_bars']:5d} | |P-K| mean={d['mean_abs_c']:.2f}c med={d['median_abs_c']:.2f}c p90={d['p90_abs_c']:.2f}c p95={d['p95_abs_c']:.2f}c | K_spr med={d['median_k_spread_c']:.1f}c | >=2c:{d['pct_ge2c']['mean']*100:.1f}% >=3c:{d['pct_ge3c']['mean']*100:.1f}% >=5c:{d['pct_ge5c']['mean']*100:.1f}% | clears_fee:{d['pct_clear_taker_fee']['mean']*100:.1f}%")
    print("--- By Category (1m) ---")
    for cat in ["NBA", "NFL", "NHL", "EPL", "FED"]:
        d = results["by_category_1m"][cat]["divergence"]
        if not d: continue
        print(f"  {cat:5s} | mkts={d['n_markets']:2d} ev={d['n_events']:2d} bars={d['n_bars']:5d} | |P-K| mean={d['mean_abs_c']:.2f}c med={d['median_abs_c']:.2f}c p90={d['p90_abs_c']:.2f}c | K_spr med={d['median_k_spread_c']:.1f}c | clears_fee:{d['pct_clear_taker_fee']['mean']*100:.1f}%")
    d60 = results["fed_60m"]["divergence"]
    if d60:
        print(f"  FED60m| mkts={d60['n_markets']:2d} ev={d60['n_events']:2d} bars={d60['n_bars']:5d} | |P-K| mean={d60['mean_abs_c']:.2f}c med={d60['median_abs_c']:.2f}c p90={d60['p90_abs_c']:.2f}c | clears_fee:{d60['pct_clear_taker_fee']['mean']*100:.1f}%")

    print("\n=== 2. LEAD-LAG CROSS-CORRELATION corr(dP_poly[t], dP_kalshi[t+L]) ===")
    for label in ["ALL_1M", "SPORTS_PREGAME", "SPORTS_INPLAY", "FED_1M"]:
        xc = results["panel_1m"][label]["lead_lag"]["xcorr"]
        row = " ".join(f"L={L:+d}:{xc[str(L)]['r']}" for L in [-3,-2,-1,0,1,2,3])
        print(f"{label:15s} | {row}")
        gr = results["panel_1m"][label]["lead_lag"]["granger"]
        if "dK_next" in gr:
            ck = gr["dK_next"]["coefs"]
            cp = gr["dP_next"]["coefs"]
            print(f"   Granger dK[t+1] (R2={gr['dK_next']['r2']}): dP_t={ck['dP_t']['b']:+.3f}(t={ck['dP_t']['t']:+.1f}) dK_t={ck['dK_t']['b']:+.3f}(t={ck['dK_t']['t']:+.1f}) (P-K)_t={ck['P_minus_K_t']['b']:+.3f}(t={ck['P_minus_K_t']['t']:+.1f})")
            print(f"   Granger dP[t+1] (R2={gr['dP_next']['r2']}): dP_t={cp['dP_t']['b']:+.3f}(t={cp['dP_t']['t']:+.1f}) dK_t={cp['dK_t']['b']:+.3f}(t={cp['dK_t']['t']:+.1f}) (P-K)_t={cp['P_minus_K_t']['b']:+.3f}(t={cp['P_minus_K_t']['t']:+.1f})")

    print("\n=== 3. CONDITIONAL CATCH-UP AFTER >= 3c MOVE ===")
    for label in ["ALL_1M", "SPORTS_PREGAME", "SPORTS_INPLAY"]:
        ll = results["panel_1m"][label]["lead_lag"]
        print(f"{label}:")
        print("  Poly->Kalshi >=3c: +1m:", fmt_ci(ll["poly_leads_k_c"]["3c_+1"]), "| +5m:", fmt_ci(ll["poly_leads_k_c"]["3c_+5"]), "| +15m:", fmt_ci(ll["poly_leads_k_c"]["3c_+15"]))
        print("  Kalshi->Poly >=3c: +1m:", fmt_ci(ll["k_leads_poly_c"]["3c_+1"]), "| +5m:", fmt_ci(ll["k_leads_poly_c"]["3c_+5"]), "| +15m:", fmt_ci(ll["k_leads_poly_c"]["3c_+15"]))

    print("\n=== 4. KALSHI-ONLY TRADEABLE EV (NET OF FEES, 15m COOLDOWN) ===")
    for label in ["ALL_1M", "SPORTS_PREGAME", "SPORTS_INPLAY"]:
        print(f"--- {label} ---")
        for th in ["2c", "3c", "5c"]:
            e = results["panel_1m"][label]["trading_ev"][th]
            print(f"  [{th}] Taker t0 settle : {fmt_ci(e['taker_t0_settle_c'])} | m15: {fmt_ci(e['taker_t0_m15_c'])}")
            print(f"  [{th}] Taker t+1 settle: {fmt_ci(e['taker_t1_settle_c'])} (gross: {fmt_ci(e['taker_t1_gross_settle_c'])}) | m15: {fmt_ci(e['taker_t1_m15_c'])}")
            print(f"  [{th}] Maker strict    : fill={e['maker_strict_fill_rate']} | filled_settle: {fmt_ci(e['maker_strict_filled_settle_c'])} | uncond: {fmt_ci(e['maker_strict_uncond_settle_c'])} | m15: {fmt_ci(e['maker_strict_filled_m15_c'])}")
            print(f"  [{th}] Maker touch     : fill={e['maker_touch_fill_rate']} | filled_settle: {fmt_ci(e['maker_touch_filled_settle_c'])}")

    print("\n--- PER-CATEGORY TAKER t+1 & MAKER STRICT (>=3c) ---")
    for cat in ["NBA", "NFL", "NHL", "EPL", "FED"]:
        e = results["by_category_1m"][cat]["trading_ev"]["3c"]
        print(f"  {cat:4s} [3c]: Taker t+1 settle={fmt_ci(e['taker_t1_settle_c'])} | m15={fmt_ci(e['taker_t1_m15_c'])} | Maker strict fill={e['maker_strict_fill_rate']} filled_settle={fmt_ci(e['maker_strict_filled_settle_c'])}")

if __name__ == "__main__":
    main()