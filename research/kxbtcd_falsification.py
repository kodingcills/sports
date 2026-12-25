#!/usr/bin/env python3
"""KXBTCD hourly BTC fair-value falsification (offline, $0).

Question: can a strictly causal spot + realized-volatility fair value beat the Kalshi
KXBTCD hourly market mid on contested (10-90c) contracts, net of the taker fee?

Inputs (cached under data/kxbtcd_falsification/, never committed):
  - events_probe.json.gz: settled KXBTCD events with nested markets (results, expiration_value = BRTI 60s avg)
  - event_candles/*.json.gz: 1-minute Kalshi event candlesticks (yes_bid / yes_ask) from T-37m to T-11m
  - coinbase_btcusd_1m.json: free Coinbase Exchange BTC-USD 1-minute candles
Pulls were paced >= 1.7 s apart and capped at 75 Kalshi REST calls in total.

Causality rules:
  - Kalshi quote at decision time t = close/bid/ask of the last 1-min candle with end_period_ts < t
    (strictly before t).
  - Spot S_t = close of the last Coinbase 1-min candle fully completed by t (start + 60 <= t).
  - Volatility / empirical distributions use only Coinbase candles completed by t.
Writes data/kxbtcd_falsification/results.json.
"""
from __future__ import annotations

import datetime as dt
import glob
import gzip
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[1]
D = REPO / "data" / "kxbtcd_falsification"
UTC = dt.timezone.utc
ET = dt.timezone(dt.timedelta(hours=-5))
HORIZONS = (30, 15)
EPS = 1e-4
RNG = np.random.default_rng(20261225)
NBOOT = 4000


def parse_ts(s: str) -> int:
    return int(dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


# ---------------------------------------------------------------- data
def load_events():
    with gzip.open(D / "events_probe.json.gz", "rt") as f:
        evs = json.load(f)["body"]["events"]
    return {e["event_ticker"]: e for e in evs}


class Coinbase:
    def __init__(self):
        rows = json.load(open(D / "coinbase_btcusd_1m.json"))
        self.start = np.array([r[0] for r in rows], dtype=np.int64)
        self.low = np.array([r[1] for r in rows], dtype=float)
        self.high = np.array([r[2] for r in rows], dtype=float)
        self.open = np.array([r[3] for r in rows], dtype=float)
        self.close = np.array([r[4] for r in rows], dtype=float)
        self.end = self.start + 60
        # 1-minute log returns between consecutive completed candles (skip gaps)
        ok = np.diff(self.start) == 60
        self.ret = np.where(ok, np.log(self.close[1:] / self.close[:-1]), np.nan)
        self.ret_end = self.end[1:]

    def idx_completed(self, t: int) -> int:
        """Index of last candle fully completed by t."""
        return int(np.searchsorted(self.end, t, side="right") - 1)

    def spot(self, t: int) -> float:
        return float(self.close[self.idx_completed(t)])

    def rets_before(self, t: int, minutes: int) -> np.ndarray:
        j = int(np.searchsorted(self.ret_end, t, side="right"))
        r = self.ret[max(0, j - minutes):j]
        return r[~np.isnan(r)]

    def sigma_cc(self, t: int, minutes: int) -> float:
        r = self.rets_before(t, minutes)
        return float(np.sqrt(np.mean(r ** 2)))  # zero-mean realized vol per sqrt(minute)

    def sigma_ewma(self, t: int, halflife: float, lookback: int = 1440) -> float:
        r = self.rets_before(t, lookback)
        w = 0.5 ** (np.arange(len(r))[::-1] / halflife)
        return float(np.sqrt(np.sum(w * r ** 2) / np.sum(w)))

    def sigma_parkinson(self, t: int, minutes: int) -> float:
        i = self.idx_completed(t)
        lo = max(0, i - minutes + 1)
        hl = np.log(self.high[lo:i + 1] / self.low[lo:i + 1])
        return float(np.sqrt(np.mean(hl ** 2) / (4 * math.log(2))))

    def h_returns(self, t: int, h: int, lookback_min: int) -> np.ndarray:
        """h-minute log returns ln(C[e] / C[e-h]) whose end e is a completed candle end <= t."""
        i = self.idx_completed(t)
        lo = max(h, i - lookback_min)
        idx = np.arange(lo, i + 1)
        # require both endpoints present and contiguous span (tolerate gaps by using timestamps)
        ends = self.end[idx]
        starts_needed = ends - 60 * h
        j = np.searchsorted(self.end, starts_needed)
        ok = (j < len(self.end)) & (self.end[np.minimum(j, len(self.end) - 1)] == starts_needed)
        return np.log(self.close[idx[ok]] / self.close[j[ok]])


def quote_before(cs, t):
    prev = [c for c in cs if c["end_period_ts"] < t]
    if not prev:
        return None
    c = prev[-1]
    try:
        bid = float(c["yes_bid"]["close_dollars"])
        ask = float(c["yes_ask"]["close_dollars"])
    except (KeyError, TypeError, ValueError):
        return None
    return {"bid": bid, "ask": ask, "end": c["end_period_ts"]}


def quote_at_or_before(cs, t):
    prev = [c for c in cs if c["end_period_ts"] <= t]
    if not prev:
        return None
    c = prev[-1]
    return {"bid": float(c["yes_bid"]["close_dollars"]), "ask": float(c["yes_ask"]["close_dollars"]),
            "end": c["end_period_ts"]}


def build_rows():
    events = load_events()
    cb = Coinbase()
    rows = []
    for fp in sorted(glob.glob(str(D / "event_candles" / "*.json.gz"))):
        d = json.load(gzip.open(fp))
        ev = events[d["event_ticker"]]
        ms = {m["ticker"]: m for m in ev["markets"]}
        close = d["close_ts"]
        b = d["resp"]["body"]
        day = dt.datetime.fromtimestamp(close, ET).date().isoformat()
        for tk, cs in zip(b["market_tickers"], b["market_candlesticks"]):
            m = ms.get(tk)
            if m is None or m.get("result") not in ("yes", "no"):
                continue
            cs = sorted(cs, key=lambda c: c["end_period_ts"])
            K = float(m["floor_strike"])
            for h in HORIZONS:
                t = close - 60 * h
                q = quote_before(cs, t)
                if q is None:
                    continue
                mid = (q["bid"] + q["ask"]) / 2
                later = quote_at_or_before(cs, t + 300)
                fresh = quote_at_or_before(cs, t)  # candle ending exactly at t (sensitivity only)
                rows.append({
                    "event": d["event_ticker"], "ticker": tk, "day": day, "h": h, "t": t, "close": close,
                    "K": K, "bid": q["bid"], "ask": q["ask"], "mid": mid, "spread": q["ask"] - q["bid"],
                    "quote_age_s": t - q["end"], "y": 1 if m["result"] == "yes" else 0,
                    "later_mid": (later["bid"] + later["ask"]) / 2 if later else None,
                    "fresh_mid": (fresh["bid"] + fresh["ask"]) / 2 if fresh else None,
                    "fresh_bid": fresh["bid"] if fresh else None,
                    "fresh_ask": fresh["ask"] if fresh else None,
                    "S": cb.spot(t),
                })
    return rows, cb, events


# ---------------------------------------------------------------- models
def model_probs(rows, cb):
    for r in rows:
        t, S, K, h = r["t"], r["S"], r["K"], r["h"]
        tau = h - 0.5  # settlement = average over the last 60 s before expiry ~ midpoint T-30s
        x = math.log(S / K)
        for name, sig in (("A_1h", cb.sigma_cc(t, 60)), ("A_4h", cb.sigma_cc(t, 240)),
                          ("A_24h", cb.sigma_cc(t, 1440)), ("A_ewma60", cb.sigma_ewma(t, 60)),
                          ("A_park4h", cb.sigma_parkinson(t, 240))):
            sd = max(sig, 1e-6) * math.sqrt(tau)
            r[name] = float(norm.cdf(x / sd))
            r["sig_" + name] = sig
        for lb_name, lb in (("B_emp3d", 3 * 1440), ("B_emp7d", 7 * 1440)):
            hr = cb.h_returns(t, h, lb)
            # P(S_T > K) = P(return > ln(K/S)); mid-rank smoothing
            if len(hr) < 50:
                r[lb_name] = float("nan")
                continue
            thr = -x
            gt = np.sum(hr > thr)
            eq = np.sum(hr == thr)
            r[lb_name] = float((gt + 0.5 * eq + 0.5) / (len(hr) + 1))
            r[lb_name + "_n"] = int(len(hr))
    return rows


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigm(z):
    return 1 / (1 + np.exp(-z))


def fit_logistic(X, y, l2=1.0):
    n, k = X.shape

    def f(w):
        z = X @ w
        ll = np.sum(np.logaddexp(0, z) - y * z)
        reg = 0.5 * l2 * np.sum(w[1:] ** 2)
        g = X.T @ (sigm(z) - y)
        g[1:] += l2 * w[1:]
        return ll + reg, g

    w0 = np.zeros(k)
    res = minimize(f, w0, jac=True, method="L-BFGS-B")
    return res.x


def walk_forward(rows, feats_by_model):
    """Fit on all earlier ET days, predict each later day. Returns dict model -> array (nan if no train)."""
    days = sorted({r["day"] for r in rows})
    out = {m: np.full(len(rows), np.nan) for m in feats_by_model}
    coefs = {m: {} for m in feats_by_model}
    day_arr = np.array([r["day"] for r in rows])
    y = np.array([r["y"] for r in rows], dtype=float)
    for m, feats in feats_by_model.items():
        F = np.column_stack([logit([r[f] for r in rows]) for f in feats])
        con = np.array([0.10 <= r["mid"] <= 0.90 for r in rows])
        for i, d in enumerate(days):
            if i == 0:
                continue
            # train only on contested rows of earlier days: the evaluation target is contested
            # contracts, and tail strikes (0/1 quotes) carry no information about that region
            tr = (day_arr < d) & con
            te = day_arr == d
            if tr.sum() < 20:
                continue
            X = np.column_stack([np.ones(tr.sum()), F[tr]])
            w = fit_logistic(X, y[tr], l2=1.0)
            out[m][te] = sigm(w[0] + F[te] @ w[1:])
            coefs[m][d] = [round(float(v), 4) for v in w]
    return out, coefs


# ---------------------------------------------------------------- metrics
def logloss(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier(p, y):
    return (p - y) ** 2


def cluster_boot_mean(vals, clusters, nboot=NBOOT):
    vals = np.asarray(vals, dtype=float)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    idx = {c: np.where(clusters == c)[0] for c in uniq}
    stats = []
    for _ in range(nboot):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx[c] for c in pick])
        stats.append(vals[ii].mean())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def fee(p):
    return 0.07 * p * (1 - p)


def taker_trades(rows, p, thr, slip=0.0, contested_only=True):
    out = []
    for r, pm in zip(rows, p):
        if np.isnan(pm):
            continue
        if contested_only and not (0.10 <= r["mid"] <= 0.90):
            continue
        if pm - r["mid"] >= thr:
            px = min(r["ask"] + slip, 0.99)
            pnl = r["y"] - px - fee(px)
            out.append({**{k: r[k] for k in ("event", "day", "h", "ticker")}, "side": "yes", "px": px, "pnl": pnl,
                        "fee": fee(px)})
        elif r["mid"] - pm >= thr:
            px = min((1 - r["bid"]) + slip, 0.99)
            pnl = (1 - r["y"]) - px - fee(px)
            out.append({**{k: r[k] for k in ("event", "day", "h", "ticker")}, "side": "no", "px": px, "pnl": pnl,
                        "fee": fee(px)})
    return out


def maker_trades(rows, p, thr, contested_only=True):
    """Upper bound: passive order at the touch is assumed filled every time (no queue / adverse selection)."""
    out = []
    for r, pm in zip(rows, p):
        if np.isnan(pm):
            continue
        if contested_only and not (0.10 <= r["mid"] <= 0.90):
            continue
        lm = r["later_mid"]
        if pm - r["bid"] >= thr and r["bid"] > 0:
            mo = (lm - r["bid"]) if lm is not None else None
            out.append({"event": r["event"], "day": r["day"], "h": r["h"], "side": "yes", "px": r["bid"],
                        "pnl": r["y"] - r["bid"], "markout5": mo})
        elif r["ask"] - pm >= thr and r["ask"] < 1:
            mo = (r["ask"] - lm) if lm is not None else None
            out.append({"event": r["event"], "day": r["day"], "h": r["h"], "side": "no", "px": 1 - r["ask"],
                        "pnl": r["ask"] - r["y"], "markout5": mo})
    return out


def summarize_trades(tr, n_events_total):
    if not tr:
        return {"n": 0}
    pnl = np.array([t["pnl"] for t in tr]) * 100
    ev = [t["event"] for t in tr]
    dy = [t["day"] for t in tr]
    m, lo, hi = cluster_boot_mean(pnl, ev)
    _, dlo, dhi = cluster_boot_mean(pnl, dy)
    res = {"n": len(tr), "events": len(set(ev)), "mean_c": round(m, 3),
           "ci_event": [round(lo, 3), round(hi, 3)], "ci_day": [round(dlo, 3), round(dhi, 3)],
           "total_usd_1lot": round(float(pnl.sum() / 100), 2),
           "hit_rate": round(float(np.mean(pnl > 0)), 4),
           "per_day_c_sum": {d: round(float(pnl[np.array(dy) == d].sum()), 1) for d in sorted(set(dy))}}
    if "fee" in tr[0]:
        res["mean_fee_c"] = round(float(np.mean([t["fee"] for t in tr]) * 100), 3)
    if "markout5" in tr[0]:
        mo = [t["markout5"] for t in tr if t["markout5"] is not None]
        res["mean_markout5_c"] = round(float(np.mean(mo) * 100), 3) if mo else None
    return res


def score_block(rows, preds, mask, label):
    idx = np.where(mask)[0]
    y = np.array([rows[i]["y"] for i in idx], dtype=float)
    ev = [rows[i]["event"] for i in idx]
    dy = [rows[i]["day"] for i in idx]
    mid = np.array([rows[i]["mid"] for i in idx])
    out = {"label": label, "n": int(len(idx)), "events": len(set(ev)), "days": len(set(dy)),
           "market_ll": round(float(logloss(mid, y).mean()), 5),
           "market_brier": round(float(brier(mid, y).mean()), 5), "models": {}}
    for name, p in preds.items():
        pp = np.asarray(p)[idx]
        ok = ~np.isnan(pp)
        if ok.sum() == 0:
            continue
        yy = y[ok]
        dll = logloss(pp[ok], yy) - logloss(mid[ok], yy)
        dbr = brier(pp[ok], yy) - brier(mid[ok], yy)
        evk = [e for e, o in zip(ev, ok) if o]
        dyk = [d for d, o in zip(dy, ok) if o]
        m, lo, hi = cluster_boot_mean(dll, evk)
        _, dlo, dhi = cluster_boot_mean(dll, dyk)
        bm, blo, bhi = cluster_boot_mean(dbr, evk)
        out["models"][name] = {
            "n": int(ok.sum()),
            "ll": round(float(logloss(pp[ok], yy).mean()), 5),
            "brier": round(float(brier(pp[ok], yy).mean()), 5),
            "dll": round(m, 5), "dll_ci_event": [round(lo, 5), round(hi, 5)],
            "dll_ci_day": [round(dlo, 5), round(dhi, 5)],
            "dbrier": round(bm, 5), "dbrier_ci_event": [round(blo, 5), round(bhi, 5)],
        }
    return out


def settlement_parity(events, cb):
    res = {"events": 0, "contracts": 0, "expval_result_mismatch": 0, "cb_proxy_outcome_disagree": 0,
           "cb_close_outcome_disagree": 0}
    diffs = []
    for e in events.values():
        if (e.get("product_metadata") or {}).get("cadence") != "hourly":
            continue
        ms = e["markets"]
        if any(m.get("result") not in ("yes", "no") for m in ms):
            continue
        v = float(ms[0]["expiration_value"])
        res["events"] += 1
        close = parse_ts(ms[0]["close_time"])
        i = int(np.searchsorted(cb.start, close - 60))
        c = None
        if i < len(cb.start) and cb.start[i] == close - 60:
            c = (cb.open[i], cb.close[i])
        if c:
            diffs.append((c[0] + c[1]) / 2 - v)
        for m in ms:
            K = float(m["floor_strike"])
            res["contracts"] += 1
            if ("yes" if v > K else "no") != m["result"]:
                res["expval_result_mismatch"] += 1
            if c:
                if ("yes" if (c[0] + c[1]) / 2 > K else "no") != m["result"]:
                    res["cb_proxy_outcome_disagree"] += 1
                if ("yes" if c[1] > K else "no") != m["result"]:
                    res["cb_close_outcome_disagree"] += 1
    d = np.array(diffs)
    res["cb_proxy_minus_brti"] = {"n": len(d), "mean": round(float(d.mean()), 2),
                                  "median": round(float(np.median(d)), 2), "std": round(float(d.std()), 2),
                                  "mae": round(float(np.abs(d).mean()), 2),
                                  "p5": round(float(np.percentile(d, 5)), 2),
                                  "p95": round(float(np.percentile(d, 95)), 2)}
    return res


def main():
    rows, cb, events = build_rows()
    rows = model_probs(rows, cb)
    res = {"created_local": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    res["settlement_parity"] = settlement_parity(events, cb)
    res["n_rows_quoted"] = len(rows)
    res["events_sampled"] = len({r["event"] for r in rows})
    contested = np.array([0.10 <= r["mid"] <= 0.90 for r in rows])
    res["n_contested"] = int(contested.sum())
    res["contested_by_h"] = {h: int(sum(1 for r in rows if r["h"] == h and 0.10 <= r["mid"] <= 0.90)) for h in HORIZONS}
    res["contested_by_day"] = {}
    for r in rows:
        if 0.10 <= r["mid"] <= 0.90:
            res["contested_by_day"][r["day"]] = res["contested_by_day"].get(r["day"], 0) + 1
    sp = np.array([r["spread"] for r in rows])[contested]
    res["contested_spread_c"] = {"mean": round(float(sp.mean() * 100), 3), "median": round(float(np.median(sp) * 100), 3),
                                 "share_1c": round(float(np.mean(np.round(sp * 100) == 1)), 4)}
    res["contested_quote_age_s"] = sorted({r["quote_age_s"] for r in rows if 0.10 <= r["mid"] <= 0.90})

    base_models = ["A_1h", "A_4h", "A_24h", "A_ewma60", "A_park4h", "B_emp3d", "B_emp7d"]
    wf_specs = {
        "MKT_recal": ["mid"],
        "C_mkt_A4h": ["mid", "A_4h"],
        "C_mkt_B7d": ["mid", "B_emp7d"],
        "C_mkt_A4h_B7d": ["mid", "A_4h", "B_emp7d"],
        "C_mkt_A1h": ["mid", "A_1h"],
        "C_mkt_A24h": ["mid", "A_24h"],
        "A4h_recal": ["A_4h"],
        "B7d_recal": ["B_emp7d"],
    }
    # walk-forward fitted separately per horizon (different tau) and pooled; use per-horizon fits
    wf_out = {m: np.full(len(rows), np.nan) for m in wf_specs}
    wf_coefs = {}
    for h in HORIZONS:
        sub_idx = [i for i, r in enumerate(rows) if r["h"] == h]
        sub = [rows[i] for i in sub_idx]
        o, c = walk_forward(sub, wf_specs)
        wf_coefs[h] = c
        for m in wf_specs:
            for j, i in enumerate(sub_idx):
                wf_out[m][i] = o[m][j]
    preds = {m: np.array([r[m] for r in rows], dtype=float) for m in base_models}
    preds.update(wf_out)
    res["wf_coefs"] = wf_coefs

    oos = ~np.isnan(wf_out["MKT_recal"])
    res["scores"] = {}
    res["scores"]["contested_all_days"] = score_block(rows, {m: preds[m] for m in base_models}, contested, "contested, all sampled days")
    res["scores"]["contested_oos"] = score_block(rows, preds, contested & oos, "contested, walk-forward OOS days")
    for h in HORIZONS:
        hm = np.array([r["h"] == h for r in rows])
        res["scores"][f"contested_oos_T-{h}m"] = score_block(rows, preds, contested & oos & hm, f"contested OOS T-{h}m")
    allq = np.ones(len(rows), dtype=bool)
    res["scores"]["all_quoted_oos"] = score_block(rows, preds, allq & oos, "all quoted strikes, OOS days")

    # market calibration on contested
    mids = np.array([r["mid"] for r in rows])[contested]
    ys = np.array([r["y"] for r in rows])[contested]
    bins = []
    for lo in np.arange(0.1, 0.9, 0.1):
        m = (mids >= lo) & (mids < lo + 0.1 + (1e-9 if lo > 0.79 else 0))
        if m.sum():
            bins.append({"bin": f"{lo:.1f}-{lo + 0.1:.1f}", "n": int(m.sum()), "mean_mid": round(float(mids[m].mean()), 4),
                         "yes_rate": round(float(ys[m].mean()), 4)})
    res["market_calibration_contested"] = bins

    # trading
    trade_models = base_models + ["C_mkt_A4h", "C_mkt_B7d", "C_mkt_A4h_B7d", "MKT_recal"]
    res["taker"] = {}
    res["maker_upper"] = {}
    for m in trade_models:
        p = preds[m]
        use_oos = m in wf_specs
        rr = [r for r, o in zip(rows, oos) if (o or not use_oos)]
        pp = [x for x, o in zip(p, oos) if (o or not use_oos)]
        res["taker"][m] = {}
        for thr in (0.02, 0.03, 0.05):
            for slip in (0.0, 0.005, 0.01):
                tr = taker_trades(rr, pp, thr, slip)
                res["taker"][m][f"thr{int(thr * 100)}_slip{slip * 100:.1f}"] = summarize_trades(tr, 0)
        res["maker_upper"][m] = {}
        for thr in (0.02, 0.03, 0.05):
            res["maker_upper"][m][f"thr{int(thr * 100)}"] = summarize_trades(maker_trades(rr, pp, thr), 0)

    # staleness check: does the market move toward the model after the decision?
    # corr between (model - mid) and (mid_5min_later - mid) on contested rows
    res["stale_quote_check"] = {}
    lm = np.array([r["later_mid"] if r["later_mid"] is not None else np.nan for r in rows])
    mid_all = np.array([r["mid"] for r in rows])
    for m in ("A_1h", "A_4h", "A_24h", "B_emp7d"):
        p = preds[m]
        ok = contested & ~np.isnan(lm) & ~np.isnan(p)
        x = p[ok] - mid_all[ok]
        ymv = lm[ok] - mid_all[ok]
        res["stale_quote_check"][m] = {"n": int(ok.sum()),
                                       "corr_edge_vs_5m_mid_move": round(float(np.corrcoef(x, ymv)[0, 1]), 4),
                                       "slope": round(float(np.polyfit(x, ymv, 1)[0]), 4),
                                       "mean_abs_5m_mid_move_c": round(float(np.mean(np.abs(ymv)) * 100), 3)}
    # ---- sensitivity: market quote from the candle ending exactly at t (fresh) instead of strictly before
    fr = {}
    sel = [i for i, r in enumerate(rows) if r["fresh_mid"] is not None and 0.10 <= r["fresh_mid"] <= 0.90]
    yv = np.array([rows[i]["y"] for i in sel], dtype=float)
    fm = np.array([rows[i]["fresh_mid"] for i in sel])
    bm = np.array([rows[i]["mid"] for i in sel])
    evs_ = [rows[i]["event"] for i in sel]
    fr["n"] = len(sel)
    fr["market_ll_fresh"] = round(float(logloss(fm, yv).mean()), 5)
    fr["market_ll_strict_before_same_rows"] = round(float(logloss(bm, yv).mean()), 5)
    fr["mean_abs_mid_diff_c"] = round(float(np.mean(np.abs(fm - bm)) * 100), 3)
    fr["models"] = {}
    for m in base_models:
        p = preds[m][sel]
        d = logloss(p, yv) - logloss(fm, yv)
        mm, lo, hi = cluster_boot_mean(d, evs_)
        fr["models"][m] = {"dll_vs_fresh_mid": round(mm, 5), "ci_event": [round(lo, 5), round(hi, 5)]}
    # taker at fresh touch
    fr["taker_fresh_touch"] = {}
    for m in ("A_4h", "A_park4h", "B_emp3d", "B_emp7d"):
        fr["taker_fresh_touch"][m] = {}
        for thr in (0.02, 0.03, 0.05):
            tr = []
            for i in sel:
                r = rows[i]
                pm = preds[m][i]
                if pm - r["fresh_mid"] >= thr:
                    px = r["fresh_ask"]
                    tr.append({"event": r["event"], "day": r["day"], "side": "yes", "pnl": r["y"] - px - fee(px), "fee": fee(px)})
                elif r["fresh_mid"] - pm >= thr:
                    px = 1 - r["fresh_bid"]
                    tr.append({"event": r["event"], "day": r["day"], "side": "no", "pnl": (1 - r["y"]) - px - fee(px), "fee": fee(px)})
            fr["taker_fresh_touch"][m][f"thr{int(thr * 100)}"] = summarize_trades(tr, 0)
    res["fresh_quote_sensitivity"] = fr

    # ---- incremental skill of blends over a market-only walk-forward recalibration
    inc = {}
    oos_mask = contested & oos
    yall = np.array([r["y"] for r in rows], dtype=float)
    evall = np.array([r["event"] for r in rows])
    dyall = np.array([r["day"] for r in rows])
    for scope, msk in (("all", oos_mask), ("T-30m", oos_mask & np.array([r["h"] == 30 for r in rows])),
                       ("T-15m", oos_mask & np.array([r["h"] == 15 for r in rows]))):
        inc[scope] = {"n": int(msk.sum())}
        for m in ("C_mkt_A4h", "C_mkt_B7d", "C_mkt_A4h_B7d", "C_mkt_A1h", "C_mkt_A24h"):
            d = logloss(preds[m][msk], yall[msk]) - logloss(preds["MKT_recal"][msk], yall[msk])
            mm, lo, hi = cluster_boot_mean(d, evall[msk])
            _, dlo, dhi = cluster_boot_mean(d, dyall[msk])
            inc[scope][m] = {"dll_vs_mkt_recal": round(mm, 5), "ci_event": [round(lo, 5), round(hi, 5)],
                             "ci_day": [round(dlo, 5), round(dhi, 5)]}
    res["blend_incremental_vs_market_recal"] = inc

    # ---- directional baseline: always buy YES / always buy NO at the touch on contested rows
    base = {}
    for scope, msk in (("all_days", contested), ("oos_days", oos_mask)):
        idx = np.where(msk)[0]
        yy = np.array([rows[i]["y"] - rows[i]["ask"] - fee(rows[i]["ask"]) for i in idx]) * 100
        nn = np.array([(1 - rows[i]["y"]) - (1 - rows[i]["bid"]) - fee(1 - rows[i]["bid"]) for i in idx]) * 100
        ev_ = [rows[i]["event"] for i in idx]
        m1, lo1, hi1 = cluster_boot_mean(yy, ev_)
        m2, lo2, hi2 = cluster_boot_mean(nn, ev_)
        base[scope] = {"n": int(len(idx)),
                       "yes_rate": round(float(np.mean([rows[i]["y"] for i in idx])), 4),
                       "mean_mid": round(float(np.mean([rows[i]["mid"] for i in idx])), 4),
                       "always_yes_taker_c": round(m1, 3), "always_yes_ci_event": [round(lo1, 3), round(hi1, 3)],
                       "always_no_taker_c": round(m2, 3), "always_no_ci_event": [round(lo2, 3), round(hi2, 3)]}
    # side split of taker trades
    base["taker_side_split"] = {}
    for m in ("A_4h", "A_park4h", "B_emp3d", "C_mkt_A4h_B7d", "MKT_recal"):
        use_oos = m in wf_specs
        rr = [r for r, o in zip(rows, oos) if (o or not use_oos)]
        pp = [x for x, o in zip(preds[m], oos) if (o or not use_oos)]
        base["taker_side_split"][m] = {}
        for thr in (0.02, 0.05):
            tr = taker_trades(rr, pp, thr)
            base["taker_side_split"][m][f"thr{int(thr * 100)}"] = {
                side: {"n": len(s), "mean_c": round(float(np.mean([t["pnl"] for t in s]) * 100), 3) if s else None}
                for side in ("yes", "no") for s in [[t for t in tr if t["side"] == side]]}
    res["directional_baseline"] = base

    # ---- BTC drift from decision time to settlement, all settled hourly events vs sampled
    sampled = {r["event"] for r in rows}
    drift = {}
    allev = []
    for e in events.values():
        if (e.get("product_metadata") or {}).get("cadence") != "hourly":
            continue
        ms = e["markets"]
        if any(m.get("result") not in ("yes", "no") for m in ms):
            continue
        close = parse_ts(ms[0]["close_time"])
        v = float(ms[0]["expiration_value"])
        allev.append({"event": e["event_ticker"], "sampled": e["event_ticker"] in sampled,
                      "mv30": v - cb.spot(close - 1800), "mv15": v - cb.spot(close - 900)})
    for grp in ("all", "sampled", "unsampled"):
        rr = [a for a in allev if grp == "all" or a["sampled"] == (grp == "sampled")]
        drift[grp] = {}
        for key in ("mv30", "mv15"):
            x = np.array([a[key] for a in rr])
            drift[grp][key] = {"n": len(x), "mean_usd": round(float(x.mean()), 2),
                               "share_up": round(float(np.mean(x > 0)), 4),
                               "t": round(float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), 2)}
    res["btc_drift_to_settlement"] = drift

    (D / "results.json").write_text(json.dumps(res, indent=1, default=str))
    for key in ("fresh_quote_sensitivity", "blend_incremental_vs_market_recal", "directional_baseline",
                "btc_drift_to_settlement"):
        print(key, json.dumps(res[key]))
    # compact print
    print(json.dumps({k: res[k] for k in ("settlement_parity", "n_rows_quoted", "events_sampled", "n_contested",
                                          "contested_by_h", "contested_by_day", "contested_spread_c")}, indent=1))
    for k, blk in res["scores"].items():
        print("==", k, "n", blk["n"], "events", blk["events"], "mkt LL", blk["market_ll"], "mkt Brier", blk["market_brier"])
        for m, v in blk["models"].items():
            print(f"  {m:16s} n={v['n']:4d} LL={v['ll']:.5f} dLL={v['dll']:+.5f} ev{v['dll_ci_event']} day{v['dll_ci_day']} dBrier={v['dbrier']:+.5f}")
    print("calibration", res["market_calibration_contested"])
    for m, d in res["taker"].items():
        print("TAKER", m, {k: (v.get("n"), v.get("mean_c"), v.get("ci_event")) for k, v in d.items()})
    for m, d in res["maker_upper"].items():
        print("MAKER", m, {k: (v.get("n"), v.get("mean_c"), v.get("ci_event"), v.get("mean_markout5_c")) for k, v in d.items()})
    print("stale", res["stale_quote_check"])
    print("coefs", json.dumps(wf_coefs)[:3000])


if __name__ == "__main__":
    main()
