#!/usr/bin/env python3
"""Equity volatility risk premium (VRP) and VIX term-structure timing: falsification.

$0 offline study. Data: Yahoo Finance public chart JSON (daily OHLCV + adjusted close),
2011-01-03 .. 2026-12-24, for ^VIX, ^VIX3M, ^VIX6M, ^VIX9D, ^VVIX, ^SKEW, SVXY, VIXY, VIXM,
VXX, UVXY, SPY, SHY, BIL, SVIX; FRED DGS3MO reused from data/spl101/. Cached gzipped under
data/spl136/ (gitignored).

Primary regime: post-Volmageddon, 2018-03-01 .. 2026-12-24 (SVXY at -0.5x from 2018-02-28).
  In-sample 2018-03-01 .. 2022-12-31, held-out OOS 2023-01-01 .. 2026-12-24.
Secondary diagnostic: full history 2012 .. 2026, with SVXY split into its -1x era
  (through 2018-02-27) and its -0.5x era. The two leverage regimes are never pooled
  for an SVXY verdict.

Execution: signal from day-t closes, traded at the t+1 OPEN (primary). The overnight leg
into t+1 is still held by the old position. Sensitivity: trade at the t+1 CLOSE.
Costs: 10 bp/side primary, 20 and 25 bp/side stress, exact break-even bp/side.
Short ETP legs: 0% short-proceeds rebate (small US retail) and 5%/yr or 10%/yr borrow fee.
Statistics: stationary block bootstrap (mean block 10 sessions, 2000 resamples), 95% CIs on
excess Sharpe over T-bills, Sharpe difference vs SPY buy-and-hold and vs SVXY buy-and-hold,
Benjamini-Hochberg FDR across all pre-registered sleeves in OOS.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "spl136"
OUT_JSON = CACHE / "results.json"
FRED = ROOT / "data" / "spl101" / "DGS3MO.csv"

TICKERS = ["^VIX", "^VIX3M", "^VXV", "^VIX6M", "^VIX9D", "^VVIX", "^SKEW",
           "SVXY", "VIXY", "VIXM", "VXX", "UVXY", "SPY", "SHY", "BIL", "SVIX"]
ASSETS = ["SVXY", "VIXM", "VIXY", "SPY", "UVXY", "VXX"]
START = "2011-01-01"
END = "2026-12-24"
POST_START = "2018-03-01"
IS_END = "2022-12-31"
OOS_START = "2023-01-01"
FULL_START = "2012-01-03"
SVXY_1X_END = "2018-02-27"
ANN = 252
N_BOOT = 2000
MEAN_BLOCK = 10
SEED = 20261228
COST = 10.0

EVENTS = {
    "yen_carry_aug2024": ("2024-08-01", "2024-08-15"),
    "tariff_apr2025": ("2025-04-01", "2025-04-15"),
    "covid_feb_mar2020": ("2020-02-19", "2020-03-23"),
    "volmageddon_feb2018": ("2018-02-01", "2018-02-09"),
}


# ------------------------------------------------------------------ data
def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def load():
    CACHE.mkdir(parents=True, exist_ok=True)
    p1 = int(pd.Timestamp(START, tz="UTC").timestamp())
    p2 = int(pd.Timestamp("2026-12-28", tz="UTC").timestamp())
    calls = 0
    raw, avail = {}, {}
    for t in TICKERS:
        f = CACHE / ("yahoo_" + t + ".json.gz")
        if not f.exists():
            f.write_bytes(gzip.compress(_get(
                "https://query1.finance.yahoo.com/v8/finance/chart/" + urllib.parse.quote(t) +
                "?period1=%d&period2=%d&interval=1d&events=div%%2Csplit" % (p1, p2)), 9))
            calls += 1
            time.sleep(0.4)
        d = json.loads(gzip.decompress(f.read_bytes()))["chart"]["result"][0]
        if not d.get("timestamp"):
            avail[t] = {"rows": 0}
            continue
        q = d["indicators"]["quote"][0]
        tz = d["meta"].get("exchangeTimezoneName", "America/New_York")
        idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert(tz).normalize().tz_localize(None)
        df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
                           "adjclose": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx)
        df = df[~df.index.duplicated(keep="last")]
        df = df[(df.index >= START) & (df.index <= END)]
        raw[t] = df
        ok = df.dropna(subset=["close"])
        splits = {pd.to_datetime(int(k), unit="s").strftime("%Y-%m-%d"): v.get("splitRatio")
                  for k, v in ((d.get("events") or {}).get("splits") or {}).items()}
        avail[t] = {"rows": int(len(ok)), "first": str(ok.index[0].date()), "last": str(ok.index[-1].date()),
                    "splits": splits}
    tb = pd.read_csv(FRED, na_values=["."])
    tb.columns = ["date", "rate"]
    tb["date"] = pd.to_datetime(tb["date"])
    tb = tb.set_index("date")["rate"].astype(float)
    return raw, tb, calls, avail


def panel(raw, tb):
    cal = raw["SPY"].dropna(subset=["close"]).index
    ac, ao = {}, {}
    for t, df in raw.items():
        x = df.reindex(cal)
        ac[t] = x["adjclose"]
        ao[t] = x["open"] * x["adjclose"] / x["close"]
    ac = pd.DataFrame(ac)
    ao = pd.DataFrame(ao)
    gaps = {}
    for t in ["^VIX", "^VIX3M", "^VIX6M", "^VIX9D", "^VVIX", "^SKEW"]:
        gaps[t] = int(ac[t].isna().sum())
        ac[t] = ac[t].ffill()          # causal: isolated missing index closes carried from prior close
    y = tb.reindex(cal.union(tb.index)).ffill().reindex(cal)
    rf = ((y.shift(1) / 100.0) / ANN).bfill()   # previous published 3M T-bill yield / 252
    return cal, ac, ao, rf, gaps


def build_signals(ac):
    s = pd.DataFrame(index=ac.index)
    s["vix"] = ac["^VIX"]
    s["vix3m"] = ac["^VIX3M"]
    s["vix9d"] = ac["^VIX9D"]
    s["vix6m"] = ac["^VIX6M"]
    s["vvix"] = ac["^VVIX"]
    s["ratio"] = s["vix"] / s["vix3m"]
    s["ratio2"] = s["ratio"].rolling(2, min_periods=2).mean()
    s["ratio5"] = s["ratio"].rolling(5, min_periods=5).mean()
    s["r9"] = s["vix9d"] / s["vix"]
    spy_r = ac["SPY"].pct_change(fill_method=None)
    s["rv21"] = spy_r.rolling(21, min_periods=21).std(ddof=1) * math.sqrt(ANN) * 100.0
    s["vrp"] = s["vix"] - s["rv21"]
    return s


# ------------------------------------------------------------------ sleeves
def flag(cond, *inputs):
    """Boolean -> float, NaN inputs -> 0 (risk-off)."""
    ok = np.ones(len(cond), dtype=bool)
    for x in inputs:
        ok &= np.isfinite(np.asarray(x, dtype=float))
    return pd.Series(np.where(ok & np.asarray(cond, dtype=bool), 1.0, 0.0), index=cond.index)


def rolling_beta(y, x, win=63):
    c = y.rolling(win, min_periods=win).cov(x)
    v = x.rolling(win, min_periods=win).var()
    return c / v


def build_sleeves(sig, ac):
    """Returns dict name -> dict(family, W target weights decided at close t, borrow, short_leg)."""
    idx = sig.index
    S = {}

    def add(name, fam, weights, borrow=0.0, short=False, note=""):
        W = pd.DataFrame(0.0, index=idx, columns=ASSETS)
        for a, w in weights.items():
            W[a] = pd.Series(w, index=idx).astype(float).fillna(0.0) if not np.isscalar(w) else float(w)
        S[name] = {"family": fam, "W": W, "borrow": borrow, "short": short, "note": note}

    r, r2, r5, r9 = sig["ratio"], sig["ratio2"], sig["ratio5"], sig["r9"]
    # Family 1: long-only SVXY, contango-gated, T-bills when off
    for thr in (0.85, 0.90, 0.95, 1.00):
        add("F1_ratio<%.2f" % thr, "F1", {"SVXY": flag(r < thr, r)})
    for thr in (0.85, 0.90, 0.95, 1.00):
        add("F1_ratio2d<%.2f" % thr, "F1", {"SVXY": flag(r2 < thr, r2)})
    for thr in (0.85, 0.90, 0.95, 1.00):
        add("F1_ratio5d<%.2f" % thr, "F1", {"SVXY": flag(r5 < thr, r5)})
    for thr in (0.90, 0.95, 1.00):
        add("F1_vix9d/vix<%.2f" % thr, "F1", {"SVXY": flag(r9 < thr, r9)})
    for thr in (15, 20, 25):
        add("F1_vix<%d&ratio<0.95" % thr, "F1", {"SVXY": flag((sig["vix"] < thr) & (r < 0.95), sig["vix"], r)})
    for thr in (0, 2, 4):
        add("F1_vrp>%d&ratio<0.95" % thr, "F1", {"SVXY": flag((sig["vrp"] > thr) & (r < 0.95), sig["vrp"], r)})
    for thr in (110, 100):
        add("F1_ratio<0.95&vvix<%d" % thr, "F1", {"SVXY": flag((r < 0.95) & (sig["vvix"] < thr), r, sig["vvix"])})

    # Family 2: SVXY in contango, long VIXM / VIXY in backwardation
    for lv in ("VIXM", "VIXY"):
        on_sv = flag(r < 1.00, r)
        on_lv = flag(r > 1.00, r)
        add("F2_svxy<1.00/%s>1.00" % lv, "F2", {"SVXY": on_sv, lv: on_lv})
        on_lv = flag(r > 1.05, r)
        add("F2_svxy<1.00/%s>1.05" % lv, "F2", {"SVXY": on_sv, lv: on_lv})

    # Family 3: SPY timing and 80/20 SPY + gated SVXY
    for thr in (0.90, 0.95, 1.00, 1.05):
        add("F3_spy_if_ratio<%.2f" % thr, "F3", {"SPY": flag(r < thr, r)})
    for thr in (0.90, 0.95, 1.00):
        add("F3_80spy+20svxy_ratio<%.2f" % thr, "F3", {"SPY": 0.8, "SVXY": 0.2 * flag(r < thr, r)})

    # Family 4: curve-slope pairs (long-only calendar proxy, and short VIXY leg)
    b_sv = rolling_beta(ac["SVXY"].pct_change(fill_method=None), ac["VIXM"].pct_change(fill_method=None))
    w_sv = (1.0 / (1.0 - b_sv)).clip(0.05, 0.95)
    w_sv = w_sv.where(b_sv < 0, 0.5).fillna(0.5)
    b_vm = rolling_beta(ac["VIXM"].pct_change(fill_method=None), ac["VIXY"].pct_change(fill_method=None))
    w_vm = (1.0 / (1.0 + b_vm)).clip(0.05, 0.95).where(b_vm > 0, 0.5).fillna(0.5)
    gates = {"always": pd.Series(1.0, index=idx), "contango": flag(r < 1.00, r)}
    for g, gf in gates.items():
        add("F4_50svxy+50vixm_%s" % g, "F4", {"SVXY": 0.5 * gf, "VIXM": 0.5 * gf})
        add("F4_betamatched_svxy+vixm_%s" % g, "F4", {"SVXY": w_sv * gf, "VIXM": (1 - w_sv) * gf})
        for bfee in (0.05, 0.10):
            tag = "borrow%d" % int(bfee * 100)
            add("F4_shortVIXY+longVIXM_50/50_%s_%s" % (g, tag), "F4",
                {"VIXY": -0.5 * gf, "VIXM": 0.5 * gf}, borrow=bfee, short=True)
            add("F4_shortVIXY+longVIXM_betamatched_%s_%s" % (g, tag), "F4",
                {"VIXY": -(1 - w_vm) * gf, "VIXM": w_vm * gf}, borrow=bfee, short=True)
    # benchmarks (not in the FDR family)
    add("BH_SVXY", "BENCH", {"SVXY": 1.0})
    add("BH_SPY", "BENCH", {"SPY": 1.0})
    add("BH_VIXM", "BENCH", {"VIXM": 1.0})
    return S, {"beta_svxy_vixm_median": float(b_sv.loc[POST_START:].median()),
               "beta_vixm_vixy_median": float(b_vm.loc[POST_START:].median())}


# ------------------------------------------------------------------ execution
def simulate(W, ac, ao, rf, mode, borrow=0.0):
    """Dollar accounting with drifting weights. Single-asset sleeves trade only when the target changes;
    multi-asset sleeves (blends, pairs) also rebalance to target at the first execution of each month.
    mode 'open': target decided at close t is traded at the open of t+1.
    mode 'close': target decided at close t is traded at the close of t+1.
    Short legs: proceeds earn 0% (rebate 0), own cash earns rf, borrow fee on short market value.
    Returns gross daily returns (before trading cost), traded notional / equity, risky exposure."""
    cols = list(W.columns)
    T = W.fillna(0.0).values
    C = ac[cols].values
    O = ao[cols].values
    RF = rf.values
    n = len(C)
    h = np.zeros(len(cols))
    cash = 1.0   # total cash including restricted short proceeds
    proceeds = 0.0
    last_t = np.zeros(len(cols))
    gross = np.zeros(n)
    traded = np.zeros(n)
    expo = np.zeros(n)

    def equity(px):
        return cash + float(np.nansum(h * px))   # cash already includes short proceeds

    month = W.index.month.values

    def trade_to(tgt, px, i, E_prev_unused=None):
        nonlocal h, cash, proceeds, last_t
        # multi-asset targets (blends, pairs) are also reset to target weights at the first
        # execution of each calendar month; single-asset 0/1 sleeves only trade on target changes
        monthly = (int(np.sum(np.abs(tgt) > 1e-12)) >= 2 or (0 < np.abs(tgt).sum() < 1 - 1e-12)) and month[i] != month[i - 1]
        if np.allclose(tgt, last_t, atol=1e-12) and not monthly:
            return
        # an asset not yet listed (NaN price) cannot be traded: stay put and retry next session
        if np.any((np.abs(tgt) > 0) & ~np.isfinite(px)):
            return
        px = np.where(np.isfinite(px), px, 0.0)
        E = equity(px)
        new_h = np.where(px > 0, tgt * E / np.where(px > 0, px, 1.0), 0.0)
        old_val = np.nan_to_num(h * px)
        new_val = new_h * px
        traded[i] += float(np.abs(new_val - old_val).sum()) / E if E > 0 else 0.0
        cash -= float((new_val - old_val).sum())
        h = new_h
        proceeds = float(-new_val[new_val < 0].sum())   # short proceeds reset at trade; earn 0%
        last_t = tgt.copy()

    for i in range(1, n):
        E0 = equity(C[i - 1])
        if mode == "open":
            # overnight: previous close -> open, old holdings
            cash += (cash - proceeds) * RF[i] / 2.0
            trade_to(T[i - 1], O[i], i)
            # intraday borrow half
            sv = float(-np.nansum(np.minimum(h * O[i], 0.0)))
            cash -= sv * borrow / ANN / 2.0
            cash += (cash - proceeds) * RF[i] / 2.0
            sv = float(-np.nansum(np.minimum(h * C[i], 0.0)))
            cash -= sv * borrow / ANN / 2.0
        else:
            cash += (cash - proceeds) * RF[i]
            sv = float(-np.nansum(np.minimum(h * C[i], 0.0)))
            cash -= sv * borrow / ANN
            trade_to(T[i - 1], C[i], i)
        E1 = equity(C[i])
        gross[i] = E1 / E0 - 1.0 if E0 > 0 else 0.0
        vals = np.nan_to_num(h * C[i])
        expo[i] = float(np.abs(vals).sum()) / E1 if E1 > 0 else 0.0
    # trading cost is proportional to equity at trade; traded[] already / equity at trade.
    # Cost hits equity at the trade and compounds; approximate by subtracting traded * c from that day's return.
    return pd.Series(gross, index=W.index), pd.Series(traded, index=W.index), pd.Series(expo, index=W.index)


def net_of_cost(gross, traded, bps):
    return gross - traded * bps / 1e4


# ------------------------------------------------------------------ stats
def sharpe(ex):
    ex = np.asarray(ex, float)
    sd = ex.std(ddof=1)
    return ex.mean() / sd * math.sqrt(ANN) if sd > 0 else np.nan


def cagr(r):
    r = np.asarray(r, float)
    return float(np.prod(1 + r) ** (ANN / len(r)) - 1)


def maxdd(r):
    eq = np.cumprod(1 + np.asarray(r, float))
    return float(np.min(eq / np.maximum.accumulate(eq) - 1))


def stationary_indices(n, rng, B=N_BOOT, mean_block=MEAN_BLOCK):
    p = 1.0 / mean_block
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, size=B)
    newblk = rng.random((B, n)) < p
    rnd = rng.integers(0, n, size=(B, n))
    for t in range(1, n):
        cont = (idx[:, t - 1] + 1) % n
        idx[:, t] = np.where(newblk[:, t], rnd[:, t], cont)
    return idx


def boot_stats(ex, bench_spy, bench_svxy, bidx):
    """Sharpe and Sharpe differences on precomputed stationary bootstrap indices."""
    def sh_rows(x):
        m = x.mean(axis=1)
        sd = x.std(axis=1, ddof=1)
        return np.where(sd > 0, m / sd * math.sqrt(ANN), np.nan)
    bs = sh_rows(ex[bidx])
    bsp = sh_rows(bench_spy[bidx])
    bsv = sh_rows(bench_svxy[bidx])
    s0 = sharpe(ex)
    out = {"sharpe": float(s0),
           "sharpe_ci": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]}
    # centered one-sided bootstrap p-value for H0: Sharpe <= 0
    out["p_excess"] = float((1 + np.sum((bs - s0) >= s0)) / (len(bs) + 1))
    for nm, b, b0 in (("spy", bsp, bench_spy), ("svxy", bsv, bench_svxy)):
        d = bs - b
        d0 = s0 - sharpe(b0)
        out["dsharpe_vs_" + nm] = float(d0)
        out["dsharpe_vs_%s_ci" % nm] = [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]
        out["p_vs_" + nm] = float((1 + np.sum((d - d0) >= d0)) / (len(d) + 1))
    return out


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return np.minimum(q, 1.0)


def breakeven_bps(gross, traded, rf, mask):
    ex0 = (gross[mask] - rf[mask]).mean()
    drag = traded[mask].mean() / 1e4
    if drag <= 0:
        return None
    return float(ex0 / drag)


def perf(r, rf, mask):
    rr = r[mask]
    ff = rf[mask]
    ex = rr - ff
    return {"cagr": cagr(rr), "tbill_cagr": cagr(ff), "excess_cagr": cagr(rr) - cagr(ff),
            "vol": float(rr.std(ddof=1) * math.sqrt(ANN)), "sharpe": sharpe(ex), "max_dd": maxdd(rr),
            "arith_excess_ann": float(ex.mean() * ANN)}


def window_stats(r, a, b):
    x = r.loc[a:b]
    return {"ret": float((1 + x).prod() - 1), "max_dd": maxdd(x), "worst_day": float(x.min()),
            "worst_day_date": str(x.idxmin().date())}


def yearly(r, rf):
    out = {}
    for y, g in r.groupby(r.index.year):
        f = rf.reindex(g.index)
        out[str(y)] = {"ret": float((1 + g).prod() - 1), "tbill": float((1 + f).prod() - 1),
                       "sharpe": sharpe(g - f), "max_dd": maxdd(g)}
    return out


# ------------------------------------------------------------------ driver
def masks_for(cal):
    m = {}
    m["IS"] = (cal >= POST_START) & (cal <= IS_END)
    m["OOS"] = (cal >= OOS_START) & (cal <= END)
    m["POST"] = (cal >= POST_START) & (cal <= END)
    m["FULL"] = (cal >= FULL_START) & (cal <= END)
    m["SVXY_1X"] = (cal >= FULL_START) & (cal <= SVXY_1X_END)
    m["SVXY_HALF"] = (cal >= "2018-02-28") & (cal <= END)
    return {k: np.asarray(v) for k, v in m.items()}


def run_all(S, ac, ao, rf, mode):
    out = {}
    for nm, sp in S.items():
        g, tr, ex = simulate(sp["W"], ac, ao, rf, mode, sp["borrow"])
        out[nm] = {"gross": g, "traded": tr, "expo": ex}
    return out


def evaluate_window(runs, S, rf, spy_net, svxy_net, mask, cal, bidx, cost=COST, boot=True):
    res = {}
    names = list(S.keys())
    rf_w = rf[mask]
    for nm in names:
        g = runs[nm]["gross"]
        tr = runs[nm]["traded"]
        net = net_of_cost(g, tr, cost)
        p = perf(net, rf, mask)
        yrs = mask.sum() / ANN
        p["turnover_oneway_yr"] = float(tr[mask].sum() / 2.0 / yrs)
        p["avg_gross_exposure"] = float(runs[nm]["expo"][mask].mean())
        p["breakeven_bps_side_vs_tbill"] = breakeven_bps(g, tr, rf, mask)
        p["time_in_market"] = float((runs[nm]["expo"][mask] > 0.01).mean())
        if boot:
            ex = (net[mask] - rf_w).values
            p.update(boot_stats(ex, (spy_net[mask] - rf_w).values, (svxy_net[mask] - rf_w).values, bidx))
        res[nm] = p
    # BH across pre-registered sleeves only
    fam = [nm for nm in names if S[nm]["family"] != "BENCH"]
    if boot:
        q = bh([res[nm]["p_excess"] for nm in fam])
        qs = bh([res[nm]["p_vs_spy"] for nm in fam])
        for nm, a, b in zip(fam, q, qs):
            res[nm]["bh_q_excess"] = float(a)
            res[nm]["bh_q_vs_spy"] = float(b)
    return res


def data_audit(cal, ac, ao, avail, gaps):
    aud = {"availability": avail, "index_missing_on_spy_calendar_ffilled": gaps}
    sv = ac["SVXY"].pct_change(fill_method=None)
    vy = ac["VIXY"].pct_change(fill_method=None)
    vm = ac["VIXM"].pct_change(fill_method=None)
    df = pd.DataFrame({"sv": sv, "vy": vy, "vm": vm})
    beta_year = {}
    for y, g in df.groupby(df.index.year):
        g = g.dropna()
        if len(g) > 20:
            beta_year[str(y)] = {"svxy_on_vixy": float(np.polyfit(g["vy"], g["sv"], 1)[0]),
                                 "svxy_on_vixm": float(np.polyfit(g["vm"], g["sv"], 1)[0])}
    aud["svxy_beta_by_year"] = beta_year
    for lab, a, b in (("minus1x_2012_2018-02-05", "2012-01-01", "2018-02-05"),
                      ("transition_2018-02-06_2018-02-27", "2018-02-06", "2018-02-27"),
                      ("half_2018-03-01_2026", POST_START, END)):
        g = df.loc[a:b].dropna()
        aud["beta_" + lab] = float(np.polyfit(g["vy"], g["sv"], 1)[0])
    # split adjustment: close-to-close ratio on split dates should be an ordinary daily move
    sp = avail["SVXY"]["splits"]
    chk = {}
    s = ac["SVXY"]
    for d, ratio in sp.items():
        ts = pd.Timestamp(d)
        if ts in s.index:
            i = s.index.get_loc(ts)
            chk[d] = {"split": ratio, "adjclose_ratio": float(s.iloc[i] / s.iloc[i - 1])}
    aud["svxy_split_day_adjclose_ratio"] = chk
    aud["svxy_worst_days"] = {str(k.date()): float(v) for k, v in sv.loc["2012":].nsmallest(5).items()}
    # cash proxy check: BIL / SHY total return vs DGS3MO accrual
    return aud


def main():
    t0 = time.time()
    raw, tb, calls, avail = load()
    cal, ac, ao, rf, gaps = panel(raw, tb)
    sig = build_signals(ac)
    S, betas = build_sleeves(sig, ac)
    M = masks_for(cal)
    res = {"meta": {"download_calls": calls, "calendar_first": str(cal[0].date()), "calendar_last": str(cal[-1].date()),
                    "n_sessions": int(len(cal)), "n_boot": N_BOOT, "mean_block": MEAN_BLOCK,
                    "windows": {k: [str(cal[v][0].date()), str(cal[v][-1].date()), int(v.sum())] for k, v in M.items()},
                    "n_preregistered": int(sum(1 for v in S.values() if v["family"] != "BENCH"))},
           "pair_betas": betas}
    res["audit"] = data_audit(cal, ac, ao, avail, gaps)

    runs = {mode: run_all(S, ac, ao, rf, mode) for mode in ("open", "close")}

    rng = np.random.default_rng(SEED)
    bidx = {k: stationary_indices(int(M[k].sum()), rng) for k in ("IS", "OOS", "POST", "FULL", "SVXY_1X", "SVXY_HALF")}

    results = {}
    for mode in ("open", "close"):
        R = runs[mode]
        spy_net = net_of_cost(R["BH_SPY"]["gross"], R["BH_SPY"]["traded"], COST)
        svxy_net = net_of_cost(R["BH_SVXY"]["gross"], R["BH_SVXY"]["traded"], COST)
        for win in ("IS", "OOS", "POST", "FULL", "SVXY_1X", "SVXY_HALF"):
            for cost in ((COST, 20.0, 25.0) if win in ("OOS", "IS") else (COST,)):
                key = "%s|%s|%dbp" % (mode, win, int(cost))
                results[key] = evaluate_window(R, S, rf, spy_net, svxy_net, M[win], cal, bidx[win], cost=cost,
                                               boot=(cost == COST))
    res["results"] = results

    # events, yearly, for primary open execution at 10bp
    R = runs["open"]
    ev, yr, sens = {}, {}, {}
    for nm in S:
        net = net_of_cost(R[nm]["gross"], R[nm]["traded"], COST)
        ev[nm] = {k: window_stats(net, a, b) for k, (a, b) in EVENTS.items()}
        yr[nm] = yearly(net[M["FULL"]], rf[M["FULL"]])
        nc = net_of_cost(runs["close"][nm]["gross"], runs["close"][nm]["traded"], COST)
        sens[nm] = {"oos_open_cagr": cagr(net[M["OOS"]]), "oos_close_cagr": cagr(nc[M["OOS"]]),
                    "oos_open_sharpe": sharpe((net[M["OOS"]] - rf[M["OOS"]])),
                    "oos_close_sharpe": sharpe((nc[M["OOS"]] - rf[M["OOS"]]))}
    res["events_open_10bp"] = ev
    res["yearly_open_10bp"] = yr
    res["exec_sensitivity"] = sens
    res["tbill_events"] = {k: float((1 + rf.loc[a:b]).prod() - 1) for k, (a, b) in EVENTS.items()}

    # signal diagnostics
    dg = {}
    for win in ("IS", "OOS", "FULL"):
        rr = sig["ratio"][M[win]]
        dg[win] = {"ratio_median": float(rr.median()), "share_ratio_lt_1": float((rr < 1).mean()),
                   "share_ratio_lt_0.9": float((rr < 0.9).mean()),
                   "vix_median": float(sig["vix"][M[win]].median()),
                   "vrp_median": float(sig["vrp"][M[win]].median())}
    # next-day SVXY open-to-open? simple: SVXY close-to-close return on day t+2 by ratio bucket at t (next-close aligned)
    fwd = ac["SVXY"].pct_change(fill_method=None).shift(-2)
    bk = pd.cut(sig["ratio"], [0, 0.85, 0.9, 0.95, 1.0, 1.05, 10])
    for win in ("IS", "OOS"):
        dg["fwd_svxy_t+2_by_ratio_" + win] = {
            str(k): {"mean_bps": float(fwd[M[win] & (bk == k)].mean() * 1e4), "n": int((M[win] & (bk == k)).sum())}
            for k in bk.cat.categories}
    res["diagnostics"] = dg

    res["meta"]["runtime_s"] = time.time() - t0
    OUT_JSON.write_text(json.dumps(res, indent=1, default=float))
    print("runtime %.1fs, sleeves %d, prereg %d, calls %d" % (res["meta"]["runtime_s"], len(S),
                                                             res["meta"]["n_preregistered"], calls))


if __name__ == "__main__":
    main()

