#!/usr/bin/env python3
"""Falsify volatility-managed portfolios (Moreira & Muir 2017), multi-asset risk parity, and
volatility-managed sector momentum (Barroso & Santa-Clara 2015) on REAL cached Yahoo daily
open / close / adjclose (total return incl. distributions) and cached Binance BTCUSDT perp daily klines.

Families (pre-registered, 173 sleeves):
 1. Single-asset vol management, 9 assets (SPY, QQQ, IWM, EFA, EEM, TLT, HYG, GLD, BTCUSDT):
    inverse-variance 21d, inverse-vol 21d, inverse-vol 63d x monthly / weekly rebalance
    x cap 1.0x (unlevered) / 1.5x / 2.0x.  Leverage above 1x pays DGS3MO + 150 bps/yr (retail margin);
    idle cash earns DGS3MO. Costs 2 bps/side ETFs, 10 bps/side BTC.
    Gate: OOS Sharpe(excess) - Sharpe(buy-and-hold same asset, excess) 95% CI > 0 AND BH q < 0.05.
 2. Risk parity SPY + TLT + GLD + DBC: monthly inverse-60d-vol weights, unlevered and vol-targeted to
    10%/yr (cap 1.5x / 2.0x, retail margin). Gate vs 60/40 SPY/IEF (and vs SPY reported).
 3. SPDR sector momentum on 9 full-history sectors (XLB XLE XLF XLI XLK XLP XLU XLV XLY):
    Top-3 / Bottom-3 L/S and Long-only Top-3, 12-1m and 6m, raw vs vol-managed (63d strategy vol,
    cap 1.5x). 3 bps/side + 100 bps/yr borrow. Gate: L/S Sharpe CI > 0; long-only diff vs SPY CI > 0;
    vol-managed also compared with its raw counterpart.

Primary execution: trade at the close of the signal day (weights from information through that close).
Robustness: trade at the next day's open (adjusted open = open * adjclose / close).
Sharpe = excess over DGS3MO. 20d circular block bootstrap, 2000 draws. Benjamini-Hochberg across all sleeves.

$0 offline study, zero downloads. Scratch in data/spl134 (gitignored).

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/vol_managed_risk_parity_falsification.py
"""
from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "data" / "spl134"
OUT = OUTDIR / "results.json"
SEED = 20261228
N_BOOT = 2000
BLOCK = 20
IS_END = pd.Timestamp("2020-12-31")
OOS_START = pd.Timestamp("2021-01-04")
OOS_END = pd.Timestamp("2026-12-24")
BTC_IS_END = pd.Timestamp("2022-12-31")
BTC_OOS_START = pd.Timestamp("2023-01-01")

SRC = {
    "SPY": "data/spl130/yahoo_SPY.json.gz", "IWM": "data/spl130/yahoo_IWM.json.gz",
    "TLT": "data/spl130/yahoo_TLT.json.gz", "IEF": "data/spl130/yahoo_IEF.json.gz",
    "HYG": "data/spl130/yahoo_HYG.json.gz", "QQQ": "data/spl117/yahoo_QQQ.json.gz",
    "EFA": "data/spl132/yahoo_EFA.json.gz", "EEM": "data/spl132/yahoo_EEM.json.gz",
    "GLD": "data/spl127/yahoo_GLD.json.gz", "DBC": "data/spl127/yahoo_DBC.json.gz",
}
SECTORS = "XLB XLE XLF XLI XLK XLP XLU XLV XLY".split()
for s in SECTORS:
    SRC[s] = f"data/spl101/yahoo_{s}.json"
VM_ASSETS = "SPY QQQ IWM EFA EEM TLT HYG GLD BTCUSDT".split()
RP_ASSETS = ["SPY", "TLT", "GLD", "DBC"]

MARGIN_RETAIL = 150.0
BORROW = 100.0
COST_ETF = 2.0
COST_BTC = 10.0
COST_SEC = 3.0


# ------------------------------------------------------------------ data
def yahoo(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(ROOT / p, "rt") as f:
        d = json.load(f)["chart"]["result"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    q = d["indicators"]["quote"][0]
    df = pd.DataFrame({"open": q["open"], "close": q["close"],
                       "adj": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx, dtype=float)
    return df[~df.index.duplicated(keep="last")]


class Asset:
    """Daily returns on one asset. r_cc close-to-close; on overnight (prev close -> open); idy open -> close."""
    def __init__(self, name, df, cal, ann):
        self.name = name
        self.ann = ann
        d = df.reindex(cal)
        self.missing = int(d["adj"].isna().sum() - d["adj"].isna().cumprod().sum())  # gaps after inception inside cal
        d = d.ffill()
        bad = (d["open"].isna()) | (d["open"] <= 0)
        d.loc[bad, "open"] = d.loc[bad, "close"]
        ao = d["open"] * d["adj"] / d["close"]
        self.A = d["adj"]
        self.r_cc = d["adj"].pct_change(fill_method=None)
        self.on = ao / d["adj"].shift(1) - 1
        self.idy = d["adj"] / ao - 1
        ident = ((1 + self.on) * (1 + self.idy) - (1 + self.r_cc)).abs().max()
        self.ident = float(ident) if np.isfinite(ident) else 0.0
        self.first = df.index[0]


def load_rf_series():
    x = pd.read_csv(ROOT / "data" / "spl117" / "DGS3MO.csv.gz", na_values=["."], index_col=0, parse_dates=True).iloc[:, 0]
    return x.astype(float).sort_index()


RF_RAW = None


def rf_daily(cal):
    """Rate known at the prior close (annual, decimal) and per-period accrual using actual calendar days."""
    y = RF_RAW.reindex(RF_RAW.index.union(cal)).ffill().reindex(cal) / 100.0
    dt = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0)
    return y.shift(1).fillna(y.iloc[0]), dt


def load_all():
    global RF_RAW
    RF_RAW = load_rf_series()
    raw = {t: yahoo(p) for t, p in SRC.items()}
    b = pd.read_parquet(ROOT / "data" / "spl116" / "daily.parquet")
    b = b[b.symbol == "BTCUSDT"].copy()
    b.index = pd.to_datetime(b.open_time, unit="ms")
    b = b.sort_index()
    raw["BTCUSDT"] = pd.DataFrame({"open": b.open, "close": b.close, "adj": b.close}, dtype=float)
    eq_cal = raw["SPY"].index
    eq_cal = eq_cal[eq_cal <= OOS_END]
    audit = {"sources": dict(SRC, BTCUSDT="data/spl116/daily.parquet"), "assets": {}}
    assets = {}
    for t in list(SRC) + ["BTCUSDT"]:
        cal = raw["BTCUSDT"].index if t == "BTCUSDT" else eq_cal
        cal = cal[(cal >= raw[t].index[0]) & (cal <= OOS_END)]
        a = Asset(t, raw[t], cal, 365 if t == "BTCUSDT" else 252)
        assets[t] = a
        r = a.r_cc.dropna()
        audit["assets"][t] = {"first": str(cal[0].date()), "last": str(cal[-1].date()), "rows": len(cal),
                              "missing_inside": a.missing, "overnight_intraday_identity_err": a.ident,
                              "max_abs_daily": round(float(r.abs().max()), 4),
                              "n_abs_daily_gt_15pct": int((r.abs() > 0.15).sum())}
    return assets, audit


# ------------------------------------------------------------------ stats
def sharpe_np(x, ann):
    sd = x.std(ddof=1)
    return x.mean() / sd * math.sqrt(ann) if sd > 0 else np.nan


def sharpe(r, rf, ann):
    x = (pd.Series(r) - pd.Series(rf).reindex(pd.Series(r).index)).dropna()
    return float(sharpe_np(x.values, ann)) if len(x) > 2 else np.nan


def cagr(r, ann):
    r = pd.Series(r).dropna()
    tot = float((1 + r).prod())
    return tot ** (ann / len(r)) - 1 if tot > 0 else -1.0


def maxdd(r):
    eq = (1 + pd.Series(r).dropna()).cumprod()
    return float((eq / eq.cummax() - 1).min())


def block_indices(n, rng):
    nb = int(math.ceil(n / BLOCK))
    st = rng.integers(0, n, size=(N_BOOT, nb))
    return ((st[:, :, None] + np.arange(BLOCK)[None, None, :]) % n).reshape(N_BOOT, -1)[:, :n]


def boot(ex, bench_ex, rng, ann, test):
    """test: 'excess' -> H0 mean excess <= 0 (L/S); 'diff' -> H0 mean(strategy - benchmark) <= 0."""
    n = len(ex)
    ii = block_indices(n, rng)
    sh = np.empty(N_BOOT)
    df = np.empty(N_BOOT)
    md = np.empty(N_BOOT)
    mx = np.empty(N_BOOT)
    for b in range(N_BOOT):
        e = ex[ii[b]]
        sh[b] = sharpe_np(e, ann)
        mx[b] = e.mean()
        if bench_ex is not None:
            s = bench_ex[ii[b]]
            df[b] = sh[b] - sharpe_np(s, ann)
            md[b] = (e - s).mean()
    out = {"sharpe_ci": [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))]}
    if bench_ex is not None:
        out["sharpe_diff"] = float(sharpe_np(ex, ann) - sharpe_np(bench_ex, ann))
        out["sharpe_diff_ci"] = [float(np.nanpercentile(df, 2.5)), float(np.nanpercentile(df, 97.5))]
        out["p_diff"] = float((np.sum(md <= 0) + 1) / (N_BOOT + 1))
    out["p_excess"] = float((np.sum(mx <= 0) + 1) / (N_BOOT + 1))
    out["p"] = out["p_diff"] if test == "diff" else out["p_excess"]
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
    return q


def period_last(index, freq):
    s = pd.Series(np.arange(len(index)), index=index)
    key = index.to_period("M") if freq == "M" else index.to_period("W-SUN")
    last = s.groupby(key).transform("max")
    return (s == last).values


# ------------------------------------------------------------------ single-asset engine
def sim_single(a, W, rf_ann, dt, cost_bps, margin_bp, mode="close", short_ok=False):
    """W[t]: target exposure decided at close of day t (NaN = no change).
    mode 'close': traded at close t, earns close-to-close from t+1.
    mode 'open': traded at open t+1; overnight t->t+1 earned at the old exposure.
    Returns daily portfolio returns, exposure held over each day's close-to-close, turnover, borrow."""
    idx = a.r_cc.index
    T = len(idx)
    rcc = a.r_cc.fillna(0.0).values
    on = a.on.fillna(0.0).values
    idy = a.idy.fillna(0.0).values
    rfv = rf_ann.values
    dtv = dt.values
    Wv = W.reindex(idx).values
    w = 0.0
    pend = np.nan
    rets = np.zeros(T)
    expo = np.zeros(T)
    turn = np.zeros(T)
    borr = np.zeros(T)
    started = np.zeros(T, bool)
    live = False
    for t in range(T):
        per_rf = rfv[t] * dtv[t] / 365.0
        fin = margin_bp / 1e4 * dtv[t] / 365.0
        c = 0.0
        if mode == "open" and not np.isnan(pend):
            # overnight at old w
            g_on = w * on[t]
            rp_on = g_on + (1 - w) * per_rf * 0.5 - max(w - 1, 0) * fin * 0.5
            eq = 1 + rp_on
            w = w * (1 + on[t]) / eq if eq > 0 else w
            tr = abs(pend - w)
            c_open = tr * cost_bps / 1e4
            turn[t] += tr
            w = pend
            pend = np.nan
            g_id = w * idy[t]
            rp_id = g_id + (1 - w) * per_rf * 0.5 - max(w - 1, 0) * fin * 0.5
            rp = eq * (1 + rp_id) * (1 - c_open) - 1
            borr[t] = max(w - 1, 0)
        else:
            rp = w * rcc[t] + (1 - w) * per_rf - max(w - 1, 0) * fin
            borr[t] = max(w - 1, 0)
            eq = 1 + rp
            w = w * (1 + rcc[t]) / eq if eq > 0 else w
        if not np.isnan(Wv[t]):
            live = True
            if mode == "close":
                tr = abs(Wv[t] - w)
                c = tr * cost_bps / 1e4
                turn[t] += tr
                w = Wv[t]
                rp = (1 + rp) * (1 - c) - 1
            else:
                pend = Wv[t]
        rets[t] = rp
        expo[t] = w
        started[t] = live
    return pd.Series(rets, idx), pd.Series(expo, idx), pd.Series(turn, idx), pd.Series(borr, idx), pd.Series(started, idx)


def realized(a, n, kind):
    r = a.r_cc
    if kind == "var":
        return r.rolling(n, min_periods=n).var(ddof=1)
    return r.rolling(n, min_periods=n).std(ddof=1) * math.sqrt(a.ann)


def vm_weights(a, sig, freq, cap, c=None, target=None):
    reb = period_last(a.r_cc.index, freq)
    s = sig.reindex(a.r_cc.index)
    if c is not None:
        raw = c / s
    else:
        raw = target / s
    w = raw.clip(lower=0.0, upper=cap)
    W = pd.Series(np.nan, index=a.r_cc.index)
    ok = reb & s.notna().values
    W[ok] = w[ok]
    return W


# ------------------------------------------------------------------ multi-asset engine
def sim_multi(cal, R_cc, ON, IDY, targets, rf_ann, dt, cost_bps, margin_bp, borrow_bp, mode="close",
              retail_short=False, ann=252):
    """targets[t]: dict/array of target weights decided at close t (None = no trade).
    Long financing: notional above equity pays DGS3MO + margin. Short: borrow fee; short proceeds earn
    DGS3MO (institutional) or 0 (retail_short)."""
    cols = list(R_cc.columns)
    T = len(cal)
    RC = R_cc.fillna(0.0).values
    ONV = ON.fillna(0.0).values
    IDV = IDY.fillna(0.0).values
    rfv = rf_ann.values
    dtv = dt.values
    w = np.zeros(len(cols))
    pend = None
    rets = np.zeros(T)
    turn = np.zeros(T)
    gross = np.zeros(T)
    live = np.zeros(T, bool)
    started = False

    def carry(w, per_rf, fin, bf):
        L = w[w > 0].sum()
        S = -w[w < 0].sum()
        if retail_short:
            cash = max(1 - L, 0) * per_rf - max(L - 1, 0) * (per_rf + fin)
        else:
            cash = (1 - L + S) * per_rf - max(L - S - 1, 0) * fin
        return cash - S * bf

    for t in range(T):
        per_rf = rfv[t] * dtv[t] / 365.0
        fin = margin_bp / 1e4 * dtv[t] / 365.0
        bf = borrow_bp / 1e4 / ann
        if mode == "open" and pend is not None:
            rp_on = (w * ONV[t]).sum() + carry(w, per_rf * 0.5, fin * 0.5, bf * 0.5)
            eq = 1 + rp_on
            w = w * (1 + ONV[t]) / eq
            tr = np.abs(pend - w).sum()
            turn[t] += tr
            w = pend.copy()
            pend = None
            rp_id = (w * IDV[t]).sum() + carry(w, per_rf * 0.5, fin * 0.5, bf * 0.5)
            rp = eq * (1 + rp_id) * (1 - tr * cost_bps / 1e4) - 1
        else:
            rp = (w * RC[t]).sum() + carry(w, per_rf, fin, bf)
            eq = 1 + rp
            w = w * (1 + RC[t]) / eq
        tg = targets[t]
        if tg is not None:
            started = True
            if mode == "close":
                tr = np.abs(tg - w).sum()
                turn[t] += tr
                w = tg.copy()
                rp = (1 + rp) * (1 - tr * cost_bps / 1e4) - 1
            else:
                pend = tg.copy()
        rets[t] = rp
        gross[t] = np.abs(w).sum()
        live[t] = started
    return (pd.Series(rets, cal), pd.Series(turn, cal), pd.Series(gross, cal), pd.Series(live, cal))


# ------------------------------------------------------------------ helpers
def win(s, a, b):
    return s[(s.index >= a) & (s.index <= b)]


def perf(r, rf, ann, a, b):
    x = win(r, a, b)
    f = rf.reindex(x.index)
    return {"start": str(x.index[0].date()), "end": str(x.index[-1].date()), "days": int(len(x)),
            "cagr": cagr(x, ann), "vol": float(x.std(ddof=1) * math.sqrt(ann)),
            "sharpe_excess": sharpe(x, f, ann), "maxdd": maxdd(x)}


def yearly(r, ann, a, b):
    x = win(r, a, b)
    return {str(y): float((1 + g).prod() - 1) for y, g in x.groupby(x.index.year)}


def rnd(o):
    if isinstance(o, dict):
        return {k: rnd(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ------------------------------------------------------------------ main
def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    assets, audit = load_all()
    sleeves = {}
    store = {}

    # ---------------- family 1: single-asset vol management
    for t in VM_ASSETS:
        a = assets[t]
        ann = a.ann
        cal = a.r_cc.index
        rf_ann, dt = rf_daily(cal)
        rf_per = rf_ann * dt / 365.0
        btc = t == "BTCUSDT"
        is_end = BTC_IS_END if btc else IS_END
        oos_a = BTC_OOS_START if btc else OOS_START
        cost = COST_BTC if btc else COST_ETF
        # buy and hold
        bh_r = a.r_cc.fillna(0.0)
        sigs = {"invvar21": (realized(a, 21, "var"), "c"),
                "invvol21": (realized(a, 21, "vol"), "t"),
                "invvol63": (realized(a, 63, "vol"), "t")}
        for sname, (sig, kind) in sigs.items():
            for freq in ("M", "W"):
                reb = period_last(cal, freq)
                for cap in (1.0, 1.5, 2.0):
                    # calibration on IS rebalance dates only
                    is_reb = reb & (cal <= is_end) & sig.notna().values
                    if kind == "c":
                        c = float(sig[is_reb].mean())  # uncapped IS average weight = 1
                        target = None
                    else:
                        # IS buy-and-hold vol over the IS period after the signal exists
                        first_sig = sig.first_valid_index()
                        bh_is = bh_r[(bh_r.index >= first_sig) & (bh_r.index <= is_end)]
                        target = float(bh_is.std(ddof=1) * math.sqrt(ann))
                        c = None
                    W = vm_weights(a, sig, freq, cap, c=c, target=target)
                    first_reb = W.first_valid_index()
                    name = f"VM_{t}_{sname}_{'monthly' if freq == 'M' else 'weekly'}_cap{cap:g}"
                    runs = {}
                    for tag, mode, cst, mg in (("primary", "close", cost, MARGIN_RETAIL),
                                               ("next_open", "open", cost, MARGIN_RETAIL),
                                               ("inst_margin25", "close", cost, 25.0),
                                               ("stress_cost", "close", cost + (5.0 if btc else 3.0), MARGIN_RETAIL),
                                               ("stress_margin200", "close", cost, 200.0)):
                        runs[tag] = sim_single(a, W, rf_ann, dt, cst, mg, mode=mode)
                    r, expo, turn, borr, live = runs["primary"]
                    # evaluation starts the day after the first rebalance
                    ev0 = cal[cal.get_loc(first_reb) + 1]
                    is_a = ev0
                    d = {"family": "vol_managed", "asset": t, "signal": sname, "rebalance": freq, "cap": cap,
                         "calib": {"c": c, "target_vol": target}, "cost_bps_side": cost,
                         "IS": perf(r, rf_per, ann, is_a, is_end), "OOS": perf(r, rf_per, ann, oos_a, OOS_END)}
                    bhr_is = perf(bh_r, rf_per, ann, is_a, is_end)
                    bhr_oos = perf(bh_r, rf_per, ann, oos_a, OOS_END)
                    d["BH_IS"] = bhr_is
                    d["BH_OOS"] = bhr_oos
                    ex_is = (win(r, is_a, is_end) - rf_per.reindex(win(r, is_a, is_end).index)).values
                    bh_is_ex = (win(bh_r, is_a, is_end) - rf_per.reindex(win(bh_r, is_a, is_end).index)).values
                    d["IS"]["sharpe_diff_vs_bh"] = float(sharpe_np(ex_is, ann) - sharpe_np(bh_is_ex, ann))
                    xo = win(r, oos_a, OOS_END)
                    ex_o = (xo - rf_per.reindex(xo.index)).values
                    bh_o = win(bh_r, oos_a, OOS_END)
                    bh_o_ex = (bh_o - rf_per.reindex(xo.index)).values
                    d["OOS"].update(boot(ex_o, bh_o_ex, rng, ann, "diff"))
                    d["OOS"]["yearly"] = yearly(r, ann, oos_a, OOS_END)
                    d["BH_OOS"]["yearly"] = yearly(bh_r, ann, oos_a, OOS_END)
                    eo = win(expo, oos_a, OOS_END)
                    d["OOS"]["avg_exposure"] = float(eo.mean())
                    d["OOS"]["frac_days_levered"] = float((win(borr, oos_a, OOS_END) > 1e-9).mean())
                    d["OOS"]["avg_borrowed"] = float(win(borr, oos_a, OOS_END).mean())
                    yrs = len(xo) / ann
                    d["OOS"]["turnover_per_year"] = float(win(turn, oos_a, OOS_END).sum() / yrs)
                    d["IS"]["avg_exposure"] = float(win(expo, is_a, is_end).mean())
                    for tag in ("next_open", "inst_margin25", "stress_cost", "stress_margin200"):
                        rr = runs[tag][0]
                        xx = win(rr, oos_a, OOS_END)
                        d[tag] = {"oos_sharpe_excess": sharpe(xx, rf_per.reindex(xx.index), ann),
                                  "oos_sharpe_diff_vs_bh": sharpe(xx, rf_per.reindex(xx.index), ann) - bhr_oos["sharpe_excess"],
                                  "oos_cagr": cagr(xx, ann)}
                    # alpha regression (appraisal): ex_s = a + b ex_bh
                    X = np.column_stack([np.ones(len(bh_o_ex)), bh_o_ex])
                    beta, *_ = np.linalg.lstsq(X, ex_o, rcond=None)
                    resid = ex_o - X @ beta
                    d["OOS"]["alpha_ann"] = float(beta[0] * ann)
                    d["OOS"]["beta_vs_bh"] = float(beta[1])
                    d["OOS"]["appraisal_ratio"] = float(beta[0] / resid.std(ddof=2) * math.sqrt(ann))
                    d["gate_kind"] = "diff"
                    sleeves[name] = d
                    store[name] = (r, bh_r)
        print("family1", t, flush=True)

    # ---------------- family 2: risk parity
    rp_assets = RP_ASSETS
    cal = assets["SPY"].r_cc.index
    start_all = max(assets[x].first for x in rp_assets + ["IEF"])
    cal = cal[cal >= start_all]
    A = pd.DataFrame({x: assets[x].A.reindex(cal) for x in rp_assets + ["IEF"]}).ffill()
    AO = pd.DataFrame({x: (assets[x].on.reindex(cal)) for x in rp_assets + ["IEF"]})
    RCC = A.pct_change(fill_method=None)
    ON = pd.DataFrame({x: assets[x].on.reindex(cal) for x in rp_assets + ["IEF"]})
    IDY = pd.DataFrame({x: assets[x].idy.reindex(cal) for x in rp_assets + ["IEF"]})
    rf_ann, dt = rf_daily(cal)
    rf_per = rf_ann * dt / 365.0
    vol60 = RCC[rp_assets].rolling(60, min_periods=60).std(ddof=1)
    reb = period_last(cal, "M")
    inv = 1.0 / vol60
    rpw = inv.div(inv.sum(axis=1), axis=0)
    # unlevered RP daily returns (close execution) to estimate strategy vol causally
    tg = [None] * len(cal)
    for i in range(len(cal)):
        if reb[i] and rpw.iloc[i].notna().all():
            tg[i] = np.r_[rpw.iloc[i].values, 0.0]
    base = sim_multi(cal, RCC, ON, IDY, tg, rf_ann, dt, 0.0, MARGIN_RETAIL, 0.0)
    base_r = base[0]
    base_live = base[3]
    rp_vol = base_r.where(base_live).rolling(60, min_periods=60).std(ddof=1) * math.sqrt(252)
    # 60/40 and SPY benchmarks
    tg6040 = [None] * len(cal)
    tgspy = [None] * len(cal)
    for i in range(len(cal)):
        if reb[i] and A.iloc[i].notna().all():
            tg6040[i] = np.array([0.6, 0.0, 0.0, 0.0, 0.4])
            tgspy[i] = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    b6040 = sim_multi(cal, RCC, ON, IDY, tg6040, rf_ann, dt, COST_ETF, MARGIN_RETAIL, 0.0)
    bspy = sim_multi(cal, RCC, ON, IDY, tgspy, rf_ann, dt, COST_ETF, MARGIN_RETAIL, 0.0)
    rp_first = base_live[base_live].index[0]
    rp_eval0 = cal[cal.get_loc(rp_first) + 1]
    for vt, cap in ((None, 1.0), (0.10, 1.5), (0.10, 2.0)):
        tg = [None] * len(cal)
        lev_used = []
        for i in range(len(cal)):
            if reb[i] and rpw.iloc[i].notna().all():
                if vt is None:
                    k = 1.0
                else:
                    v = rp_vol.iloc[i]
                    if not np.isfinite(v):
                        continue
                    k = float(np.clip(vt / v, 0, cap))
                tg[i] = np.r_[rpw.iloc[i].values * k, 0.0]
        name = "RP_invvol60_unlevered" if vt is None else f"RP_invvol60_vt10_cap{cap:g}"
        runs = {}
        for tag, mode, cst, mg in (("primary", "close", COST_ETF, MARGIN_RETAIL), ("next_open", "open", COST_ETF, MARGIN_RETAIL),
                                   ("inst_margin25", "close", COST_ETF, 25.0), ("stress_cost", "close", 5.0, MARGIN_RETAIL),
                                   ("stress_margin200", "close", COST_ETF, 200.0)):
            runs[tag] = sim_multi(cal, RCC, ON, IDY, tg, rf_ann, dt, cst, mg, 0.0, mode=mode)
        r, turn, gross, live = runs["primary"]
        e0 = cal[cal.get_loc(live[live].index[0]) + 1]
        d = {"family": "risk_parity", "IS": perf(r, rf_per, 252, e0, IS_END), "OOS": perf(r, rf_per, 252, OOS_START, OOS_END)}
        d["BENCH_6040_IS"] = perf(b6040[0], rf_per, 252, e0, IS_END)
        d["BENCH_6040_OOS"] = perf(b6040[0], rf_per, 252, OOS_START, OOS_END)
        d["BENCH_SPY_IS"] = perf(bspy[0], rf_per, 252, e0, IS_END)
        d["BENCH_SPY_OOS"] = perf(bspy[0], rf_per, 252, OOS_START, OOS_END)
        xi = win(r, e0, IS_END)
        d["IS"]["sharpe_diff_vs_6040"] = sharpe(xi, rf_per, 252) - sharpe(win(b6040[0], e0, IS_END), rf_per, 252)
        d["IS"]["sharpe_diff_vs_spy"] = sharpe(xi, rf_per, 252) - sharpe(win(bspy[0], e0, IS_END), rf_per, 252)
        xo = win(r, OOS_START, OOS_END)
        ex_o = (xo - rf_per.reindex(xo.index)).values
        b6 = (win(b6040[0], OOS_START, OOS_END) - rf_per.reindex(xo.index)).values
        bs = (win(bspy[0], OOS_START, OOS_END) - rf_per.reindex(xo.index)).values
        d["OOS"].update(boot(ex_o, b6, rng, 252, "diff"))
        bs_boot = boot(ex_o, bs, rng, 252, "diff")
        d["OOS"]["sharpe_diff_vs_spy"] = bs_boot["sharpe_diff"]
        d["OOS"]["sharpe_diff_vs_spy_ci"] = bs_boot["sharpe_diff_ci"]
        d["OOS"]["p_vs_spy"] = bs_boot["p_diff"]
        d["OOS"]["yearly"] = yearly(r, 252, OOS_START, OOS_END)
        d["BENCH_6040_OOS"]["yearly"] = yearly(b6040[0], 252, OOS_START, OOS_END)
        d["BENCH_SPY_OOS"]["yearly"] = yearly(bspy[0], 252, OOS_START, OOS_END)
        yrs = len(xo) / 252
        d["OOS"]["avg_gross"] = float(win(gross, OOS_START, OOS_END).mean())
        d["OOS"]["turnover_per_year"] = float(win(turn, OOS_START, OOS_END).sum() / yrs)
        # average weights
        for tag in ("next_open", "inst_margin25", "stress_cost", "stress_margin200"):
            xx = win(runs[tag][0], OOS_START, OOS_END)
            d[tag] = {"oos_sharpe_excess": sharpe(xx, rf_per, 252),
                      "oos_sharpe_diff_vs_6040": sharpe(xx, rf_per, 252) - d["BENCH_6040_OOS"]["sharpe_excess"],
                      "oos_cagr": cagr(xx, 252)}
        d["gate_kind"] = "diff"
        sleeves[name] = d
        print("family2", name, flush=True)

    # ---------------- family 3: sector momentum
    cal = assets["SPY"].r_cc.index
    cal = cal[cal >= assets["XLB"].first]
    P = pd.DataFrame({x: assets[x].A.reindex(cal) for x in SECTORS}).ffill()
    RCC = P.pct_change(fill_method=None)
    ON = pd.DataFrame({x: assets[x].on.reindex(cal) for x in SECTORS})
    IDY = pd.DataFrame({x: assets[x].idy.reindex(cal) for x in SECTORS})
    spyA = assets["SPY"].A.reindex(cal)
    rf_ann, dt = rf_daily(cal)
    rf_per = rf_ann * dt / 365.0
    reb = period_last(cal, "M")
    mom = {"12-1m": P.shift(21) / P.shift(252) - 1, "6m": P / P.shift(126) - 1}
    spy_r = spyA.pct_change(fill_method=None).fillna(0.0)
    sec_summary = {}
    for lb, M in mom.items():
        for kind in ("ls", "lo"):
            tg = [None] * len(cal)
            for i in range(len(cal)):
                if reb[i] and M.iloc[i].notna().all():
                    rk = M.iloc[i].rank(ascending=False, method="first")
                    w = np.zeros(len(SECTORS))
                    w[(rk <= 3).values] = 1.0 / 3.0
                    if kind == "ls":
                        w[(rk > len(SECTORS) - 3).values] = -1.0 / 3.0
                    tg[i] = w
            raw = sim_multi(cal, RCC, ON, IDY, tg, rf_ann, dt, COST_SEC, MARGIN_RETAIL, BORROW)
            raw_r, raw_live = raw[0], raw[3]
            # raw strategy excess returns for vol estimate (BSC scale the momentum strategy)
            raw_ex = raw_r - rf_per
            sv = raw_ex.where(raw_live).rolling(126, min_periods=126).std(ddof=1) * math.sqrt(252)
            sv63 = raw_ex.where(raw_live).rolling(63, min_periods=63).std(ddof=1) * math.sqrt(252)
            e_raw0 = cal[cal.get_loc(raw_live[raw_live].index[0]) + 1]
            tgt = float(raw_ex[(raw_ex.index >= e_raw0) & (raw_ex.index <= IS_END)].std(ddof=1) * math.sqrt(252))
            # vol-managed targets: scale at each month-end by target / 63d realized vol of raw strategy through that close
            tg_vm = [None] * len(cal)
            scales = pd.Series(np.nan, index=cal)
            for i in range(len(cal)):
                if tg[i] is not None and np.isfinite(sv63.iloc[i]):
                    k = float(np.clip(tgt / sv63.iloc[i], 0, 1.5))
                    tg_vm[i] = tg[i] * k
                    scales.iloc[i] = k
            vm = sim_multi(cal, RCC, ON, IDY, tg_vm, rf_ann, dt, COST_SEC, MARGIN_RETAIL, BORROW)
            for variant, run, tgs in (("raw", raw, tg), ("vm63", vm, tg_vm)):
                name = f"SEC_{kind}_{lb}_{variant}"
                r, turn, gross, live = run
                e0 = cal[cal.get_loc(live[live].index[0]) + 1]
                test = "diff" if kind == "lo" else "excess"
                d = {"family": "sector_momentum", "kind": kind, "lookback": lb, "variant": variant,
                     "target_vol_is": tgt if variant == "vm63" else None,
                     "IS": perf(r, rf_per, 252, e0, IS_END), "OOS": perf(r, rf_per, 252, OOS_START, OOS_END)}
                xi = win(r, e0, IS_END)
                d["IS"]["sharpe_diff_vs_spy"] = sharpe(xi, rf_per, 252) - sharpe(win(spy_r, e0, IS_END), rf_per, 252)
                xo = win(r, OOS_START, OOS_END)
                ex_o = (xo - rf_per.reindex(xo.index)).values
                sp_o = (win(spy_r, OOS_START, OOS_END) - rf_per.reindex(xo.index)).values
                d["OOS"].update(boot(ex_o, sp_o, rng, 252, test))
                d["SPY_OOS"] = perf(spy_r, rf_per, 252, OOS_START, OOS_END)
                d["OOS"]["yearly"] = yearly(r, 252, OOS_START, OOS_END)
                yrs = len(xo) / 252
                d["OOS"]["avg_gross"] = float(win(gross, OOS_START, OOS_END).mean())
                d["OOS"]["turnover_per_year"] = float(win(turn, OOS_START, OOS_END).sum() / yrs)
                # robustness runs
                rob = {}
                for tag, mode, cst, brw, rs in (("next_open", "open", COST_SEC, BORROW, False),
                                                ("stress_cost6", "close", 6.0, BORROW, False),
                                                ("retail_short0", "close", COST_SEC, BORROW, True)):
                    rr = sim_multi(cal, RCC, ON, IDY, tgs, rf_ann, dt, cst, MARGIN_RETAIL, brw, mode=mode, retail_short=rs)[0]
                    xx = win(rr, OOS_START, OOS_END)
                    rob[tag] = {"oos_sharpe_excess": sharpe(xx, rf_per, 252),
                                "oos_sharpe_diff_vs_spy": sharpe(xx, rf_per, 252) - d["SPY_OOS"]["sharpe_excess"],
                                "oos_cagr": cagr(xx, 252)}
                # vm vs raw
                if variant == "vm63":
                    rr = win(raw_r, OOS_START, OOS_END)
                    raw_o = (rr - rf_per.reindex(rr.index)).values
                    bb = boot(ex_o, raw_o, rng, 252, "diff")
                    rob["vs_raw"] = {"oos_sharpe_diff": bb["sharpe_diff"], "ci": bb["sharpe_diff_ci"], "p": bb["p_diff"]}
                    rob["avg_scale_oos"] = float(scales[(scales.index >= OOS_START)].dropna().mean())
                d["robustness"] = rob
                d["gate_kind"] = test
                sleeves[name] = d
            print("family3", lb, kind, flush=True)

    # ---------------- BH across all pre-registered sleeves
    names = list(sleeves)
    q = bh([sleeves[n]["OOS"]["p"] for n in names])
    for n, qq in zip(names, q):
        sleeves[n]["OOS"]["bh_q"] = float(qq)

    def gate_lo(n):
        return sleeves[n]["OOS"]["sharpe_diff_ci"][0] if sleeves[n]["gate_kind"] == "diff" else sleeves[n]["OOS"]["sharpe_ci"][0]

    surv = [n for n in names if gate_lo(n) > 0 and sleeves[n]["OOS"]["bh_q"] < 0.05]
    ci_pos = [n for n in names if gate_lo(n) > 0]
    res = {"audit": audit, "n_sleeves": len(names), "survivors": surv, "gate_ci_positive": ci_pos,
           "min_q": float(min(sleeves[n]["OOS"]["bh_q"] for n in names)), "sleeves": sleeves,
           "settings": {"seed": SEED, "n_boot": N_BOOT, "block": BLOCK, "margin_retail_bp": MARGIN_RETAIL,
                        "borrow_bp": BORROW, "cost_etf_bps": COST_ETF, "cost_btc_bps": COST_BTC, "cost_sector_bps": COST_SEC}}
    OUT.write_text(json.dumps(rnd(res), indent=1, default=str))
    print("n", len(names), "survivors", surv, "ci_pos", ci_pos, "min_q", res["min_q"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
