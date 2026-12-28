#!/usr/bin/env python3
"""Falsify international country-ETF momentum, dual momentum (Antonacci GEM and country-level),
short-term reversal and USD-regime rotation on REAL Yahoo daily open / close / adjclose
(total return including distributions).

Universe: 26 liquid single-country iShares MSCI ETFs (the 25 named + EPOL, which is available),
handled causally: a country enters only once it has a full lookback of its own history; no backfill.
Sample 2007-2026, in-sample 2007-2020, held-out OOS 2021-01-04..2026-12-24.

Execution: every signal is computed at the close of day t and traded at the OPEN of day t+1
(adjusted open = open * adjclose / close). Primary costs 5 bps per side + 100 bps/yr borrow on short
legs; stress 10 bps/side + 200 bps/yr. Idle cash and (institutional case) short proceeds earn DGS3MO;
the small-retail case pays 0% on short proceeds. Sharpe = excess over DGS3MO.

$0 offline study. Yahoo chart JSONs cached in data/spl132 (gitignored); DGS3MO reused from data/spl117.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/intl_country_etf_rotation_falsification.py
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
D = ROOT / "data" / "spl132"
OUT = D / "results.json"
ANN = 252
SEED = 20261228
N_BOOT = 2000
BLOCK = 20
START = pd.Timestamp("2007-01-03")
IS_END = pd.Timestamp("2020-12-31")
OOS_START = pd.Timestamp("2021-01-04")
OOS_END = pd.Timestamp("2026-12-24")

DEV = "EWJ EWG EWU EWQ EWC EWA EWL EWP EWI EWN EWD EWH EWS".split()
EM = "EWY EWT EWZ EWW EZA INDA FXI MCHI EWM EIDO THD TUR EPOL".split()
CTY = DEV + EM  # 26
BENCH = ["EFA", "EEM", "UUP", "SPY"]
ALL = CTY + BENCH
K = 4
H = {"1m": 21, "3m": 63, "6m": 126, "12m": 252}
COST = 5.0
BORROW = 100.0


# ------------------------------------------------------------------ data
def yahoo(t):
    d = json.loads(gzip.open(D / f"yahoo_{t}.json.gz").read())["chart"]["result"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    q = d["indicators"]["quote"][0]
    df = pd.DataFrame({"open": q["open"], "close": q["close"], "volume": q["volume"],
                       "adjclose": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx, dtype=float)
    df = df[~df.index.duplicated(keep="last")]
    ev = d.get("events", {})
    meta = {"first": str(df.index[0].date()), "last": str(df.index[-1].date()), "rows": int(len(df)),
            "splits": [(str(pd.to_datetime(v["date"], unit="s").date()), f"{v['numerator']:g}:{v['denominator']:g}")
                       for v in ev.get("splits", {}).values()],
            "n_dividends": len(ev.get("dividends", {}))}
    return df, meta


def load():
    raw, meta = {}, {}
    for t in ALL:
        raw[t], meta[t] = yahoo(t)
    cal = raw["SPY"].index
    cal = cal[cal <= OOS_END]
    O, C, A, V = (pd.DataFrame({t: raw[t][k].reindex(cal) for t in raw}) for k in ("open", "close", "adjclose", "volume"))
    audit = {"meta": meta, "missing_after_inception": {}, "bad_open_filled": {}, "repairs": []}
    for t in ALL:
        s = A[t].dropna()
        audit["missing_after_inception"][t] = int(len(cal[cal >= s.index[0]].difference(s.index)))
    A = A.ffill()
    C = C.ffill()
    for t in ALL:
        bad = (O[t].isna() | (O[t] <= 0)) & A[t].notna()
        audit["bad_open_filled"][t] = int(bad.sum())
        O.loc[bad, t] = C.loc[bad, t]
    # isolated bad prints: one-day |move| > 25% fully reversed the next day
    for t in ALL:
        s = A[t]
        r = s.pct_change(fill_method=None)
        nxt = r.shift(-1)
        bad = (r.abs() > 0.25) & (np.sign(nxt) == -np.sign(r)) & (nxt.abs() > 0.20) & ((s.shift(-1) / s.shift(1) - 1).abs() < 0.10)
        for dt in s.index[bad.fillna(False)]:
            i = s.index.get_loc(dt)
            audit["repairs"].append({"ticker": t, "date": str(dt.date()), "bad": float(s.iloc[i]),
                                     "prev": float(s.iloc[i - 1]), "next": float(s.iloc[i + 1])})
            A.loc[dt, t] = s.iloc[i - 1]
            C.loc[dt, t] = C[t].iloc[i - 1]
            O.loc[dt, t] = C[t].iloc[i - 1]
    F = A / C
    AO = O * F
    on = AO / A.shift(1) - 1
    intr = A / AO - 1
    cc = A.pct_change(fill_method=None)
    audit["overnight_intraday_identity_max_abs_err"] = float(((1 + on) * (1 + intr) - (1 + cc)).abs().max().max())
    audit["adj_open_gap_gt_8pct"] = {t: [(str(k.date()), round(float(v), 3)) for k, v in on[t][on[t].abs() > 0.08].items()]
                                     for t in ALL if (on[t].abs() > 0.08).any()}
    big = cc[cc.abs() > 0.15]
    audit["close_moves_gt_15pct"] = {t: [(str(k.date()), round(float(v), 3)) for k, v in big[t].dropna().items()]
                                     for t in ALL if big[t].notna().any()}
    audit["first_date"] = {t: str(raw[t].index[0].date()) for t in ALL}
    return cal, A, AO, audit


def load_rf(cal):
    x = pd.read_csv(ROOT / "data" / "spl117" / "DGS3MO.csv.gz", na_values=["."], index_col=0, parse_dates=True).iloc[:, 0]
    x = x.astype(float).sort_index()
    y = x.reindex(x.index.union(cal)).ffill().reindex(cal) / 100.0
    dt = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0)
    rf = y.shift(1).fillna(y.iloc[0]) * dt / 365.0
    return rf, y


# ------------------------------------------------------------------ stats
def sharpe(r):
    r = pd.Series(r).dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(ANN)) if sd > 0 else np.nan


def cagr(r):
    r = pd.Series(r).dropna()
    if len(r) == 0:
        return np.nan
    tot = float((1 + r).prod())
    return tot ** (ANN / len(r)) - 1 if tot > 0 else -1.0


def ann_vol(r):
    return float(pd.Series(r).std(ddof=1) * math.sqrt(ANN))


def maxdd(r):
    eq = (1 + pd.Series(r).dropna()).cumprod()
    return float((eq / eq.cummax() - 1).min())


def _sharpe_np(x):
    sd = x.std(ddof=1)
    return x.mean() / sd * math.sqrt(ANN) if sd > 0 else np.nan


def block_indices(n, rng, n_boot=N_BOOT, block=BLOCK):
    nb = int(math.ceil(n / block))
    st = rng.integers(0, n, size=(n_boot, nb))
    return ((st[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]


def boot_stats(ex, exspy, rng, vs_spy):
    """20d circular block bootstrap. CI of excess Sharpe, CI of Sharpe difference vs SPY, and one-sided p:
    mean excess <= 0 for L/S sleeves; mean(strategy - SPY) <= 0 for long-only / rotation sleeves."""
    n = len(ex)
    ii = block_indices(n, rng)
    sh = np.empty(N_BOOT)
    df = np.empty(N_BOOT)
    md = np.empty(N_BOOT)
    mex = np.empty(N_BOOT)
    for b in range(N_BOOT):
        e = ex[ii[b]]
        s = exspy[ii[b]]
        sh[b] = _sharpe_np(e)
        df[b] = sh[b] - _sharpe_np(s)
        md[b] = (e - s).mean()
        mex[b] = e.mean()
    p_ex = float((np.sum(mex <= 0) + 1) / (N_BOOT + 1))
    p_sp = float((np.sum(md <= 0) + 1) / (N_BOOT + 1))
    return {"sharpe_ci": [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))],
            "sharpe_diff_ci": [float(np.nanpercentile(df, 2.5)), float(np.nanpercentile(df, 97.5))],
            "p_excess": p_ex, "p_vs_spy": p_sp, "p": p_sp if vs_spy else p_ex}


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def month_end_mask(index):
    s = pd.Series(np.arange(len(index)), index=index)
    last = s.groupby(index.to_period("M")).transform("max")
    return (s == last).values


# ------------------------------------------------------------------ simulator
class Market:
    def __init__(self, cal, A, AO, rf):
        self.cal = cal
        self.cols = list(A.columns)
        self.ON = (AO / A.shift(1) - 1).fillna(0.0).values
        self.ID = (A / AO - 1).fillna(0.0).values
        self.rf = rf.values
        self.T = len(cal)


def simulate(m, open_t, close_t=None, cost_bps=COST, borrow_bp=BORROW, retail=False):
    """open_t[d]: target weights traded to at the OPEN of day d (NaN row = no trade).
    close_t[d]: target weights traded to at the CLOSE of day d.
    Overnight leg earns weights held at the previous close; intraday leg earns post-open weights.
    Institutional: cash = 1 - net exposure (idle cash + short proceeds) earns DGS3MO.
    Retail: short proceeds earn 0; idle cash max(1 - long notional, 0) earns DGS3MO; long notional
    above equity is financed at DGS3MO. Borrow fee on short notional. Cost on traded notional."""
    cols = m.cols
    Ot = open_t.reindex(index=m.cal, columns=cols)
    to = ~Ot.isna().all(axis=1).values
    Ov = Ot.fillna(0.0).values
    if close_t is None:
        tc = np.zeros(m.T, bool)
        Cv = np.zeros_like(Ov)
    else:
        Ct = close_t.reindex(index=m.cal, columns=cols)
        tc = ~Ct.isna().all(axis=1).values
        Cv = Ct.fillna(0.0).values
    w = np.zeros(len(cols))
    rets = np.zeros(m.T)
    turn_tot = 0.0
    gross_acc = 0.0
    live = np.zeros(m.T, bool)
    started = False

    def cash_int(w, rfd):
        L = w[w > 0].sum()
        S = -w[w < 0].sum()
        if not retail:
            return (1 - L + S) * rfd
        return (1 - L) * rfd

    for t in range(m.T):
        rfd = m.rf[t]
        g_on = w * m.ON[t]
        rp_on = g_on.sum() + cash_int(w, rfd) * 0.5
        eq = 1 + rp_on
        w = w * (1 + m.ON[t]) / eq
        c = 0.0
        if to[t]:
            started = True
            turn = np.abs(Ov[t] - w).sum()
            c = turn * cost_bps / 1e4
            turn_tot += turn
            w = Ov[t].copy()
        g_id = w * m.ID[t]
        bc = np.maximum(-w, 0) * borrow_bp / 1e4 / ANN
        rp_id = g_id.sum() + cash_int(w, rfd) * 0.5 - bc.sum()
        eq2 = 1 + rp_id - c
        w = w * (1 + m.ID[t]) / (1 + rp_id)
        gross_acc += np.abs(w).sum()
        c2 = 0.0
        if tc[t]:
            started = True
            turn = np.abs(Cv[t] - w).sum()
            c2 = turn * cost_bps / 1e4
            turn_tot += turn
            w = Cv[t].copy()
        rets[t] = eq * eq2 * (1 - c2) - 1
        live[t] = started
    info = {"turnover_total": float(turn_tot), "avg_gross": gross_acc / m.T}
    return pd.Series(rets, index=m.cal), info


def exec_frames(m, dec, exec_at="open", lag=1):
    x = dec.shift(lag)
    nan = pd.DataFrame(np.nan, index=m.cal, columns=m.cols)
    return (x, None) if exec_at == "open" else (nan, x)


# ------------------------------------------------------------------ signals
def eligible_mask(A, cols, need):
    """Country usable at t if it has a price at t and at least need observations up to and including t."""
    out = pd.DataFrame(False, index=A.index, columns=cols)
    for c in cols:
        cnt = A[c].notna().cumsum()
        out[c] = A[c].notna() & (cnt >= need)
    return out


def trailing(A, lb, skip=0):
    return A.shift(skip) / A.shift(lb) - 1.0


def tbill_trailing(rf, lb, skip=0):
    cum = np.log1p(rf).cumsum()
    return np.expm1(cum.shift(skip).fillna(0.0) - cum.shift(lb))


def rank_legs(score_row, ok):
    s = score_row[ok].dropna().sort_values(kind="mergesort")
    if len(s) < 2 * K + 2:
        return None, None
    return list(s.index[:K]), list(s.index[-K:])


def xs_weights(A, vol, reb, lb, skip, weighting, mode, cols=None):
    cols = CTY if cols is None else cols
    score = trailing(A, lb, skip)
    E = eligible_mask(A, cols, lb + 1)
    W = pd.DataFrame(np.nan, index=A.index, columns=ALL)
    for i in np.where(reb)[0]:
        ok = [c for c in cols if E[c].iloc[i]]
        lo, hi = rank_legs(score.iloc[i], ok)
        if lo is None:
            continue
        w = pd.Series(0.0, index=ALL)
        if weighting == "IV":
            iv = 1.0 / vol.iloc[i]
            if iv[lo + hi].isna().any():
                continue
        if weighting == "EW":
            w[hi] = 1.0 / K
            if mode == "ls":
                w[lo] = -1.0 / K
        else:
            w[hi] = iv[hi] / iv[hi].sum()
            if mode == "ls":
                w[lo] = -iv[lo] / iv[lo].sum()
        W.iloc[i] = w.values
    return W


def dual_country_weights(A, rf, reb, lb, cols=None):
    cols = CTY if cols is None else cols
    score = trailing(A, lb)
    tb = tbill_trailing(rf, lb)
    E = eligible_mask(A, cols, lb + 1)
    W = pd.DataFrame(np.nan, index=A.index, columns=ALL)
    for i in np.where(reb)[0]:
        ok = [c for c in cols if E[c].iloc[i] and not np.isnan(score[c].iloc[i])]
        if len(ok) < 2 * K + 2 or np.isnan(tb.iloc[i]):
            continue
        top = list(score.iloc[i][ok].sort_values(kind="mergesort").index[-K:])
        w = pd.Series(0.0, index=ALL)
        for c in top:
            if score[c].iloc[i] > tb.iloc[i]:
                w[c] = 1.0 / K  # failed slot stays in T-bills
        W.iloc[i] = w.values
    return W


def gem_weights(A, rf, reb, lb, assets):
    score = trailing(A, lb)
    tb = tbill_trailing(rf, lb)
    W = pd.DataFrame(np.nan, index=A.index, columns=ALL)
    for i in np.where(reb)[0]:
        s = score.iloc[i][assets]
        if s.isna().any() or np.isnan(tb.iloc[i]):
            continue
        win = s.idxmax()
        w = pd.Series(0.0, index=ALL)
        if s[win] > tb.iloc[i]:
            w[win] = 1.0
        W.iloc[i] = w.values
    return W


def tsmom_weights(A, vol, reb, horizons, long_only, cols=None):
    cols = CTY if cols is None else cols
    sig = None
    for hz in horizons:
        past = trailing(A[cols], hz)
        sg = np.sign(past).where(past.notna())
        sig = sg if sig is None else sig + sg
    sig = sig / len(horizons)
    E = eligible_mask(A, cols, max(horizons) + 1)
    W = pd.DataFrame(np.nan, index=A.index, columns=ALL)
    for i in np.where(reb)[0]:
        ok = [c for c in cols if E[c].iloc[i] and not np.isnan(sig[c].iloc[i]) and vol[c].iloc[i] > 0]
        if len(ok) < 2 * K + 2:
            continue
        iv = 1.0 / vol.iloc[i][ok]
        s = sig.iloc[i][ok]
        w = pd.Series(0.0, index=ALL)
        if long_only:
            # share of horizons with positive trend scales the leg; rest stays in T-bills
            w[ok] = iv * s.clip(lower=0.0) / iv.sum()
        else:
            w[ok] = s * iv / iv.sum()  # gross <= 1
        W.iloc[i] = w.values
    return W


def reversal_weights(A, freq, cols=None):
    cols = CTY if cols is None else cols
    lb = freq
    score = trailing(A, lb)
    E = eligible_mask(A, cols, lb + 1)
    idx = A.index
    first = idx.get_loc(idx[idx >= START][0])
    W = pd.DataFrame(np.nan, index=idx, columns=ALL)
    for i in range(first - 1, len(idx) - 1, freq):
        ok = [c for c in cols if E[c].iloc[i]]
        lo, hi = rank_legs(score.iloc[i], ok)
        if lo is None:
            continue
        w = pd.Series(0.0, index=ALL)
        w[lo] = 1.0 / K   # long losers
        w[hi] = -1.0 / K  # short winners
        W.iloc[i] = w.values
    return W


def usd_weights(A, ma_len, intl, risk_off):
    ma = A["UUP"].rolling(ma_len, min_periods=ma_len).mean()
    W = pd.DataFrame(np.nan, index=A.index, columns=ALL)
    prev = None
    for i in range(len(A)):
        if np.isnan(ma.iloc[i]) or A.index[i] < START - pd.Timedelta(days=10):
            continue
        falling = A["UUP"].iloc[i] < ma.iloc[i]
        w = pd.Series(0.0, index=ALL)
        if falling:
            for c in intl:
                w[c] = 1.0 / len(intl)
        elif risk_off == "SPY":
            w["SPY"] = 1.0
        key = tuple(w.values)
        if key != prev:  # trade only on regime change
            W.iloc[i] = w.values
            prev = key
    return W


def ew_basket_weights(A, reb, cols=None):
    cols = CTY if cols is None else cols
    W = pd.DataFrame(np.nan, index=A.index, columns=ALL)
    for i in np.where(reb)[0]:
        if A.index[i] < START - pd.Timedelta(days=10):
            continue
        ok = [c for c in cols if A[c].notna().iloc[i] and A[c].notna().iloc[: i + 1].sum() > 21]
        w = pd.Series(0.0, index=ALL)
        w[ok] = 1.0 / len(ok)
        W.iloc[i] = w.values
    return W


def build_sleeves(A, rf, vol):
    rebM = month_end_mask(A.index)
    S = {}
    for wt in ("EW", "IV"):
        for hz in ("1m", "3m", "6m", "12m", "12-1m"):
            lb, sk = (252, 21) if hz == "12-1m" else (H[hz], 0)
            S[f"XSLS_{hz}_{wt}"] = dict(fam="xs_ls", kind="ls", dec=xs_weights(A, vol, rebM, lb, sk, wt, "ls"),
                                        spec=("xs", lb, sk, wt, "ls"))
        for hz in ("3m", "6m", "12m", "12-1m"):
            lb, sk = (252, 21) if hz == "12-1m" else (H[hz], 0)
            S[f"XSLO_{hz}_{wt}"] = dict(fam="xs_lo", kind="lo", dec=xs_weights(A, vol, rebM, lb, sk, wt, "lo"),
                                        spec=("xs", lb, sk, wt, "lo"))
    for hz in ("3m", "6m", "12m"):
        S[f"DUAL_country_{hz}"] = dict(fam="dual", kind="lo", dec=dual_country_weights(A, rf, rebM, H[hz]),
                                       spec=("dual", H[hz]))
    for hz in ("6m", "12m"):
        S[f"GEM_SPY_EFA_{hz}"] = dict(fam="gem", kind="lo", dec=gem_weights(A, rf, rebM, H[hz], ["SPY", "EFA"]),
                                      spec=("gem",))
        S[f"GEM_SPY_EFA_EEM_{hz}"] = dict(fam="gem", kind="lo", dec=gem_weights(A, rf, rebM, H[hz], ["SPY", "EFA", "EEM"]),
                                          spec=("gem",))
    for hz, hs in (("multi", [21, 63, 252]), ("6m", [126]), ("12m", [252])):
        S[f"TSMOM_LS_{hz}"] = dict(fam="tsmom_ls", kind="ls", dec=tsmom_weights(A, vol, rebM, hs, False),
                                   spec=("tsmom", hs, False))
        S[f"TSMOM_LO_{hz}"] = dict(fam="tsmom_lo", kind="lo", dec=tsmom_weights(A, vol, rebM, hs, True),
                                   spec=("tsmom", hs, True))
    for f in (5, 20):
        S[f"REV_LS_reb{f}d"] = dict(fam="rev", kind="ls", dec=reversal_weights(A, f), spec=("rev", f))
    for ma in (60, 120):
        for intl, tag in ((["EEM"], "EEM"), (["EFA"], "EFA"), (["EFA", "EEM"], "EFA_EEM")):
            for ro in ("SPY", "TBILL"):
                S[f"USD_ma{ma}_{tag}_off{ro}"] = dict(fam="usd", kind="lo", dec=usd_weights(A, ma, intl, ro),
                                                      spec=("usd",))
    return S


def rebuild(A, rf, vol, spec, drop):
    rebM = month_end_mask(A.index)
    cols = [c for c in CTY if c not in drop]
    if spec[0] == "xs":
        _, lb, sk, wt, mode = spec
        return xs_weights(A, vol, rebM, lb, sk, wt, mode, cols=cols)
    if spec[0] == "dual":
        return dual_country_weights(A, rf, rebM, spec[1], cols=cols)
    if spec[0] == "tsmom":
        return tsmom_weights(A, vol, rebM, spec[1], spec[2], cols=cols)
    if spec[0] == "rev":
        return reversal_weights(A, spec[1], cols=cols)
    return None  # GEM / USD do not select among the country universe


def run(m, dec, exec_at="open", lag=1, cost=COST, borrow=BORROW, retail=False):
    ot, ct = exec_frames(m, dec, exec_at, lag)
    return simulate(m, ot, ct, cost_bps=cost, borrow_bp=borrow, retail=retail)


# ------------------------------------------------------------------ evaluation
def summarize(r, rf, spy, rng, vs_spy, boot=True):
    out = {}
    for per, a, b in (("IS", START, IS_END), ("OOS", OOS_START, OOS_END), ("FULL", START, OOS_END)):
        x = r[(r.index >= a) & (r.index <= b)]
        ex = (x - rf.reindex(x.index)).values
        exs = (spy.reindex(x.index) - rf.reindex(x.index)).values
        d = {"start": str(x.index[0].date()), "cagr": cagr(x), "vol": ann_vol(x), "sharpe_excess": sharpe(ex),
             "maxdd": maxdd(x), "tbill_cagr": cagr(rf.reindex(x.index)),
             "spy_sharpe_excess": _sharpe_np(exs), "spy_cagr": cagr(spy.reindex(x.index))}
        d["sharpe_diff_vs_spy"] = d["sharpe_excess"] - d["spy_sharpe_excess"]
        j = pd.concat([x, spy], axis=1, keys=["s", "spy"], sort=True).dropna()
        d["corr_spy"] = float(j["s"].corr(j["spy"]))
        if boot:
            d.update(boot_stats(ex, exs, rng, vs_spy))
        out[per] = d
    o = r[(r.index >= OOS_START) & (r.index <= OOS_END)]
    out["yearly_oos"] = {str(y): float((1 + g).prod() - 1) for y, g in o.groupby(o.index.year)}
    return out


def rnd(x, k=4):
    if isinstance(x, dict):
        return {kk: rnd(v, k) for kk, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, k) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), k)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def robustness(m, A, rf, vol, spy, S, n, rng):
    s = S[n]
    vs = s["kind"] == "lo"
    R = {}
    r, _ = run(m, s["dec"], exec_at="close")
    R["t1_close"] = summarize(r, rf, spy, rng, vs)
    r, _ = run(m, s["dec"], exec_at="close", lag=0)
    R["same_close_MOC"] = summarize(r, rf, spy, rng, vs, boot=False)
    r, _ = run(m, s["dec"], cost=10.0, borrow=200.0)
    R["stress_10bps_200bp"] = summarize(r, rf, spy, rng, vs)
    r, _ = run(m, s["dec"], cost=10.0, borrow=200.0, retail=True)
    R["stress_10bps_200bp_retail_zero_rebate"] = summarize(r, rf, spy, rng, vs)
    r, _ = run(m, s["dec"], retail=True)
    R["primary_retail_zero_rebate"] = summarize(r, rf, spy, rng, vs)
    base, info = run(m, s["dec"])
    oos = base[(base.index >= OOS_START) & (base.index <= OOS_END)]
    contrib = {}
    if s["spec"][0] in ("xs", "dual", "tsmom", "rev"):
        for c in CTY:
            d2 = rebuild(A, rf, vol, s["spec"], {c})
            r2, _ = run(m, d2)
            o2 = r2[(r2.index >= OOS_START) & (r2.index <= OOS_END)]
            contrib[c] = float(np.log1p(oos).sum() - np.log1p(o2).sum())
        top2 = sorted(contrib, key=contrib.get, reverse=True)[:2]
        d2 = rebuild(A, rf, vol, s["spec"], set(top2))
        r2, _ = run(m, d2)
        R["drop_top2"] = {"dropped": top2, "stats": summarize(r2, rf, spy, rng, vs)}
        R["per_country_contrib_log_oos"] = contrib
    R["turnover_per_year"] = info["turnover_total"] / (len(base[base.index >= START]) / ANN)
    R["avg_gross"] = info["avg_gross"]
    lg = np.log1p(oos)
    R["oos_log_share_by_year"] = {str(y): float(v / lg.sum()) if lg.sum() != 0 else None
                                  for y, v in lg.groupby(lg.index.year).sum().items()}
    ex22 = oos[oos.index.year != 2022]
    R["oos_sharpe_ex_2022"] = sharpe(ex22 - rf.reindex(ex22.index))
    return R


def main():
    rng = np.random.default_rng(SEED)
    cal, A, AO, audit = load()
    rf, yld = load_rf(cal)
    m = Market(cal, A, AO, rf)
    spy = A["SPY"].pct_change(fill_method=None)
    vol = A.pct_change(fill_method=None).rolling(60, min_periods=40).std() * math.sqrt(ANN)
    S = build_sleeves(A, rf, vol)
    print("sleeves", len(S), flush=True)
    rebM = month_end_mask(cal)
    ew, _ = run(m, ew_basket_weights(A, rebM))
    so = spy[(spy.index >= OOS_START) & (spy.index <= OOS_END)]
    res = {"audit": audit, "n_sleeves": len(S),
           "spy_yearly_oos": {str(y): float((1 + g).prod() - 1) for y, g in so.groupby(so.index.year)},
           "benchmarks": {"SPY": summarize(spy, rf, spy, rng, False),
                          "EW_country_basket_monthly": summarize(ew, rf, spy, rng, True)}}
    out = {}
    for i, (n, s) in enumerate(S.items()):
        r, info = run(m, s["dec"])
        d = summarize(r, rf, spy, rng, s["kind"] == "lo")
        rs, _ = run(m, s["dec"], cost=10.0, borrow=200.0)
        d["stress_10bps_200bp"] = {p: {"sharpe_excess": sharpe((rs - rf)[(rs.index >= a) & (rs.index <= b)]),
                                       "cagr": cagr(rs[(rs.index >= a) & (rs.index <= b)])}
                                   for p, a, b in (("IS", START, IS_END), ("OOS", OOS_START, OOS_END))}
        if s["kind"] == "ls":
            rr, _ = run(m, s["dec"], retail=True)
            d["retail_zero_rebate"] = {p: {"sharpe_excess": sharpe((rr - rf)[(rr.index >= a) & (rr.index <= b)]),
                                           "cagr": cagr(rr[(rr.index >= a) & (rr.index <= b)])}
                                       for p, a, b in (("IS", START, IS_END), ("OOS", OOS_START, OOS_END))}
        if s["kind"] == "lo":
            x = r[(r.index >= OOS_START) & (r.index <= OOS_END)]
            e = ew.reindex(x.index)
            d["oos_sharpe_diff_vs_ew_basket"] = sharpe(x - rf.reindex(x.index)) - sharpe(e - rf.reindex(x.index))
        d["family"] = s["fam"]
        d["kind"] = s["kind"]
        d["turnover_per_year"] = info["turnover_total"] / (len(r[r.index >= START]) / ANN)
        d["avg_gross"] = info["avg_gross"]
        out[n] = d
        o = d["OOS"]
        print(i, n, "IS", round(d["IS"]["sharpe_excess"], 2), "OOS", round(o["sharpe_excess"], 2),
              "diff", round(o["sharpe_diff_vs_spy"], 2), "p", round(o["p"], 3), flush=True)
    names = list(out)
    q = bh([out[n]["OOS"]["p"] for n in names])
    for n, qq in zip(names, q):
        out[n]["OOS"]["bh_q"] = float(qq)
    def ci_lo(n):
        o = out[n]["OOS"]
        return o["sharpe_diff_ci"][0] if out[n]["kind"] == "lo" else o["sharpe_ci"][0]
    surv = [n for n in names if ci_lo(n) > 0 and out[n]["OOS"]["bh_q"] < 0.05]
    near = [n for n in names if ci_lo(n) > 0]
    res["sleeves"] = out
    res["survivors"] = surv
    res["ci_positive"] = near
    best_ls = max([n for n in names if out[n]["kind"] == "ls"], key=lambda n: out[n]["OOS"]["sharpe_excess"])
    best_lo = max([n for n in names if out[n]["kind"] == "lo"], key=lambda n: out[n]["OOS"]["sharpe_diff_vs_spy"])
    rob = {}
    for n in sorted(set(surv) | set(near) | {best_ls, best_lo}):
        rob[n] = robustness(m, A, rf, vol, spy, S, n, rng)
        print("robustness", n, flush=True)
    res["best_ls"] = best_ls
    res["best_lo"] = best_lo
    res["robustness"] = rob
    OUT.write_text(json.dumps(rnd(res), indent=1, default=str))
    print("survivors", surv, "ci_positive", near, "best", best_ls, best_lo)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
