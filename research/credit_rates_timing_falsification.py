#!/usr/bin/env python3
"""Falsify US fixed-income credit-spread regime timing, yield-curve duration rotation,
cross-bond momentum and credit-to-equity lead-lag on REAL Yahoo daily adjclose total returns.

Sample 2007-2026 (inception-dependent), in-sample inception-2020, held-out OOS 2021-01-04..2026-12-24.

DATA NOTE: FRED fredgraph.csv timed out on every attempt on 2026-12-28 (curl HTTP/2 error,
HTTP/1.1 and urllib read timeouts, from the Mac and from the box), so the ICE BofA OAS series
(BAMLH0A0HYM2, BAMLC0A0CM) and FRED T10Y2Y / T10Y3M could not be downloaded. Substitutes:
  * curve slopes: US Treasury daily par yield curve CSVs (home.treasury.gov), 10Y-2Y and 10Y-3M.
  * HY credit-spread regime: causal proxy from ETF total returns, spread_proxy = -log(HYG/IEF)
    (rises when HY underperforms duration-matched Treasuries, i.e. spreads widen). LQD/IEF proxy
    reported as a diagnostic. Because the proxy is an ETF close (known at the close), the OAS
    sleeves are ALSO run with the ETF-style 1-day lag as a sensitivity.

Anti-leakage (literal reading of the pre-registration):
  * OAS / credit-spread-proxy signals: value observed at close t-2 sets the position held over
    close t -> close t+1 (target row t = signal at t-2).
  * ETF price / Treasury curve signals: value observed at close t-1 sets the position held over
    close t -> close t+1 (target row t = signal at t-1).
Costs: 3 bps per side (per unit traded notional) primary, 5 bps stress; short legs pay 100 bps/yr
borrow; idle cash and short proceeds earn DGS3MO (prior close, ACT/365). Sharpe = excess over DGS3MO.

$0 offline study. Data cached in data/spl130 (gitignored); DGS3MO from data/spl117.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/credit_rates_timing_falsification.py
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
D = ROOT / "data" / "spl130"
OUT = D / "results.json"
ANN = 252
SEED = 20261228
N_BOOT = 2000
BLOCK = 20
IS_END = pd.Timestamp("2020-12-31")
OOS_START = pd.Timestamp("2021-01-04")
OOS_END = pd.Timestamp("2026-12-24")
START = pd.Timestamp("2007-01-01")

BONDS = "SHY IEI IEF TLT TIP LQD HYG JNK BKLN EMB MUB AGG".split()
EQ = ["SPY", "IWM"]
ALL = BONDS + EQ
ROT = "TLT IEF TIP LQD HYG EMB MUB SHY".split()
H = {"1m": 21, "3m": 63, "6m": 126, "12m": 252}
BORROW = 100
PRIMARY_COST = 3.0
STRESS_COST = 5.0
LAG_ETF = 1
LAG_OAS = 2


# ------------------------------------------------------------------ data
def yahoo(t):
    d = json.loads(gzip.open(D / f"yahoo_{t}.json.gz").read())["chart"]["result"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    q = d["indicators"]["quote"][0]
    a = pd.Series(d["indicators"]["adjclose"][0]["adjclose"], index=idx, dtype=float)
    c = pd.Series(q["close"], index=idx, dtype=float)
    o = pd.Series(q["open"], index=idx, dtype=float)
    a = a[~a.index.duplicated(keep="last")]
    c = c[~c.index.duplicated(keep="last")]
    o = o[~o.index.duplicated(keep="last")]
    meta = {"first": str(a.index[0].date()), "last": str(a.index[-1].date()), "rows": int(len(a)),
            "n_dividends": len(d.get("events", {}).get("dividends", {}))}
    return a, o * (a / c), meta  # adjclose, split/dividend-adjusted open


def load_prices():
    A, O, meta = {}, {}, {}
    for t in ALL:
        A[t], O[t], meta[t] = yahoo(t)
    P = pd.DataFrame(A)
    cal = P["SPY"].dropna().index
    cal = cal[(cal >= pd.Timestamp("2006-01-01")) & (cal <= pd.Timestamp("2026-12-24"))]
    P = P.reindex(cal)
    OP = pd.DataFrame(O).reindex(cal)
    audit = {"meta": meta, "missing_after_inception": {}, "repairs": []}
    for t in ALL:
        s = P[t].dropna()
        audit["missing_after_inception"][t] = int(len(cal[cal >= s.index[0]].difference(s.index)))
    # isolated bad prints: >20% one-day move fully reversed next day
    for t in ALL:
        s = P[t]
        r = s.pct_change(fill_method=None)
        bad = (r.abs() > 0.20) & (r.shift(-1) * r < 0) & (r.shift(-1).abs() > 0.15) & ((s.shift(-1) / s.shift(1) - 1).abs() < 0.08)
        for dt in s.index[bad.fillna(False)]:
            audit["repairs"].append({"ticker": t, "date": str(dt.date())})
            P.loc[dt, t] = s.shift(1).loc[dt]
    P = P.ffill(limit=3)
    OP = OP.ffill(limit=3)
    R = P.pct_change(fill_method=None)
    audit["moves_gt_12pct"] = {t: [(str(k.date()), round(float(v), 3)) for k, v in R[t][R[t].abs() > 0.12].items()] for t in ALL}
    return P, OP, audit


def load_rf(cal):
    x = pd.read_csv(ROOT / "data" / "spl117" / "DGS3MO.csv.gz", na_values=["."], index_col=0, parse_dates=True).iloc[:, 0]
    x = x.astype(float).sort_index()
    y = x.reindex(x.index.union(cal)).ffill().reindex(cal) / 100.0
    dt = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0)
    rf = y.shift(1).fillna(y.iloc[0]) * dt / 365.0
    return rf


def load_curve(cal):
    T = []
    for p in sorted(D.glob("treas_*.csv*")):
        x = pd.read_csv(p, parse_dates=["Date"])
        T.append(x[["Date", "3 Mo", "2 Yr", "10 Yr"]])
    T = pd.concat(T).drop_duplicates("Date").set_index("Date").sort_index()
    T = T.apply(pd.to_numeric, errors="coerce")
    T = T.reindex(T.index.union(cal)).ffill().reindex(cal)
    return (T["10 Yr"] - T["2 Yr"]), (T["10 Yr"] - T["3 Mo"]), T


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


def boot_indices(n, rng, n_boot=N_BOOT, block=BLOCK):
    nb = int(math.ceil(n / block))
    st = rng.integers(0, n, size=(n_boot, nb))
    return ((st[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]


def sh_vec(x):
    sd = x.std(axis=1, ddof=1)
    return np.where(sd > 0, x.mean(axis=1) / np.where(sd > 0, sd, 1) * math.sqrt(ANN), np.nan)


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


def period_end_mask(index, freq):
    s = pd.Series(np.arange(len(index)), index=index)
    key = index.to_period("M") if freq == "M" else index.to_period("W-FRI")
    last = s.groupby(key).transform("max")
    return (s == last).values


# ------------------------------------------------------------------ simulation
def simulate(T, reb, R, rf, cost_bps=PRIMARY_COST, borrow_bp=BORROW):
    """T: target weights on decision rows t (NaN = no decision), position earns R[t+1] (close t -> close t+1).
    Between rebalances holdings drift. rf credited on 1 - net exposure; borrow on short notional."""
    cols = list(R.columns)
    Tv = T.reindex(columns=cols).values
    Rv = R[cols].values
    n, k = Rv.shape
    rb = np.asarray(reb, bool)
    rfv = rf.values
    h = np.zeros(k)
    out = np.zeros(n)
    turn = 0.0
    live = np.zeros(n, bool)
    started = False
    for t in range(n - 1):
        cost = 0.0
        if rb[t] and not np.all(np.isnan(Tv[t])):
            base = np.nan_to_num(Tv[t])
            started = True
            traded = np.abs(base - h).sum()
            cost = traded * cost_bps / 1e4
            turn += traded
            h = base.copy()
        live[t + 1] = started
        rr = Rv[t + 1]
        contrib = np.where(np.isnan(rr), 0.0, h * rr)
        pnl = float(contrib.sum())
        net = float(h.sum())
        short_notional = float(-h[h < 0].sum())
        fin = rfv[t + 1] * (1.0 - net) - short_notional * borrow_bp / 1e4 / ANN
        out[t + 1] = pnl + fin - cost
        grown = h * np.where(np.isnan(rr), 1.0, 1.0 + rr)
        denom = 1.0 + pnl
        h = grown / denom if denom > 0 else grown
    s = pd.Series(out, index=R.index)[live]
    yrs = len(s) / ANN if len(s) else np.nan
    return s, {"turnover_per_yr": turn / yrs if yrs else np.nan}


def simulate_open(T, reb, P, OP, rf, cost_bps=PRIMARY_COST, borrow_bp=BORROW):
    """Next-open execution: target decided on row t (same information as the close-t baseline trade)
    is filled at the OPEN of t+1. Position earns open-to-open returns; the overnight close t -> open t+1
    is earned by the OLD holdings."""
    cols = list(P.columns)
    idx = P.index
    n, k = len(idx), len(cols)
    Tv = T.reindex(columns=cols).values
    rb = np.asarray(reb, bool)
    Pc, Po, rfv = P[cols].values, OP[cols].values, rf.values
    h = np.zeros(k)
    pending = None
    out = np.zeros(n)
    live = np.zeros(n, bool)
    started = False
    for t in range(n - 1):
        # overnight close t -> open t+1 with current holdings
        on = Po[t + 1] / Pc[t] - 1.0
        on = np.where(np.isnan(on), 0.0, on)
        pnl_on = float((h * on).sum())
        eq_on = 1.0 + pnl_on
        h_open = h * (1.0 + on) / eq_on if eq_on > 0 else h
        cost = 0.0
        if pending is not None:
            cost = np.abs(pending - h_open).sum() * cost_bps / 1e4
            h_open = pending.copy()
            pending = None
        if rb[t] and not np.all(np.isnan(Tv[t])):
            pending = np.nan_to_num(Tv[t])
            started = True
        # intraday open t+1 -> close t+1
        intr = Pc[t + 1] / Po[t + 1] - 1.0
        intr = np.where(np.isnan(intr), 0.0, intr)
        pnl_in = float((h_open * intr).sum())
        net = float(h_open.sum())
        short_notional = float(-h_open[h_open < 0].sum())
        fin = rfv[t + 1] * (1.0 - net) - short_notional * borrow_bp / 1e4 / ANN
        out[t + 1] = eq_on * (1.0 + pnl_in - cost) - 1.0 + fin
        h = h_open * (1.0 + intr) / (1.0 + pnl_in) if (1.0 + pnl_in) > 0 else h_open
        live[t + 1] = started
    return pd.Series(out, index=idx)[live]


# ------------------------------------------------------------------ sleeve construction
def w_from_gate(idx, gate, on_legs, off_legs):
    """gate: boolean Series already aligned to decision rows (NaN -> undefined)."""
    W = pd.DataFrame(np.nan, index=idx, columns=ALL)
    g = gate
    for i in range(len(idx)):
        v = g.iloc[i]
        if pd.isna(v):
            continue
        w = pd.Series(0.0, index=ALL)
        legs = on_legs if bool(v) else off_legs
        for a, x in legs.items():
            w[a] += x
        W.iloc[i] = w
    return W


def build_sleeves(P, rf, s2, s3):
    idx = P.index
    n = len(idx)
    rebM = period_end_mask(idx, "M")
    rebW = period_end_mask(idx, "W")
    rebD = np.ones(n, bool)
    sleeves = {}  # name -> dict(W, reb, family, bench, lag, kind)

    def add(name, W, reb, family, bench, lag, kind):
        sleeves[name] = dict(W=W, reb=reb, family=family, bench=bench, lag=lag, kind=kind)

    # credit spread proxy (HY): rises when spreads widen
    prox = -np.log(P["HYG"] / P["IEF"])
    prox_ig = -np.log(P["LQD"] / P["IEF"])
    oas_on = {m: (prox < prox.rolling(m, min_periods=m).mean()).where(prox.rolling(m, min_periods=m).mean().notna())
              for m in (60, 120)}
    oas_on_ig = {m: (prox_ig < prox_ig.rolling(m, min_periods=m).mean()).where(prox_ig.rolling(m, min_periods=m).mean().notna())
                 for m in (60, 120)}

    # 1a. HYG momentum gates (monthly)
    for hk, h in H.items():
        mom = P["HYG"] / P["HYG"].shift(h) - 1.0
        rel = mom - (P["SHY"] / P["SHY"].shift(h) - 1.0)
        for ck, g0 in (("abs", mom > 0), ("relSHY", rel > 0)):
            g0 = g0.where(mom.notna() & rel.notna())
            g = g0.astype(float).where(g0.notna()).shift(LAG_ETF)
            for off, legs in (("SHY", {"SHY": 1.0}), ("TBILL", {})):
                add(f"hy_mom_{hk}_{ck}_off{off}", w_from_gate(idx, g, {"HYG": 1.0}, legs), rebM,
                    "hy_timing", "HYG", LAG_ETF, "timing")
    # 1b. HY spread-proxy regime (daily)
    for m in (60, 120):
        g = oas_on[m].astype(float).where(oas_on[m].notna()).shift(LAG_OAS)
        for off, legs in (("SHY", {"SHY": 1.0}), ("TBILL", {})):
            add(f"hy_spreadregime_ma{m}_off{off}", w_from_gate(idx, g, {"HYG": 1.0}, legs), rebD,
                "hy_timing", "HYG", LAG_OAS, "timing")
    # 1c. HYG/IEF L/S gated by spread regime (daily)
    for m in (60, 120):
        g = oas_on[m].astype(float).where(oas_on[m].notna()).shift(LAG_OAS)
        add(f"hy_ief_ls_spreadregime_ma{m}", w_from_gate(idx, g, {"HYG": 1.0, "IEF": -1.0}, {}), rebD,
            "hy_ls", None, LAG_OAS, "ls")

    # 2a. curve slope duration timing (daily)
    sigs = {
        "t10y2y_pos": (s2 > 0).where(s2.notna()),
        "t10y3m_pos": (s3 > 0).where(s3.notna()),
        "t10y2y_rise60": (s2 > s2.shift(60)).where(s2.shift(60).notna()),
    }
    for a in ("TLT", "IEF"):
        for sk, g0 in sigs.items():
            g = g0.astype(float).where(g0.notna()).shift(LAG_ETF)
            for off, legs in (("SHY", {"SHY": 1.0}), ("TBILL", {})):
                add(f"curve_{a}_{sk}_off{off}", w_from_gate(idx, g, {a: 1.0}, legs), rebD,
                    "curve_timing", a, LAG_ETF, "timing")
    # 2b. TLT TSMOM (monthly)
    for hk, h in H.items():
        mom = P["TLT"] / P["TLT"].shift(h) - 1.0
        up = (mom > 0).where(mom.notna())
        g = up.astype(float).where(up.notna()).shift(LAG_ETF)
        add(f"tlt_tsmom_ls_{hk}", w_from_gate(idx, g, {"TLT": 1.0}, {"TLT": -1.0}), rebM, "rate_tsmom", None, LAG_ETF, "ls")
        add(f"tlt_tsmom_lo_{hk}", w_from_gate(idx, g, {"TLT": 1.0}, {}), rebM, "rate_tsmom", "TLT", LAG_ETF, "timing")

    # 3. cross-fixed-income momentum rotation
    vol60 = P[ROT].pct_change(fill_method=None).rolling(60, min_periods=40).std()
    tb_trail = {}
    for hk, h in H.items():
        tb_trail[hk] = (1 + rf).rolling(h).apply(np.prod, raw=True) - 1.0
    for freq, reb in (("M", rebM), ("W", rebW)):
        for k in (2, 3):
            for hk, h in H.items():
                trail = P[ROT] / P[ROT].shift(h) - 1.0
                for dual in (False, True):
                    W = pd.DataFrame(np.nan, index=idx, columns=ALL)
                    for i in np.where(reb)[0]:
                        j = i - LAG_ETF
                        if j < 0:
                            continue
                        row = trail.iloc[j].dropna()
                        row = row[[c for c in row.index if not np.isnan(P[c].iloc[j])]]
                        if len(row) < 6:
                            continue
                        top = list(row.sort_values(ascending=False).index[:k])
                        w = pd.Series(0.0, index=ALL)
                        if dual:
                            keep = []
                            for c in top:
                                hurdle = tb_trail[hk].iloc[j] if c == "SHY" else trail["SHY"].iloc[j]
                                if not np.isnan(hurdle) and row[c] > hurdle:
                                    keep.append(c)
                            # each slot gets 1/k; unfilled slots sit in T-bills
                            if keep:
                                w[keep] = 1.0 / k
                        else:
                            w[top] = 1.0 / k
                        W.iloc[i] = w
                    nm = f"rot_{'dual' if dual else 'lo'}_top{k}_{hk}_{freq}"
                    add(nm, W, reb, "rotation_lo", "EW8", LAG_ETF, "timing")
        for hk, h in H.items():
            trail = P[ROT] / P[ROT].shift(h) - 1.0
            for wt in ("EW", "IV"):
                W = pd.DataFrame(np.nan, index=idx, columns=ALL)
                for i in np.where(reb)[0]:
                    j = i - LAG_ETF
                    if j < 0:
                        continue
                    row = trail.iloc[j].dropna()
                    if wt == "IV":
                        row = row[[c for c in row.index if vol60[c].iloc[j] > 0]]
                    if len(row) < 6:
                        continue
                    srt = row.sort_values()
                    bot, top = list(srt.index[:2]), list(srt.index[-2:])
                    w = pd.Series(0.0, index=ALL)
                    if wt == "EW":
                        w[top] = 0.5
                        w[bot] = -0.5
                    else:
                        iv = 1.0 / vol60.iloc[j]
                        w[top] = (iv[top] / iv[top].sum()).values
                        w[bot] = -(iv[bot] / iv[bot].sum()).values
                    W.iloc[i] = w
                add(f"rot_ls_top2bot2_{hk}_{wt}_{freq}", W, reb, "rotation_ls", None, LAG_ETF, "ls")

    # 4. credit-to-equity lead-lag (daily)
    for eq in EQ:
        for m in (60, 120):
            g = oas_on[m].astype(float).where(oas_on[m].notna()).shift(LAG_OAS)
            add(f"leadlag_{eq}_spreadregime_ma{m}", w_from_gate(idx, g, {eq: 1.0}, {}), rebD,
                "leadlag", eq, LAG_OAS, "timing")
        for lb in (20, 60):
            ex = (P["HYG"] / P["HYG"].shift(lb)) - (P["IEF"] / P["IEF"].shift(lb))
            g0 = (ex > 0).where(ex.notna())
            g = g0.astype(float).where(g0.notna()).shift(LAG_ETF)
            add(f"leadlag_{eq}_hyief_ex{lb}", w_from_gate(idx, g, {eq: 1.0}, {}), rebD,
                "leadlag", eq, LAG_ETF, "timing")

    # sensitivities (NOT in BH family): OAS-proxy sleeves with the ETF-style 1-day lag; IG proxy
    sens = {}
    for m in (60, 120):
        g1 = oas_on[m].astype(float).where(oas_on[m].notna()).shift(LAG_ETF)
        sens[f"hy_spreadregime_ma{m}_offTBILL_lag1"] = (w_from_gate(idx, g1, {"HYG": 1.0}, {}), rebD)
        sens[f"leadlag_SPY_spreadregime_ma{m}_lag1"] = (w_from_gate(idx, g1, {"SPY": 1.0}, {}), rebD)
        gi = oas_on_ig[m].astype(float).where(oas_on_ig[m].notna()).shift(LAG_OAS)
        sens[f"hy_IGspreadregime_ma{m}_offTBILL"] = (w_from_gate(idx, gi, {"HYG": 1.0}, {}), rebD)
        sens[f"leadlag_SPY_IGspreadregime_ma{m}"] = (w_from_gate(idx, gi, {"SPY": 1.0}, {}), rebD)
    diag = {"prox": prox, "prox_ig": prox_ig}
    return sleeves, sens, diag


def ew8_benchmark(P, R, rf):
    idx = P.index
    rebM = period_end_mask(idx, "M")
    W = pd.DataFrame(np.nan, index=idx, columns=ALL)
    for i in np.where(rebM)[0]:
        ok = [c for c in ROT if not np.isnan(P[c].iloc[i])]
        if len(ok) < 6:
            continue
        w = pd.Series(0.0, index=ALL)
        w[ok] = 1.0 / len(ok)
        W.iloc[i] = w
    r, _ = simulate(W, rebM, R, rf, 0.0)
    return r


# ------------------------------------------------------------------ evaluation
def window(r, a, b):
    return r[(r.index >= a) & (r.index <= b)]


def perf(r, rf):
    ex = r - rf.reindex(r.index)
    return {"start": str(r.index[0].date()), "end": str(r.index[-1].date()), "n_days": int(len(r)),
            "cagr": cagr(r), "vol": ann_vol(r), "sharpe_excess": sharpe(ex), "maxdd": maxdd(r)}


def evaluate(r, rf, benches, spy, rng, bench_name):
    out = {}
    for per, a in (("IS", None), ("OOS", OOS_START)):
        x = r[r.index <= IS_END] if per == "IS" else window(r, OOS_START, OOS_END)
        x = x[x.index <= OOS_END]
        if len(x) < 120:
            out[per] = None
            continue
        d = perf(x, rf)
        ex = (x - rf.reindex(x.index)).values
        bi = boot_indices(len(x), rng)
        bs = sh_vec(ex[bi])
        d["sharpe_ci"] = [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
        bm = ex[bi].mean(axis=1)
        d["p_excess_gt0"] = float((1 + (bm <= 0).sum()) / (len(bm) + 1))
        for bn, bser in benches.items():
            b = bser.reindex(x.index)
            if b.isna().any():
                d[f"diff_vs_{bn}"] = None
                continue
            bex = (b - rf.reindex(x.index)).values
            obs = sharpe(ex) - sharpe(bex)
            bd = sh_vec(ex[bi]) - sh_vec(bex[bi])
            d[f"sharpe_{bn}"] = sharpe(bex)
            d[f"diff_vs_{bn}"] = obs
            d[f"diff_vs_{bn}_ci"] = [float(np.nanpercentile(bd, 2.5)), float(np.nanpercentile(bd, 97.5))]
            d[f"p_beat_{bn}"] = float((1 + (bd <= 0).sum()) / (len(bd) + 1))
        j = pd.concat([x, spy], axis=1, keys=["s", "spy"], sort=True).dropna()
        d["corr_spy"] = float(j["s"].corr(j["spy"]))
        out[per] = d
    o = window(r, OOS_START, OOS_END)
    out["yearly_oos"] = {str(y): float((1 + g).prod() - 1) for y, g in o.groupby(o.index.year)}
    out["bench_for_test"] = bench_name
    return out


def ex2022_diff(r, b, rf):
    x = window(r, OOS_START, OOS_END)
    x = x[x.index.year != 2022]
    bb = b.reindex(x.index)
    return sharpe(x - rf.reindex(x.index)) - sharpe(bb - rf.reindex(x.index))


def main():
    rng = np.random.default_rng(SEED)
    P, OP, audit = load_prices()
    cal = P.index
    rf = load_rf(cal)
    s2, s3, T = load_curve(cal)
    audit["curve_missing"] = {"10y2y": int(s2[cal >= START].isna().sum()), "10y3m": int(s3[cal >= START].isna().sum())}
    R = P[ALL].pct_change(fill_method=None)
    spy = R["SPY"]

    sleeves, sens, diag = build_sleeves(P, rf, s2, s3)
    names = list(sleeves)
    print("n sleeves", len(names))

    bh_r = {t: R[t].dropna() for t in ALL}
    ew8 = ew8_benchmark(P, R, rf)
    benches = {t: bh_r[t] for t in ["HYG", "SHY", "IEF", "TLT", "AGG", "SPY", "IWM"]}
    benches["EW8"] = ew8

    store, info = {}, {}
    for nm, s in sleeves.items():
        for c in (PRIMARY_COST, STRESS_COST):
            r, inf = simulate(s["W"], s["reb"], R, rf, c)
            store[(nm, c)] = r
            if c == PRIMARY_COST:
                info[nm] = inf

    results = {}
    for nm in names:
        s = sleeves[nm]
        results[nm] = {"family": s["family"], "kind": s["kind"], "bench": s["bench"], "lag": s["lag"],
                       "turnover_per_yr": info[nm]["turnover_per_yr"]}
        for c in (PRIMARY_COST, STRESS_COST):
            results[nm][f"cost_{int(c)}bps"] = evaluate(store[(nm, c)], rf, benches, spy, rng, s["bench"])

    # BH across all pre-registered sleeves, on the hypothesis appropriate to the sleeve type
    def test_p(nm, c):
        o = results[nm][f"cost_{int(c)}bps"]["OOS"]
        if sleeves[nm]["kind"] == "ls":
            return o["p_excess_gt0"]
        return o[f"p_beat_{sleeves[nm]['bench']}"]

    for c in (PRIMARY_COST, STRESS_COST):
        q_main = bh([test_p(nm, c) for nm in names])
        q_exc = bh([results[nm][f"cost_{int(c)}bps"]["OOS"]["p_excess_gt0"] for nm in names])
        for nm, q1, q2 in zip(names, q_main, q_exc):
            results[nm][f"cost_{int(c)}bps"]["bh_q_main"] = float(q1)
            results[nm][f"cost_{int(c)}bps"]["bh_q_excess"] = float(q2)

    def clears(nm, c):
        o = results[nm][f"cost_{int(c)}bps"]["OOS"]
        if o is None:
            return False
        if sleeves[nm]["kind"] == "ls":
            ok = o["sharpe_ci"][0] > 0
        else:
            b = sleeves[nm]["bench"]
            ok = o["sharpe_ci"][0] > 0 and o.get(f"diff_vs_{b}_ci") is not None and o[f"diff_vs_{b}_ci"][0] > 0
        return bool(ok and results[nm][f"cost_{int(c)}bps"]["bh_q_main"] < 0.05)

    survivors = [nm for nm in names if clears(nm, PRIMARY_COST)]
    survivors_5 = [nm for nm in names if clears(nm, STRESS_COST)]

    checks = {}
    for nm in survivors:
        s = sleeves[nm]
        c = {}
        ro = simulate_open(s["W"], s["reb"], P[ALL], OP[ALL], rf, PRIMARY_COST)
        c["open_exec"] = evaluate(ro, rf, benches, spy, rng, s["bench"])["OOS"]
        r10, _ = simulate(s["W"], s["reb"], R, rf, 10.0)
        c["cost_10bps"] = evaluate(r10, rf, benches, spy, rng, s["bench"])["OOS"]
        r = store[(nm, PRIMARY_COST)]
        b = benches[s["bench"]] if s["bench"] else None
        if b is not None:
            c["ex2022_diff_vs_bench"] = ex2022_diff(r, b, rf)
        x = window(r, OOS_START, OOS_END)
        x = x[x.index.year != 2022]
        c["ex2022_sharpe_excess"] = sharpe(x - rf.reindex(x.index))
        checks[nm] = c

    sens_res = {}
    for nm, (W, reb) in sens.items():
        r, _ = simulate(W, reb, R, rf, PRIMARY_COST)
        sens_res[nm] = evaluate(r, rf, benches, spy, rng, None)

    bench_stats = {bn: {per: perf((bser[bser.index <= IS_END] if per == "IS" else window(bser, OOS_START, OOS_END)), rf)
                        for per in ("IS", "OOS")} for bn, bser in benches.items()}
    for bn in bench_stats:
        b = benches[bn]
        o = window(b, OOS_START, OOS_END)
        bench_stats[bn]["yearly_oos"] = {str(y): float((1 + g).prod() - 1) for y, g in o.groupby(o.index.year)}

    # proxy diagnostics: how the HYG/IEF spread proxy moved in known stress windows
    prox = diag["prox"]
    diag_out = {"proxy_change": {}}
    for lab, a, b in (("GFC 2008-09..2008-12", "2008-09-01", "2008-12-31"), ("COVID 2020-02-19..2020-03-23", "2020-02-19", "2020-03-23"),
                      ("2022", "2022-01-03", "2022-12-30")):
        seg = prox[(prox.index >= a) & (prox.index <= b)]
        diag_out["proxy_change"][lab] = float(seg.iloc[-1] - seg.iloc[0])
    on60 = (prox < prox.rolling(60, min_periods=60).mean())
    diag_out["hy_regime_on_fraction_by_year"] = {str(y): float(g.mean()) for y, g in on60[on60.index >= "2008"].groupby(on60[on60.index >= "2008"].index.year)}
    diag_out["curve_inverted_fraction_by_year_10y2y"] = {str(y): float((g < 0).mean()) for y, g in s2[s2.index >= START].groupby(s2[s2.index >= START].index.year)}

    out = {"audit": audit, "n_sleeves": len(names), "results": results, "survivors_3bps": survivors,
           "survivors_5bps": survivors_5, "checks": checks, "sensitivities": sens_res, "benchmarks": bench_stats,
           "diagnostics": diag_out}
    OUT.write_text(json.dumps(out, indent=1, default=float))

    print("audit repairs", audit["repairs"], "missing", audit["missing_after_inception"], "curve", audit["curve_missing"])
    for bn, v in bench_stats.items():
        print(f"BENCH {bn:5s} IS {v['IS']['sharpe_excess']:.2f} OOS {v['OOS']['sharpe_excess']:.2f} OOScagr {v['OOS']['cagr']*100:.2f}% MDD {v['OOS']['maxdd']*100:.1f}%")
    hdr = f"{'sleeve':40s} {'ISsh':>5s} {'OOSsh':>5s} {'CI':>14s} {'bench':>5s} {'diff':>5s} {'diffCI':>14s} {'p':>6s} {'q':>6s} {'qexc':>6s} {'cagr':>6s} {'mdd':>6s} {'corr':>5s} {'sh5':>5s} {'d5':>5s}"
    print(hdr)
    for nm in names:
        p = results[nm]["cost_3bps"]
        o = p["OOS"]
        i_ = p["IS"]
        b = sleeves[nm]["bench"]
        ci = o["sharpe_ci"]
        if b:
            dv, dci = o[f"diff_vs_{b}"], o[f"diff_vs_{b}_ci"]
            bs = f"{b}"
        else:
            dv, dci, bs = float("nan"), [float("nan")] * 2, "-"
        o5 = results[nm]["cost_5bps"]["OOS"]
        d5 = o5.get(f"diff_vs_{b}") if b else float("nan")
        print(f"{nm:40s} {i_['sharpe_excess'] if i_ else float('nan'):5.2f} {o['sharpe_excess']:5.2f} [{ci[0]:5.2f},{ci[1]:5.2f}] {bs:>5s} "
              f"{dv:5.2f} [{dci[0]:5.2f},{dci[1]:5.2f}] {test_p(nm, 3.0):6.3f} {p['bh_q_main']:6.3f} {p['bh_q_excess']:6.3f} "
              f"{o['cagr']*100:5.1f}% {o['maxdd']*100:5.1f}% {o['corr_spy']:5.2f} {o5['sharpe_excess']:5.2f} {d5 if d5 is not None else float('nan'):5.2f}")
    print("survivors 3bps", survivors)
    print("survivors 5bps", survivors_5)
    print(json.dumps(checks, indent=0, default=float)[:4000])
    for nm, v in sens_res.items():
        o = v["OOS"]
        print("SENS", nm, "IS", round(v["IS"]["sharpe_excess"], 2), "OOS", round(o["sharpe_excess"], 2),
              {b: (round(o[f"diff_vs_{b}"], 2), [round(z, 2) for z in o[f"diff_vs_{b}_ci"]]) for b in ("HYG", "SPY") if o.get(f"diff_vs_{b}") is not None})
    print(json.dumps(diag_out, default=float))
    print("yearly:")
    for nm in names:
        print(nm, {k: round(v * 100, 1) for k, v in results[nm]["cost_3bps"]["yearly_oos"].items()})


if __name__ == "__main__":
    main()
