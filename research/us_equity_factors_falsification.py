#!/usr/bin/env python3
"""US equity cross-sectional factor falsification (2016-2026, held-out OOS 2021-01-01..2026-12-24).

$0 offline study. Tests six pre-registered factor families on two universes:
  A. Current S&P 500 members (data/spl106/universe.json; prices from data/spl106 + data/spl105 Yahoo JSON).
     Mild survivorship bias: current members only.
  B. Broad liquid US equities from data/spl120/prices.lzma (Form 4 issuer candidates; Yahoo 404s drop
     delisted tickers), contemporaneous trailing-20d ADV >= $20M and close >= $5.
Families: 12-1 momentum, volatility-scaled 12-1 momentum, 52-week-high momentum, BAB / low IVOL,
10d/20d residual reversal (market- and sector-neutral), December-January tax-loss rebound.
Signals at close t, executed at open t+1 (primary) or close t+1 (robustness). Costs 5/10 bps per side,
short borrow 50 bps/yr (A) / 100 bps/yr (B), exact DGS3MO T-bill on collateral and idle cash.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/us_equity_factors_falsification.py
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "spl121"
OUT.mkdir(exist_ok=True)
SEED = 121
NBOOT = 2000
BLOCK = 21
OOS_START = pd.Timestamp("2021-01-01")
END = pd.Timestamp("2026-12-24")
START = pd.Timestamp("2016-01-01")


# ----------------------------------------------------------------------------- data
def load_yahoo_json(path):
    path = Path(path)
    if str(path).endswith(".gz"):
        with gzip.open(path) as f:
            d = json.loads(f.read())
    else:
        d = json.loads(path.read_text())
    d = d["chart"]["result"][0]
    q = d["indicators"]["quote"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    df = pd.DataFrame({"open": q["open"], "close": q["close"], "volume": q.get("volume"),
                       "adjclose": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx)
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=["close", "adjclose"])
    df = df[(df.close > 0) & (df.adjclose > 0)]
    df["open"] = df["open"].where(df["open"] > 0, df["close"])
    df["adjopen"] = df["open"] * df["adjclose"] / df["close"]
    return df


def load_broad():
    import lzma
    with lzma.open(ROOT / "data" / "spl120" / "prices.lzma") as f:
        n = int.from_bytes(f.read(8), "little")
        meta = json.loads(f.read(n))
        rest = f.read()
    N = meta["n"]
    a = np.frombuffer(rest[:N * 6], dtype="<i2").reshape(N, 3).astype("float64")
    vol = np.frombuffer(rest[N * 6:N * 8], dtype="<u2").astype("float64")
    dd = np.frombuffer(rest[N * 8:N * 12], dtype="<i4").astype("int64")
    for k, v in zip(meta["over_idx"], meta["over_val"]):
        i, c = divmod(k, 3)
        a[i, c] = v
    starts = meta["starts"]
    ends = starts[1:] + [N]
    tick, dates = [], []
    for t, s0, e0 in zip(meta["tickers"], starts, ends):
        tick.extend([t] * (e0 - s0))
        dates.append(np.cumsum(dd[s0:e0]))
        for c in range(3):
            a[s0:e0, c] = np.cumsum(a[s0:e0, c])
    px = np.exp(a / meta["scale"])
    p = pd.DataFrame({"ticker": tick, "date": pd.to_datetime(np.concatenate(dates), unit="D"),
                      "open": px[:, 0], "close": px[:, 1], "adjclose": px[:, 2],
                      "volume": np.expm1(vol / 50.0)})
    st = pd.read_parquet(ROOT / "data" / "spl120" / "yahoo_status.parquet")
    return p, st


def find_sp_file(t):
    t = t.replace(".", "-")
    for d in ("spl106", "spl105"):
        f = ROOT / "data" / d / f"yahoo_{t}.json"
        if f.exists():
            return f
    raise FileNotFoundError(t)


# ----------------------------------------------------------------------------- stats
def nw_t(x, lags=BLOCK):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 30:
        return np.nan, np.nan
    e = x - x.mean()
    g0 = e @ e / n
    s = g0
    for L in range(1, lags + 1):
        g = e[L:] @ e[:-L] / n
        s += 2 * (1 - L / (lags + 1)) * g
    se = np.sqrt(max(s, 1e-18) / n)
    t = x.mean() / se
    from math import erf, sqrt
    p_one = 1 - 0.5 * (1 + erf(t / sqrt(2)))
    return float(t), float(p_one)


def bh(pvals):
    p = np.asarray(pvals, float)
    ok = np.isfinite(p)
    q = np.full(len(p), np.nan)
    pp = p[ok]
    n = len(pp)
    order = np.argsort(pp)
    ranked = pp[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def sharpe(ex):
    ex = np.asarray(ex, float)
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan


def block_indices(n, rng, block=BLOCK):
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=nb)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def boot_ci(ex, rng, bench_ex=None, nboot=NBOOT):
    ex = np.asarray(ex, float)
    n = len(ex)
    sh, dsh = [], []
    for _ in range(nboot):
        ii = block_indices(n, rng)
        sh.append(sharpe(ex[ii]))
        if bench_ex is not None:
            dsh.append(sharpe(ex[ii]) - sharpe(bench_ex[ii]))
    lo, hi = np.nanpercentile(sh, [2.5, 97.5])
    res = {"sharpe_lo": float(lo), "sharpe_hi": float(hi)}
    if bench_ex is not None:
        lo, hi = np.nanpercentile(dsh, [2.5, 97.5])
        res.update({"dsharpe_lo": float(lo), "dsharpe_hi": float(hi)})
    return res


def max_dd(r):
    eq = np.cumprod(1 + np.asarray(r, float))
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1).min())


def cagr(r):
    r = np.asarray(r, float)
    if len(r) == 0:
        return np.nan
    tot = np.prod(1 + r)
    return float(tot ** (252 / len(r)) - 1) if tot > 0 else -1.0


# ----------------------------------------------------------------------------- panel
class Panel:
    def __init__(self, name, cal, tickers, AO, AC, RAW, VOL, sectors, borrow, adv_min, px_min, member_mask=None):
        self.name = name
        self.cal = cal
        self.tickers = list(tickers)
        self.AO = AO  # adjusted open, NaN if missing
        self.AC = AC  # adjusted close
        self.RAW = RAW
        self.VOL = VOL
        self.sectors = sectors  # array of sector or None
        self.borrow = borrow
        self.adv_min = adv_min
        self.px_min = px_min
        T, N = AC.shape
        self.T, self.N = T, N
        # filled close for valuation (carry last price); returns computed from filled series
        ACf = pd.DataFrame(AC).ffill().values
        self.ACf = ACf
        AOf = np.where(np.isfinite(AO), AO, ACf)  # if open missing use close (no overnight move)
        self.AOf = AOf
        with np.errstate(invalid="ignore", divide="ignore"):
            cc = ACf[1:] / ACf[:-1] - 1
            on = AOf[1:] / ACf[:-1] - 1
            idr = ACf[1:] / AOf[1:] - 1
        cc = np.vstack([np.zeros((1, N)), cc])
        on = np.vstack([np.zeros((1, N)), on])
        idr = np.vstack([np.zeros((1, N)), idr])
        for arr in (cc, on, idr):
            arr[~np.isfinite(arr)] = 0.0
        # data errors: absurd one-day moves (> +400% or < -95%) treated as no move and counted
        bad = (cc > 4.0) | (cc < -0.95)
        self.bad_moves = int(bad.sum())
        cc[bad] = 0.0
        on[bad] = 0.0
        idr[bad] = 0.0
        self.r_cc, self.r_on, self.r_id = cc, on, idr
        # observed close returns for signal estimation (NaN where not observed on both days)
        obs = np.isfinite(AC)
        rr = np.full((T, N), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            tmp = AC[1:] / AC[:-1] - 1
        ok = obs[1:] & obs[:-1]
        tmp[~ok] = np.nan
        tmp[(tmp > 4.0) | (tmp < -0.95)] = np.nan
        rr[1:] = tmp
        self.r_obs = rr
        dv = RAW * VOL
        self.ADV20 = pd.DataFrame(dv).rolling(20, min_periods=15).mean().values
        self.member_mask = member_mask

    def eligible(self, s):
        m = np.isfinite(self.AC[s]) & (self.RAW[s] >= self.px_min) & (self.ADV20[s] >= self.adv_min)
        m &= np.nan_to_num(self.VOL[s]) > 0
        if self.member_mask is not None:
            m &= self.member_mask
        return m


def build_panels():
    spy = load_yahoo_json(ROOT / "data" / "spl117" / "yahoo_SPY.json.gz")
    iwm = load_yahoo_json(ROOT / "data" / "spl117" / "yahoo_IWM.json.gz")
    cal = spy.index[(spy.index >= "2015-06-01") & (spy.index <= END)]
    cal = cal.intersection(iwm.index)
    spy = spy.reindex(cal)
    iwm = iwm.reindex(cal)
    tb = pd.read_csv(ROOT / "data" / "spl117" / "DGS3MO.csv.gz", na_values=["."])
    tb["observation_date"] = pd.to_datetime(tb["observation_date"])
    tb = tb.set_index("observation_date")["DGS3MO"].astype(float).sort_index() / 100.0
    rf = tb.reindex(cal.union(tb.index)).ffill().reindex(cal).shift(1).bfill().values / 252.0

    # Universe A: current S&P 500
    uni = json.loads((ROOT / "data" / "spl106" / "universe.json").read_text())
    frames = {}
    for u in uni:
        frames[u["ticker"].replace(".", "-")] = load_yahoo_json(find_sp_file(u["ticker"]))
    secmap = {u["ticker"].replace(".", "-"): u["sector"] for u in uni}
    ta = sorted(frames)
    def piv(field):
        return pd.DataFrame({t: frames[t][field] for t in ta}).reindex(cal)
    ACa = piv("adjclose").values
    AOa = piv("adjopen").values
    RAWa = piv("close").values
    VOLa = piv("volume").values
    PA = Panel("A_SP500", cal, ta, AOa, ACa, RAWa, VOLa, np.array([secmap[t] for t in ta]), 0.0050, 0.0, 5.0)

    # Universe B: broad
    p, st = load_broad()
    eq = set(st[(st.ok == 1) & (st.type == "EQUITY")].ticker)
    p = p[p.ticker.isin(eq)]
    tb_ = sorted(p.ticker.unique())
    ACb = p.pivot(index="date", columns="ticker", values="adjclose").reindex(cal)[tb_]
    Cb = p.pivot(index="date", columns="ticker", values="close").reindex(cal)[tb_]
    Ob = p.pivot(index="date", columns="ticker", values="open").reindex(cal)[tb_]
    Vb = p.pivot(index="date", columns="ticker", values="volume").reindex(cal)[tb_]
    AOb = (Ob * ACb / Cb).values
    PB = Panel("B_Broad", cal, tb_, AOb, ACb.values, Cb.values, Vb.values,
               np.array([secmap.get(t) for t in tb_]), 0.0100, 20e6, 5.0)
    status_counts = st.ok.value_counts().to_dict()
    code_counts = st[st.ok == 0].code.value_counts().to_dict()
    meta = {"broad_status_ok": int(status_counts.get(1, 0)), "broad_status_fail": int(status_counts.get(0, 0)),
            "broad_fail_codes": {str(k): int(v) for k, v in code_counts.items()},
            "broad_equities_used": len(tb_), "sp500_members": len(ta),
            "broad_first_date": str(p.date.min().date()), "broad_last_date": str(p.date.max().date())}
    benches = {"SPY": spy, "IWM": iwm}
    return PA, PB, rf, benches, meta, secmap


# ----------------------------------------------------------------------------- signals
def trailing_beta(P, spy_r, win=252, minp=200):
    R = pd.DataFrame(P.r_obs)
    m = pd.Series(spy_r, index=R.index)
    cov = R.rolling(win, min_periods=minp).cov(m)
    var = m.rolling(win, min_periods=minp).var()
    return cov.div(var, axis=0).values


def signal_mom(P, s):
    if s - 252 < 0:
        return None
    a, b = P.AC[s - 21], P.AC[s - 252]
    with np.errstate(invalid="ignore", divide="ignore"):
        v = a / b - 1
    v[~np.isfinite(v)] = np.nan
    return v


def signal_52w(P, s):
    if s - 251 < 0:
        return None
    W = P.AC[s - 251:s + 1]
    cnt = np.isfinite(W).sum(0)
    with np.errstate(invalid="ignore"):
        hi = np.nanmax(np.where(np.isfinite(W), W, -np.inf), axis=0)
    v = P.AC[s] / hi
    v[(cnt < 200) | ~np.isfinite(v)] = np.nan
    return v


def signal_ivol(P, spy_r, s, win=63, minp=50):
    if s - win + 1 < 0:
        return None
    R = P.r_obs[s - win + 1:s + 1]
    m = spy_r[s - win + 1:s + 1]
    ok = np.isfinite(R)
    n = ok.sum(0)
    Rz = np.where(ok, R, 0.0)
    mz = np.where(ok, m[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mr = Rz.sum(0) / n
        mm = mz.sum(0) / n
        cov = (Rz * mz).sum(0) / n - mr * mm
        vm = (mz * mz).sum(0) / n - mm * mm
        vr = (Rz * Rz).sum(0) / n - mr * mr
        beta = cov / vm
        iv = vr - beta ** 2 * vm
    iv = np.sqrt(np.clip(iv, 0, None))
    iv[(n < minp) | ~np.isfinite(iv)] = np.nan
    return iv


def signal_reversal(P, spy_r, beta, s, k, sector=False):
    if s - k + 1 < 0:
        return None
    R = P.r_obs[s - k + 1:s + 1]
    m = spy_r[s - k + 1:s + 1]
    b = beta[s - k]  # beta estimated before the formation window
    b = np.where(np.isfinite(b), np.clip(b, -1, 4), 1.0)
    ok = np.isfinite(R)
    if sector:
        resid = np.full_like(R, np.nan)
        for sec in pd.unique(P.sectors[pd.notna(P.sectors)]):
            cols = np.where(P.sectors == sec)[0]
            sub = R[:, cols]
            with np.errstate(invalid="ignore"):
                med = np.nanmedian(sub, axis=1)
            cnt = np.isfinite(sub).sum(1)
            med[cnt < 5] = np.nan
            resid[:, cols] = sub - med[:, None]
    else:
        resid = R - b[None, :] * m[:, None]
    n = np.isfinite(resid).sum(0)
    cum = np.nansum(resid, axis=0)
    cum[(n < k - 2)] = np.nan
    return cum


def signal_ytd(P, s, year_start_idx):
    base = year_start_idx - 1  # last close of prior year
    if base < 0:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        v = P.AC[s] / P.AC[base] - 1
    v[~np.isfinite(v)] = np.nan
    return v


# ----------------------------------------------------------------------------- weights
def leg_weights(sig, elig, frac_long, frac_short, long_high=True, sector_neutral=False, sectors=None):
    """Return target weights: long leg sums to +1, short leg sums to -1 (if frac_short>0)."""
    N = len(sig)
    w = np.zeros(N)
    ok = elig & np.isfinite(sig)
    if sector_neutral:
        groups = [np.where(ok & (sectors == sec))[0] for sec in pd.unique(sectors[pd.notna(sectors)])]
    else:
        groups = [np.where(ok)[0]]
    longs, shorts = [], []
    for g in groups:
        n = len(g)
        if n < (10 if not sector_neutral else 8):
            continue
        order = g[np.argsort(sig[g], kind="mergesort")]
        kl = max(1, int(np.floor(n * frac_long)))
        ks = max(1, int(np.floor(n * frac_short))) if frac_short > 0 else 0
        if long_high:
            lg = order[-kl:]
            sh = order[:ks] if ks else np.array([], int)
        else:
            lg = order[:kl]
            sh = order[-ks:] if ks else np.array([], int)
        longs.append(lg)
        shorts.append(sh)
    if not longs:
        return None
    L = np.concatenate(longs)
    S = np.concatenate(shorts) if shorts else np.array([], int)
    w[L] = 1.0 / len(L)
    if len(S):
        w[S] = -1.0 / len(S)
    return w


# ----------------------------------------------------------------------------- simulation
def simulate(P, rf, schedule, execution="open", cost=0.0010, borrow=None, mode="ls", scale=None, hedge=None,
             bench_r=None):
    """schedule: list of (exec_day, target_weights or None for cash). Weights: long sums +1, short -1.
    mode 'ls': dollar-neutral, collateral earns rf. mode 'long': long-only, idle cash earns rf.
    mode 'bab': weights already beta-scaled (long 1/bL, short -1/bH); excess-return financing.
    scale: optional dict exec_day -> leverage multiplier.
    hedge: optional benchmark daily return series to short 100% against a long-only book.
    Returns daily total returns, turnover per year, avg holdings.
    """
    T = P.T
    borrow = P.borrow if borrow is None else borrow
    w = np.zeros(P.N)
    hw = 0.0  # hedge weight (negative)
    ret = np.full(T, np.nan)
    turn = np.zeros(T)
    expo_short = np.zeros(T)
    sched = {d: tw for d, tw in schedule}
    days = sorted(sched)
    if not days:
        return None
    first = days[0]
    for d in range(first, T):
        rfd = rf[d]
        if execution == "close":
            # old weights earn close-to-close, rebalance at close
            pr = float(w @ P.r_cc[d])
            if hedge is not None:
                pr += hw * bench_r[d]
            w = w * (1 + P.r_cc[d])
            if d in sched:
                tw = sched[d]
                new = np.zeros(P.N) if tw is None else tw.copy()
                if scale is not None and tw is not None:
                    new = new * scale.get(d, 1.0)
                # normalize drifted weights to current capital base
                base = 1.0
                tr = float(np.abs(new - w).sum())
                if hedge is not None:
                    new_h = -1.0 if tw is not None else 0.0
                    tr += abs(new_h - hw)
                    hw = new_h
                turn[d] = tr
                pr -= cost * tr
                w = new
        else:
            # overnight with old weights, rebalance at open, intraday with new weights
            pr = float(w @ P.r_on[d])
            if hedge is not None:
                pr += hw * bench_r["on"][d]
            w = w * (1 + P.r_on[d])
            if d in sched:
                tw = sched[d]
                new = np.zeros(P.N) if tw is None else tw.copy()
                if scale is not None and tw is not None:
                    new = new * scale.get(d, 1.0)
                tr = float(np.abs(new - w).sum())
                if hedge is not None:
                    new_h = -1.0 if tw is not None else 0.0
                    tr += abs(new_h - hw)
                    hw = new_h
                turn[d] = tr
                pr -= cost * tr
                w = new
            pr += float(w @ P.r_id[d])
            if hedge is not None:
                pr += hw * bench_r["id"][d]
            w = w * (1 + P.r_id[d])
        long_expo = float(w[w > 0].sum())
        short_expo = float(-w[w < 0].sum())
        if hedge is not None:
            short_expo += -hw
        # financing
        if mode == "long":
            fin = rfd * (1.0 - long_expo) if hedge is None else rfd
        elif mode == "bab":
            fin = rfd * (1.0 - long_expo + short_expo)
        else:
            fin = rfd
        bc = borrow * short_expo / 252.0
        ret[d] = pr + fin - bc
        expo_short[d] = short_expo
    return {"ret": ret, "turn": turn, "first": first, "short": expo_short}


# ----------------------------------------------------------------------------- schedules
def month_end_indices(cal):
    s = pd.Series(np.arange(len(cal)), index=cal)
    return s.groupby([cal.year, cal.month]).max().values


def week_end_indices(cal):
    s = pd.Series(np.arange(len(cal)), index=cal)
    iso = cal.isocalendar()
    return s.groupby([iso.year.values, iso.week.values]).max().values


def make_schedule(P, signal_days, weight_fn, lag_exec=1):
    sched = []
    info = []
    for s in signal_days:
        d = s + lag_exec
        if d >= P.T:
            continue
        tw = weight_fn(s)
        if tw is None:
            continue
        sched.append((d, tw))
        info.append((s, d, int((tw > 0).sum()), int((tw < 0).sum())))
    return sched, info


# ----------------------------------------------------------------------------- patched simulator (equity-normalized drift)
def simulate(P, rf, schedule, execution="open", cost=0.0010, borrow=None, mode="ls", scale=None, hedge=None,
             bench_r=None):
    """schedule: list of (exec_day, target_weights or None for cash).
    Target weights are fractions of current equity: long leg +1, short leg -1 for dollar-neutral books.
    mode 'ls'  : dollar-neutral; collateral (equity) earns rf.
    mode 'long': long-only; idle cash earns rf; (hedged version shorts 100% benchmark, earns rf on equity).
    mode 'bab' : beta-scaled legs (long 1/bL, short -1/bH); financing rf*(1 - L + S).
    Drift is buy-and-hold between rebalances, weights renormalized by equity growth.
    """
    T = P.T
    borrow = P.borrow if borrow is None else borrow
    w = np.zeros(P.N)
    hw = 0.0
    ret = np.full(T, np.nan)
    turn = np.zeros(T)
    short_hist = np.zeros(T)
    lev_hist = np.zeros(T)
    sched = {d: tw for d, tw in schedule}
    if not sched:
        return None
    first = min(sched)

    def drift(w, hw, r, rh):
        pr = float(w @ r) + (hw * rh if hedge is not None else 0.0)
        g = 1.0 + pr
        if g <= 1e-6:
            g = 1e-6
        return w * (1 + r) / g, (hw * (1 + rh) / g if hedge is not None else 0.0), pr

    def rebalance(d, w, hw, pr):
        tw = sched[d]
        new = np.zeros(P.N) if tw is None else tw.copy()
        if scale is not None and tw is not None:
            new = new * scale.get(d, 1.0)
        tr = float(np.abs(new - w).sum())
        new_h = hw
        if hedge is not None:
            new_h = -1.0 if tw is not None else 0.0
            tr += abs(new_h - hw)
        turn[d] = tr
        return new, new_h, pr - cost * tr

    for d in range(first, T):
        rfd = rf[d]
        if execution == "close":
            w, hw, pr = drift(w, hw, P.r_cc[d], bench_r["cc"][d] if hedge is not None else 0.0)
            if d in sched:
                w, hw, pr = rebalance(d, w, hw, pr)
        else:
            w, hw, pr1 = drift(w, hw, P.r_on[d], bench_r["on"][d] if hedge is not None else 0.0)
            if d in sched:
                w, hw, pr1 = rebalance(d, w, hw, pr1)
            w, hw, pr2 = drift(w, hw, P.r_id[d], bench_r["id"][d] if hedge is not None else 0.0)
            pr = (1 + pr1) * (1 + pr2) - 1
        long_expo = float(w[w > 0].sum())
        short_expo = float(-w[w < 0].sum()) + (-hw if hedge is not None else 0.0)
        if mode == "long":
            fin = rfd if hedge is not None else rfd * (1.0 - long_expo)
        elif mode == "bab":
            fin = rfd * (1.0 - long_expo + short_expo)
        else:
            fin = rfd
        ret[d] = pr + fin - borrow * short_expo / 252.0
        short_hist[d] = short_expo
        lev_hist[d] = long_expo + short_expo
    return {"ret": ret, "turn": turn, "first": first, "short": short_hist, "lev": lev_hist}


# ----------------------------------------------------------------------------- evaluation
def bench_returns(b):
    c = b["adjclose"].values
    o = b["adjopen"].values
    cc = np.r_[0.0, c[1:] / c[:-1] - 1]
    on = np.r_[0.0, o[1:] / c[:-1] - 1]
    idr = np.r_[0.0, c[1:] / o[1:] - 1]
    return {"cc": cc, "on": on, "id": idr}


def period_stats(ret, rf, cal, start, end, bench_ex=None, rng=None, boot=True):
    m = (cal >= start) & (cal <= end) & np.isfinite(ret)
    r = ret[m]
    f = rf[m]
    if len(r) < 60:
        return None
    ex = r - f
    out = {"n_days": int(len(r)), "start": str(cal[m][0].date()), "end": str(cal[m][-1].date()),
           "cagr": cagr(r), "excess_cagr": cagr(r) - cagr(f), "arith_excess_ann": float(ex.mean() * 252),
           "vol": float(r.std(ddof=1) * np.sqrt(252)), "sharpe": sharpe(ex), "max_dd": max_dd(r),
           "total_return": float(np.prod(1 + r) - 1)}
    t, p = nw_t(ex)
    out["nw_t"] = t
    out["p_one_sided"] = p
    if bench_ex is not None:
        bx = bench_ex[m]
        out["sharpe_bench"] = sharpe(bx)
        out["dsharpe"] = out["sharpe"] - out["sharpe_bench"]
        # active return vs benchmark total (bench_ex + rf)
        act = ex - bx
        ta, pa = nw_t(act)
        out["active_ann"] = float(act.mean() * 252)
        out["active_t"] = ta
        out["p_active"] = pa
    if boot and rng is not None:
        out.update(boot_ci(ex, rng, bench_ex[m] if bench_ex is not None else None))
    return out


def yearly(ret, rf, cal, bench_ret=None):
    out = {}
    for y in range(2016, 2027):
        m = (cal.year == y) & np.isfinite(ret)
        if m.sum() < 20:
            continue
        row = {"ret": float(np.prod(1 + ret[m]) - 1), "excess": float(np.prod(1 + ret[m]) - np.prod(1 + rf[m]))}
        if bench_ret is not None:
            row["bench"] = float(np.prod(1 + bench_ret[m]) - 1)
        out[str(y)] = row
    return out


def run_all():
    rng = np.random.default_rng(SEED)
    PA, PB, rf, benches, meta, secmap = F_build = build_panels()
    cal = PA.cal
    spy_r = bench_returns(benches["SPY"])
    iwm_r = bench_returns(benches["IWM"])
    spy_cc = spy_r["cc"]
    results = {"meta": meta, "sleeves": {}}
    me = month_end_indices(cal)
    we = week_end_indices(cal)
    me = me[me + 1 < len(cal)]
    we = we[we + 1 < len(cal)]

    sleeves = {}  # key -> dict(ret, turn, first, kind, universe, family)
    holdings_log = {}

    for P in (PA, PB):
        U = P.name
        beta = trailing_beta(P, spy_cc)
        beta_shr = 0.6 * beta + 0.4

        def elig_hist(s, need):
            e = P.eligible(s)
            return e

        # ---- generic builders
        def build(sig_fn, days, frac_l, frac_s, long_high, sector_neutral=False):
            def wf(s):
                sig = sig_fn(s)
                if sig is None:
                    return None
                e = P.eligible(s)
                if sector_neutral:
                    e = e & pd.notna(P.sectors)
                return leg_weights(sig, e, frac_l, frac_s, long_high, sector_neutral, P.sectors)
            return make_schedule(P, days, wf)

        defs = []
        # 1. 12-1 momentum
        defs.append(("MOM_LS", "mom", lambda s: signal_mom(P, s), me, 0.1, 0.1, True, False, "ls"))
        defs.append(("MOM_LO", "mom", lambda s: signal_mom(P, s), me, 0.2, 0.0, True, False, "long"))
        # 3. 52-week high
        defs.append(("HIGH52_LS", "high52", lambda s: signal_52w(P, s), me, 0.1, 0.1, True, False, "ls"))
        defs.append(("HIGH52_LO", "high52", lambda s: signal_52w(P, s), me, 0.2, 0.0, True, False, "long"))
        # 4. BAB + IVOL
        defs.append(("BAB_DOLLAR_LS", "bab", lambda s: -beta_shr[s], me, 0.1, 0.1, True, False, "ls"))
        defs.append(("LOWBETA_LO", "bab", lambda s: -beta_shr[s], me, 0.2, 0.0, True, False, "long"))
        defs.append(("LOWIVOL_LS", "ivol", lambda s: -signal_ivol(P, spy_cc, s) if signal_ivol(P, spy_cc, s) is not None else None, me, 0.1, 0.1, True, False, "ls"))
        defs.append(("LOWIVOL_LO", "ivol", lambda s: -signal_ivol(P, spy_cc, s) if signal_ivol(P, spy_cc, s) is not None else None, me, 0.2, 0.0, True, False, "long"))
        # 5. reversal
        for k in (10, 20):
            defs.append((f"REV{k}_MKT_LS", "reversal", lambda s, k=k: signal_reversal(P, spy_cc, beta, s, k, False), we, 0.1, 0.1, False, False, "ls"))
            defs.append((f"REV{k}_SEC_LS", "reversal", lambda s, k=k: signal_reversal(P, spy_cc, beta, s, k, True), we, 0.1, 0.1, False, True, "ls"))

        built = {}
        for name, fam, fn, days, fl, fs, lh, sn, mode in defs:
            sched, info = build(fn, days, fl, fs, lh, sn)
            built[name] = (sched, info, mode, fam)
            holdings_log[f"{U}|{name}"] = {"n_rebalances": len(info),
                                           "first_signal": str(cal[info[0][0]].date()) if info else None,
                                           "avg_long": float(np.mean([x[2] for x in info])) if info else 0,
                                           "avg_short": float(np.mean([x[3] for x in info])) if info else 0}

        # BAB beta-neutral
        def bab_wf(s):
            sig = -beta_shr[s]
            e = P.eligible(s) & np.isfinite(beta_shr[s]) & (beta_shr[s] > 0.05)
            w = leg_weights(sig, e, 0.1, 0.1, True)
            if w is None:
                return None
            bL = float(beta_shr[s][w > 0].mean())
            bH = float(beta_shr[s][w < 0].mean())
            if not (bL > 0.05 and bH > 0.05):
                return None
            w = w.copy()
            w[w > 0] /= bL
            w[w < 0] /= bH
            return w
        sched, info = make_schedule(P, me, bab_wf)
        built["BAB_BETANEUTRAL"] = (sched, info, "bab", "bab")
        holdings_log[f"{U}|BAB_BETANEUTRAL"] = {"n_rebalances": len(info),
                                                "first_signal": str(cal[info[0][0]].date()) if info else None,
                                                "avg_long": float(np.mean([x[2] for x in info])) if info else 0,
                                                "avg_short": float(np.mean([x[3] for x in info])) if info else 0}

        for name, (sched, info, mode, fam) in built.items():
            for exn in ("open", "close"):
                for cb in (0.0005, 0.0010):
                    sim = simulate(P, rf, sched, execution=exn, cost=cb, mode=mode)
                    if sim is None:
                        continue
                    sleeves[(U, name, exn, cb)] = dict(sim=sim, kind=mode, family=fam)

        # 2. vol-scaled momentum (Barroso-Santa-Clara), scaling from the unscaled LS gross returns
        base = sleeves[(U, "MOM_LS", "open", 0.0 if (U, "MOM_LS", "open", 0.0) in sleeves else 0.0005)]["sim"]
        gross = simulate(P, rf, built["MOM_LS"][0], execution="open", cost=0.0, borrow=0.0, mode="ls")
        gex = gross["ret"] - rf
        for name, src in (("MOM_VS_LS", "MOM_LS"), ("MOM_VS_LO", "MOM_LO")):
            sched = built[src][0]
            g = simulate(P, rf, sched, execution="open", cost=0.0, borrow=0.0, mode=built[src][2])
            gx = g["ret"] - (rf if built[src][2] == "ls" else 0.0)
            if built[src][2] == "long":
                gx = g["ret"] - spy_cc  # scale long-only by its own realized vol
                gx = g["ret"]
            scale = {}
            levs = []
            for s_exec, tw in sched:
                s = s_exec - 1
                hist = gx[max(0, s - 125):s + 1]
                hist = hist[np.isfinite(hist)]
                if len(hist) < 100:
                    lv = 1.0
                else:
                    vol = hist.std(ddof=1) * np.sqrt(252)
                    lv = 0.12 / vol if vol > 0 else 1.0
                lv = float(min(lv, 3.0))
                scale[s_exec] = lv
                levs.append(lv)
            holdings_log[f"{U}|{name}"] = {"avg_leverage": float(np.mean(levs)), "max_leverage": float(np.max(levs)),
                                           "min_leverage": float(np.min(levs)), "cap": 3.0}
            for exn in ("open", "close"):
                for cb in (0.0005, 0.0010):
                    sim = simulate(P, rf, sched, execution=exn, cost=cb, mode=built[src][2], scale=scale)
                    sleeves[(U, name, exn, cb)] = dict(sim=sim, kind=built[src][2], family="mom_vs")

        # 6. tax-loss rebound
        tl_sched_by = {}
        years = range(2017, 2027)
        events = []
        for y in years:
            dec20 = pd.Timestamp(f"{y}-12-20")
            ent = np.where(cal >= dec20)[0]
            if len(ent) == 0 or cal[ent[0]] > END or cal[ent[0]].year != y:
                continue
            e_day = ent[0]
            if not len(np.where(cal >= pd.Timestamp(f"{y + 1}-01-15"))[0]):
                continue  # holding window not complete within the sample
            sig = e_day - 1
            ys = np.where(cal >= pd.Timestamp(f"{y}-01-01"))[0][0]
            jan15 = pd.Timestamp(f"{y + 1}-01-15")
            xd = np.where(cal >= jan15)[0]
            x_day = xd[0] if len(xd) and cal[xd[0]] <= END else None
            events.append((y, sig, e_day, x_day, ys))
        def tl_wf_factory(sig_day, ys):
            def wf(s):
                v = signal_ytd(P, s, ys)
                if v is None:
                    return None
                return leg_weights(v, P.eligible(s), 0.1, 0.0, long_high=False)
            return wf
        sched = []
        tl_info = []
        for (y, sig, e_day, x_day, ys) in events:
            tw = tl_wf_factory(sig, ys)(sig)
            if tw is None:
                continue
            sched.append((e_day, tw))
            tl_info.append((y, str(cal[sig].date()), str(cal[e_day].date()), str(cal[x_day].date()) if x_day is not None else None, int((tw > 0).sum())))
            if x_day is not None:
                # exit at close of x_day: represent as rebalance to cash. For open execution the simulator
                # rebalances at the open; exit at close is handled by using close execution for the exit only
                # -> approximate by exiting at the open of x_day+1 (one extra day) is NOT used; see exit handling.
                sched.append((x_day, None))
        holdings_log[f"{U}|TAXLOSS"] = tl_info
        tl_sched_by[U] = sched
        for exn in ("open", "close"):
            for cb in (0.0005, 0.0010):
                sim = simulate(P, rf, sched, execution=exn, cost=cb, mode="long")
                sleeves[(U, "TAXLOSS_LO", exn, cb)] = dict(sim=sim, kind="long", family="taxloss")
                for bn, br in (("SPY", spy_r), ("IWM", iwm_r)):
                    simh = simulate(P, rf, sched, execution=exn, cost=cb, mode="long", hedge=True, bench_r=br)
                    sleeves[(U, f"TAXLOSS_HEDGE_{bn}", exn, cb)] = dict(sim=simh, kind="ls", family="taxloss")

    # ---- evaluate
    spy_total = spy_cc.copy()
    spy_ex = spy_cc - rf
    iwm_ex = iwm_r["cc"] - rf
    is_end = OOS_START - pd.Timedelta(days=1)
    table = []
    for (U, name, exn, cb), v in sleeves.items():
        sim = v["sim"]
        ret = sim["ret"]
        kind = v["kind"]
        longonly = kind == "long"
        bench_ex = spy_ex if longonly else None
        oos = period_stats(ret, rf, cal, OOS_START, END, bench_ex, rng, boot=(exn == "open" and cb == 0.0010))
        ins = period_stats(ret, rf, cal, START, is_end, bench_ex, rng, boot=False)
        yrs = yearly(ret, rf, cal, spy_cc if longonly else None)
        m = (cal >= OOS_START) & (cal <= END)
        yrs_span = m.sum() / 252
        turn_ann = float(np.nansum(sim["turn"][m]) / yrs_span)
        row = {"universe": U, "sleeve": name, "execution": exn, "cost_bps": cb * 1e4, "kind": kind,
               "family": v["family"], "oos": oos, "is": ins, "yearly": yrs, "turnover_ann_oos": turn_ann,
               "avg_short_expo_oos": float(np.nanmean(sim["short"][m])),
               "avg_gross_lev_oos": float(np.nanmean(sim["lev"][m]))}
        table.append(row)
    # BH across primary tests: open t+1, 10 bps
    prim = [r for r in table if r["execution"] == "open" and abs(r["cost_bps"] - 10) < 1e-9 and r["oos"]]
    pv = []
    for r in prim:
        o = r["oos"]
        pv.append(o["p_active"] if r["kind"] == "long" else o["p_one_sided"])
    q = bh(pv)
    for r, qq in zip(prim, q):
        r["bh_q"] = float(qq)
        r["p_for_fdr"] = float(r["oos"]["p_active"] if r["kind"] == "long" else r["oos"]["p_one_sided"])
    results["table"] = table
    results["holdings"] = holdings_log
    # benchmarks
    bm = {}
    for bn, br in (("SPY", spy_cc), ("IWM", iwm_r["cc"])):
        bm[bn] = {"oos": period_stats(br, rf, cal, OOS_START, END, None, rng, True),
                  "is": period_stats(br, rf, cal, START, is_end, None, rng, False),
                  "yearly": yearly(br, rf, cal)}
    results["benchmarks"] = bm
    results["bad_moves"] = {"A": PA.bad_moves, "B": PB.bad_moves}
    results["stress"] = stress_tests(PA, PB, rf, benches)
    with open(OUT / "results.json", "w") as f:
        json.dump(results, f, indent=1, default=float)
    return results


# ----------------------------------------------------------------------------- stress tests and survivorship
def _summ(ret, rf, cal, start=OOS_START, end=END):
    m = (cal >= start) & (cal <= end) & np.isfinite(ret)
    if m.sum() < 60:
        return None
    ex = ret[m] - rf[m]
    t, p = nw_t(ex)
    yrs = {str(y): float(np.prod(1 + ret[(cal.year == y) & np.isfinite(ret)]) - 1) for y in range(2016, 2027)
           if ((cal.year == y) & np.isfinite(ret)).sum() > 20}
    return {"cagr": cagr(ret[m]), "excess_cagr": cagr(ret[m]) - cagr(rf[m]), "sharpe": sharpe(ex),
            "nw_t": t, "p_one_sided": p, "max_dd": max_dd(ret[m]), "yearly": yrs}


def _vs_scale(P, rf, sched, mode):
    g = simulate(P, rf, sched, execution="open", cost=0.0, borrow=0.0, mode=mode)
    gx = g["ret"] - (rf if mode == "ls" else 0.0)
    scale = {}
    for s_exec, tw in sched:
        s = s_exec - 1
        hist = gx[max(0, s - 125):s + 1]
        hist = hist[np.isfinite(hist)]
        lv = 1.0 if len(hist) < 100 else 0.12 / (hist.std(ddof=1) * np.sqrt(252))
        scale[s_exec] = float(min(lv, 3.0))
    return scale


def _mom_sched(P, spy_cc, kind, me):
    def wf(s):
        if kind.startswith("mom"):
            sig = signal_mom(P, s)
        elif kind.startswith("high"):
            sig = signal_52w(P, s)
        else:
            iv = signal_ivol(P, spy_cc, s)
            sig = None if iv is None else -iv
        if sig is None:
            return None
        e = P.eligible(s)
        if kind.endswith("LS"):
            return leg_weights(sig, e, 0.1, 0.1, True)
        return leg_weights(sig, e, 0.2, 0.0, True)
    return make_schedule(P, me, wf)[0]


def stress_tests(PA, PB, rf, benches):
    cal = PA.cal
    spy_cc = bench_returns(benches["SPY"])["cc"]
    me = month_end_indices(cal)
    me = me[me + 1 < len(cal)]
    out = {"liquidity_borrow": [], "taxloss_windows": [], "survivorship": {}}
    for P0, advs in ((PB, [20e6, 50e6, 100e6]), (PA, [0.0])):
        for adv in advs:
            old = P0.adv_min
            P0.adv_min = adv
            for kind in ("momLS", "momLO", "highLS", "ivolLS"):
                sched = _mom_sched(P0, spy_cc, kind, me)
                mode = "ls" if kind.endswith("LS") else "long"
                borrows = [P0.borrow, 0.03, 0.10] if mode == "ls" else [0.0]
                for b in borrows:
                    sim = simulate(P0, rf, sched, execution="open", cost=0.001, borrow=b, mode=mode)
                    out["liquidity_borrow"].append({"universe": P0.name, "adv_min": adv, "sleeve": kind,
                                                    "borrow": b, "oos": _summ(sim["ret"], rf, cal)})
                    if kind == "momLS":
                        sc = _vs_scale(P0, rf, sched, "ls")
                        sv = simulate(P0, rf, sched, execution="open", cost=0.001, borrow=b, mode="ls", scale=sc)
                        out["liquidity_borrow"].append({"universe": P0.name, "adv_min": adv, "sleeve": "momVS_LS",
                                                        "borrow": b, "oos": _summ(sv["ret"], rf, cal)})
            P0.adv_min = old

    # beta and ex-2022 diagnostics for broad momentum LS
    P = PB
    sched = _mom_sched(P, spy_cc, "momLS", me)
    sim = simulate(P, rf, sched, execution="open", cost=0.001, mode="ls")
    sv = simulate(P, rf, sched, execution="open", cost=0.001, mode="ls", scale=_vs_scale(P, rf, sched, "ls"))
    m = (cal >= OOS_START) & (cal <= END) & np.isfinite(sim["ret"])
    x = spy_cc[m] - rf[m]
    diag = {}
    for nm, rr in (("MOM_LS", sim["ret"]), ("MOM_VS_LS", sv["ret"])):
        y = rr[m] - rf[m]
        b, a = np.polyfit(x, y, 1)
        mm = m & (cal.year != 2022)
        exx = rr[mm] - rf[mm]
        h = y - b * x
        # bootstrap CI for ex-2022 Sharpe and beta-hedged Sharpe
        rng = np.random.default_rng(SEED + 1)
        ci_ex = boot_ci(exx, rng)
        ci_h = boot_ci(h, rng)
        diag[nm] = {"beta_spy": float(b), "alpha_ann": float(a * 252),
                    "oos_ex2022_sharpe": sharpe(exx), "oos_ex2022_sharpe_ci": [ci_ex["sharpe_lo"], ci_ex["sharpe_hi"]],
                    "oos_ex2022_arith_excess_ann": float(exx.mean() * 252),
                    "oos_beta_hedged_sharpe": sharpe(h), "oos_beta_hedged_sharpe_ci": [ci_h["sharpe_lo"], ci_h["sharpe_hi"]]}
    # leg decomposition
    legs = {}
    for P in (PA, PB):
        for side in ("L", "S"):
            def wf(s, P=P, side=side):
                sig = signal_mom(P, s)
                if sig is None:
                    return None
                w = leg_weights(sig, P.eligible(s), 0.1, 0.1, True)
                if w is None:
                    return None
                w = w.copy()
                if side == "L":
                    w[w < 0] = 0
                else:
                    w[w > 0] = 0
                    w = -w
                return w
            sch, _ = make_schedule(P, me, wf)
            sm = simulate(P, rf, sch, execution="open", cost=0.001, mode="long")
            legs[f"{P.name}|{side}"] = {str(y): float(np.prod(1 + sm["ret"][(cal.year == y) & np.isfinite(sm["ret"])]) - 1)
                                        for y in range(2018, 2027) if ((cal.year == y) & np.isfinite(sm["ret"])).sum() > 20}
    legs["SPY"] = {str(y): float(np.prod(1 + spy_cc[cal.year == y]) - 1) for y in range(2018, 2027)}
    diag["legs_yearly"] = legs
    out["momentum_diag"] = diag

    # tax-loss windows
    for P in (PA, PB):
        for y in range(2017, 2026):
            ent = np.where(cal >= pd.Timestamp(f"{y}-12-20"))[0]
            if len(ent) == 0 or cal[ent[0]].year != y:
                continue
            e_day = ent[0]
            sig = e_day - 1
            ys = np.where(cal >= pd.Timestamp(f"{y}-01-01"))[0][0]
            xd = np.where(cal >= pd.Timestamp(f"{y + 1}-01-15"))[0]
            if len(xd) == 0 or cal[xd[0]] > END:
                continue
            x_day = xd[0]
            v = signal_ytd(P, sig, ys)
            w = leg_weights(v, P.eligible(sig), 0.1, 0.0, long_high=False)
            if w is None:
                continue
            L = np.where(w > 0)[0]
            pr = P.ACf[x_day] / P.AOf[e_day] - 1
            el = np.where(P.eligible(sig))[0]
            row = {"universe": P.name, "year": y, "entry": str(cal[e_day].date()), "exit": str(cal[x_day].date()),
                   "n": int(len(L)), "losers": float(np.nanmean(pr[L])), "losers_median": float(np.nanmedian(pr[L])),
                   "ew_universe": float(np.nanmean(pr[el]))}
            for bn in ("SPY", "IWM"):
                bb = benches[bn]
                row[bn] = float(bb.adjclose.values[x_day] / bb.adjopen.values[e_day] - 1)
            row["tbill"] = float(np.prod(1 + rf[e_day:x_day + 1]) - 1)
            out["taxloss_windows"].append(row)

    # survivorship
    P = PB
    ended = 0
    for j in range(P.N):
        idx = np.where(np.isfinite(P.AC[:, j]))[0]
        if len(idx) and cal[idx[-1]] < pd.Timestamp("2026-12-01"):
            ended += 1
    st = pd.read_parquet(ROOT / "data" / "spl120" / "yahoo_status.parquet")
    out["survivorship"] = {
        "broad_candidates": int(len(st)),
        "broad_yahoo_ok": int((st.ok == 1).sum()),
        "broad_yahoo_404": int(((st.ok == 0) & (st.code.astype(str) == "404")).sum()),
        "broad_yahoo_no_timestamps": int(((st.ok == 0) & (st.code.astype(str) != "404")).sum()),
        "broad_equity_series_ending_before_2026_12": int(ended),
        "sp500_members_current_list": int(PA.N),
    }
    return out


if __name__ == "__main__":
    res = run_all()
    for r in res["table"]:
        if r["execution"] == "open" and abs(r["cost_bps"] - 10) < 1e-9 and r["oos"]:
            o = r["oos"]
            extra = f" dSharpe {o.get('dsharpe', float('nan')):+.2f}" if r["kind"] == "long" else ""
            print(f"{r['universe']:8s} {r['sleeve']:20s} CAGR {o['cagr']*100:+6.2f}% ex {o['excess_cagr']*100:+6.2f}% "
                  f"Sh {o['sharpe']:+.2f} [{o.get('sharpe_lo', float('nan')):+.2f},{o.get('sharpe_hi', float('nan')):+.2f}]"
                  f"{extra} q {r.get('bh_q', float('nan')):.3f} turn {r['turnover_ann_oos']:.1f}")


