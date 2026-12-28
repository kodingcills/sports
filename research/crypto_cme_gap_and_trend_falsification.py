#!/usr/bin/env python3
"""Falsify CME weekend gap fill / continuation and multi-horizon crypto time-series trend.

Family A: CME Bitcoin/Ether weekend gap (Friday 17:00 ET close -> Sunday 18:00 ET open, entry Sunday
  19:00 ET open) and the US-equity/ETF clock (Friday 16:00 ET close -> Monday 09:00 ET close, entry
  Monday 10:00 ET open). Gap fade and gap continuation, thresholds 0/1/2/3/5%, fixed holds
  4/12/24/48/72/120h and a target-fill exit (max 72h), on BTC, ETH and BTC+ETH.
Family B: daily time-series trend (TSMOM, Donchian breakouts, SMA crossovers), long-only on BTC, ETH
  and the equal-weight 20-major universe (plain and 20%-vol-scaled, cap 1.0x), and long-short across
  the 20 majors (equal-weight and vol-scaled, gross cap 1.0x). Signal from the completed 00:00 UTC
  close, executed at the 01:00 UTC open.

Reads data/spl133/hourly_1h_wide_delta.parquet (1h open/close), data/spl108/<SYM>USDT_klines.csv
(daily high/low for Donchian channels and gap-fill touch checks; already on disk) and
data/spl125/DGS3MO.csv. Writes data/spl140/results.json. No network access.
"""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H1 = os.path.join(ROOT, "data/spl133/hourly_1h_wide_delta.parquet")
TB = os.path.join(ROOT, "data/spl125/DGS3MO.csv")
OUTDIR = os.path.join(ROOT, "data/spl140")
OUTJ = os.path.join(OUTDIR, "results.json")

MAJORS = "BTC ETH SOL BNB XRP ADA DOGE AVAX LINK LTC BCH DOT UNI AAVE ATOM NEAR ARB OP SUI APT".split()
SYMS = [s + "USDT" for s in MAJORS]
START = pd.Timestamp("2021-01-01")
IS_END = pd.Timestamp("2023-01-01")
OOS_END = pd.Timestamp("2026-12-26")  # exclusive
ETF = pd.Timestamp("2024-01-11")
FEE = 10e-4
FEE_STRESS = 20e-4
NBOOT = 2000
MEAN_BLOCK = 20
SEED = 140
VOL_TARGET = 0.20


def decode(v):
    v = v.astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    out = np.full(len(v), np.nan)
    prev = np.nan
    for i in range(len(v)):
        if np.isnan(v[i]):
            prev = np.nan
            continue
        out[i] = v[i] if np.isnan(prev) else prev + v[i]
        prev = out[i]
    return out / 1e8


def load():
    r = pd.read_parquet(H1)
    idx = pd.to_datetime(r.open_time.values, unit="ms")
    O = pd.DataFrame({s: decode(r[s + "_o"]) for s in SYMS}, index=idx)
    C = pd.DataFrame({s: decode(r[s + "_c"]) for s in SYMS}, index=idx)
    D = {}
    for s in SYMS:
        d = pd.read_csv(os.path.join(ROOT, f"data/spl108/{s}_klines.csv"))
        d.index = pd.to_datetime(d.open_time, unit="ms")
        D[s] = d[["open", "high", "low", "close"]]
    DH = pd.DataFrame({s: D[s].high for s in SYMS})
    DL = pd.DataFrame({s: D[s].low for s in SYMS})
    tb = pd.read_csv(TB, parse_dates=["observation_date"]).set_index("observation_date").DGS3MO
    tb = pd.to_numeric(tb, errors="coerce").ffill()
    return O, C, DH, DL, tb


class Mkt:
    def __init__(self, O, C, DH, DL, tb):
        self.idx = O.index
        self.T = len(O)
        self.N = O.shape[1]
        self.Oraw = O.to_numpy()
        self.Craw = C.to_numpy()
        self.listed = np.isfinite(self.Oraw) & np.isfinite(self.Craw)
        # forward-fill only for marking; missing bars are handled by availability masks
        self.O = O.ffill().to_numpy()
        self.C = C.ffill().to_numpy()
        nxt = np.vstack([self.O[1:], self.O[-1:]])
        with np.errstate(invalid="ignore", divide="ignore"):
            R = nxt / self.O - 1.0
        R[~np.isfinite(R)] = 0.0
        self.R = R
        days = pd.date_range(self.idx[0].normalize(), self.idx[-1].normalize(), freq="D")
        self.days = days
        self.DH = DH.reindex(days).to_numpy()
        self.DL = DL.reindex(days).to_numpy()
        # daily close at 00:00 UTC of day d+1 = close of the 23:00 bar of day d
        c23 = C[C.index.hour == 23].copy()
        c23.index = c23.index.normalize()
        self.DC = c23.reindex(days).to_numpy(dtype=float, copy=True)
        tbd = tb.reindex(pd.date_range(tb.index[0], days[-1], freq="D")).ffill().reindex(days)
        self.rf_day = (tbd.to_numpy() / 100.0) / 365.0
        self.rf_hour_by_day = self.rf_day / 24.0
        self.day_of_hour = self.idx.normalize()
        dpos = pd.Series(np.arange(len(days)), index=days)
        self.hour_daypos = dpos.reindex(self.day_of_hour).to_numpy()
        self.rf_hour = self.rf_hour_by_day[self.hour_daypos]
        self.et = self.idx.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
        self.pos = pd.Series(np.arange(self.T), index=self.idx)

    def at_et(self, date, hour):
        ts_et = pd.Timestamp(date) + pd.Timedelta(hours=hour)
        ts_utc = ts_et.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
        return int(self.pos.get(ts_utc, -1))


def simulate(M, Wt, reb, fee):
    """Wt: target weights (T,N) set at the open of hour t when reb[t]; held/drifted otherwise.
    Returns hourly net returns, turnover, gross exposure."""
    T, N = Wt.shape
    W = np.zeros(N)
    out = np.zeros(T)
    turn = np.zeros(T)
    gross_expo = np.zeros(T)
    R = M.R
    for t in range(T):
        tu = 0.0
        if reb[t]:
            tgt = Wt[t]
            tu = np.abs(tgt - W).sum()
            W = tgt.copy()
        g = float(W @ R[t])
        gross = np.abs(W).sum()
        idle = max(0.0, 1.0 - gross)
        out[t] = g + idle * M.rf_hour[t] - fee * tu
        turn[t] = tu
        gross_expo[t] = gross
        den = 1.0 + g + idle * M.rf_hour[t]
        if den > 1e-9:
            W = W * (1.0 + R[t]) / den
    # liquidate at the end
    return out, turn, gross_expo


def hourly_to_daily(M, x):
    s = pd.Series(x, index=M.idx)
    return (1.0 + s).groupby(s.index.normalize()).prod() - 1.0


def sharpe(d, rf):
    x = np.asarray(d) - np.asarray(rf)
    if len(x) < 5 or x.std(ddof=1) == 0:
        return np.nan
    return float(x.mean() / x.std(ddof=1) * np.sqrt(365))


def cagr(d):
    d = np.asarray(d)
    eq = np.prod(1.0 + d)
    if eq <= 0:
        return -1.0
    return float(eq ** (365.0 / len(d)) - 1.0)


def maxdd(d):
    eq = np.cumprod(1.0 + np.asarray(d))
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1.0).min())


def stationary_indices(n, rng, nboot=NBOOT, mean_block=MEAN_BLOCK):
    p = 1.0 / mean_block
    ii = np.empty((nboot, n), dtype=np.int64)
    ii[:, 0] = rng.integers(0, n, size=nboot)
    newblk = rng.random((nboot, n)) < p
    starts = rng.integers(0, n, size=(nboot, n))
    for t in range(1, n):
        ii[:, t] = np.where(newblk[:, t], starts[:, t], (ii[:, t - 1] + 1) % n)
    return ii


def boot_stats(d, rf, bench, ii):
    """Stationary-bootstrap CIs: excess Sharpe over T-bills and Sharpe difference vs benchmark."""
    x = np.asarray(d) - np.asarray(rf)
    b = np.asarray(bench) - np.asarray(rf)
    X = x[ii]
    B = b[ii]
    sx = X.std(1, ddof=1)
    sb = B.std(1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sh = X.mean(1) / sx * np.sqrt(365)
        shb = B.mean(1) / sb * np.sqrt(365)
    diff = sh - shb
    obs = sharpe(d, rf)
    obs_diff = obs - sharpe(bench, rf)
    lo, hi = np.nanpercentile(sh, [2.5, 97.5])
    dlo, dhi = np.nanpercentile(diff, [2.5, 97.5])
    if np.isfinite(obs) and obs > 0:
        p = (1.0 + np.sum((sh - obs) >= obs)) / (len(sh) + 1.0)
    else:
        p = 1.0
    return dict(sh_lo=float(lo), sh_hi=float(hi), p=float(p), d_lo=float(dlo), d_hi=float(dhi),
                sh_diff=float(obs_diff))


def bh_fdr(pvals):
    p = np.asarray(pvals)
    m = len(p)
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def breakeven_fee(gross_daily_fn):
    """Largest per-side fee (bps) at which OOS CAGR net of T-bill drag stays >= 0 is not required;
    breakeven = fee where mean daily net return = 0, found by bisection."""
    lo, hi = 0.0, 0.05
    if gross_daily_fn(0.0).mean() <= 0:
        # already negative gross: report negative breakeven via linear extrapolation
        g0 = gross_daily_fn(0.0).mean()
        g1 = gross_daily_fn(10e-4).mean()
        slope = (g1 - g0) / 10e-4
        if slope >= 0:
            return np.nan
        return float(g0 / -slope * 1e4)
    if gross_daily_fn(hi).mean() > 0:
        return float(hi * 1e4)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if gross_daily_fn(mid).mean() > 0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi) * 1e4)


# ----------------------------------------------------------------------------- Family A
CLOCKS = {
    # name: (friday ET hour of close, reopen day offset, reopen ET hour, reopen price kind, entry day offset, entry ET hour)
    "CME": dict(fri_close_hour=17, re_off=2, re_hour=18, re_kind="open", en_off=2, en_hour=19),
    "ETF": dict(fri_close_hour=16, re_off=3, re_hour=9, re_kind="close", en_off=3, en_hour=10),
}
THRS = [0.0, 0.01, 0.02, 0.03, 0.05]
HOLDS = [4, 12, 24, 48, 72, 120]
A_ASSETS = {"BTC": [0], "ETH": [1], "BTCETH": [0, 1]}


def build_events(M):
    fri = pd.date_range("2020-12-25", "2026-12-25", freq="W-FRI")
    ev = {k: [] for k in CLOCKS}
    for k, c in CLOCKS.items():
        for f in fri:
            i_fc_bar = M.at_et(f, c["fri_close_hour"] - 1)  # bar whose close is the Friday close
            rd = f + pd.Timedelta(days=c["re_off"])
            i_re_bar = M.at_et(rd, c["re_hour"] if c["re_kind"] == "open" else c["re_hour"] - 1)
            i_en = M.at_et(f + pd.Timedelta(days=c["en_off"]), c["en_hour"])
            if min(i_fc_bar, i_re_bar, i_en) < 0:
                continue
            p_fc = M.C[i_fc_bar]
            p_re = M.O[i_re_bar] if c["re_kind"] == "open" else M.C[i_re_bar]
            ev[k].append(dict(fri=f, i_fc=i_fc_bar, i_re=i_re_bar, i_en=i_en, p_fc=p_fc.copy(),
                              gap=p_re / p_fc - 1.0, entry_time=M.idx[i_en]))
    return ev


def target_exit(M, j, i_en, p_fc, max_h=72):
    """Conservative fill check using hourly opens/closes (1h panel has no high/low) and the daily
    high/low: a UTC day strictly inside the holding window whose range crosses Friday's close counts
    as a touch, and the exit is the NEXT day's 00:00 UTC open (never the target price)."""
    side = np.sign(M.O[i_en, j] - p_fc)  # +1: target below, -1: target above
    if side == 0:
        return i_en, False
    end = i_en + max_h
    t = i_en
    while t < end:
        # open of bar t (t > i_en): observable at the start of the bar
        if t > i_en:
            if (side > 0 and M.O[t, j] <= p_fc) or (side < 0 and M.O[t, j] >= p_fc):
                return t, True
        ct = M.C[t, j]
        crossed = (side > 0 and ct <= p_fc) or (side < 0 and ct >= p_fc)
        if crossed:
            return min(t + 1, end), True
        # daily range check: bar t is the 23:00 UTC bar -> day completed, next open = t+1
        if M.idx[t].hour == 23 and t + 1 < end:
            day = M.hour_daypos[t]
            # the day must start at or after the entry bar
            day_start = t - 23
            if day_start >= i_en:
                hi, lo = M.DH[day, j], M.DL[day, j]
                if np.isfinite(hi) and ((side > 0 and lo <= p_fc) or (side < 0 and hi >= p_fc)):
                    return t + 1, True
        t += 1
    return end, False


def gap_sleeve(M, events, clock, direction, thr, asset, exit_rule):
    legs = A_ASSETS[asset]
    T = M.T
    W = np.zeros((T, M.N))
    trades = []
    skipped_filled = 0
    for e in events:
        i_en = e["i_en"]
        for j in legs:
            gap = e["gap"][j]
            if not np.isfinite(gap) or gap == 0 or abs(gap) <= thr:
                continue
            sgn = np.sign(gap) * (1 if direction == "CONT" else -1)
            p_fc = e["p_fc"][j]
            if exit_rule == "fill":
                # already filled between reopen and entry -> no trade
                pe = M.O[i_en, j]
                if (gap > 0 and pe <= p_fc) or (gap < 0 and pe >= p_fc):
                    skipped_filled += 1
                    continue
                i_ex, filled = target_exit(M, j, i_en, p_fc, 72)
            else:
                i_ex, filled = i_en + int(exit_rule), None
            if i_ex >= T or M.idx[i_ex] >= OOS_END + pd.Timedelta(days=2):
                continue
            w = sgn / len(legs)
            W[i_en:i_ex, j] += w
            gross = sgn * (M.O[i_ex, j] / M.O[i_en, j] - 1.0)
            trades.append(dict(entry=e["entry_time"], fri=e["fri"], leg=j, gross=gross, filled=filled,
                               hold=i_ex - i_en, gap=gap, w=abs(w)))
    reb = np.zeros(T, dtype=bool)
    ch = np.zeros(T, dtype=bool)
    ch[1:] = np.any(W[1:] != W[:-1], axis=1)
    ch[0] = np.any(W[0] != 0)
    # rebalance whenever the target changes; drift within a constant-target stretch is left alone
    reb = ch
    # also reset drift at exit/entry handled by change detection; within a hold, weights drift: fine
    return W, reb, trades, skipped_filled


def cluster_ci(vals, clusters, rng, nboot=NBOOT):
    vals = np.asarray(vals)
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    cl = pd.Series(vals).groupby(np.asarray(clusters)).mean()
    v = cl.to_numpy()
    n = len(v)
    bs = v[rng.integers(0, n, size=(nboot, n))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


# ----------------------------------------------------------------------------- Family B
def daily_signals(M):
    """Signals indexed by UTC day d, using daily bars through day d (known at 00:00 UTC of d+1)."""
    DC = pd.DataFrame(M.DC, index=M.days, columns=SYMS)
    DH = pd.DataFrame(M.DH, index=M.days, columns=SYMS)
    DL = pd.DataFrame(M.DL, index=M.days, columns=SYMS)
    # coins with missing hourly bars in 2022: daily file still has them; use daily file close where panel missing
    sig = {}
    lr = np.log(DC).diff()
    vol20 = lr.rolling(20, min_periods=15).std() * np.sqrt(365)
    sig["vol20"] = vol20
    for L in [3, 7, 14, 30, 60]:
        sig[f"tsmom{L}"] = np.sign(DC / DC.shift(L) - 1.0)
    blend = sum(np.sign(DC / DC.shift(L) - 1.0) for L in [7, 14, 30, 60]) / 4.0
    sig["tsmom_blend"] = blend
    for f, s in [(5, 20), (10, 30), (20, 50)]:
        sig[f"sma{f}_{s}"] = np.sign(DC.rolling(f).mean() - DC.rolling(s).mean())
    for ni, no in [(10, 5), (20, 10), (30, 15), (50, 20)]:
        hi_in = DH.shift(1).rolling(ni).max()
        lo_in = DL.shift(1).rolling(ni).min()
        hi_out = DH.shift(1).rolling(no).max()
        lo_out = DL.shift(1).rolling(no).min()
        L = pd.DataFrame(0.0, index=DC.index, columns=DC.columns)
        S = pd.DataFrame(0.0, index=DC.index, columns=DC.columns)
        for j, c in enumerate(DC.columns):
            st_l = 0.0
            st_s = 0.0
            cl = DC[c].to_numpy(); hin = hi_in[c].to_numpy(); lin = lo_in[c].to_numpy()
            hout = hi_out[c].to_numpy(); lout = lo_out[c].to_numpy()
            a = np.zeros(len(cl)); b = np.zeros(len(cl))
            for k in range(len(cl)):
                if not np.isfinite(cl[k]) or not np.isfinite(hin[k]) or not np.isfinite(lout[k]):
                    st_l = 0.0; st_s = 0.0
                    a[k] = 0.0; b[k] = 0.0
                    continue
                if st_l == 0.0 and cl[k] > hin[k]:
                    st_l = 1.0
                elif st_l == 1.0 and cl[k] < lout[k]:
                    st_l = 0.0
                if st_s == 0.0 and cl[k] < lin[k]:
                    st_s = -1.0
                elif st_s == -1.0 and cl[k] > hout[k]:
                    st_s = 0.0
                a[k] = st_l
                b[k] = st_s
            L[c] = a
            S[c] = b
        sig[f"don{ni}_{no}_long"] = L
        sig[f"don{ni}_{no}_ls"] = L + S  # if both happen to be on, they net; rare
    return sig, DC


def trend_weights(M, sig, DC, name, universe, mode, volscaled, exclude=()):
    """mode: 'long' or 'ls'. Returns hourly target weights and rebalance mask."""
    T, N = M.T, M.N
    cols = list(DC.columns)
    ids = [cols.index(u + "USDT") for u in universe if u not in exclude]
    if name.startswith("don"):
        S = sig[name + ("_long" if mode == "long" else "_ls")]
    else:
        S = sig[name]
    S = S.to_numpy()
    V = sig["vol20"].to_numpy()
    Wt = np.zeros((T, N))
    reb = np.zeros(T, dtype=bool)
    hours = M.idx.hour.values
    dpos = M.hour_daypos
    for t in range(T):
        if hours[t] != 1:
            continue
        d = dpos[t] - 1  # day completed at 00:00 UTC today
        if d < 0:
            continue
        reb[t] = True
        s = S[d, ids].copy()
        v = V[d, ids]
        avail = np.isfinite(M.Oraw[t, ids]) & np.isfinite(s)
        # require listing for the lookback: signal nan -> unavailable
        n_av = int(avail.sum())
        if n_av == 0:
            continue
        s = np.where(avail, s, 0.0)
        if mode == "long":
            pos = np.where(s > 0, s, 0.0)  # blend in (0,1]; binary signals are 0/1
        else:
            pos = s
        if volscaled:
            scale = np.where(np.isfinite(v) & (v > 0), np.minimum(1.0, VOL_TARGET / np.where(v > 0, v, np.nan)), 0.0)
            scale = np.nan_to_num(scale)
            pos = pos * scale
        w = pos / n_av
        if np.abs(w).sum() > 1.0 + 1e-12:
            w = w / np.abs(w).sum()
        Wt[t, ids] = w
    # carry targets forward between rebalances (targets only change at rebalances)
    last = np.zeros(N)
    for t in range(T):
        if reb[t]:
            last = Wt[t].copy()
        else:
            Wt[t] = last
    return Wt, reb


def bench_weights(M, universe):
    T, N = M.T, M.N
    ids = [SYMS.index(u + "USDT") for u in universe]
    Wt = np.zeros((T, N))
    reb = np.zeros(T, dtype=bool)
    hours = M.idx.hour.values
    for t in range(T):
        if hours[t] != 1:
            continue
        reb[t] = True
        av = [j for j in ids if np.isfinite(M.Oraw[t, j])]
        if av:
            Wt[t, av] = 1.0 / len(av)
    last = np.zeros(N)
    for t in range(T):
        if reb[t]:
            last = Wt[t].copy()
        else:
            Wt[t] = last
    return Wt, reb


# ----------------------------------------------------------------------------- scoring
def lin_breakeven(d0, d10):
    """Per-side fee (bps) where the OOS mean daily net return is zero, linear between 0 and 10 bps."""
    g0, g1 = float(np.mean(d0)), float(np.mean(d10))
    slope = (g1 - g0) / 10.0
    if slope >= 0:
        return float("nan")
    return g0 / -slope


def period_masks(days):
    return {
        "IS": (days >= START) & (days < IS_END),
        "OOS": (days >= IS_END) & (days < OOS_END),
        "ETF": (days >= ETF) & (days < OOS_END),
        "2023": (days >= "2023-01-01") & (days < "2024-01-01"),
        "2024": (days >= "2024-01-01") & (days < "2025-01-01"),
        "2025": (days >= "2025-01-01") & (days < "2026-01-01"),
        "2026": (days >= "2026-01-01") & (days < OOS_END),
    }


def score_daily(d, rf, benches, masks, ii_oos, turn_daily=None, expo_daily=None):
    res = {}
    for k, m in masks.items():
        x = d[m]
        r = rf[m]
        row = dict(cagr=cagr(x), sharpe=sharpe(x, r), maxdd=maxdd(x), n=int(m.sum()))
        for bn, b in benches.items():
            row["diff_" + bn] = row["sharpe"] - sharpe(b[m], r)
        if turn_daily is not None:
            row["turnover_yr"] = float(turn_daily[m].sum() / (m.sum() / 365.0))
        if expo_daily is not None:
            row["avg_gross"] = float(expo_daily[m].mean())
        res[k] = row
    m = masks["OOS"]
    bs = boot_stats(d[m], rf[m], benches["BTC"][m], ii_oos)
    res["OOS"].update(bs)
    bs2 = boot_stats(d[m], rf[m], benches["EW20"][m], ii_oos)
    res["OOS"]["d_ew_lo"], res["OOS"]["d_ew_hi"] = bs2["d_lo"], bs2["d_hi"]
    res["OOS"]["sh_diff_ew"] = bs2["sh_diff"]
    m = masks["ETF"]
    res["ETF"]["sh_diff"] = res["ETF"]["diff_BTC"]
    return res


def f(x, n=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{n}f}"


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    O, C, DH, DL, tb = load()
    M = Mkt(O, C, DH, DL, tb)
    # fill daily closes missing from the panel (LTC/NEAR/SOL/XRP 2022 archive gap) from the daily files
    for j, s in enumerate(SYMS):
        d = pd.read_csv(os.path.join(ROOT, f"data/spl108/{s}_klines.csv"))
        d.index = pd.to_datetime(d.open_time, unit="ms")
        miss = ~np.isfinite(M.DC[:, j])
        fill = d.close.reindex(M.days).to_numpy()
        M.DC[miss, j] = fill[miss]
    days = M.days
    masks = period_masks(days)
    rf = M.rf_day
    out = {"familyA": {}, "familyB": {}, "bench": {}}

    # ---------------- benchmarks
    benches = {}
    for bn, uni in [("BTC", ["BTC"]), ("EW20", MAJORS)]:
        Wt, reb = bench_weights(M, uni)
        h, tu, ge = simulate(M, Wt, reb, 0.0)
        benches[bn] = hourly_to_daily(M, h).reindex(days).to_numpy()
    for bn in benches:
        out["bench"][bn] = {k: dict(cagr=cagr(benches[bn][m]), sharpe=sharpe(benches[bn][m], rf[m]),
                                    maxdd=maxdd(benches[bn][m])) for k, m in masks.items()}
    out["bench"]["TBILL"] = {k: dict(cagr=cagr(rf[m])) for k, m in masks.items()}
    ii_oos = stationary_indices(int(masks["OOS"].sum()), rng)
    print("benchmarks", json.dumps(out["bench"], indent=1), flush=True)

    # ---------------- Family A
    events = build_events(M)
    ev_stats = {}
    for k, evs in events.items():
        et = pd.Series([e["entry_time"] for e in evs])
        gaps = np.array([e["gap"][:2] for e in evs])
        ev_stats[k] = dict(n=len(evs), first=str(et.min()), last=str(et.max()),
                           n_is=int(((et >= START) & (et < IS_END)).sum()),
                           n_oos=int(((et >= IS_END) & (et < OOS_END)).sum()),
                           abs_gap_median_btc=float(np.nanmedian(np.abs(gaps[:, 0]))),
                           abs_gap_median_eth=float(np.nanmedian(np.abs(gaps[:, 1]))),
                           share_gap_gt2_btc=float(np.nanmean(np.abs(gaps[:, 0]) > 0.02)))
    out["familyA_events"] = ev_stats
    print("events", ev_stats, flush=True)
    nA = 0
    for clock in CLOCKS:
        evs = [e for e in events[clock] if e["entry_time"] >= START and e["entry_time"] < OOS_END]
        for direction in ["FADE", "CONT"]:
            for thr in THRS:
                for asset in A_ASSETS:
                    for ex in [str(h) for h in HOLDS] + ["fill"]:
                        name = f"A|{clock}|{direction}|thr{int(thr*100)}|{asset}|{'fill72' if ex == 'fill' else 'h' + ex}"
                        W, reb, trades, skipped = gap_sleeve(M, evs, clock, direction, thr, asset, ex)
                        runs = {}
                        for fee in [0.0, FEE, FEE_STRESS]:
                            h, tu, ge = simulate(M, W, reb, fee)
                            runs[fee] = (hourly_to_daily(M, h).reindex(days).to_numpy(),
                                         pd.Series(tu, index=M.idx).groupby(M.idx.normalize()).sum().reindex(days).to_numpy(),
                                         pd.Series(ge, index=M.idx).groupby(M.idx.normalize()).mean().reindex(days).to_numpy())
                        d10, t10, g10 = runs[FEE]
                        sc = score_daily(d10, rf, benches, masks, ii_oos, t10, g10)
                        sc["stress20"] = {k: dict(cagr=cagr(runs[FEE_STRESS][0][m]), sharpe=sharpe(runs[FEE_STRESS][0][m], rf[m]))
                                          for k, m in masks.items() if k in ("IS", "OOS", "ETF")}
                        sc["gross"] = {k: dict(cagr=cagr(runs[0.0][0][m]), sharpe=sharpe(runs[0.0][0][m], rf[m]))
                                       for k, m in masks.items() if k in ("IS", "OOS", "ETF")}
                        sc["breakeven_bps"] = lin_breakeven(runs[0.0][0][masks["OOS"]], runs[FEE][0][masks["OOS"]])
                        # event level
                        evl = {}
                        for per, (a, b) in {"IS": (START, IS_END), "OOS": (IS_END, OOS_END), "ETF": (ETF, OOS_END)}.items():
                            tr = [t for t in trades if a <= t["entry"] < b]
                            if not tr:
                                evl[per] = dict(n=0)
                                continue
                            gr = np.array([t["gross"] for t in tr])
                            net = (1 + gr) * (1 - FEE) / (1 + FEE) - 1.0
                            net20 = (1 + gr) * (1 - FEE_STRESS) / (1 + FEE_STRESS) - 1.0
                            cl = [t["fri"] for t in tr]
                            mean, lo, hi = cluster_ci(net, cl, rng)
                            row = dict(n=len(tr), n_clusters=len(set(cl)), gross_mean=float(gr.mean()),
                                       net_mean=mean, net_lo=lo, net_hi=hi, net20_mean=float(net20.mean()),
                                       hit=float((net > 0).mean()), avg_hold_h=float(np.mean([t["hold"] for t in tr])))
                            if ex == "fill":
                                row["fill_rate"] = float(np.mean([t["filled"] for t in tr]))
                            # gross breakeven per side from event returns
                            evl[per] = row
                        evl["skipped_already_filled"] = skipped
                        sc["events"] = evl
                        out["familyA"][name] = sc
                        nA += 1
                        if nA % 40 == 0:
                            print("A", nA, name, flush=True)

    # ---------------- Family B
    sig, DC = daily_signals(M)
    trend_names = [f"tsmom{L}" for L in [3, 7, 14, 30, 60]] + ["tsmom_blend"] + \
                  [f"don{a}_{b}" for a, b in [(10, 5), (20, 10), (30, 15), (50, 20)]] + \
                  [f"sma{a}_{b}" for a, b in [(5, 20), (10, 30), (20, 50)]]
    ls_names = [f"tsmom{L}" for L in [3, 7, 14, 30, 60]] + ["tsmom_blend"] + \
               [f"don{a}_{b}" for a, b in [(10, 5), (20, 10), (30, 15), (50, 20)]]
    specs = []
    for uni in ["BTC", "ETH", "EW20"]:
        for nm in trend_names:
            for vs in [False, True]:
                specs.append(dict(name=f"B|LO|{uni}|{nm}|{'vol' if vs else 'plain'}", mode="long",
                                  uni=MAJORS if uni == "EW20" else [uni], sig=nm, vs=vs, group=uni))
    for nm in ls_names:
        for vs in [False, True]:
            specs.append(dict(name=f"B|LS|EW20|{nm}|{'vol' if vs else 'plain'}", mode="ls",
                              uni=MAJORS, sig=nm, vs=vs, group="LS"))
    coin_contrib_days = None
    for sp in specs:
        Wt, reb = trend_weights(M, sig, DC, sp["sig"], sp["uni"], sp["mode"], sp["vs"])
        runs = {}
        for fee in [0.0, FEE, FEE_STRESS]:
            h, tu, ge = simulate(M, Wt, reb, fee)
            runs[fee] = (hourly_to_daily(M, h).reindex(days).to_numpy(),
                         pd.Series(tu, index=M.idx).groupby(M.idx.normalize()).sum().reindex(days).to_numpy(),
                         pd.Series(ge, index=M.idx).groupby(M.idx.normalize()).mean().reindex(days).to_numpy())
        d10, t10, g10 = runs[FEE]
        sc = score_daily(d10, rf, benches, masks, ii_oos, t10, g10)
        sc["stress20"] = {k: dict(cagr=cagr(runs[FEE_STRESS][0][m]), sharpe=sharpe(runs[FEE_STRESS][0][m], rf[m]))
                          for k, m in masks.items() if k in ("IS", "OOS", "ETF")}
        sc["gross"] = {k: dict(cagr=cagr(runs[0.0][0][m]), sharpe=sharpe(runs[0.0][0][m], rf[m]))
                       for k, m in masks.items() if k in ("IS", "OOS", "ETF")}
        sc["breakeven_bps"] = lin_breakeven(runs[0.0][0][masks["OOS"]], runs[FEE][0][masks["OOS"]])
        sc["spec"] = sp
        if sp["group"] in ("EW20", "LS"):
            # coin contribution OOS at 10 bps: sum of weight * return, and ex-top-3 rerun
            contrib = {}
            Wd = pd.DataFrame(Wt, index=M.idx)
            for j, s in enumerate(SYMS):
                pnl = pd.Series(Wt[:, j] * M.R[:, j], index=M.idx)
                pnl = pnl[(pnl.index >= IS_END) & (pnl.index < OOS_END)]
                contrib[s.replace("USDT", "")] = float(pnl.sum())
            top3 = sorted(contrib, key=contrib.get, reverse=True)[:3]
            Wt2, reb2 = trend_weights(M, sig, DC, sp["sig"], sp["uni"], sp["mode"], sp["vs"], exclude=tuple(top3))
            h2, _, _ = simulate(M, Wt2, reb2, FEE)
            d2 = hourly_to_daily(M, h2).reindex(days).to_numpy()
            m = masks["OOS"]
            sc["top3"] = top3
            sc["ex_top3"] = dict(cagr=cagr(d2[m]), sharpe=sharpe(d2[m], rf[m]),
                                 diff_BTC=sharpe(d2[m], rf[m]) - sharpe(benches["BTC"][m], rf[m]))
            sc["contrib"] = contrib
        out["familyB"][sp["name"]] = sc
        print("B", sp["name"], f(sc["OOS"]["sharpe"]), flush=True)

    # ---------------- BH across all sleeves (OOS, 10 bps, excess Sharpe over T-bills)
    names = list(out["familyA"]) + list(out["familyB"])
    allsc = {**out["familyA"], **out["familyB"]}
    q = bh_fdr([allsc[n]["OOS"]["p"] for n in names])
    for n, qq in zip(names, q):
        allsc[n]["OOS"]["q"] = float(qq)
    # BH within family too (diagnostic)
    for fam in ("familyA", "familyB"):
        nn = list(out[fam])
        qq = bh_fdr([out[fam][n]["OOS"]["p"] for n in nn])
        for n, v in zip(nn, qq):
            out[fam][n]["OOS"]["q_family"] = float(v)
    out["n_sleeves"] = dict(A=len(out["familyA"]), B=len(out["familyB"]), total=len(names))
    with open(OUTJ, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print("wrote", OUTJ, out["n_sleeves"])


if __name__ == "__main__":
    main()
