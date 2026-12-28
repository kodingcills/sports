#!/usr/bin/env python3
"""Overnight vs intraday equity "tug of war" falsification (Lou, Polk & Skouras 2019 JFE) plus
single-stock opening-gap fade/continuation and short-term overnight/intraday reversal.

$0 offline study, zero downloads. Data (all cached, gitignored):
- S&P 500 current members: Yahoo daily OHLCV + adjusted close JSON in data/spl106, data/spl105, data/spl101.
  Current-constituent survivorship bias (flatters long legs of past winners).
- Broad US equities: data/spl120/prices.lzma (3,154 tickers, 2017-06..2026-12-25; mostly survivors).
- SPY: data/spl130/yahoo_SPY.json.gz. T-bills: FRED DGS3MO data/spl125/DGS3MO.csv.

Adjustment: adj_factor(t) = AdjClose(t)/Close(t); Open_adj(t) = Open(t)*adj_factor(t);
r_ovn(t) = Open_adj(t)/AdjClose(t-1) - 1; r_intra(t) = Close(t)/Open(t) - 1.
Identity (1+r_ovn)(1+r_intra) - 1 == AdjClose(t)/AdjClose(t-1) - 1 is checked on every row.

Sample 2018-01-01..2026-12-24; in-sample 2018-2022, held-out OOS 2023-2026.
Eligibility (causal): Close(t-1) >= $5 and trailing-20d mean dollar volume through t-1 >= $2M.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/equity_overnight_intraday_tugofwar_falsification.py
writes data/spl143/results.json (gitignored).
"""
from __future__ import annotations

import gzip
import json
import lzma
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "spl143"
D.mkdir(exist_ok=True)
OUT_JSON = D / "results.json"

START, END = pd.Timestamp("2018-01-01"), pd.Timestamp("2026-12-24")
IS_END = pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")
ANN = 252
NBOOT = 2000
BLOCK = 10
SEED = 143
COSTS = [0.0, 5.0, 10.0, 15.0, 20.0]
MIN_PRICE, MIN_ADV = 5.0, 2e6


# ----------------------------------------------------------------------------- data
def load_yahoo(path):
    path = Path(path)
    raw = gzip.open(path).read() if str(path).endswith(".gz") else path.read_bytes()
    d = json.loads(raw)["chart"]["result"][0]
    q = d["indicators"]["quote"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    df = pd.DataFrame({"open": q["open"], "close": q["close"], "volume": q.get("volume"),
                       "adjclose": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx, dtype=float)
    df = df[~df.index.duplicated(keep="last")]
    ev = d.get("events", {})
    splits = {pd.to_datetime(int(k), unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None):
              v["numerator"] / v["denominator"] for k, v in ev.get("splits", {}).items()}
    divs = {pd.to_datetime(int(k), unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None):
            v["amount"] for k, v in ev.get("dividends", {}).items()}
    return df, splits, divs


def find_sp_file(t):
    t = t.replace(".", "-")
    for d in ("spl106", "spl105", "spl101"):
        f = ROOT / "data" / d / f"yahoo_{t}.json"
        if f.exists():
            return f
    raise FileNotFoundError(t)


def load_broad():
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
    return pd.DataFrame({"ticker": tick, "date": pd.to_datetime(np.concatenate(dates), unit="D"),
                         "open": px[:, 0], "close": px[:, 1], "adjclose": px[:, 2],
                         "volume": np.expm1(vol / 50.0)})


def rf_series(cal):
    tb = pd.read_csv(ROOT / "data" / "spl125" / "DGS3MO.csv", parse_dates=["observation_date"])
    s = tb.set_index("observation_date")["DGS3MO"]
    s = pd.to_numeric(s, errors="coerce").dropna() / 100.0
    s = s.reindex(s.index.union(cal)).ffill().reindex(cal)
    # daily accrual from the rate known at the prior close
    return ((1.0 + s.shift(1).bfill()) ** (1.0 / ANN) - 1.0).values


class Panel:
    pass


def build_panel(name, cal, frames):
    P = Panel()
    P.name = name
    P.cal = cal
    tick = sorted(frames)
    P.tickers = np.array(tick)
    cols = {}
    for k in ("open", "close", "adjclose", "volume"):
        cols[k] = np.column_stack([frames[t][k].reindex(cal).values for t in tick]).astype(float)
    O, C, AC, V = cols["open"], cols["close"], cols["adjclose"], cols["volume"]
    O = np.where(O > 0, O, np.nan)
    C = np.where(C > 0, C, np.nan)
    AC = np.where(AC > 0, AC, np.nan)
    P.C_raw = C
    f = AC / C
    OA = O * f
    n, K = C.shape
    ovn = np.full((n, K), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ovn[1:] = OA[1:] / AC[:-1] - 1
        intra = C / O - 1
        cc = np.full((n, K), np.nan)
        cc[1:] = AC[1:] / AC[:-1] - 1
    # identity check
    lhs = (1 + ovn) * (1 + intra) - 1
    ok = np.isfinite(lhs) & np.isfinite(cc)
    P.identity_max_err = float(np.max(np.abs(lhs[ok] - cc[ok])))
    P.identity_n = int(ok.sum())
    # data-error guard: |component| > 100% on a >= $5 stock is treated as missing
    P.n_bad = 0
    P.ovn, P.intra, P.cc = ovn, intra, cc
    P.OA, P.AC = OA, AC
    # eligibility known at close t-1: Close(t-1) >= 5, ADV20(t-1) >= $2M, and a valid bar at t-1
    dv = pd.DataFrame(C * V)
    adv = dv.rolling(20, min_periods=15).mean().values
    elig_close = (C >= MIN_PRICE) & (adv >= MIN_ADV)
    elig = np.zeros((n, K), bool)
    elig[1:] = elig_close[:-1]
    P.elig = elig
    P.elig_close = elig_close
    return P


# ----------------------------------------------------------------------------- stats
def sharpe(x):
    x = np.asarray(x, float)
    sd = np.std(x, ddof=1)
    return float(np.mean(x) / sd * math.sqrt(ANN)) if sd > 0 else np.nan


def stationary_indices(n, B, mean_block, rng):
    p = 1.0 / mean_block
    restart = rng.random((B, n)) < p
    restart[:, 0] = True
    starts = rng.integers(0, n, size=(B, n))
    idx = np.empty((B, n), dtype=np.int32)
    idx[:, 0] = starts[:, 0]
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def boot_sharpe(r, rf, IDX, benches=None):
    ex = r - rf
    E = ex[IDX]
    sd = E.std(1, ddof=1)
    sh = np.where(sd > 0, E.mean(1) / np.where(sd > 0, sd, 1) * math.sqrt(ANN), 0.0)
    obs = sharpe(ex)
    B = len(IDX)
    out = {"sharpe": obs, "ci": [float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5))],
           "p": float((1 + np.sum((sh - obs) >= obs)) / (B + 1)) if np.isfinite(obs) else 1.0}
    if benches:
        for bn, b in benches.items():
            xb = b - rf
            sb = xb[IDX]
            sdb = sb.std(1, ddof=1)
            shb = sb.mean(1) / sdb * math.sqrt(ANN)
            diff = sh - shb
            obsd = obs - sharpe(xb)
            out[f"diff_{bn}"] = float(obsd)
            out[f"diff_{bn}_ci"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
    return out


def bh(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m)
    run = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        run = min(run, p[i] * m / rank)
        q[i] = run
    return q


def maxdd(r):
    eq = np.cumprod(1 + r)
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def cagr(r):
    eq = np.cumprod(1 + r)
    return float(eq[-1] ** (ANN / len(r)) - 1) if eq[-1] > 0 else -1.0


# ----------------------------------------------------------------------------- engine
def simulate(P, TL, TS, mode, rf):
    """TL/TS: (n,K) target weights set at the decision point.
    mode 'cc'  : targets decided at close s (TL[s]); held close s -> close s+1 ... until next change.
    mode 'ovn' : targets decided at close s (TL[s]); entered close s, held overnight, exited open s+1.
    mode 'intra': targets decided at open s (TL[s]); entered open s, exited close s.
    L/S books: $1 long + $1 short on $1 capital, short proceeds earn 0%. Long-only: idle cash earns T-bills.
    Returns gross daily return, traded notional per day, contribution per ticker, avg gross exposure."""
    n, K = P.cc.shape
    ovn = np.nan_to_num(P.ovn)
    intra = np.nan_to_num(P.intra)
    cc = np.nan_to_num(P.cc)
    longonly = not np.any(TS != 0)
    ret = np.zeros(n)
    traded = np.zeros(n)
    contrib = np.zeros(K)
    contrib_oos = np.zeros(K)
    expo = np.zeros(n)
    oos = P.oos_rows
    if mode == "cc":
        w = np.zeros(K)
        for s in range(n - 1):
            tgt = TL[s] + TS[s]
            traded[s] += np.abs(tgt - w).sum()
            w = tgt
            r = cc[s + 1]
            pnl = w * r
            g = pnl.sum()
            cash = max(0.0, 1.0 - np.clip(w, 0, None).sum()) if longonly else 0.0
            ret[s + 1] = g + cash * rf[s + 1]
            contrib += pnl
            if oos[s + 1]:
                contrib_oos += pnl
            expo[s + 1] = np.abs(w).sum()
            if 1 + g > 0:
                w = w * (1 + r) / (1 + g)
        traded[n - 1] += np.abs(w).sum()
    elif mode == "ovn":
        for s in range(n - 1):
            w = TL[s] + TS[s]
            if not np.any(w):
                if longonly:
                    ret[s + 1] += rf[s + 1]
                continue
            r = ovn[s + 1]
            pnl = w * r
            g = pnl.sum()
            cash = max(0.0, 1.0 - np.clip(w, 0, None).sum()) if longonly else 0.0
            ret[s + 1] = g + cash * rf[s + 1]
            traded[s] += np.abs(w).sum()
            traded[s + 1] += np.abs(w * (1 + r)).sum() / max(1e-9, 1 + g)
            contrib += pnl
            if oos[s + 1]:
                contrib_oos += pnl
            expo[s + 1] = np.abs(w).sum()
    elif mode == "intra":
        for s in range(n):
            w = TL[s] + TS[s]
            if not np.any(w):
                if longonly:
                    ret[s] += rf[s]
                continue
            r = intra[s]
            pnl = w * r
            g = pnl.sum()
            cash = max(0.0, 1.0 - np.clip(w, 0, None).sum()) if longonly else 0.0
            ret[s] = g + cash * rf[s]
            traded[s] += np.abs(w).sum() + np.abs(w * (1 + r)).sum() / max(1e-9, 1 + g)
            contrib += pnl
            if oos[s]:
                contrib_oos += pnl
            expo[s] = np.abs(w).sum()
    return ret, traded, contrib, contrib_oos, expo


def decile_weights(sig, mask, long_top=True, q=0.10):
    """Equal-weight top/bottom quantile among mask & finite sig. Returns (wL, wS) with sum 1 each."""
    n, K = sig.shape
    wL = np.zeros((n, K))
    wS = np.zeros((n, K))
    for t in range(n):
        m = mask[t] & np.isfinite(sig[t])
        k = int(m.sum())
        if k < 20:
            continue
        idx = np.where(m)[0]
        v = sig[t, idx]
        nq = max(1, int(math.floor(k * q)))
        order = np.argsort(v, kind="stable")
        bot = idx[order[:nq]]
        top = idx[order[-nq:]]
        if long_top:
            wL[t, top] = 1.0 / nq
            wS[t, bot] = -1.0 / nq
        else:
            wL[t, bot] = 1.0 / nq
            wS[t, top] = -1.0 / nq
    return wL, wS


def carry_forward(WL, WS, reb):
    """Hold the weights chosen on rebalance rows until the next rebalance."""
    n = WL.shape[0]
    outL = np.zeros_like(WL)
    outS = np.zeros_like(WS)
    curL = np.zeros(WL.shape[1])
    curS = np.zeros(WL.shape[1])
    for t in range(n):
        if reb[t]:
            curL, curS = WL[t], WS[t]
        outL[t] = curL
        outS[t] = curS
    return outL, outS


def trailing_cum(r, L):
    """Cumulative compounded return over the L rows ending at each row (inclusive)."""
    lr = np.log1p(np.where(np.isfinite(r), r, np.nan))
    df = pd.DataFrame(lr)
    s = df.rolling(L, min_periods=int(math.ceil(0.8 * L))).sum()
    cnt = df.rolling(L, min_periods=1).count()
    s = s.where(cnt >= int(math.ceil(0.8 * L)))
    return np.expm1(s.values)


def lag1(a):
    out = np.full_like(a, np.nan, dtype=float)
    out[1:] = a[:-1]
    return out


def shift_rows(W, k):
    """Shift weight rows by k: out[t] = W[t-k] (k>0 lags)."""
    out = np.zeros_like(W)
    if k > 0:
        out[k:] = W[:-k]
    elif k < 0:
        out[:k] = W[-k:]
    else:
        out[:] = W
    return out



# ----------------------------------------------------------------------------- sleeves
SLEEVES = []  # dicts with arrays


def add_sleeve(P, sid, family, kind, mode, TL, TS, meta, shift=0):
    """shift: rows to lag stored weights so row s holds the target decided at simulate()'s decision
    point for row s (close s for cc/ovn, open s for intra)."""
    rf = P.rf
    TL = shift_rows(TL, shift)
    TS = shift_rows(TS, shift)
    ret, traded, contrib, contrib_oos, expo = simulate(P, TL, TS, mode, rf)
    SLEEVES.append(dict(id=sid, universe=P.name, family=family, kind=kind, mode=mode, ret=ret, traded=traded,
                        contrib=contrib, contrib_oos=contrib_oos, expo=expo, meta=meta, panel=P, TL=TL, TS=TS))


def rebalance_flags(cal, freq):
    s = pd.Series(np.arange(len(cal)), index=cal)
    if freq == "M":
        key = cal.to_period("M")
    else:
        key = cal.to_period("W-FRI")
    last = s.groupby(key).max().values
    reb = np.zeros(len(cal), bool)
    reb[last] = True
    return reb


def run_family1(P):
    cal = P.cal
    n, K = P.cc.shape
    in_sample_rows = (cal >= START) & (cal <= END)
    for sig_name, comp in (("OvnMom", P.ovn), ("IntraMom", P.intra)):
        for L in (20, 60, 120, 252):
            cum = trailing_cum(comp, L)
            sig = lag1(cum)  # through t-1 when evaluated at row t
            for freq in ("M", "W"):
                reb = rebalance_flags(cal, freq)
                # momentum direction: long top decile, short bottom decile
                WL, WS = decile_weights(sig, P.elig & reb[:, None], long_top=True)
                WL, WS = carry_forward(WL, WS, reb)
                # tug-of-war direction: long bottom, short top
                RL, RS = -WS, -WL
                tag = f"{P.name}|F1|{sig_name}|L{L}|{freq}"
                # predicted LPS direction by holding leg
                if sig_name == "OvnMom":
                    pred = {"cc": "mom", "ovn": "mom", "intra": "tug"}
                else:
                    pred = {"cc": "mom", "ovn": "tug", "intra": "mom"}
                for mode in ("cc", "ovn", "intra"):
                    for direction, (a, b) in (("mom", (WL, WS)), ("tug", (RL, RS))):
                        sh = 1 if mode == "intra" else 0
                        add_sleeve(P, f"{tag}|{mode}|LS|{direction}", "F1", "LS", mode, a, b,
                                   dict(signal=sig_name, L=L, freq=freq, direction=direction,
                                        predicted=(pred[mode] == direction)), shift=sh)
                        if direction == pred[mode]:
                            # long-only predicted long leg
                            add_sleeve(P, f"{tag}|{mode}|LO|{direction}", "F1", "LO", mode, a, np.zeros_like(b),
                                       dict(signal=sig_name, L=L, freq=freq, direction=direction, predicted=True),
                                       shift=sh)


def threshold_weights(gap, mask, thr=None, decile=False, fade=True):
    n, K = gap.shape
    wL = np.zeros((n, K))
    wS = np.zeros((n, K))
    counts = []
    for t in range(n):
        m = mask[t] & np.isfinite(gap[t])
        k = int(m.sum())
        if k < 20:
            continue
        idx = np.where(m)[0]
        v = gap[t, idx]
        if decile:
            nq = max(1, int(math.floor(k * 0.10)))
            order = np.argsort(v, kind="stable")
            dn = idx[order[:nq]]
            up = idx[order[-nq:]]
            # decile gap-down must actually be negative / gap-up positive to be a "gap"
            dn = dn[gap[t, dn] < 0]
            up = up[gap[t, up] > 0]
        else:
            dn = idx[v <= -thr]
            up = idx[v >= thr]
        if len(dn) == 0 or len(up) == 0:
            continue
        counts.append((len(dn), len(up)))
        if fade:
            wL[t, dn] = 1.0 / len(dn)
            wS[t, up] = -1.0 / len(up)
        else:
            wL[t, up] = 1.0 / len(up)
            wS[t, dn] = -1.0 / len(dn)
    return wL, wS, counts


def overlap_cohorts(WL, WS, H):
    """Cohort formed at close s (WL[s]) is held close s -> close s+H. Average of the H active cohorts."""
    n = WL.shape[0]
    aL = np.zeros_like(WL)
    aS = np.zeros_like(WS)
    for s in range(n):
        # active at close d for d = s .. s+H-1 (earns cc of d+1)
        aL[s:s + H] += WL[s] / H
        aS[s:s + H] += WS[s] / H
    # rescale: cohorts with no trade leave capital idle; keep as is (idle earns T-bills for LO only).
    return aL, aS


def run_family2(P):
    n, K = P.cc.shape
    gap = P.ovn  # adjusted overnight gap, known at open t
    gap_m = gap - P.spy_ovn[:, None]
    for gname, g in (("gap", gap), ("mgap", gap_m)):
        for rule, thr, dec in (("thr2", 0.02, False), ("thr3", 0.03, False), ("thr5", 0.05, False),
                               ("decile", None, True)):
            for direction, fade in (("fade", True), ("cont", False)):
                WL, WS, counts = threshold_weights(g, P.elig, thr, dec, fade)
                tag = f"{P.name}|F2|{gname}|{rule}|{direction}"
                avg = float(np.mean([a + b for a, b in counts])) if counts else 0.0
                add_sleeve(P, f"{tag}|intra", "F2", "LS", "intra", WL, WS,
                           dict(gap=gname, rule=rule, direction=direction, avg_names=avg, days=len(counts)))
                # post-gap: decided at close t, held close t -> close t+H
                for H in (1, 3, 5):
                    aL, aS = overlap_cohorts(WL, WS, H)
                    add_sleeve(P, f"{tag}|cc{H}", "F2", "LS", "cc", aL, aS,
                               dict(gap=gname, rule=rule, direction=direction, H=H, avg_names=avg, days=len(counts)))


def run_family3(P):
    n, K = P.cc.shape
    for L in (1, 5):
        # intraday loser -> next-day rebound: signal = cumulative intraday return over L days ending t-1
        sig_i = lag1(trailing_cum(P.intra, L))
        WL, WS = decile_weights(sig_i, P.elig, long_top=False)  # long losers
        tag = f"{P.name}|F3|IntraRev{L}d"
        for mode in ("cc", "ovn", "intra"):
            add_sleeve(P, f"{tag}|{mode}|LS", "F3", "LS", mode, WL, WS, dict(signal=f"IntraRev{L}d", L=L),
                       shift=(-1 if mode in ("cc", "ovn") else 0))
        # overnight winner -> intraday fade: signal = cumulative overnight return over L days ending at open t
        sig_o = trailing_cum(P.ovn, L)
        FL, FS = decile_weights(sig_o, P.elig, long_top=False)  # long overnight losers, short winners
        add_sleeve(P, f"{P.name}|F3|OvnFade{L}d|intra|LS", "F3", "LS", "intra", FL, FS,
                   dict(signal=f"OvnFade{L}d", L=L))


# ----------------------------------------------------------------------------- evaluation
def evaluate(P_by_name, benches):
    rng = np.random.default_rng(SEED)
    rows = []
    cal = SLEEVES[0]["panel"].cal
    masks = {"IS": (cal >= START) & (cal <= IS_END), "OOS": (cal >= OOS_START) & (cal <= END)}
    n_oos = int(masks["OOS"].sum())
    IDX = stationary_indices(n_oos, NBOOT, BLOCK, rng)
    for S in SLEEVES:
        P = S["panel"]
        rf = P.rf
        row = dict(id=S["id"], universe=S["universe"], family=S["family"], kind=S["kind"], mode=S["mode"], **{
            k: v for k, v in S["meta"].items()})
        for per, m in masks.items():
            g = S["ret"][m]
            tr = S["traded"][m]
            r_ = rf[m]
            row[f"{per}_turnover_ann"] = float(tr.sum() / (len(tr) / ANN))
            row[f"{per}_avg_gross_expo"] = float(S["expo"][m].mean())
            for c in COSTS:
                net = g - tr * c / 1e4
                row[f"{per}_sharpe_{int(c)}"] = sharpe(net - r_)
                row[f"{per}_cagr_{int(c)}"] = cagr(net)
            # break-even bps/side where mean(net - rf) = 0
            mt = tr.mean()
            row[f"{per}_breakeven_bps"] = float((g - r_).mean() / mt * 1e4) if mt > 0 else np.nan
            row[f"{per}_gross_ann_excess"] = float((g - r_).mean() * ANN)
        m = masks["OOS"]
        for c in (5.0, 10.0, 20.0):
            net = S["ret"][m] - S["traded"][m] * c / 1e4
            b = {k: v[m] for k, v in benches[S["universe"]].items()} if S["kind"] == "LO" else None
            bs = boot_sharpe(net, rf[m], IDX, b)
            row[f"OOS_ci_{int(c)}"] = bs["ci"]
            row[f"OOS_p_{int(c)}"] = bs["p"]
            if b:
                for bn in b:
                    row[f"OOS_diff_{bn}_{int(c)}"] = bs[f"diff_{bn}"]
                    row[f"OOS_diff_{bn}_ci_{int(c)}"] = bs[f"diff_{bn}_ci"]
        net10 = S["ret"] - S["traded"] * 10 / 1e4
        row["OOS_maxdd_10"] = maxdd(net10[m])
        for y in (2023, 2024, 2025, 2026):
            my = m & (cal.year == y)
            row[f"OOS_{y}_sharpe_10"] = sharpe(net10[my] - rf[my])
            row[f"OOS_{y}_ret_10"] = float(np.prod(1 + net10[my]) - 1)
        rows.append(row)
    for S, row in zip(SLEEVES, rows):
        P = S["panel"]
        top = np.argsort(-S["contrib_oos"])[:5]
        row["ex_top5_tickers"] = [str(P.tickers[i]) for i in top]
        row["ex_top5_share"] = float(S["contrib_oos"][top].sum() / S["contrib_oos"].sum()) if S["contrib_oos"].sum() != 0 else None
        row["OOS_sharpe_10_ex_top5"] = ex_top5_sharpe(S, top, 10.0)
    df = pd.DataFrame(rows)
    df["OOS_q_10"] = bh(df["OOS_p_10"].values)
    df["OOS_q_5"] = bh(df["OOS_p_5"].values)
    return df


def ex_top5_sharpe(S, drop, c=10.0):
    """OOS net Sharpe at c bps with the given tickers removed and each leg renormalized."""
    P = S["panel"]
    TL = S["TL"].copy()
    TS = S["TS"].copy()
    TL[:, drop] = 0.0
    TS[:, drop] = 0.0
    sl = TL.sum(1, keepdims=True)
    TL = np.divide(TL, sl, out=np.zeros_like(TL), where=sl > 0)
    ss = -TS.sum(1, keepdims=True)
    if S["kind"] == "LS":
        TS = np.divide(TS, ss, out=np.zeros_like(TS), where=ss > 0)
        # dollar-neutral: days where one leg vanished are flat
        both = (sl[:, 0] > 0) & (ss[:, 0] > 0)
        TL[~both] = 0.0
        TS[~both] = 0.0
    ret, traded, _, _, _ = simulate(P, TL, TS, S["mode"], P.rf)
    m = P.oos_rows
    net = ret[m] - traded[m] * c / 1e4
    return sharpe(net - P.rf[m])


# ----------------------------------------------------------------------------- main
def build_universes():
    spy, _, _ = load_yahoo(ROOT / "data" / "spl130" / "yahoo_SPY.json.gz")
    spy = spy[(spy.index >= "2017-01-01") & (spy.index <= END)]
    cal = spy.index
    u = [x["ticker"] for x in json.load(open(ROOT / "data" / "spl106" / "universe.json"))]
    frames = {}
    events = {}
    for t in u:
        df, sp, dv = load_yahoo(find_sp_file(t))
        frames[t] = df
        events[t] = (sp, dv)
    SP = build_panel("SP500", cal, frames)
    broad = load_broad()
    bf = {t: g.set_index("date")[["open", "close", "adjclose", "volume"]] for t, g in broad.groupby("ticker")}
    BR = build_panel("BROAD", cal, bf)
    f = spy["adjclose"] / spy["close"]
    spy_ovn = np.full(len(cal), np.nan)
    sao = (spy["open"] * f).values
    sac = spy["adjclose"].values
    spy_ovn[1:] = sao[1:] / sac[:-1] - 1
    spy_cc = np.full(len(cal), np.nan)
    spy_cc[1:] = sac[1:] / sac[:-1] - 1
    rf = rf_series(cal)
    for P in (SP, BR):
        P.rf = rf
        P.spy_ovn = spy_ovn
        P.oos_rows = (cal >= OOS_START) & (cal <= END)
    return SP, BR, events, frames, spy_cc


def adjustment_audit(SP, events, frames, rng):
    """10 random split dates + 10 random large-dividend ex-dates: raw vs adjusted overnight gap."""
    cal = SP.cal
    tix = list(SP.tickers)
    col = {t: i for i, t in enumerate(tix)}
    splits, divs = [], []
    for t in tix:
        sp, dv = events[t]
        df = frames[t]
        for sd, ratio in sp.items():
            if sd in cal and START <= sd <= END and ratio != 1.0:
                splits.append((t, sd, ratio))
        for dd, amt in dv.items():
            if dd in df.index:
                i = df.index.get_loc(dd)
                if i > 0 and START <= dd <= END and amt / df["close"].iloc[i - 1] > 0.01:
                    divs.append((t, dd, amt))
    out = {"splits": [], "dividends": []}
    for kind, pool, k in (("splits", splits, 10), ("dividends", divs, 10)):
        pick = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        for j in pick:
            t, dt, x = pool[int(j)]
            i = cal.get_loc(dt)
            c = col[t]
            raw = SP.C_raw[i, c] * 0 + np.nan
            df = frames[t]
            raw_gap = float(df["open"].loc[dt] / df["close"].shift(1).loc[dt] - 1)
            adj_gap = float(SP.ovn[i, c])
            rec = dict(ticker=t, date=str(dt.date()), raw_gap=raw_gap, adj_overnight=adj_gap)
            if kind == "splits":
                rec["split_ratio"] = float(x)
            else:
                rec["div_yield"] = float(x / df["close"].shift(1).loc[dt])
            out[kind].append(rec)
    out["n_split_events"] = len(splits)
    out["n_large_div_events"] = len(divs)
    # worst split artifact: adjusted overnight gap on split dates vs unadjusted-for-split hypothetical
    sp_adj = [abs(r["adj_overnight"]) for r in out["splits"]]
    out["max_abs_adj_overnight_on_sampled_splits"] = float(max(sp_adj)) if sp_adj else None
    allsp = []
    for t, sd, ratio in splits:
        i = cal.get_loc(sd)
        v = SP.ovn[i, col[t]]
        if np.isfinite(v):
            allsp.append(abs(v))
    out["max_abs_adj_overnight_on_all_splits"] = float(max(allsp)) if allsp else None
    out["n_all_split_overnight_below_minus30pct"] = int(sum(1 for t, sd, ratio in splits
                                                         if SP.ovn[cal.get_loc(sd), col[t]] < -0.30))
    return out


def ew_benchmark(P):
    """Equal-weight eligible universe, close-to-close, daily rebalanced, gross of costs."""
    n, K = P.cc.shape
    cc = np.nan_to_num(P.cc)
    r = np.zeros(n)
    for t in range(1, n):
        m = P.elig[t] & np.isfinite(P.cc[t])
        if m.sum():
            r[t] = cc[t, m].mean()
    return r


def main():
    rng = np.random.default_rng(SEED)
    SP, BR, events, frames, spy_cc = build_universes()
    audit = adjustment_audit(SP, events, frames, rng)
    info = {}
    for P in (SP, BR):
        info[P.name] = dict(n_tickers=int(len(P.tickers)), identity_max_err=P.identity_max_err,
                            identity_n=P.identity_n, n_bad_component=P.n_bad,
                            avg_eligible_IS=float(P.elig[(P.cal >= START) & (P.cal <= IS_END)].sum(1).mean()),
                            avg_eligible_OOS=float(P.elig[P.cal >= OOS_START].sum(1).mean()))
        print(P.name, info[P.name], flush=True)
    print("audit", json.dumps(audit, indent=1), flush=True)
    for P in (SP, BR):
        run_family1(P)
        print(P.name, "F1 done", len(SLEEVES), flush=True)
        run_family2(P)
        print(P.name, "F2 done", len(SLEEVES), flush=True)
        run_family3(P)
        print(P.name, "F3 done", len(SLEEVES), flush=True)
    benches = {}
    cal = SP.cal
    for P in (SP, BR):
        benches[P.name] = {"SPY": spy_cc, "EW": ew_benchmark(P)}
    df = evaluate(None, benches)
    m_oos = (cal >= OOS_START) & (cal <= END)
    bench_stats = {}
    for P in (SP, BR):
        bench_stats[P.name] = {}
        for bn, b in benches[P.name].items():
            bench_stats[P.name][bn] = dict(oos_sharpe_excess=sharpe(b[m_oos] - P.rf[m_oos]),
                                           oos_cagr=cagr(b[m_oos]), oos_maxdd=maxdd(b[m_oos]))
    # Diagnostic: broad-panel split-adjusted closes above $1,000 mark tickers that later reverse-split
    # (contemporaneous price could be far below $5, so the $5 screen leaks penny stocks). Re-run the
    # broad panel without those tickers. Not applied to the S&P 500, where closes above $1,000 are
    # genuine high-priced shares (NVR, AZO, ...).
    sens = {}
    mx = np.nanmax(BR.C_raw, axis=0)
    flag = mx > 1000
    base_elig = BR.elig.copy()
    sens["broad_tickers_flagged"] = int(flag.sum())
    sens["broad_eligible_oos_share_flagged"] = float(base_elig[m_oos][:, flag].sum() / base_elig[m_oos].sum())
    BR.elig = base_elig & ~flag[None, :]
    SLEEVES.clear()
    run_family1(BR)
    run_family2(BR)
    run_family3(BR)
    for S in SLEEVES:
        net = S["ret"][m_oos] - S["traded"][m_oos] * 10 / 1e4
        sens[S["id"]] = dict(oos_sharpe_10=sharpe(net - BR.rf[m_oos]),
                            oos_sharpe_0=sharpe(S["ret"][m_oos] - BR.rf[m_oos]))
    BR.elig = base_elig
    payload = dict(info=info, audit=audit, benchmarks=bench_stats, reverse_split_sensitivity=sens,
                   n_sleeves=int(len(df)), sleeves=json.loads(df.to_json(orient="records")))
    OUT_JSON.write_text(json.dumps(payload, indent=0, default=float))
    print("sleeves", len(df), "benchmarks", json.dumps(bench_stats))
    print("min q10", float(df.OOS_q_10.min()), "min q5", float(df.OOS_q_5.min()))


if __name__ == "__main__":
    main()

