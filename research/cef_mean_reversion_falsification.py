#!/usr/bin/env python3
"""Falsify US closed-end fund (CEF) discount-proxy mean-reversion, December tax-loss selling ->
January rebound, and within-sector CEF reversal on REAL Yahoo daily open / close / adjclose
(total return including distributions).

Sample 2010-2026, in-sample 2010-2020, held-out OOS 2021-01-04..2026-12-24.
Signals computed at day t close are executed at day t+1 OPEN (adjusted open = open * adjclose / close),
which removes close-to-close bid-ask bounce. Robustness: execution at day t+1 CLOSE.
Costs: 10 bps/side primary, 20 and 30 bps/side stress, charged on traded notional.
Short borrow: sector-ETF hedges 100 bps/yr primary (50/200 sensitivity); individual CEF shorts
250 bps/yr primary (500 stress). Cash and short proceeds earn DGS3MO; Sharpe = excess over DGS3MO.

$0 offline study. Yahoo chart JSONs cached in data/spl128 (gitignored); DGS3MO from data/spl117.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/cef_mean_reversion_falsification.py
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
D = ROOT / "data" / "spl128"
OUT = D / "results.json"
ANN = 252
SEED = 20261228
N_BOOT = 2000
BLOCK = 20
START = pd.Timestamp("2010-01-04")
IS_END = pd.Timestamp("2020-12-31")
OOS_START = pd.Timestamp("2021-01-04")
OOS_END = pd.Timestamp("2026-12-24")

SECTORS = {
    "muni": "NEA NAD NVG NZF NUV VMO VGM MUA".split(),
    "credit": "PDI PTY PCN GOF HYT BKT EFR DSU".split(),
    "equity": "USA GAB ADX CET RVT BST EOS ETY EXG EOI EVT ETV BDJ CII".split(),
    "util": "UTF UTG RQI RNP DNP".split(),
}
BENCH = {"muni": ["MUB"], "credit": ["HYG"], "equity": ["SPY"], "util": ["XLU", "VNQ"]}
CEFS = [t for s in SECTORS.values() for t in s]
ETFS = ["MUB", "HYG", "SPY", "XLU", "VNQ"]
SEC_OF = {t: s for s, v in SECTORS.items() for t in v}
PRIMARY_COST = 10.0
ETF_BORROW = 100.0
CEF_BORROW = 250.0
CAP = 0.10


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
    for t in CEFS + ETFS:
        raw[t], meta[t] = yahoo(t)
    cal = raw["SPY"].index
    cal = cal[(cal >= "2009-01-02") & (cal <= OOS_END)]
    O, C, A, V = (pd.DataFrame({t: raw[t][k].reindex(cal) for t in raw}) for k in ("open", "close", "adjclose", "volume"))
    audit = {"meta": meta, "missing_after_inception": {}, "bad_open": {}}
    for t in raw:
        s = A[t].dropna()
        audit["missing_after_inception"][t] = int(len(cal[cal >= s.index[0]].difference(s.index)))
        audit["bad_open"][t] = int(((O[t] <= 0) | (O[t].isna() & A[t].notna())).sum())
    O, C, A = O.ffill(), C.ffill(), A.ffill()
    F = A / C  # adjustment factor, identical for open and close of the same day
    AO = O * F
    audit["adj_factor_last"] = {t: round(float(F[t].iloc[-1]), 6) for t in raw}
    audit["adj_factor_decreases_gt_0.1pct"] = {t: int((F[t].diff() < -1e-3).sum()) for t in raw}
    on = AO / A.shift(1) - 1
    intr = A / AO - 1
    cc = A.pct_change(fill_method=None)
    audit["overnight_intraday_identity_max_abs_err"] = float(((1 + on) * (1 + intr) - (1 + cc)).abs().max().max())
    # adjusted open vs adjusted prior close: distribution sanity (overnight gaps)
    gap = (AO / A.shift(1) - 1).abs()
    audit["adj_open_gap_gt_10pct"] = {t: int((gap[t] > 0.10).sum()) for t in raw}
    audit["open_equals_prev_close_frac_2010plus"] = {
        t: round(float((O[t].round(4) == C[t].shift(1).round(4))[cal >= START].mean()), 3) for t in raw}
    audit["zero_volume_days"] = {t: int((V[t] == 0).sum()) for t in raw if (V[t] == 0).any()}
    big = cc[cc.abs() > 0.15]
    audit["close_moves_gt_15pct"] = {t: [(str(k.date()), round(float(v), 3)) for k, v in big[t].dropna().items()]
                                     for t in raw if big[t].notna().any()}
    return cal, A, AO, audit


def load_rf(cal):
    x = pd.read_csv(ROOT / "data" / "spl117" / "DGS3MO.csv.gz", na_values=["."], index_col=0, parse_dates=True).iloc[:, 0]
    x = x.astype(float).sort_index()
    y = x.reindex(x.index.union(cal)).ffill().reindex(cal) / 100.0
    dt = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0)
    return y.shift(1).fillna(y.iloc[0]) * dt / 365.0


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


def block_boot(x, rng, n_boot=N_BOOT, block=BLOCK):
    x = np.asarray(x, float)
    n = len(x)
    nb = int(math.ceil(n / block))
    sh = np.empty(n_boot)
    mu = np.empty(n_boot)
    for b in range(n_boot):
        st = rng.integers(0, n, size=nb)
        ii = ((st[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        s = x[ii]
        sd = s.std(ddof=1)
        sh[b] = s.mean() / sd * math.sqrt(ANN) if sd > 0 else np.nan
        mu[b] = s.mean()
    return sh, mu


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


def summarize(r, rf, spy, rng, boot=True):
    r = r[(r.index >= START) & (r.index <= OOS_END)]
    out = {}
    for per, a, b in (("IS", START, IS_END), ("OOS", OOS_START, OOS_END), ("FULL", START, OOS_END)):
        x = r[(r.index >= a) & (r.index <= b)]
        ex = x - rf.reindex(x.index)
        d = {"cagr": cagr(x), "vol": ann_vol(x), "sharpe_excess": sharpe(ex), "maxdd": maxdd(x),
             "tbill_cagr": cagr(rf.reindex(x.index))}
        j = pd.concat([x, spy], axis=1, keys=["s", "spy"], sort=True).dropna()
        d["corr_spy"] = float(j["s"].corr(j["spy"]))
        if boot:
            sh, mu = block_boot(ex.values, rng)
            d["sharpe_ci"] = [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))]
            d["p_one_sided"] = float((np.sum(mu <= 0) + 1) / (len(mu) + 1))
        out[per] = d
    o = r[r.index >= OOS_START]
    out["yearly_oos"] = {str(y): float((1 + g).prod() - 1) for y, g in o.groupby(o.index.year)}
    return out


# ------------------------------------------------------------------ simulator
class Market:
    def __init__(self, cal, A, AO, rf):
        self.cal = cal
        self.cols = list(A.columns)
        self.ON = (AO / A.shift(1) - 1).fillna(0.0).values
        self.ID = (A / AO - 1).fillna(0.0).values
        self.CC = A.pct_change(fill_method=None).fillna(0.0).values
        self.rf = rf.values
        self.T = len(cal)


def simulate(m: Market, open_t: pd.DataFrame, close_t: pd.DataFrame | None = None, cost_bps: float = PRIMARY_COST,
             etf_borrow: float = ETF_BORROW, cef_borrow: float = CEF_BORROW, attrib: bool = False):
    """Daily engine. Holdings drift with prices.
    open_t[d]: target weights to trade to at the OPEN of day d (NaN row = no open trade).
    close_t[d]: target weights to trade to at the CLOSE of day d (NaN row = no close trade).
    Overnight leg (prev close -> open) earns the weights held at the previous close; intraday leg
    (open -> close) earns the post-open-trade weights. Cash (incl. short proceeds) earns DGS3MO.
    Returns daily portfolio returns (net of costs and borrow)."""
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
    borrow = np.array([(cef_borrow if c in SEC_OF else etf_borrow) for c in cols]) / 1e4
    w = np.zeros(len(cols))
    rets = np.zeros(m.T)
    turn_tot = 0.0
    attr = np.zeros(len(cols))
    for t in range(m.T):
        rfd = m.rf[t]
        g_on = w * m.ON[t]
        rp_on = g_on.sum() + (1 - w.sum()) * rfd * 0.5
        eq = 1 + rp_on
        w = w * (1 + m.ON[t]) / eq
        c = 0.0
        if to[t]:
            turn = np.abs(Ov[t] - w).sum()
            c = turn * cost_bps / 1e4
            turn_tot += turn
            w = Ov[t].copy()
        g_id = w * m.ID[t]
        bc = np.maximum(-w, 0) * borrow / ANN
        rp_id = g_id.sum() + (1 - w.sum()) * rfd * 0.5 - bc.sum()
        eq2 = 1 + rp_id - c
        w = w * (1 + m.ID[t]) / (1 + rp_id)
        c2 = 0.0
        if tc[t]:
            turn = np.abs(Cv[t] - w).sum()
            c2 = turn * cost_bps / 1e4
            turn_tot += turn
            w = Cv[t].copy()
        rets[t] = eq * eq2 * (1 - c2) - 1
        if attrib:
            attr += g_on + eq * (g_id - bc)
    info = {"turnover_total": float(turn_tot)}
    if attrib:
        info["attr"] = pd.Series(attr, index=cols)
    return pd.Series(rets, index=m.cal), info


def exec_frames(m, dec: pd.DataFrame, exec_at: str, lag: int = 1):
    """dec[t] = desired weights decided at close of day t (NaN row = no decision that day).
    Executed lag trading days later at the open (exec_at='open') or at the close (exec_at='close')."""
    x = dec.shift(lag)
    nan = pd.DataFrame(np.nan, index=m.cal, columns=m.cols)
    return (x, None) if exec_at == "open" else (nan, x)


# ------------------------------------------------------------------ signals
def bench_log(A):
    return {s: sum(np.log(A[b]) for b in BENCH[s]) / len(BENCH[s]) for s in BENCH}


def bench_ret(A):
    cc = A.pct_change(fill_method=None)
    return {s: cc[b].mean(axis=1) for b, s in [(v, k) for k, v in BENCH.items()]}, cc


def rolling_beta(cc, bret, c, s):
    rb = bret[s]
    cov = cc[c].rolling(120, min_periods=100).cov(rb)
    var = rb.rolling(120, min_periods=100).var()
    return (cov / var).clip(0.0, 3.0)


def zscore_positions(A, spread="raw", win=20, thr=1.5, maxhold=20):
    """For each CEF, state at close t: in an MR trade or not. Entry when Z < -thr; exit when Z >= 0 or
    after maxhold closes in the trade (after a max-hold exit, re-entry requires Z to recover to >= -thr)."""
    bret, cc = bench_ret(A)
    bl = bench_log(A)
    pos, zs = {}, {}
    for c in CEFS:
        s = SEC_OF[c]
        if spread == "raw":
            sp = np.log(A[c]) - bl[s]
        else:
            beta_lag = rolling_beta(cc, bret, c, s).shift(1)
            resid = cc[c] - beta_lag * bret[s]
            sp = resid.fillna(0.0).cumsum().where(beta_lag.notna() & cc[c].notna() & A[c].notna())
            sp = sp.where(A.index >= A[c].first_valid_index())
        mu = sp.rolling(win, min_periods=win).mean()
        sd = sp.rolling(win, min_periods=win).std()
        z = (sp - mu) / sd.replace(0.0, np.nan)
        zs[c] = z
        zv = z.values
        inp, held, cool = False, 0, False
        st = np.zeros(len(z), bool)
        for t in range(len(z)):
            zz = zv[t]
            if np.isnan(zz):
                st[t] = inp
                continue
            if inp:
                held += 1
                if zz >= 0:
                    inp = False
                elif held >= maxhold:
                    inp, cool = False, True
            else:
                if cool and zz >= -thr:
                    cool = False
                if (not cool) and zz < -thr:
                    inp, held = True, 0
            st[t] = inp
        pos[c] = pd.Series(st, index=A.index)
    return pos, zs


def mr_targets(A, pos, mode, spread):
    idx = A.index
    P = pd.DataFrame(pos)
    n = P.sum(axis=1)
    w_each = pd.Series(np.where(n > 0, np.minimum(CAP, 1.0 / np.maximum(n, 1)), 0.0), index=idx)
    W = pd.DataFrame(0.0, index=idx, columns=CEFS + ETFS)
    for c in CEFS:
        W[c] = P[c].astype(float) * w_each
    if mode == "hedged":
        bret, cc = bench_ret(A)
        for c in CEFS:
            s = SEC_OF[c]
            if spread == "beta":
                h = rolling_beta(cc, bret, c, s).fillna(1.0)  # beta through close t
            else:
                h = 1.0
            for b in BENCH[s]:
                W[b] = W[b] - W[c] * h / len(BENCH[s])
    ch = W.diff().abs().sum(axis=1) > 1e-12
    ch.iloc[0] = True
    W[~ch] = np.nan
    return W


def dec_trades(A, sig_day, rule, univ, exit_day, mode):
    idx = A.index
    sectors = ["muni", "credit"] if univ == "municredit" else list(SECTORS)
    trades = []
    for y in range(2009, 2026):
        dec = idx[(idx.year == y) & (idx.month == 12) & (idx.day <= sig_day)]
        if len(dec) == 0:
            continue
        sd = dec[-1]
        prior = idx[idx.year < y]
        prev_ye = prior[-1] if len(prior) else idx[0]  # 2009: first cached day (2009-01-02) proxy
        ytd = A.loc[sd] / A.loc[prev_ye] - 1
        sel = []
        for s in sectors:
            names = [c for c in SECTORS[s] if A[c].first_valid_index() <= prev_ye and not np.isnan(ytd[c])]
            if rule == "neg":
                sel += [c for c in names if ytd[c] < 0]
            else:
                k = len(names) // 2
                sel += list(ytd[names].sort_values().index[:k])
        i_sd = idx.get_loc(sd)
        if i_sd + 1 >= len(idx):
            continue
        ed = idx[i_sd + 1]
        jan = idx[(idx.year == y + 1) & (idx.month == 1) & (idx.day <= exit_day)]
        if len(jan) == 0:
            continue
        xd = jan[-1]
        w = pd.Series(0.0, index=CEFS + ETFS)
        if sel:
            for c in sel:
                w[c] = 1.0 / len(sel)
            if mode == "hedged":
                for c in sel:
                    s = SEC_OF[c]
                    for b in BENCH[s]:
                        w[b] -= 1.0 / len(sel) / len(BENCH[s])
        trades.append({"year": y, "signal": sd, "entry": ed, "exit": xd, "selected": sel, "w": w})
    return trades


def dec_frames(m, trades, exec_at):
    nan = pd.DataFrame(np.nan, index=m.cal, columns=m.cols)
    open_t, close_t = nan.copy(), nan.copy()
    for tr in trades:
        if exec_at == "open":
            open_t.loc[tr["entry"]] = tr["w"].values
        else:
            close_t.loc[tr["entry"]] = tr["w"].values
        close_t.loc[tr["exit"]] = 0.0  # exit at the close of the exit day
    return open_t, close_t


def reversal_targets(A, freq, lb, mode, sectors=None):
    idx = A.index
    trail = A / A.shift(lb) - 1
    first = idx.get_loc(idx[idx >= START][0])
    W = pd.DataFrame(np.nan, index=idx, columns=CEFS + ETFS)
    secs = sectors or list(SECTORS)
    for t in range(first - 1, len(idx) - 1, freq):
        w = pd.Series(0.0, index=CEFS + ETFS)
        legs = []
        for s in secs:
            names = [c for c in SECTORS[s] if not np.isnan(trail[c].iloc[t]) and A[c].first_valid_index() < idx[t]]
            if len(names) < 5:
                continue
            r = trail[names].iloc[t].sort_values(kind="mergesort")
            legs.append((s, list(r.index[:2]), list(r.index[-2:])))
        if legs:
            nl = sum(len(l[1]) for l in legs)
            if mode == "losers_hedged":
                for s, lo, hi in legs:
                    for c in lo:
                        w[c] += 1.0 / nl
                    for b in BENCH[s]:
                        w[b] -= 1.0 / nl / len(BENCH[s])
            else:
                ns = sum(len(l[2]) for l in legs)
                for s, lo, hi in legs:
                    for c in lo:
                        w[c] += 1.0 / nl
                    for c in hi:
                        w[c] -= 1.0 / ns
        W.iloc[t] = w.values
    return W


def ew_basket(m, A):
    """Monthly equal-weight basket of available CEFs, rebalanced at month-end close, 10 bps/side."""
    idx = A.index
    W = pd.DataFrame(np.nan, index=idx, columns=m.cols)
    me = pd.Series(idx, index=idx).groupby(idx.to_period("M")).max().values
    for d in me:
        avail = [c for c in CEFS if A[c].first_valid_index() <= d and not np.isnan(A[c].loc[d])]
        w = pd.Series(0.0, index=m.cols)
        for c in avail:
            w[c] = 1.0 / len(avail)
        W.loc[d] = w.values
    nan = pd.DataFrame(np.nan, index=idx, columns=m.cols)
    return simulate(m, nan, W, cost_bps=PRIMARY_COST)[0]


# ------------------------------------------------------------------ main
def build_sleeves(m, A):
    """Return dict name -> dict(kind, builder...) for all pre-registered sleeves."""
    S = {}
    for spread in ("raw", "beta"):
        for win in (20, 60):
            for thr in (1.5, 2.0):
                for mh in (20, 40):
                    pos, _ = zscore_positions(A, spread, win, thr, mh)
                    for mode in ("hedged", "longonly"):
                        nm = f"MR_{mode}_{spread}_z{win}_e{thr}_h{mh}"
                        S[nm] = {"family": "mr", "mode": mode, "spread": spread, "dec": mr_targets(A, pos, mode, spread),
                                 "pos": pos}
    for sd in (10, 15):
        for rule in ("neg", "bottom"):
            for univ in ("all", "municredit"):
                for xd in (20, 31):
                    for mode in ("longonly", "hedged"):
                        nm = f"DEC_{mode}_dec{sd}_{rule}_{univ}_jan{xd}"
                        S[nm] = {"family": "dec", "mode": mode,
                                 "trades": dec_trades(A, sd, rule, univ, xd, mode)}
    for freq in (5, 20):
        for lb in (5, 20, 60):
            for mode in ("losers_hedged", "ls"):
                nm = f"REV_{mode}_reb{freq}_lb{lb}"
                S[nm] = {"family": "rev", "mode": mode, "dec": reversal_targets(A, freq, lb, mode),
                         "freq": freq, "lb": lb}
    return S


def run_sleeve(m, s, exec_at="open", cost=PRIMARY_COST, etf_borrow=ETF_BORROW, cef_borrow=CEF_BORROW, attrib=False):
    if s["family"] == "dec":
        ot, ct = dec_frames(m, s["trades"], exec_at)
    else:
        ot, ct = exec_frames(m, s["dec"], exec_at)
    return simulate(m, ot, ct, cost_bps=cost, etf_borrow=etf_borrow, cef_borrow=cef_borrow, attrib=attrib)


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


def main():
    rng = np.random.default_rng(SEED)
    cal, A, AO, audit = load()
    rf = load_rf(cal)
    m = Market(cal, A, AO, rf)
    spy = A["SPY"].pct_change(fill_method=None)
    res = {"audit": audit}
    res["benchmarks"] = {
        "SPY": summarize(spy, rf, spy, rng),
        "EW_CEF_basket_monthly": summarize(ew_basket(m, A), rf, spy, rng),
    }
    S = build_sleeves(m, A)
    print("sleeves", len(S), flush=True)
    out = {}
    series = {}
    for i, (nm, s) in enumerate(S.items()):
        r, info = run_sleeve(m, s)
        series[nm] = r
        d = summarize(r, rf, spy, rng)
        r20, _ = run_sleeve(m, s, cost=20.0)
        d["stress_20bps"] = {p: {"sharpe_excess": sharpe((r20 - rf)[(r20.index >= a) & (r20.index <= b)]),
                                 "cagr": cagr(r20[(r20.index >= a) & (r20.index <= b)])}
                             for p, a, b in (("IS", START, IS_END), ("OOS", OOS_START, OOS_END))}
        d["family"] = s["family"]
        d["turnover_total"] = info["turnover_total"]
        if s["family"] == "dec":
            d["trades"] = [{"year": t["year"], "signal": str(t["signal"].date()), "entry": str(t["entry"].date()),
                            "exit": str(t["exit"].date()), "n_selected": len(t["selected"])} for t in s["trades"]]
        if s["family"] == "mr":
            P = pd.DataFrame(s["pos"])
            d["avg_active_positions"] = {p: float(P[(P.index >= a) & (P.index <= b)].sum(axis=1).mean())
                                         for p, a, b in (("IS", START, IS_END), ("OOS", OOS_START, OOS_END))}
        out[nm] = d
        print(i, nm, "OOS SR", round(d["OOS"]["sharpe_excess"], 3), "IS SR", round(d["IS"]["sharpe_excess"], 3), flush=True)
    names = list(out)
    q = bh([out[n]["OOS"]["p_one_sided"] for n in names])
    for n, qq in zip(names, q):
        out[n]["OOS"]["bh_q"] = float(qq)
    res["sleeves"] = out
    survivors = [n for n in names if out[n]["OOS"]["sharpe_ci"][0] > 0 and out[n]["OOS"]["bh_q"] < 0.05]
    res["survivors"] = survivors
    # Robustness battery: run for survivors, and always for the best OOS sleeve (diagnostic only).
    best = max(names, key=lambda n: out[n]["OOS"]["sharpe_excess"])
    res["best_oos_sleeve"] = best
    rob = {}
    for n in sorted(set(survivors) | {best}):
        s = S[n]
        R = {}
        rc, _ = run_sleeve(m, s, exec_at="close")
        R["t1_close_entry"] = summarize(rc, rf, spy, rng, boot=True)
        for cst in (20.0, 30.0):
            rx, _ = run_sleeve(m, s, cost=cst)
            R[f"cost_{int(cst)}bps"] = summarize(rx, rf, spy, rng, boot=False)
        for eb in (50.0, 200.0):
            rx, _ = run_sleeve(m, s, etf_borrow=eb)
            R[f"etf_borrow_{int(eb)}"] = summarize(rx, rf, spy, rng, boot=False)
        if s["family"] == "rev" and s["mode"] == "ls":
            rx, _ = run_sleeve(m, s, cef_borrow=500.0)
            R["cef_borrow_500"] = summarize(rx, rf, spy, rng, boot=False)
        # concentration: attribution over OOS by instrument
        _, info = run_sleeve(m, s, attrib=True)
        # per-CEF attribution needs per-period; recompute OOS attribution by rerunning on OOS slice via weights
        rob[n] = R
    res["robustness"] = rob
    # concentration / sector breakdown handled by exclusion reruns
    conc = {}
    for n in sorted(set(survivors) | {best}):
        s = S[n]
        conc[n] = concentration(m, A, s, rf, spy, rng)
    res["concentration"] = conc
    res["diagnostics_best"] = best_diagnostics(m, A, S[best], rf, spy)
    res["december_events"] = december_events(m, S, rf)
    OUT.write_text(json.dumps(rnd(res), indent=1, default=str))
    print("survivors", survivors, "best", best)
    print("wrote", OUT)


def best_diagnostics(m, A, s, rf, spy):
    """Post-hoc diagnostics (not part of the pre-registered family) for the best OOS sleeve."""
    rng = np.random.default_rng(SEED)
    spy_r = A["SPY"].pct_change(fill_method=None)
    base, info = run_sleeve(m, s)
    oos = base[(base.index >= OOS_START) & (base.index <= OOS_END)]
    lg = np.log1p(oos)
    out = {"turnover_per_year": info["turnover_total"] / (len(base[base.index >= START]) / ANN),
           "oos_log_growth_share_2022": float(lg[lg.index.year == 2022].sum() / lg.sum())}
    ex = oos[oos.index.year != 2022]
    out["oos_sharpe_ex_2022"] = sharpe(ex - rf.reindex(ex.index))
    for lab, kw in (("zero_cost_zero_borrow", dict(cost=0.0, cef_borrow=0.0, etf_borrow=0.0)),
                    ("cost_5bps", dict(cost=5.0))):
        r, _ = run_sleeve(m, s, **kw)
        out[lab] = summarize(r, rf, spy_r, rng, boot=False)
    if s["family"] != "dec":
        ot, ct = exec_frames(m, s["dec"], "close", lag=0)
        r, _ = simulate(m, ot, ct, cost_bps=PRIMARY_COST)
        out["same_close_execution_bounce_exposed"] = summarize(r, rf, spy_r, rng, boot=False)
    if s["family"] == "rev":
        contrib = {}
        for c in CEFS:
            dec = reversal_targets(A.assign(**{c: np.nan}), s["freq"], s["lb"], s["mode"])
            r, _ = run_sleeve(m, {"family": "rev", "mode": s["mode"], "dec": dec})
            o2 = r[(r.index >= OOS_START) & (r.index <= OOS_END)]
            contrib[c] = float(lg.sum() - np.log1p(o2).sum())
        top2 = sorted(contrib, key=contrib.get, reverse=True)[:2]
        dec = reversal_targets(A.assign(**{k: np.nan for k in top2}), s["freq"], s["lb"], s["mode"])
        r, _ = run_sleeve(m, {"family": "rev", "mode": s["mode"], "dec": dec})
        out["drop_top2"] = {"dropped": top2, "stats": summarize(r, rf, spy_r, rng)}
        out["per_cef_contrib_log_oos"] = contrib
    return out


def december_events(m, S, rf):
    """Per-event window returns (entry open -> exit close) and excess over T-bills for every December sleeve."""
    out = {}
    for nm, s in S.items():
        if s["family"] != "dec":
            continue
        r, _ = run_sleeve(m, s)
        ev = []
        for t in s["trades"]:
            seg = r[(r.index >= t["entry"]) & (r.index <= t["exit"])]
            rfs = rf.reindex(seg.index)
            ev.append({"exit_year": t["year"] + 1, "ret": float((1 + seg).prod() - 1),
                       "excess_vs_tbill": float((1 + seg).prod() - (1 + rfs).prod()), "n_selected": len(t["selected"])})
        o = [e["excess_vs_tbill"] for e in ev if e["exit_year"] >= 2021]
        i = [e["excess_vs_tbill"] for e in ev if e["exit_year"] <= 2020]
        out[nm] = {"events": ev, "oos_mean_excess": float(np.mean(o)), "oos_positive": int(sum(x > 0 for x in o)),
                   "oos_n": len(o), "is_mean_excess": float(np.mean(i)), "is_positive": int(sum(x > 0 for x in i)),
                   "is_n": len(i)}
    return out


def oos_attr_by_exclusion(m, A, s, drop, sectors=None):
    """Rebuild sleeve with some CEFs removed from the universe (signals recomputed within remaining names)."""
    if s["family"] == "mr":
        # reuse positions (per-CEF signals independent of other CEFs), zero dropped names
        pos = {c: (p if c not in drop else p & False) for c, p in s["pos"].items()}
        return {"family": "mr", "dec": mr_targets(A, pos, s["mode"], s["spread"])}
    if s["family"] == "dec":
        tr = []
        for t in s["trades"]:
            sel = [c for c in t["selected"] if c not in drop]
            w = pd.Series(0.0, index=CEFS + ETFS)
            if sel:
                for c in sel:
                    w[c] = 1.0 / len(sel)
                if s["mode"] == "hedged":
                    for c in sel:
                        for b in BENCH[SEC_OF[c]]:
                            w[b] -= 1.0 / len(sel) / len(BENCH[SEC_OF[c]])
            tr.append({**t, "selected": sel, "w": w})
        return {"family": "dec", "mode": s["mode"], "trades": tr}
    secs = sectors
    return {"family": "rev", "mode": s["mode"], "dec": reversal_targets(A, s["freq"], s["lb"], s["mode"], secs)}


def concentration(m, A, s, rf, spy, rng):
    base, _ = run_sleeve(m, s)
    oos = base[(base.index >= OOS_START) & (base.index <= OOS_END)]
    out = {"drop_top2": None, "by_sector": {}}
    # contribution of each CEF: rerun excluding each CEF, contribution = base OOS log growth - excluded
    contrib = {}
    if s["family"] != "rev":
        for c in CEFS:
            s2 = oos_attr_by_exclusion(m, A, s, {c})
            r2, _ = run_sleeve(m, s2)
            o2 = r2[(r2.index >= OOS_START) & (r2.index <= OOS_END)]
            contrib[c] = float(np.log1p(oos).sum() - np.log1p(o2).sum())
        top2 = sorted(contrib, key=contrib.get, reverse=True)[:2]
        s2 = oos_attr_by_exclusion(m, A, s, set(top2))
        r2, _ = run_sleeve(m, s2)
        out["drop_top2"] = {"dropped": top2, "contrib_log": {k: contrib[k] for k in top2},
                            **{"stats": summarize(r2, rf, spy, rng)}}
        out["per_cef_contrib_log_oos"] = contrib
    for sec in SECTORS:
        if s["family"] == "rev":
            s2 = oos_attr_by_exclusion(m, A, s, set(), sectors=[sec])
        else:
            s2 = oos_attr_by_exclusion(m, A, s, set(c for c in CEFS if SEC_OF[c] != sec))
        r2, _ = run_sleeve(m, s2)
        out["by_sector"][sec] = summarize(r2, rf, spy, rng, boot=True)
    return out


if __name__ == "__main__":
    main()
