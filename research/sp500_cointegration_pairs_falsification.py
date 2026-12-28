#!/usr/bin/env python3
"""Classic Gatev-Goetzmann-Rouwenhorst distance pairs and Engle-Granger cointegration pairs,
strictly within GICS sectors, on current S&P 500 members. Falsification, 2016-2026, OOS 2021-2026.

$0 offline study. Zero downloads: reuses cached Yahoo daily OHLCV under data/spl106/ and data/spl105/,
SPY and DGS3MO under data/spl117/. Scratch output goes to data/spl131/ (gitignored).

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sp500_cointegration_pairs_falsification.py
"""
from __future__ import annotations

import gzip
import itertools
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "spl131"
OUT.mkdir(parents=True, exist_ok=True)

START = "2015-06-01"
END = "2026-12-24"
IS_END = "2020-12-31"
OOS_START = "2021-01-04"
ANN = 252
FORM = 252
TRADE = 126
N_BOOT = 2000
BLOCK = 20
SEED = 20261228
BETA_LO, BETA_HI = 0.5, 2.0


# ------------------------------------------------------------------ data
def find(name):
    for d in ("spl106", "spl105"):
        f = ROOT / "data" / d / name
        if f.exists() and f.stat().st_size > 500:
            return f
    return None


def load_yahoo(t):
    f = find("yahoo_" + t + ".json")
    if f is not None:
        j = json.loads(f.read_text())
    elif t == "SPY":
        j = json.loads(gzip.open(ROOT / "data" / "spl117" / "yahoo_SPY.json.gz").read())
    else:
        return None
    r = j["chart"].get("result")
    if not r or "timestamp" not in r[0]:
        return None
    d = r[0]
    q = d["indicators"]["quote"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    df = pd.DataFrame({"open": q["open"], "close": q["close"],
                       "adjclose": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx)
    df = df[~df.index.duplicated(keep="last")]
    df = df[(df.index >= START) & (df.index <= END)]
    if t == "DHR":
        # Yahoo records the DHR/Fortive spin-off (2016-07-05) as a 1319:1000 split in adjclose
        # (fake +61% adjusted return while close rose 3.6%). Rescale pre-spin adjusted history.
        d0 = pd.Timestamp("2016-07-05")
        if d0 in df.index:
            i0 = df.index.get_loc(d0)
            if i0 > 0:
                f_pre = df["adjclose"].iloc[i0 - 1] / df["close"].iloc[i0 - 1]
                f_post = df["adjclose"].iloc[i0] / df["close"].iloc[i0]
                df.loc[df.index < d0, "adjclose"] *= f_post / f_pre
    df["adjopen"] = df["open"] * df["adjclose"] / df["close"]
    return df


def load_all():
    uni = json.loads((ROOT / "data" / "spl106" / "universe.json").read_text())
    sector = {u["ticker"].replace(".", "-"): u["sector"] for u in uni}
    spy = load_yahoo("SPY")
    cal = spy.index
    AC, AO, OP, CL = {}, {}, {}, {}
    missing = []
    for t in sector:
        df = load_yahoo(t)
        if df is None:
            missing.append(t)
            continue
        df = df.reindex(cal)
        AC[t], AO[t], OP[t], CL[t] = df["adjclose"], df["adjopen"], df["open"], df["close"]
    tick = list(AC)
    AC, AO = pd.DataFrame(AC), pd.DataFrame(AO)
    tb = pd.read_csv(ROOT / "data" / "spl117" / "DGS3MO.csv.gz", na_values=["."])
    tb.columns = ["date", "rate"]
    tb["date"] = pd.to_datetime(tb["date"])
    tb = tb.set_index("date")["rate"].astype(float).sort_index() / 100.0
    rf = tb.reindex(cal.union(tb.index)).ffill().reindex(cal).shift(1).bfill() / ANN
    audit = {
        "n_universe": len(uni), "n_with_prices": len(tick), "missing": missing,
        "calendar_first": str(cal[0].date()), "calendar_last": str(cal[-1].date()), "calendar_days": len(cal),
        "sectors": pd.Series([sector[t] for t in tick]).value_counts().to_dict(),
    }
    holes = 0
    for t in tick:
        s = AC[t]
        fv = s.first_valid_index()
        holes += int(s.loc[fv:].isna().sum()) + int(AO[t].loc[fv:].isna().sum())
    audit["internal_holes_close_or_open"] = holes
    fac = AC / pd.DataFrame(CL)
    audit["adj_factor_outside_(0,1]"] = int(((fac <= 0) | (fac > 1.0001)).sum().sum())
    # adjusted-open continuity across corporate actions where raw close jumps
    checks = {}
    for t, d in (("KDP", "2018-07-10"), ("GEN", "2020-02-03"), ("DHR", "2016-07-05")):
        if t in AC:
            i = cal.get_loc(pd.Timestamp(d))
            checks[t + " " + d] = {
                "raw_close_prev": float(pd.DataFrame(CL)[t].iloc[i - 1]), "raw_close": float(pd.DataFrame(CL)[t].iloc[i]),
                "adjclose_prev": float(AC[t].iloc[i - 1]), "adjopen": float(AO[t].iloc[i]), "adjclose": float(AC[t].iloc[i]),
            }
    audit["adjopen_corporate_action_checks"] = checks
    rr = AC.pct_change(fill_method=None)
    audit["abs_adj_return_gt_50pct"] = [(t, str(d.date()), round(float(v), 3)) for t in tick for d, v in rr[t][rr[t].abs() > 0.5].items()]
    return tick, sector, cal, AC, AO, spy, rf, audit


# ------------------------------------------------------------------ pair selection
def adf1_t(E):
    """ADF(1) t-stat of rho in delta e_t = rho e_{t-1} + gamma delta e_{t-1} + u_t (no constant), columns = series."""
    de = np.diff(E, axis=0)            # de[k] = e[k+1]-e[k]
    y = de[1:]                         # delta e_t, t = 2..T-1
    x1 = E[1:-1]                       # e_{t-1}
    x2 = de[:-1]                       # delta e_{t-1}
    s11 = (x1 * x1).sum(0); s12 = (x1 * x2).sum(0); s22 = (x2 * x2).sum(0)
    s1y = (x1 * y).sum(0); s2y = (x2 * y).sum(0); syy = (y * y).sum(0)
    det = s11 * s22 - s12 ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = (s22 * s1y - s12 * s2y) / det
        gam = (s11 * s2y - s12 * s1y) / det
        rss = syy - rho * s1y - gam * s2y
        n = y.shape[0]
        sig2 = rss / (n - 2)
        var_rho = sig2 * s22 / det
        t = rho / np.sqrt(var_rho)
    t[~np.isfinite(t)] = np.inf
    return t


def ols_pair(Y, X):
    """regress each column Y on column X with intercept. returns alpha, beta, resid."""
    xm = X.mean(); ym = Y.mean(0)
    xc = X - xm; yc = Y - ym
    beta = (yc * xc[:, None]).sum(0) / (xc * xc).sum()
    alpha = ym - beta * xm
    resid = Y - alpha[None, :] - X[:, None] * beta[None, :]
    return alpha, beta, resid


class Selector:
    def __init__(self, tick, sector, AC):
        self.tick = tick
        self.N = len(tick)
        self.sec = np.array([sector[t] for t in tick])
        self.logc = np.log(AC.values)
        self.ac = AC.values
        self.cache = {}

    def candidates(self, f0, f1):
        """All same-sector pairs with complete formation data. Returns dict of arrays."""
        key = (f0, f1)
        if key in self.cache:
            return self.cache[key]
        L = self.logc[f0:f1 + 1]
        P = self.ac[f0:f1 + 1]
        ok = np.isfinite(L).all(0) & np.isfinite(P).all(0) & (P > 0).all(0)
        I, J = [], []
        for s in pd.unique(self.sec):
            cols = np.where(ok & (self.sec == s))[0]
            for a, b in itertools.combinations(cols, 2):
                I.append(a); J.append(b)
        I = np.array(I); J = np.array(J)
        # GGR distance: normalized total-return index = 1 at formation start
        norm = P / P[0]
        ssd = ((norm[:, I] - norm[:, J]) ** 2).sum(0)
        corr = np.array([np.corrcoef(np.diff(L[:, a]), np.diff(L[:, b]))[0, 1] for a, b in zip(I, J)])
        # Engle-Granger both directions
        best_t = np.full(len(I), np.inf); dep = np.zeros(len(I), int)
        alpha = np.zeros(len(I)); beta = np.zeros(len(I))
        for direction in (0, 1):
            # direction 0: regress I on J (dep=I, indep=J); direction 1: regress J on I
            al = np.zeros(len(I)); be = np.zeros(len(I)); tt = np.full(len(I), np.inf)
            for x_col in np.unique(J if direction == 0 else I):
                if direction == 0:
                    m = J == x_col; ys = I[m]
                else:
                    m = I == x_col; ys = J[m]
                a_, b_, res = ols_pair(L[:, ys], L[:, x_col])
                t_ = adf1_t(res)
                bad = (b_ < BETA_LO) | (b_ > BETA_HI)
                t_[bad] = np.inf
                al[m] = a_; be[m] = b_; tt[m] = t_
            upd = tt < best_t
            best_t[upd] = tt[upd]; dep[upd] = direction; alpha[upd] = al[upd]; beta[upd] = be[upd]
        out = dict(I=I, J=J, ssd=ssd, corr=corr, eg_t=best_t, eg_dep=dep, eg_alpha=alpha, eg_beta=beta, n_eligible=int(ok.sum()))
        self.cache[key] = out
        return out


def select(c, method, K, disjoint=False):
    I, J = c["I"], c["J"]
    if method == "ggr":
        order = np.argsort(c["ssd"], kind="stable")
    else:
        order = np.argsort(c["eg_t"], kind="stable")
        order = order[np.isfinite(c["eg_t"][order])]
    picks = []
    used = set()
    for k in order:
        if disjoint and (I[k] in used or J[k] in used):
            continue
        picks.append(k)
        used.add(I[k]); used.add(J[k])
        if len(picks) >= K:
            break
    return np.array(picks, int)


# ------------------------------------------------------------------ trading simulation
def simulate_pair(a, b, method, dep, alpha, beta, f0, f1, t0, t1, LC, PX, zmode, entry, maxhold, stop,
                  cost, borrow, rf, lag_extra=0):
    """Simulate one pair over trading window [t0, t1] (close indices). Execution at bar e = signal close + 1 (+lag_extra).
    PX is the execution price matrix (adjusted open, or adjusted close for the delayed-close robustness).
    Returns per-interval arrays indexed by interval start bar e (holding PX[e] -> PX[e+1])."""
    T = LC.shape[0]
    last_exec = min(t1 + 1 + lag_extra, T - 1)   # forced liquidation bar
    # spread on closes
    if method == "ggr":
        s_all = np.exp(LC[:, a] - LC[f0, a]) - np.exp(LC[:, b] - LC[f0, b])
        wa_long_spread = None
    else:
        if dep == 0:   # a dependent
            s_all = LC[:, a] - alpha - beta * LC[:, b]
        else:
            s_all = LC[:, b] - alpha - beta * LC[:, a]
    if zmode == "form":
        sf = s_all[f0:f1 + 1]
        mu_c, sd_c = sf.mean(), sf.std(ddof=1)
    # weights: spread long => long dependent, short independent
    if method == "ggr":
        w_dep, w_ind = 0.5, 0.5
    else:
        w_dep, w_ind = 1.0 / (1.0 + beta), beta / (1.0 + beta)
    if method == "ggr" or dep == 0:
        wA_when_long_spread, wB_when_long_spread = w_dep, -w_ind
    else:
        wA_when_long_spread, wB_when_long_spread = -w_ind, w_dep

    n_int = last_exec - t0  # intervals e = t0 .. last_exec-1
    ret_tr = np.zeros(n_int); cash_fr = np.ones(n_int); short_fr = np.zeros(n_int)
    gross_fr = np.zeros(n_int); turn_fr = np.zeros(n_int)
    active = np.zeros(n_int, bool)
    cash = 1.0; sha = 0.0; shb = 0.0; pos = 0; held = 0; blocked = False
    pending = None  # target position for next execution
    # signal at the close of the last formation day (t0-1) can open at the first trading bar
    if lag_extra == 0:
        s = s_all[t0 - 1]
        if zmode == "form":
            mu, sd = mu_c, sd_c
        else:
            w = s_all[t0 - 60:t0]
            mu, sd = w.mean(), w.std(ddof=1)
        if np.isfinite(s) and np.isfinite(sd) and sd > 0:
            z = (s - mu) / sd
            if abs(z) > entry:
                pending = -1 if z > 0 else 1
    trades = 0
    trade_pnl = []
    eq_at_entry = None
    first_signal = t0 - 1
    last_signal = t1 - 1
    for e in range(t0, last_exec + 1):
        sig = e - 1 - lag_extra   # close that generated the order executed at bar e
        traded = 0.0
        # ---- execute pending order at bar e
        if e == last_exec:
            target = 0
        elif pending is not None:
            target = pending
        else:
            target = pos
        pending = None
        pa, pb = PX[e, a], PX[e, b]
        if target != pos:
            if pos != 0:
                proceeds = sha * pa + shb * pb
                traded += abs(sha * pa) + abs(shb * pb)
                cash += proceeds
                sha = shb = 0.0
                pos = 0
            if target != 0 and e < last_exec:
                eq = cash
                sgn = 1 if target > 0 else -1
                da = sgn * wA_when_long_spread * eq
                db = sgn * wB_when_long_spread * eq
                traded += abs(da) + abs(db)
                sha = da / pa; shb = db / pb
                cash -= da + db
                pos = target
                held = 0
                trades += 1
                eq_at_entry = eq
        if traded > 0:
            c_cost = cost * traded
            cash -= c_cost
        if e == last_exec:
            if eq_at_entry is not None:
                trade_pnl.append(cash - eq_at_entry); eq_at_entry = None
            break
        eq_start = cash + sha * pa + shb * pb
        short_mv = (abs(sha * pa) if sha < 0 else 0.0) + (abs(shb * pb) if shb < 0 else 0.0)
        k = e - t0
        # borrow accrual over the interval
        bcost = borrow / ANN * short_mv
        cash -= bcost
        pa1, pb1 = PX[e + 1, a], PX[e + 1, b]
        eq_end = cash + sha * pa1 + shb * pb1
        ret_tr[k] = eq_end / eq_start - 1.0
        cash_fr[k] = cash / eq_start + bcost / eq_start  # cash before borrow deduction
        short_fr[k] = short_mv / eq_start
        gross_fr[k] = (abs(sha * pa) + abs(shb * pb)) / eq_start
        turn_fr[k] = traded / eq_start
        active[k] = pos != 0
        # ---- observe close of bar e (signal time), decide order for next execution
        if pos != 0:
            held += 1
        c = e  # close index observed now
        if c < first_signal or c > t1:
            continue
        s = s_all[c]
        if zmode == "form":
            mu, sd = mu_c, sd_c
        else:
            w = s_all[c - 59:c + 1]
            mu, sd = w.mean(), w.std(ddof=1)
        if not np.isfinite(s) or not np.isfinite(sd) or sd <= 0:
            continue
        z = (s - mu) / sd
        if pos != 0:
            exit_ = False
            if pos > 0 and z >= 0:
                exit_ = True
            if pos < 0 and z <= 0:
                exit_ = True
            if held >= maxhold:
                exit_ = True
            if stop and abs(z) > 4.0:
                exit_ = True
                blocked = True
            if c >= last_signal:
                exit_ = True
            if exit_:
                pending = 0
                if eq_at_entry is not None:
                    trade_pnl.append(eq_end - eq_at_entry); eq_at_entry = None
        else:
            if blocked and abs(z) < entry:
                blocked = False
            if c <= last_signal and not blocked and abs(z) > entry:
                pending = -1 if z > 0 else 1   # z>0: spread rich -> short spread
    return dict(ret_tr=ret_tr, cash_fr=cash_fr, short_fr=short_fr, gross_fr=gross_fr, turn_fr=turn_fr,
                active=active, e0=t0, trades=trades, trade_pnl=trade_pnl)


# ------------------------------------------------------------------ statistics
def sharpe(x):
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(ANN)) if sd > 0 else float("nan")


def perf(r, rf, spy_r):
    n = len(r)
    if n < 20:
        return {}
    ex = r - rf
    eq = np.cumprod(1 + r)
    dd = eq / np.maximum.accumulate(eq) - 1
    return dict(cagr=float(eq[-1] ** (ANN / n) - 1), vol=float(r.std(ddof=1) * math.sqrt(ANN)),
                sharpe_ex=sharpe(ex), maxdd=float(dd.min()), total=float(eq[-1] - 1),
                corr_spy=float(np.corrcoef(r, spy_r)[0, 1]) if np.std(spy_r) > 0 else float("nan"), n=int(n))


def block_boot(ex, rng):
    n = len(ex)
    nb = math.ceil(n / BLOCK)
    starts = rng.integers(0, n, size=(N_BOOT, nb))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]) % n
    idx = idx.reshape(N_BOOT, -1)[:, :n]
    samp = ex[idx]
    m = samp.mean(1); sd = samp.std(1, ddof=1)
    sh = m / sd * math.sqrt(ANN)
    lo, hi = np.percentile(sh, [2.5, 97.5])
    p = float((1 + np.sum(m <= 0)) / (N_BOOT + 1))
    return float(lo), float(hi), p


def bh(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m)
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * m / rank)
        q[i] = prev
    return q


# ------------------------------------------------------------------ main
def main():
    t_start = time.time()
    tick, sector, cal, AC, AO, spy, rf_s, audit = load_all()
    T = len(cal)
    LC = np.log(AC.values)
    AOv = AO.values
    ACv = AC.values
    rf = rf_s.values
    spy_ao = spy["adjopen"].values
    spy_ac = spy["adjclose"].values
    sel = Selector(tick, sector, AC)

    first = FORM  # first trading start index with a full 252d formation window
    cohorts = {}
    for step in (126, 63):
        lst = []
        s = first
        while s < T - 1:
            lst.append((s, min(s + TRADE - 1, T - 1)))
            s += step
        cohorts[step] = lst
    audit["first_trading_day"] = str(cal[first].date())
    audit["cohorts"] = {str(k): [(str(cal[a].date()), str(cal[b].date())) for a, b in v] for k, v in cohorts.items()}

    methods = [("ggr", 20, False, "GGR20"), ("ggr", 50, False, "GGR50"), ("ggr", 50, True, "GGR50disjoint"),
               ("eg", 20, False, "EG20"), ("eg", 50, False, "EG50")]
    selections = {}
    sel_stats = {}
    for step in (126, 63):
        for ci, (t0, t1) in enumerate(cohorts[step]):
            c = sel.candidates(t0 - FORM, t0 - 1)
            # require trading-window prices too (current members: checked)
            for m, K, dj, name in methods:
                selections[(step, ci, name)] = select(c, m, K, dj)
            sel_stats[(step, ci)] = dict(n_pairs=len(c["I"]), n_eligible=c["n_eligible"],
                                         eg_pass=int(np.isfinite(c["eg_t"]).sum()),
                                         corr_top50=float(np.median(c["corr"][np.argsort(c["ssd"])[:50]])))
    print("selection done", round(time.time() - t_start, 1), "s", flush=True)

    sleeves = []
    for step in (126, 63):
        for _, _, _, name in methods:
            for zmode in ("form", "roll60"):
                for entry in (2.0, 1.5):
                    for mh in (20, 40):
                        for stop in (False, True):
                            sleeves.append(dict(step=step, sel=name, z=zmode, entry=entry, maxhold=mh, stop=stop))
    print("sleeves", len(sleeves), flush=True)

    sim_cache = {}

    def run_sleeve(sl, cost, borrow, lag_extra=0, px="open", drop_pairs=frozenset()):
        PX = AOv if px == "open" else ACv
        step = sl["step"]
        # per calendar interval e (holding from bar e to e+1): accumulate slot returns
        acc = {k: np.zeros(T) for k in ("inst", "retl", "gross", "turn", "act", "cnt", "fi_inst", "fi_retl", "fi_cnt")}
        pair_contrib = {}
        trades = 0
        trade_pnls = []
        name = sl["sel"]
        m = "ggr" if name.startswith("GGR") else "eg"
        for ci, (t0, t1) in enumerate(cohorts[step]):
            c = sel.candidates(t0 - FORM, t0 - 1)
            picks = selections[(step, ci, name)]
            for k in picks:
                a, b = int(c["I"][k]), int(c["J"][k])
                pid = (tick[a], tick[b])
                if pid in drop_pairs:
                    continue
                key = (a, b, m, int(c["eg_dep"][k]), step, ci, sl["z"], sl["entry"], sl["maxhold"], sl["stop"],
                       cost, borrow, lag_extra, px)
                if key not in sim_cache:
                    sim_cache[key] = simulate_pair(a, b, m, int(c["eg_dep"][k]), float(c["eg_alpha"][k]),
                                                   float(c["eg_beta"][k]), t0 - FORM, t0 - 1, t0, t1, LC, PX,
                                                   sl["z"], sl["entry"], sl["maxhold"], sl["stop"], cost, borrow, rf,
                                                   lag_extra)
                r = sim_cache[key]
                e0 = r["e0"]
                n = len(r["ret_tr"])
                es = np.arange(e0, e0 + n)
                # interval e runs from bar e to bar e+1; rf for that interval ~ rf at e+1 (prior close known)
                rfi = rf[np.minimum(es + 1, T - 1)]
                inst = r["ret_tr"] + rfi * r["cash_fr"]
                retl = r["ret_tr"] + rfi * (r["cash_fr"] - r["short_fr"])
                acc["inst"][es] += inst
                acc["retl"][es] += retl
                acc["gross"][es] += r["gross_fr"]
                acc["turn"][es] += r["turn_fr"]
                acc["act"][es] += r["active"]
                acc["cnt"][es] += 1
                acc["fi_inst"][es] += np.where(r["active"], inst, 0)
                acc["fi_retl"][es] += np.where(r["active"], retl, 0)
                acc["fi_cnt"][es] += r["active"]
                trades += r["trades"]
                contrib = float(np.sum(inst - rfi))
                pair_contrib[pid] = pair_contrib.get(pid, 0.0) + contrib
                for p in r["trade_pnl"]:
                    trade_pnls.append((es[0], p))
        return acc, pair_contrib, trades, trade_pnls

    def series_from(acc, case="inst", basis="committed"):
        cnt = acc["cnt"]
        live = cnt > 0
        # interval e -> return realized at e+1; date it by e+1
        idx = np.arange(T - 1)
        rfi_next = rf[idx + 1]
        if basis == "committed":
            r = np.where(live[idx], acc[case][idx] / np.maximum(cnt[idx], 1), rfi_next)
        else:
            fc = acc["fi_cnt"]
            r = np.where(fc[idx] > 0, acc["fi_" + case][idx] / np.maximum(fc[idx], 1), rfi_next)
        dates = cal[idx + 1]
        util = np.where(live[idx], acc["gross"][idx] / np.maximum(cnt[idx], 1), 0)
        act = np.where(live[idx], acc["act"][idx] / np.maximum(cnt[idx], 1), 0)
        turn = np.where(live[idx], acc["turn"][idx] / np.maximum(cnt[idx], 1), 0)
        slots = cnt[idx]
        return pd.Series(r, index=dates), pd.Series(rfi_next, index=dates), util, act, turn, slots

    spy_oo = pd.Series(spy_ao, index=cal).pct_change(fill_method=None).iloc[1:]
    spy_cc = pd.Series(spy_ac, index=cal).pct_change(fill_method=None).iloc[1:]

    results = []
    store = {}
    rng = np.random.default_rng(SEED)
    for si, sl in enumerate(sleeves):
        row = dict(sl)
        label = f"{sl['sel']}|step{sl['step']}|{sl['z']}|z{sl['entry']}|h{sl['maxhold']}|{'stop' if sl['stop'] else 'nostop'}"
        row["label"] = label
        for cost, borrow, tag in ((0.0005, 0.005, "base"), (0.0010, 0.010, "stress")):
            acc, pc, trades, tp = run_sleeve(sl, cost, borrow)
            for case in ("inst", "retl"):
                for basis in ("committed", "full"):
                    r, rfs, util, act, turn, slots = series_from(acc, case, basis)
                    for per, lo, hi in (("IS", None, IS_END), ("OOS", OOS_START, END)):
                        m = (r.index >= (lo or "1900")) & (r.index <= hi)
                        if per == "IS":
                            m &= r.index >= cal[first]
                        sp = (spy_cc if False else spy_oo)[m].values
                        st = perf(r[m].values, rfs[m].values, sp)
                        pre = f"{tag}_{case}_{basis}_{per}_"
                        for kk, vv in st.items():
                            row[pre + kk] = vv
                        if tag == "base" and basis == "committed" and per == "OOS":
                            ex = r[m].values - rfs[m].values
                            lo_, hi_, p_ = block_boot(ex, rng)
                            row[pre + "ci_lo"] = lo_; row[pre + "ci_hi"] = hi_; row[pre + "p"] = p_
                        if tag == "base" and case == "inst" and basis == "committed":
                            row[pre + "util"] = float(np.mean(util[m]))
                            row[pre + "avg_active_slots_frac"] = float(np.mean(act[m]))
                            row[pre + "avg_slots"] = float(np.mean(slots[m]))
                            row[pre + "turnover_ann"] = float(np.sum(turn[m]) / len(turn[m]) * ANN)
                            if per == "OOS":
                                yrs = {}
                                for y in range(2021, 2027):
                                    mm = m & (r.index.year == y)
                                    yrs[str(y)] = float(np.prod(1 + r[mm].values) - 1)
                                row["oos_years"] = yrs
                                row["oos_trades"] = trades
            if tag == "base":
                store[label] = (acc, pc)
        results.append(row)
        if si % 10 == 0:
            print("sleeve", si, label, round(time.time() - t_start, 1), "s", flush=True)

    df = pd.DataFrame(results)
    for case in ("inst", "retl"):
        df[f"q_{case}"] = bh(df[f"base_{case}_committed_OOS_p"].values)
    df["pass_inst"] = (df["base_inst_committed_OOS_ci_lo"] > 0) & (df["q_inst"] < 0.05)
    df["pass_retl"] = (df["base_retl_committed_OOS_ci_lo"] > 0) & (df["q_retl"] < 0.05)

    # robustness for passing sleeves, plus the best OOS institutional sleeve regardless
    robust = {}
    cand = list(df.index[df["pass_inst"] | df["pass_retl"]])
    best = int(df["base_inst_committed_OOS_sharpe_ex"].idxmax())
    if best not in cand:
        cand.append(best)
    for i in cand:
        sl = sleeves[i]
        label = df.at[i, "label"]
        out = {}
        acc, pc, _, _ = run_sleeve(sl, 0.0005, 0.005, lag_extra=0, px="close")
        r, rfs, *_ = series_from(acc, "inst")
        m = (r.index >= OOS_START) & (r.index <= END)
        out["delay_close_inst_oos"] = perf(r[m].values, rfs[m].values, spy_cc[m].values)
        r, rfs, *_ = series_from(acc, "retl")
        out["delay_close_retl_oos"] = perf(r[m].values, rfs[m].values, spy_cc[m].values)
        acc, pc, _, _ = run_sleeve(sl, 0.0010, 0.005)
        r, rfs, *_ = series_from(acc, "retl")
        out["stress10_retl_oos"] = perf(r[m].values, rfs[m].values, spy_oo[m].values)
        _, pc = store[label]
        top3 = frozenset(sorted(pc, key=pc.get, reverse=True)[:3])
        acc, _, _, _ = run_sleeve(sl, 0.0005, 0.005, drop_pairs=frozenset(top3))
        r, rfs, *_ = series_from(acc, "inst")
        out["drop_top3_inst_oos"] = perf(r[m].values, rfs[m].values, spy_oo[m].values)
        out["top3_pairs"] = [list(p) + [pc[p]] for p in top3]
        srt = sorted(pc.items(), key=lambda kv: kv[1], reverse=True)
        tot = sum(v for _, v in srt)
        out["top3_share_of_net_excess"] = float(sum(v for _, v in srt[:3]) / tot) if tot != 0 else None
        out["n_distinct_pairs"] = len(pc)
        robust[label] = out

    # selection diagnostics
    diag = {}
    for step in (126, 63):
        vals = [sel_stats[(step, ci)] for ci in range(len(cohorts[step]))]
        diag[str(step)] = dict(n_cohorts=len(vals),
                               median_pairs=float(np.median([v["n_pairs"] for v in vals])),
                               median_eligible=float(np.median([v["n_eligible"] for v in vals])),
                               median_eg_beta_pass=float(np.median([v["eg_pass"] for v in vals])),
                               median_corr_top50_ssd=float(np.median([v["corr_top50"] for v in vals])))
    # overlap of GGR and EG selections
    ov = []
    for step in (126,):
        for ci in range(len(cohorts[step])):
            c = sel.candidates(cohorts[step][ci][0] - FORM, cohorts[step][ci][0] - 1)
            g = set(selections[(step, ci, "GGR20")].tolist()); e = set(selections[(step, ci, "EG20")].tolist())
            ov.append(len(g & e))
    diag["overlap_ggr20_eg20_step126"] = ov

    out = dict(audit=audit, diag=diag, robust=robust, runtime_s=time.time() - t_start)
    df.to_json(OUT / "results_sleeves.json", orient="records", indent=1)
    (OUT / "results_meta.json").write_text(json.dumps(out, indent=1, default=str))
    print("done", round(time.time() - t_start, 1), "s")
    cols = ["label", "base_inst_committed_IS_sharpe_ex", "base_inst_committed_OOS_sharpe_ex", "base_inst_committed_OOS_ci_lo",
            "base_inst_committed_OOS_cagr", "q_inst", "base_retl_committed_OOS_sharpe_ex", "q_retl"]
    print(df.sort_values("base_inst_committed_OOS_sharpe_ex", ascending=False)[cols].head(25).to_string())
    print("pass inst", int(df.pass_inst.sum()), "pass retl", int(df.pass_retl.sum()))


if __name__ == "__main__":
    main()

