#!/usr/bin/env python3
"""Falsify leveraged & inverse ETF volatility-decay pairs: simultaneously short the Bull AND the Bear
leveraged ETF (50% short bull + 50% short bear = 100% gross short notional per $1 equity).

Universe: TQQQ/SQQQ, UPRO/SPXU, TNA/TZA, SOXL/SOXS, LABU/LABD, FAS/FAZ, TMF/TMV (3x), BOIL/KOLD (2x).
Real Yahoo daily adjclose total returns (split- and distribution-adjusted; audited below).
Sample 2012-01-03..2026-12-24, in-sample inception-2020, held-out OOS 2021-01-04..2026-12-24.

Accounting (per $1 equity, daily, ACT/365 calendar-day accrual, DGS3MO known at prior close):
  pnl      = sum_i h_i * r_i                       (h_i < 0 for shorts)
  Case A (institutional / full short-proceeds rebate): equity AND short proceeds earn DGS3MO
           total = pnl + rf*(1 + S) - S*borrow - cost ;  excess = pnl + rf*S - S*borrow - cost
  Case B (small US retail, 0% on short proceeds): short proceeds earn nothing
           total = pnl + rf*1     - S*borrow - cost ;  excess = pnl       - S*borrow - cost
  S = short notional / equity at the start of the day.  Sharpe = excess over DGS3MO.
  (Note: the brief's Case A formula omits the +rf*S credit that "short proceeds earn DGS3MO" implies;
   that formula is exactly Case B here. Both are reported.)

$0 offline study. Yahoo chart JSONs cached in data/spl129 (gitignored); SPY and DGS3MO reused from data/spl117.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/leveraged_etf_vol_decay_falsification.py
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
D = ROOT / "data" / "spl129"
OUT = D / "results.json"
ANN = 252
SEED = 20261228
N_BOOT = 2000
BLOCK = 20
START = pd.Timestamp("2012-01-03")
IS_END = pd.Timestamp("2020-12-31")
OOS_START = pd.Timestamp("2021-01-04")
OOS_END = pd.Timestamp("2026-12-24")

PAIRS = [("TQQQ", "SQQQ"), ("UPRO", "SPXU"), ("TNA", "TZA"), ("SOXL", "SOXS"),
         ("LABU", "LABD"), ("FAS", "FAZ"), ("TMF", "TMV"), ("BOIL", "KOLD")]
EQUITY6 = PAIRS[:6]
ALL = [t for p in PAIRS for t in p]
BORROWS = [100, 200, 400, 600, 1000]
PRIMARY_BORROW = 200
COST_BPS = 5.0
DRIFT = 0.10
DRIFT_MODE = "literal"  # "literal": |w_bull - w_bear| > 0.10 ; "relative": |w_bull - w_bear| / (|w_bull| + |w_bear|) > 0.10


# ------------------------------------------------------------------ data
def yahoo(path):
    d = json.loads(gzip.open(path).read())["chart"]["result"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    q = d["indicators"]["quote"][0]
    a = pd.Series(d["indicators"]["adjclose"][0]["adjclose"], index=idx, dtype=float)
    c = pd.Series(q["close"], index=idx, dtype=float)
    o = pd.Series(q["open"], index=idx, dtype=float)
    ev = d.get("events", {})
    meta = {
        "first": str(idx[0].date()), "last": str(idx[-1].date()), "rows": int(len(idx)),
        "splits": [(str(pd.to_datetime(v["date"], unit="s").date()), f"{v['numerator']:g}:{v['denominator']:g}")
                   for v in ev.get("splits", {}).values()],
        "n_dividends": len(ev.get("dividends", {})),
    }
    dup = idx.duplicated(keep="last")
    a, c, o = a[~dup], c[~dup], o[~dup]
    oadj = o * (a / c)  # dividend-adjust opens with the same-day adjclose/close factor
    return a, c, oadj, meta


def load_prices():
    A, C, O, meta = {}, {}, {}, {}
    for t in ALL:
        A[t], C[t], O[t], meta[t] = yahoo(D / f"yahoo_{t}.json.gz")
    spy, _, _, meta["SPY"] = yahoo(ROOT / "data" / "spl117" / "yahoo_SPY.json.gz")
    cal = spy.dropna().index
    cal = cal[(cal >= pd.Timestamp("2011-06-01")) & (cal <= OOS_END)]
    P = pd.DataFrame(A).reindex(cal)
    OP = pd.DataFrame(O).reindex(cal)
    audit = {"meta": meta, "missing_after_inception": {}, "split_day_adj_returns": {}, "reversal_flags_not_modified": []}
    for t in ALL:
        s = P[t].dropna()
        audit["missing_after_inception"][t] = int(len(cal[cal >= s.index[0]].difference(s.index)))
        rows = []
        for dt, ratio in meta[t]["splits"]:
            ts = pd.Timestamp(dt)
            if ts in s.index and s.index.get_loc(ts) > 0:
                i = s.index.get_loc(ts)
                rows.append((dt, ratio, round(float(s.iloc[i] / s.iloc[i - 1] - 1), 4)))
        audit["split_day_adj_returns"][t] = rows
    # isolated bad prints: |move| > 25% fully reversed next day back to the prior level
    for t in ALL:
        s = P[t]
        r = s.pct_change(fill_method=None)
        nxt = r.shift(-1)
        bad = (r.abs() > 0.25) & (np.sign(nxt) == -np.sign(r)) & (nxt.abs() > 0.20) & ((s.shift(-1) / s.shift(1) - 1).abs() < 0.10)
        for dt in s.index[bad.fillna(False)]:
            audit["reversal_flags_not_modified"].append({"ticker": t, "date": str(dt.date())})
    R = P.pct_change(fill_method=None)
    audit["moves_gt_40pct"] = {t: [(str(k.date()), round(float(v), 3)) for k, v in R[t][R[t].abs() > 0.40].items()]
                              for t in ALL if (R[t].abs() > 0.40).any()}
    # pair decay diagnostic: cumulative adjclose total return of each leg since 2012 (or inception)
    dec = {}
    for b, s_ in PAIRS:
        x = P[[b, s_]].dropna()
        x = x[x.index >= START]
        yrs = len(x) / ANN
        dec[f"{b}/{s_}"] = {"start": str(x.index[0].date()),
                           b: float((x[b].iloc[-1] / x[b].iloc[0]) ** (1 / yrs) - 1),
                           s_: float((x[s_].iloc[-1] / x[s_].iloc[0]) ** (1 / yrs) - 1),
                           "half_sum_daily_pair_short_ann": float((-0.5 * x[b].pct_change() - 0.5 * x[s_].pct_change()).mean() * ANN)}
    audit["leg_cagr_since_2012_or_inception"] = dec
    return P, OP, spy.reindex(cal), audit


def load_rf(cal):
    x = pd.read_csv(ROOT / "data" / "spl117" / "DGS3MO.csv.gz", na_values=["."], index_col=0, parse_dates=True).iloc[:, 0]
    x = x.astype(float).sort_index()
    y = x.reindex(x.index.union(cal)).ffill().reindex(cal) / 100.0
    dt = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0)
    ylag = y.shift(1).fillna(y.iloc[0])
    return ylag * dt / 365.0, dt / 365.0, y


def period_end_mask(index, freq):
    s = pd.Series(np.arange(len(index)), index=index)
    key = index.to_period("M") if freq == "M" else index.to_period("W-FRI")
    last = s.groupby(key).transform("max")
    return (s == last).values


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


def maxdd(r):
    eq = (1 + pd.Series(r).dropna()).cumprod()
    return float((eq / eq.cummax() - 1).min())


def worst(r, k):
    eq = (1 + pd.Series(r).dropna()).cumprod()
    if k == 1:
        return float(pd.Series(r).min())
    return float((eq / eq.shift(k) - 1).min())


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


# ------------------------------------------------------------------ simulation
def simulate(P, pairs, schedule, alloc, rf, dtf, cost_bps=COST_BPS, borrow_bp=PRIMARY_BORROW,
             OP=None, execution="close", vol=None):
    """pairs: list of (bull, bear). schedule: 'D','W','M','drift'. alloc: 'EW' or 'IV' (inverse trailing 60d vol of
    the pair's own -0.5/-0.5 short return, causal).
    execution 'close': decide and trade at close t, hold over t->t+1.
    execution 'open': decide at close t, trade at open t+1 (old holdings earn close t->open t+1, new holdings open->close t+1).
    Returns dict with gross pnl, short-notional accrual, cost, turnover, margin ratio series (Case A equity / short MV)."""
    idx = P.index
    cols = [t for p in pairs for t in p]
    k = len(cols)
    Rv = P[cols].pct_change(fill_method=None).values
    if OP is not None:
        ONv = (OP[cols] / P[cols].shift(1)).values - 1.0  # close t-1 -> open t
        IDv = (P[cols] / OP[cols]).values - 1.0  # open t -> close t
    n = len(idx)
    rebW = period_end_mask(idx, "W")
    rebM = period_end_mask(idx, "M")
    pr = {"D": np.ones(n, bool), "W": rebW, "M": rebM, "drift": np.zeros(n, bool)}[schedule]
    volv = vol[cols].values if vol is not None else None
    avail = P[cols].notna().values

    def targets(t):
        ok = [j for j, (b, s) in enumerate(pairs) if avail[t, 2 * j] and avail[t, 2 * j + 1]]
        if not ok:
            return None
        if alloc == "IV":
            vs = []
            for j in ok:
                vb, vs_ = volv[t, 2 * j], volv[t, 2 * j + 1]
                if np.isnan(vb) or np.isnan(vs_):
                    return None
                vs.append(0.5 * (vb + vs_))
            w = 1.0 / np.asarray(vs)
            w = w / w.sum()
        else:
            w = np.full(len(ok), 1.0 / len(ok))
        tgt = np.zeros(k)
        for j, wj in zip(ok, w):
            tgt[2 * j] = -0.5 * wj
            tgt[2 * j + 1] = -0.5 * wj
        return tgt

    h = np.zeros(k)  # signed dollar holdings per $1 equity
    started = False
    pend = None  # target decided at prior close, to execute at today's open
    out_pnl = np.zeros(n)
    out_short = np.zeros(n)  # short notional * day-fraction (ACT/365)
    out_cost = np.zeros(n)
    out_turn = np.zeros(n)
    live = np.zeros(n, bool)
    minratio = np.full(n, np.nan)
    eqA = 1.0
    npair_hist = []
    for t in range(n - 1):
        # ---- close t decision
        do = False
        tgt = None
        if schedule == "drift":
            if not started:
                do = True
            else:
                for j in range(len(pairs)):
                    a_, b_ = abs(h[2 * j]), abs(h[2 * j + 1])
                    if ((abs(a_ - b_) > DRIFT) if DRIFT_MODE == "literal" else (a_ + b_ > 0 and abs(a_ - b_) / (a_ + b_) > DRIFT)):  # literal pre-registered rule |w_bull - w_bear| > 0.10
                        do = True
                        break
                # a newly listed pair should be added at the next drift check only if triggered; also add when a pair becomes available
                cur = targets(t)
                if cur is not None and started:
                    newlegs = (cur != 0) & (h == 0)
                    if newlegs.any() and pr_week_end(rebW, t):
                        do = True
        else:
            do = bool(pr[t])
        if do:
            tgt = targets(t)
            if tgt is None:
                do = False
        cost_today = 0.0
        if do and execution == "close":
            traded = np.abs(tgt - h).sum()
            cost_today = traded * cost_bps / 1e4
            out_turn[t + 1] += traded
            h = tgt.copy()
            started = True
        if do and execution == "open":
            pend = tgt
        # ---- day t+1
        if not started and pend is None:
            continue
        rr = Rv[t + 1]
        rr = np.where(np.isnan(rr), 0.0, rr)
        if execution == "close" or pend is None:
            S0 = float(-h[h < 0].sum())
            pnl = float((h * rr).sum())
            grown = h * (1.0 + rr)
            turn_cost = cost_today
            # margin ratio low within day approximated by close
            eq_end = eqA * (1 + pnl + rf.iloc[t + 1] * (1 + S0) - S0 * borrow_bp / 1e4 * dtf.iloc[t + 1] - turn_cost)
            smv_end = float(-grown[grown < 0].sum()) * eqA
            ratio = eq_end / smv_end if smv_end > 0 else np.nan
        else:
            on = ONv[t + 1]
            idr = IDv[t + 1]
            on = np.where(np.isnan(on), 0.0, on)
            idr = np.where(np.isnan(idr), 0.0, idr)
            S0 = float(-h[h < 0].sum())
            pnl_on = float((h * on).sum())
            h_open = h * (1.0 + on)
            eq_open_factor = 1.0 + pnl_on
            w_open = h_open / eq_open_factor
            traded = np.abs(pend - w_open).sum()
            c_open = traded * cost_bps / 1e4
            out_turn[t + 1] += traded
            h_new = pend * (eq_open_factor - c_open)  # per original equity
            pnl_id = float((h_new * idr).sum())
            pnl = pnl_on + pnl_id
            grown = h_new * (1.0 + idr)
            turn_cost = c_open
            S_open = float(-h_new[h_new < 0].sum())
            S0 = 0.5 * (S0 + S_open)  # borrow accrues on average short notional
            eq_end = eqA * (1 + pnl + rf.iloc[t + 1] * (1 + S0) - S0 * borrow_bp / 1e4 * dtf.iloc[t + 1] - turn_cost)
            smv_end = float(-grown[grown < 0].sum()) * eqA
            ratio = eq_end / smv_end if smv_end > 0 else np.nan
            started = True
            pend = None
        live[t + 1] = True
        out_pnl[t + 1] = pnl
        out_short[t + 1] = S0 * dtf.iloc[t + 1]
        out_cost[t + 1] = turn_cost
        # convert holdings to weights of end-of-day equity
        fin = rf.iloc[t + 1] * (1 + S0) - S0 * borrow_bp / 1e4 * dtf.iloc[t + 1] - turn_cost
        denom = 1.0 + pnl + fin
        h = grown / denom if denom > 0 else grown
        eqA = eq_end
        minratio[t + 1] = ratio
        npair_hist.append(int(sum(1 for j in range(len(pairs)) if h[2 * j] != 0)))
    ix = idx[live]
    return {"pnl": pd.Series(out_pnl, index=idx)[live], "short": pd.Series(out_short, index=idx)[live],
            "cost": pd.Series(out_cost, index=idx)[live], "turn": pd.Series(out_turn, index=idx)[live],
            "ratio": pd.Series(minratio, index=idx)[live], "npairs_last": npair_hist[-1] if npair_hist else 0}


def pr_week_end(rebW, t):
    return bool(rebW[t])


def build_returns(sim, rf, dtf, case, borrow_bp):
    """Return (total, excess). short series stores S * dt/365 so S*rf = short * y_rate; recover via rf/dtf."""
    ix = sim["pnl"].index
    r_f = rf.reindex(ix)
    frac = dtf.reindex(ix)
    rate_day = r_f  # already y*dt/365
    y = (r_f / frac).where(frac > 0, 0.0)
    Sdt = sim["short"]
    proceeds_credit = Sdt * y  # = S * y * dt/365
    borrow = Sdt * borrow_bp / 1e4
    excess = sim["pnl"] - sim["cost"] - borrow + (proceeds_credit if case == "A" else 0.0)
    total = excess + rate_day
    return total, excess


def breakeven_borrow_bp(sim, rf, dtf, case, a, b):
    ix = sim["pnl"].index
    m = (ix >= a) & (ix <= b)
    _, ex0 = build_returns(sim, rf, dtf, case, 0.0)
    ex0 = ex0[m]
    sdt = sim["short"][m]
    yrs = len(ex0) / ANN
    # solve mean excess = 0: borrow_bp/1e4 * sum(Sdt)/yrs = annualized excess at zero borrow
    denom = sdt.sum() / yrs
    if denom <= 0:
        return np.nan
    return float(ex0.sum() / yrs / denom * 1e4)


def summarize(total, excess, rf, spy, rng, boot=True):
    out = {}
    for per, a, b in (("IS", total.index.min(), IS_END), ("OOS", OOS_START, OOS_END), ("FULL", total.index.min(), OOS_END)):
        x = total[(total.index >= a) & (total.index <= b)]
        ex = excess.reindex(x.index)
        if len(x) < 60:
            out[per] = None
            continue
        d = {"start": str(x.index[0].date()), "end": str(x.index[-1].date()), "n_days": int(len(x)),
             "cagr": cagr(x), "vol": float(x.std(ddof=1) * math.sqrt(ANN)), "sharpe_excess": sharpe(ex),
             "maxdd": maxdd(x), "worst_1d": worst(x, 1), "worst_5d": worst(x, 5), "worst_20d": worst(x, 20),
             "tbill_cagr": cagr(rf.reindex(x.index)), "ann_excess_mean": float(ex.mean() * ANN)}
        j = pd.concat([x, spy], axis=1, keys=["s", "spy"], sort=True).dropna()
        d["corr_spy"] = float(j["s"].corr(j["spy"]))
        if boot:
            sh, mu = block_boot(ex.values, rng)
            d["sharpe_ci"] = [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))]
            d["p_one_sided"] = float((mu <= 0).mean())
        out[per] = d
    o = total[total.index >= OOS_START]
    out["yearly_oos"] = {str(y): float((1 + g).prod() - 1) for y, g in o.groupby(o.index.year)}
    return out


def main():
    rng = np.random.default_rng(SEED)
    P, OP, spy_px, audit = load_prices()
    cal = P.index
    rf, dtf, yld = load_rf(cal)
    spy = spy_px.pct_change(fill_method=None)
    R = P.pct_change(fill_method=None)
    vol = R.rolling(60, min_periods=40).std() * math.sqrt(ANN)
    # pair vol: average of legs (used for IV allocation)
    P = P[P.index >= pd.Timestamp("2011-10-01")]

    sleeves = {}  # name -> (pairs, schedule, alloc)
    for b, s in PAIRS:
        sleeves[f"pair_{b}_{s}_W"] = ([(b, s)], "W", "EW")
        sleeves[f"pair_{b}_{s}_drift"] = ([(b, s)], "drift", "EW")
    for sch in ("D", "W", "M", "drift"):
        sleeves[f"basket8_EW_{sch}"] = (PAIRS, sch, "EW")
    for sch in ("W", "drift"):
        sleeves[f"basket8_IV_{sch}"] = (PAIRS, sch, "IV")
    for sch in ("D", "W", "M", "drift"):
        sleeves[f"basket6eq_EW_{sch}"] = (EQUITY6, sch, "EW")

    sims = {}
    for nme, (prs, sch, al) in sleeves.items():
        sm = simulate(P, prs, sch, al, rf, dtf, OP=OP, vol=vol)
        # trim to START
        for kk in ("pnl", "short", "cost", "turn", "ratio"):
            sm[kk] = sm[kk][sm[kk].index >= START]
        sims[nme] = sm

    results = {}
    for nme, sm in sims.items():
        res = {"turnover_per_yr": float(sm["turn"].sum() / (len(sm["turn"]) / ANN)),
               "avg_short_notional": float((sm["short"] / dtf.reindex(sm["short"].index)).mean()),
               "min_margin_ratio_caseA": float(sm["ratio"].min()),
               "min_margin_ratio_date": str(sm["ratio"].idxmin().date())}
        yrs = len(sm["turn"]) / ANN
        res["gross_short_pnl_ann"] = float(sm["pnl"].sum() / yrs)
        res["cost_ann"] = float(sm["cost"].sum() / yrs)
        for case in ("A", "B"):
            for bp in BORROWS:
                tot, ex = build_returns(sm, rf, dtf, case, bp)
                boot = bp in (PRIMARY_BORROW, 400)
                res[f"case{case}_{bp}bp"] = summarize(tot, ex, rf, spy, rng, boot=boot)
            res[f"breakeven_borrow_bp_case{case}"] = {
                "IS": breakeven_borrow_bp(sm, rf, dtf, case, START, IS_END),
                "OOS": breakeven_borrow_bp(sm, rf, dtf, case, OOS_START, OOS_END),
                "FULL": breakeven_borrow_bp(sm, rf, dtf, case, START, OOS_END)}
        results[nme] = res

    names = list(sleeves)
    for case in ("A", "B"):
        q = bh([results[n][f"case{case}_{PRIMARY_BORROW}bp"]["OOS"]["p_one_sided"] for n in names])
        qi = bh([results[n][f"case{case}_{PRIMARY_BORROW}bp"]["IS"]["p_one_sided"] if results[n][f"case{case}_{PRIMARY_BORROW}bp"]["IS"] else 1.0 for n in names])
        for n, a, b in zip(names, q, qi):
            results[n][f"bh_q_oos_case{case}"] = float(a)
            results[n][f"bh_q_is_case{case}"] = float(b)

    survivors = [n for n in names if results[n][f"caseA_{PRIMARY_BORROW}bp"]["OOS"]["sharpe_ci"][0] > 0
                 and results[n]["bh_q_oos_caseA"] < 0.05]
    survivors400 = [n for n in names if results[n]["caseA_400bp"]["OOS"]["sharpe_ci"][0] > 0]

    # robustness checks (always computed for the headline baskets so the report can show them)
    checks = {}
    drop_sets = {
        "drop_BOIL_KOLD_LABU_LABD": [p for p in PAIRS if p not in (("BOIL", "KOLD"), ("LABU", "LABD"))],
    }
    for nme in [n for n in names if ("drift" in n or n.startswith("basket"))] + ["pair_SOXL_SOXS_W", "pair_LABU_LABD_W"]:
        prs, sch, al = sleeves[nme]
        c = {}
        sm_o = simulate(P, prs, sch, al, rf, dtf, OP=OP, vol=vol, execution="open")
        for kk in ("pnl", "short", "cost", "turn", "ratio"):
            sm_o[kk] = sm_o[kk][sm_o[kk].index >= START]
        for case in ("A", "B"):
            tot, ex = build_returns(sm_o, rf, dtf, case, PRIMARY_BORROW)
            c[f"open_exec_case{case}"] = summarize(tot, ex, rf, spy, rng, boot=False)
        if len(prs) == 8:
            sm_d = simulate(P, drop_sets["drop_BOIL_KOLD_LABU_LABD"], sch, al, rf, dtf, OP=OP, vol=vol)
            for kk in ("pnl", "short", "cost", "turn", "ratio"):
                sm_d[kk] = sm_d[kk][sm_d[kk].index >= START]
            for case in ("A", "B"):
                tot, ex = build_returns(sm_d, rf, dtf, case, PRIMARY_BORROW)
                c[f"drop_BOIL_LABU_case{case}"] = summarize(tot, ex, rf, spy, rng, boot=False)
        checks[nme] = c

    # relative-drift sensitivity (diagnostic, not in BH family)
    global DRIFT_MODE
    DRIFT_MODE = "relative"
    rel = {}
    for nme in [n for n in names if "drift" in n]:
        prs, sch, al = sleeves[nme]
        sm = simulate(P, prs, sch, al, rf, dtf, OP=OP, vol=vol)
        for kk in ("pnl", "short", "cost", "turn", "ratio"):
            sm[kk] = sm[kk][sm[kk].index >= START]
        rel[nme] = {"rebalances": int((sm["turn"] > 1e-9).sum())}
        for case in ("A", "B"):
            tot, ex = build_returns(sm, rf, dtf, case, PRIMARY_BORROW)
            rel[nme][f"case{case}"] = summarize(tot, ex, rf, spy, rng, boot=False)
    DRIFT_MODE = "literal"
    for nme in [n for n in names if "drift" in n]:
        checks.setdefault(nme, {})["relative_drift_sensitivity"] = rel[nme]

    # pure daily-rebalanced decay harvest per pair (gross, before any financing), by year
    daily_pairs = {}
    for b_, s_ in PAIRS:
        sm = simulate(P, [(b_, s_)], "D", "EW", rf, dtf, OP=OP, vol=vol)
        p_ = sm["pnl"][sm["pnl"].index >= START]
        daily_pairs[f"{b_}/{s_}"] = {str(y_): float(g.sum()) for y_, g in p_.groupby(p_.index.year)}
        for case in ("A", "B"):
            tot, ex = build_returns({kk: sm[kk][sm[kk].index >= START] for kk in ("pnl", "short", "cost", "turn", "ratio")}, rf, dtf, case, PRIMARY_BORROW)
            daily_pairs[f"{b_}/{s_}"][f"case{case}_200_OOS_sharpe"] = sharpe(ex[ex.index >= OOS_START])
            daily_pairs[f"{b_}/{s_}"][f"case{case}_200_IS_sharpe"] = sharpe(ex[ex.index <= IS_END])

    # SOXL/SOXS weekly: the only Case B sleeve with OOS CI > 0. Concentration and execution checks.
    soxl = {}
    for sch in ("W", "drift", "D"):
        for ex in (("close", "open") if sch == "W" else ("close",)):
            sm = simulate(P, [("SOXL", "SOXS")], sch, "EW", rf, dtf, OP=OP, vol=vol, execution=ex)
            for kk in ("pnl", "short", "cost", "turn", "ratio"):
                sm[kk] = sm[kk][sm[kk].index >= START]
            for case in ("A", "B"):
                for bp in (200, 400, 1000):
                    tot, ex_ = build_returns(sm, rf, dtf, case, bp)
                    oos = ex_[(ex_.index >= OOS_START) & (ex_.index <= OOS_END)]
                    pre = oos[oos.index.year < 2026]
                    sh, mu = block_boot(pre.values, rng)
                    soxl[f"{sch}_{ex}_case{case}_{bp}bp"] = {
                        "oos_sharpe": sharpe(oos), "oos_ex2026_sharpe": sharpe(pre),
                        "oos_ex2026_ci": [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))],
                        "oos_ex2026_p": float((mu <= 0).mean()),
                        "full_sharpe": sharpe(ex_[ex_.index <= OOS_END]),
                        "oos_cagr": cagr(tot[tot.index >= OOS_START]),
                        "oos_excess_sum_by_year": {str(y_): float(g.sum()) for y_, g in oos.groupby(oos.index.year)},
                    }

    out = {"audit": audit, "n_sleeves": len(names), "results": results, "survivors_caseA_200": survivors,
           "ci_positive_caseA_400": survivors400, "checks": checks, "daily_rebalanced_pairs_gross_by_year": daily_pairs, "soxl_checks": soxl,
           "tbill_by_year_oos": {str(y_): float(g.mean()) for y_, g in yld[(yld.index >= OOS_START) & (yld.index <= OOS_END)].groupby(yld[(yld.index >= OOS_START) & (yld.index <= OOS_END)].index.year)}}
    OUT.write_text(json.dumps(out, indent=1, default=float))

    print("reversal flags (not modified)", len(audit["reversal_flags_not_modified"]), "missing", audit["missing_after_inception"])
    print("big moves", audit["moves_gt_40pct"])
    print(json.dumps(audit["leg_cagr_since_2012_or_inception"], indent=0, default=float))
    for case in ("A", "B"):
        print(f"=== Case {case} primary 5bps + {PRIMARY_BORROW}bp borrow")
        print(f"{'sleeve':26s} {'ISsh':>6s} {'OOSsh':>6s} {'CI':>16s} {'p':>6s} {'q':>6s} {'OOScagr':>8s} {'MDD':>7s} {'w20':>7s} {'corr':>5s} {'turn':>5s} {'BE_OOS':>7s} {'BE_IS':>7s} {'minMR':>6s}")
        for n in names:
            p = results[n][f"case{case}_{PRIMARY_BORROW}bp"]
            o = p["OOS"]
            i_ = p["IS"]
            ci = o["sharpe_ci"]
            be = results[n][f"breakeven_borrow_bp_case{case}"]
            print(f"{n:26s} {i_['sharpe_excess'] if i_ else float('nan'):6.2f} {o['sharpe_excess']:6.2f} "
                  f"[{ci[0]:6.2f},{ci[1]:6.2f}] {o['p_one_sided']:6.3f} {results[n][f'bh_q_oos_case{case}']:6.3f} "
                  f"{o['cagr']*100:7.2f}% {o['maxdd']*100:6.1f}% {o['worst_20d']*100:6.1f}% {o['corr_spy']:5.2f} "
                  f"{results[n]['turnover_per_yr']:5.1f} {be['OOS']:7.0f} {be['IS']:7.0f} {results[n]['min_margin_ratio_caseA']:6.2f}"
                  f"  {({k: round(v*100, 1) for k, v in p['yearly_oos'].items()})}")
    for k_, v_ in soxl.items():
        print("soxl", k_, {a_: ((round(b_, 2) if isinstance(b_, float) else b_) if not isinstance(b_, dict) else {c_: round(d_ * 100, 1) for c_, d_ in b_.items()}) for a_, b_ in v_.items()})
    print("survivors", survivors, "ci>0 at 400", survivors400)
    for n in names:
        print(n, "sweepA", {bp: round(results[n][f"caseA_{bp}bp"]["OOS"]["sharpe_excess"], 2) for bp in BORROWS},
              "sweepB", {bp: round(results[n][f"caseB_{bp}bp"]["OOS"]["sharpe_excess"], 2) for bp in BORROWS},
              "gross", round(results[n]["gross_short_pnl_ann"] * 100, 2), "S", round(results[n]["avg_short_notional"], 3))
    print("tbill by year", {k: round(v * 100, 2) for k, v in out["tbill_by_year_oos"].items()})
    for k_, v_ in daily_pairs.items():
        print("daily pair", k_, {a_: round(b_ * 100, 1) if abs(b_) < 1 else round(b_, 2) for a_, b_ in v_.items()})
    for n, c in checks.items():
        for kk, v in c.items():
            if kk == "relative_drift_sensitivity":
                print("rel", n, "rebalances", v["rebalances"], {cs: (round(v[cs]["OOS"]["sharpe_excess"], 2), round(v[cs]["IS"]["sharpe_excess"], 2)) for cs in ("caseA", "caseB")})
                continue
            o = v["OOS"]
            print("check", n, kk, "OOS sh", round(o["sharpe_excess"], 2), "cagr", round(o["cagr"] * 100, 2), "IS sh", round(v["IS"]["sharpe_excess"], 2) if v["IS"] else None)


if __name__ == "__main__":
    main()
