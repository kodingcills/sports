#!/usr/bin/env python3
"""Liquid US ETF systematic anomalies falsification.

$0 offline study. Data: Yahoo Finance public chart JSON (daily OHLCV + adjclose)
for 20 liquid US ETFs, FRED DGS3MO for the time-varying T-bill hurdle.
Cached under data/spl101/ (gitignored).

Protocol
- Variant selection strictly on 2015-2020 (in-sample net Sharpe at 2 bp round trip).
- Held-out OOS evaluation 2021-01-04 .. 2026-12-24.
- Costs: 2 and 5 bps round trip (half per side on traded notional).
- 10-day circular block bootstrap, 2000 resamples, 95% CIs.
- Signals use information available at the close of the decision day; positions earn
  the next day's return (overnight strategies earn close -> open).
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "spl101"
OUT_JSON = CACHE / "results.json"

ETFS = ["SPY", "QQQ", "IWM", "TLT", "IEF", "SHY", "GLD", "HYG", "LQD", "EFA", "EEM",
        "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU", "XLY", "XLB"]
SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU", "XLY", "XLB"]
TSMOM_ASSETS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "HYG", "GLD"]

START = "2015-01-01"
END = "2026-12-26"
IS_END = "2020-12-31"
OOS_START = "2021-01-01"
IS_EVAL_START = "2016-01-04"   # after 12m lookback warmup
ANN = 252
N_BOOT = 2000
BLOCK = 10
SEED = 20261227
MARGIN_SPREAD = 0.015   # annual financing spread over T-bill on borrowed notional
SHORT_BORROW = 0.0030   # annual borrow fee on short ETF notional


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def load_prices():
    CACHE.mkdir(parents=True, exist_ok=True)
    p1 = int(pd.Timestamp(START, tz="UTC").timestamp())
    p2 = int(pd.Timestamp("2026-12-28", tz="UTC").timestamp())
    frames = {}
    calls = 0
    for t in ETFS:
        f = CACHE / ("yahoo_" + t + ".json")
        if not f.exists():
            f.write_bytes(_get("https://query1.finance.yahoo.com/v8/finance/chart/" + t +
                               "?period1=%d&period2=%d&interval=1d&events=div%%2Csplit" % (p1, p2)))
            calls += 1
            time.sleep(0.4)
        d = json.loads(f.read_text())["chart"]["result"][0]
        q = d["indicators"]["quote"][0]
        idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
        df = pd.DataFrame({
            "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
            "adjclose": d["indicators"]["adjclose"][0]["adjclose"], "volume": q["volume"],
        }, index=idx)
        df = df[~df.index.duplicated(keep="last")].dropna(subset=["open", "close", "adjclose"])
        df = df[(df.index >= START) & (df.index <= END)]
        df["adjopen"] = df["open"] * df["adjclose"] / df["close"]
        frames[t] = df
    ff = CACHE / "DGS3MO.csv"
    if not ff.exists():
        ff.write_bytes(_get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO"))
        calls += 1
    tb = pd.read_csv(ff, na_values=["."])
    tb.columns = ["date", "rate"]
    tb["date"] = pd.to_datetime(tb["date"])
    tb = tb.set_index("date")["rate"].astype(float)
    return frames, tb, {"download_calls": calls}


def build_panel(frames, tb):
    cal = frames["SPY"].index
    for t in ETFS:
        cal = cal.union(frames[t].index)
    adjc = pd.DataFrame({t: frames[t]["adjclose"].reindex(cal) for t in ETFS})
    adjo = pd.DataFrame({t: frames[t]["adjopen"].reindex(cal) for t in ETFS})
    missing = int(adjc.isna().sum().sum())
    adjc = adjc.ffill()
    adjo = adjo.fillna(adjc)
    ret = adjc.pct_change()
    on = adjo / adjc.shift(1) - 1.0
    intr = adjc / adjo - 1.0
    y = tb.reindex(cal.union(tb.index)).ffill().reindex(cal)
    rf = ((y.shift(1) / 100.0) / ANN).bfill()
    return cal, adjc, ret, on, intr, rf, y, missing


def month_end_flags(idx):
    m = idx.to_period("M")
    return np.r_[m[1:] != m[:-1], True]


def week_end_flags(idx):
    w = idx.to_period("W-FRI")
    return np.r_[w[1:] != w[:-1], True]


def apply_costs(gross, traded, rt_bps):
    return gross - traded * (rt_bps / 2.0) / 1e4


def weights_to_returns(W, ret, rf):
    """W row t = target weights decided at close of day t, held over day t+1."""
    W = W.fillna(0.0)
    Wl = W.shift(1).fillna(0.0)
    risky = (Wl * ret.fillna(0.0)).sum(axis=1)
    expo = Wl.sum(axis=1)
    short_notional = (-Wl.clip(upper=0)).sum(axis=1)
    cash = 1.0 - expo
    fin = np.maximum(-cash, 0.0) * MARGIN_SPREAD / ANN
    borrow = short_notional * SHORT_BORROW / ANN
    gross = risky + cash * rf - fin - borrow
    traded = (W - W.shift(1).fillna(0.0)).abs().sum(axis=1).shift(1).fillna(0.0)
    return gross, traded


def perf(r, rf, spy, traded=None):
    r = r.dropna()
    rf_ = rf.reindex(r.index)
    ex = r - rf_
    n = len(r)
    yrs = n / ANN
    cagr = float((1 + r).prod() ** (1 / yrs) - 1)
    rf_cagr = float((1 + rf_).prod() ** (1 / yrs) - 1)
    vol = float(r.std(ddof=1) * math.sqrt(ANN))
    sharpe = float(ex.mean() / ex.std(ddof=1) * math.sqrt(ANN)) if ex.std() > 0 else float("nan")
    dd = math.sqrt((np.minimum(ex, 0) ** 2).sum() / n) * math.sqrt(ANN)
    sortino = float(ex.mean() * ANN / dd) if dd > 0 else float("nan")
    eq = (1 + r).cumprod()
    mdd = float((eq / eq.cummax() - 1).min())
    s = spy.reindex(r.index)
    sx = s - rf_
    if r.std() > 0 and sx.std() > 0:
        beta, alpha = np.polyfit(sx.values, ex.values, 1)
        resid = ex.values - (alpha + beta * sx.values)
        appr = float(alpha / resid.std(ddof=2) * math.sqrt(ANN))
        corr = float(np.corrcoef(r.values, s.values)[0, 1])
    else:
        beta, alpha, appr, corr = 0.0, float(ex.mean()), float("nan"), float("nan")
    act = r - s
    ir_active = float(act.mean() / act.std(ddof=1) * math.sqrt(ANN)) if act.std() > 0 else float("nan")
    out = {
        "n_days": n, "cagr": cagr, "tbill_cagr": rf_cagr, "excess_cagr_vs_tbill": cagr - rf_cagr,
        "ann_excess_arith": float(ex.mean() * ANN), "vol": vol, "sharpe": sharpe, "sortino": sortino,
        "max_dd": mdd, "alpha_vs_spy_ann": float(alpha * ANN), "beta_vs_spy": float(beta),
        "appraisal_ratio": appr, "ir_active_vs_spy": ir_active, "spy_corr": corr,
    }
    if traded is not None:
        out["ann_turnover_oneway"] = float(traded.reindex(r.index).sum() / yrs / 2.0)
    return out


def block_indices(n, rng):
    nb = int(math.ceil(n / BLOCK))
    starts = rng.integers(0, n, size=nb)
    ii = (starts[:, None] + np.arange(BLOCK)[None, :]) % n
    return ii.ravel()[:n]


def _sharpe(e):
    sd = e.std(ddof=1)
    return e.mean() / sd * math.sqrt(ANN) if sd > 0 else np.nan


def boot_ci(r, rf, spy, seed=SEED):
    rng = np.random.default_rng(seed)
    ex = (r - rf.reindex(r.index)).values
    sx = (spy.reindex(r.index) - rf.reindex(r.index)).values
    n = len(ex)
    sh, al, exm = [], [], []
    for _ in range(N_BOOT):
        ii = block_indices(n, rng)
        e = ex[ii]
        s = sx[ii]
        sh.append(_sharpe(e))
        b, a = np.polyfit(s, e, 1)
        al.append(a * ANN)
        exm.append(e.mean() * ANN)
    q = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return {"sharpe_ci": q(sh), "alpha_ci": q(al), "ann_excess_ci": q(exm),
            "p_sharpe_le_0": float(np.mean(np.array(sh) <= 0))}


def boot_diff_sharpe(r1, r2, rf, seed=SEED + 1):
    rng = np.random.default_rng(seed)
    idx = r1.index
    e1 = (r1 - rf.reindex(idx)).values
    e2 = (r2.reindex(idx) - rf.reindex(idx)).values
    n = len(idx)
    d = []
    for _ in range(N_BOOT):
        ii = block_indices(n, rng)
        d.append(_sharpe(e1[ii]) - _sharpe(e2[ii]))
    d = np.array(d)
    return {"diff": float(_sharpe(e1) - _sharpe(e2)),
            "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def breakeven_rt_bps(gross, traded, rf, mask):
    ex0 = (gross[mask] - rf[mask]).mean() * ANN
    drag = traded[mask].mean() * ANN / 1e4 / 2.0
    if drag <= 0:
        return None
    return float(ex0 / drag)


# ------------------------------------------------------------------ strategies
def sector_momentum(adjc, ret, lookback=252, skip=21, top=3):
    mom = adjc[SECTORS].shift(skip) / adjc[SECTORS].shift(lookback) - 1.0
    flag = month_end_flags(adjc.index)
    W = pd.DataFrame(0.0, index=adjc.index, columns=SECTORS)
    cur = None
    for i, dt in enumerate(adjc.index):
        if flag[i] and mom.loc[dt].notna().all():
            cur = list(mom.loc[dt].nlargest(top).index)
        if cur is not None:
            W.loc[dt, cur] = 1.0 / top
    pr = (W.shift(1) * ret[SECTORS].fillna(0)).sum(axis=1)
    pr[W.shift(1).sum(axis=1) == 0] = np.nan
    return W, pr


def run_A(adjc, ret, rf):
    idx = adjc.index
    is_mask = (idx <= IS_END)
    Wm, mom_ret = sector_momentum(adjc, ret)
    under = {"SPY": ret["SPY"], "QQQ": ret["QQQ"], "SECMOM": mom_ret}
    variants = {}
    for uname, uret in under.items():
        for window in (21, 63):
            rv = uret.pow(2).rolling(window, min_periods=window).mean() * ANN
            inv = 1.0 / rv
            for freq in ("M", "W"):
                flag = month_end_flags(idx) if freq == "M" else week_end_flags(idx)
                raw = inv.where(flag).ffill()
                base = raw[is_mask & raw.notna()]
                c = float(1.0 / base.mean())
                for cap in (1.0, 1.5):
                    w = (c * raw).clip(upper=cap)
                    if uname == "SECMOM":
                        W = Wm.mul(w, axis=0)
                    else:
                        W = pd.DataFrame({uname: w}, index=idx)
                    W = W.where(w.notna(), 0.0).fillna(0.0)
                    g, tr = weights_to_returns(W, ret, rf)
                    variants["A|%s|rv%d|%s|cap%.1f" % (uname, window, freq, cap)] = (g, tr, W, c)
    # unmanaged references (not selectable): plain SECMOM
    g, tr = weights_to_returns(Wm, ret, rf)
    variants["A|SECMOM|unmanaged"] = (g, tr, Wm, None)
    return variants


def run_B(adjc, ret, rf):
    idx = adjc.index
    variants = {}
    wk = week_end_flags(idx)
    for k in (5, 10, 21):
        past = adjc[SECTORS] / adjc[SECTORS].shift(k) - 1.0
        for mode in ("LS", "LO"):
            W = pd.DataFrame(np.nan, index=idx, columns=SECTORS)
            for i, dt in enumerate(idx):
                if wk[i] and past.loc[dt].notna().all():
                    rk = past.loc[dt].rank(method="first")
                    losers = rk.nsmallest(3).index
                    winners = rk.nlargest(3).index
                    row = pd.Series(0.0, index=SECTORS)
                    if mode == "LS":
                        row[losers] = 0.5 / 3
                        row[winners] = -0.5 / 3
                    else:
                        row[losers] = 1.0 / 3
                    W.loc[dt] = row
            W = W.ffill().fillna(0.0)
            g, tr = weights_to_returns(W, ret, rf)
            variants["B|SECREV%d|%s" % (k, mode)] = (g, tr, W)
    vol40 = ret[TSMOM_ASSETS].rolling(40).std() * math.sqrt(ANN)
    flag = month_end_flags(idx)
    for lb in (21, 63, 252):
        past = adjc[TSMOM_ASSETS] / adjc[TSMOM_ASSETS].shift(lb) - 1.0
        ex_past = past.sub(rf.rolling(lb).sum(), axis=0)
        for mode in ("LS", "LO"):
            sig = np.sign(ex_past)
            if mode == "LO":
                sig = sig.clip(lower=0)
            size = (0.10 / vol40).clip(upper=2.0)
            Wraw = sig * size / len(TSMOM_ASSETS)
            ok = vol40.notna().all(axis=1) & ex_past.notna().all(axis=1)
            Wraw = Wraw.where(ok, 0.0)
            W = Wraw.where(pd.Series(flag, index=idx), np.nan).ffill().fillna(0.0)
            g, tr = weights_to_returns(W, ret, rf)
            variants["B|TSMOM%d|%s" % (lb, mode)] = (g, tr, W)
    return variants


def run_C(adjc, on, intr, rf):
    out = {}
    traded = pd.Series(2.0, index=adjc.index)
    traded.iloc[0] = 0.0
    for t in ("SPY", "QQQ", "IWM"):
        g_on = (1 + on[t].fillna(0)) * (1 + rf) - 1
        g_in = (1 + intr[t].fillna(0)) * (1 + rf) - 1
        out["C|%s|overnight" % t] = (g_on, traded)
        out["C|%s|intraday" % t] = (g_in, traded.copy())
    return out


def tom_flags(idx, before, after):
    m = idx.to_period("M")
    df = pd.DataFrame({"m": m}, index=idx)
    df["pos"] = df.groupby("m").cumcount()
    df["cnt"] = df.groupby("m")["m"].transform("size")
    from_end = df["cnt"] - df["pos"]
    return ((from_end <= before) | (df["pos"] < after)).values


def run_D(adjc, ret, rf):
    idx = adjc.index
    out = {}
    for before, after in ((1, 3), (1, 4), (4, 0), (0, 3)):
        hold = pd.Series(tom_flags(idx, before, after).astype(float), index=idx)
        # W row t decides the position held on day t+1; calendar is known in advance
        Wd = hold.shift(-1)
        Wd.iloc[-1] = 0.0
        for t in ("SPY", "QQQ"):
            W = pd.DataFrame({t: Wd}, index=idx)
            g, tr = weights_to_returns(W, ret, rf)
            out["D|%s|TOM[-%d,+%d]" % (t, before, after)] = (g, tr, W)
    return out


def masks(idx):
    oos = idx >= OOS_START
    is_ = (idx <= IS_END) & (idx >= IS_EVAL_START)
    return is_, oos


def evaluate(name, gross, traded, rf, spy, costs=(2.0, 5.0), boot=True):
    idx = gross.index
    is_, oos = masks(idx)
    res = {"name": name}
    for label, mask in (("IS", is_), ("OOS", oos)):
        res[label] = {}
        for cb in (0.0,) + tuple(costs):
            net = apply_costs(gross, traded, cb)
            p = perf(net[mask], rf, spy, traded)
            if boot and label == "OOS":
                p.update(boot_ci(net[mask], rf, spy))
            res[label]["%gbp" % cb] = p
    res["breakeven_rt_bps_oos"] = breakeven_rt_bps(gross, traded, rf, oos)
    res["breakeven_rt_bps_is"] = breakeven_rt_bps(gross, traded, rf, is_)
    return res


def select(variants, rf, spy, pred=None):
    best, best_s, table = None, -1e9, {}
    for k, v in variants.items():
        if pred and not pred(k):
            continue
        g, tr = v[0], v[1]
        is_, _ = masks(g.index)
        s = perf(apply_costs(g, tr, 2.0)[is_], rf, spy)["sharpe"]
        table[k] = s
        if s > best_s:
            best, best_s = k, s
    return best, table


def main():
    t0 = time.time()
    frames, tb, meta = load_prices()
    cal, adjc, ret, on, intr, rf, y, missing = build_panel(frames, tb)
    spy = ret["SPY"]
    idx = cal
    is_, oos = masks(idx)

    checks = {}
    for t in ("SPY", "QQQ", "IWM"):
        lhs = (1 + on[t]) * (1 + intr[t]) - 1
        checks[t] = {"max_abs_decomp_err": float((lhs - ret[t]).abs().iloc[1:].max()),
                     "oos_on_cum": float((1 + on[t][oos]).prod() - 1),
                     "oos_intr_cum": float((1 + intr[t][oos]).prod() - 1),
                     "oos_cc_cum": float((1 + ret[t][oos]).prod() - 1)}
    results = {"meta": {
        "etfs": ETFS, "n_etfs": len(ETFS),
        "first_date": str(idx[0].date()), "last_date": str(idx[-1].date()), "n_days": len(idx),
        "oos_days": int(oos.sum()), "is_eval_days": int(is_.sum()), "missing_cells_filled": missing,
        "tbill_source": "FRED DGS3MO", "tbill_last": str(tb.dropna().index[-1].date()),
        "tbill_mean_is": float(y[idx <= IS_END].mean()), "tbill_mean_oos": float(y[oos].mean()),
        "decomp_checks": checks, "margin_spread": MARGIN_SPREAD, "short_borrow": SHORT_BORROW, **meta,
    }}

    bench = {}
    for nm, series in (("SPY_BH", spy), ("QQQ_BH", ret["QQQ"]), ("TBILL", rf)):
        p_oos = perf(series[oos], rf, spy)
        if nm != "TBILL":
            p_oos.update(boot_ci(series[oos], rf, spy))
        eq = (1 + series.fillna(0)).cumprod()
        bench[nm] = {"IS": perf(series[is_], rf, spy), "OOS": p_oos,
                     "max_dd_full": float((eq / eq.cummax() - 1).min())}
    results["benchmarks"] = bench

    vA = run_A(adjc, ret, rf)
    selectableA = {k: v for k, v in vA.items() if "unmanaged" not in k}
    bestA, tabA = select(selectableA, rf, spy)
    results["A"] = {"selected": bestA, "is_sharpe_table": tabA, "variants": {}}
    for k, v in vA.items():
        g, tr, W = v[0], v[1], v[2]
        e = evaluate(k, g, tr, rf, spy, boot=True)
        e["avg_gross_exposure_oos"] = float(W.shift(1).abs().sum(axis=1)[oos].mean())
        e["c_scale"] = v[3]
        net2 = apply_costs(g, tr, 2.0)
        e["sharpe_diff_vs_spy_oos_2bp"] = boot_diff_sharpe(net2[oos], spy[oos], rf)
        results["A"]["variants"][k] = e

    vB = run_B(adjc, ret, rf)
    bestB, tabB = select(vB, rf, spy)
    bestB_rev, _ = select(vB, rf, spy, lambda k: "SECREV" in k)
    bestB_ts, _ = select(vB, rf, spy, lambda k: "TSMOM" in k)
    results["B"] = {"selected": bestB, "selected_reversal": bestB_rev, "selected_tsmom": bestB_ts,
                    "is_sharpe_table": tabB, "variants": {}}
    for k, (g, tr, W) in vB.items():
        e = evaluate(k, g, tr, rf, spy, boot=True)
        e["avg_gross_exposure_oos"] = float(W.shift(1).abs().sum(axis=1)[oos].mean())
        results["B"]["variants"][k] = e

    vC = run_C(adjc, on, intr, rf)
    results["C"] = {"variants": {}}
    tabC = {}
    for k, (g, tr) in vC.items():
        e = evaluate(k, g, tr, rf, spy, costs=(1.0, 2.0, 5.0), boot=True)
        for cb in (1.0, 2.0, 5.0):
            net = apply_costs(g, tr, cb)
            e["OOS"]["%gbp" % cb]["sharpe_diff_vs_spy"] = boot_diff_sharpe(net[oos], spy[oos], rf)
        results["C"]["variants"][k] = e
        tabC[k] = perf(apply_costs(g, tr, 2.0)[is_], rf, spy)["sharpe"]
    results["C"]["is_sharpe_table"] = tabC
    results["C"]["selected"] = max((k for k in tabC if "overnight" in k), key=lambda k: tabC[k])

    vD = run_D(adjc, ret, rf)
    bestD, tabD = select(vD, rf, spy)
    results["D"] = {"selected": bestD, "is_sharpe_table": tabD, "variants": {}}
    for k, (g, tr, W) in vD.items():
        e = evaluate(k, g, tr, rf, spy, boot=True)
        e["frac_days_invested_oos"] = float(W.shift(1).abs().sum(axis=1)[oos].mean())
        net2 = apply_costs(g, tr, 2.0)
        e["sharpe_diff_vs_spy_oos_2bp"] = boot_diff_sharpe(net2[oos], spy[oos], rf)
        results["D"]["variants"][k] = e
    diag = {}
    for t in ("SPY", "QQQ"):
        hold = pd.Series(tom_flags(idx, 1, 3), index=idx)
        for label, mask in (("IS", is_), ("OOS", oos), ("FULL", np.ones(len(idx), dtype=bool))):
            mask = pd.Series(np.asarray(mask), index=idx)
            ex = ret[t] - rf
            diag["%s|%s" % (t, label)] = {
                "tom_mean_bps": float(ex[mask & hold].mean() * 1e4),
                "other_mean_bps": float(ex[mask & ~hold].mean() * 1e4),
                "tom_days": int((mask & hold).sum()),
                "tom_share_of_total_excess": float(ex[mask & hold].sum() / ex[mask].sum()),
            }
    # month-end bond/equity rebalancing diagnostic: equity-minus-bond return over the month
    # vs SPY return on the last 3 trading days (pension rebalancing pressure)
    m = idx.to_period("M")
    from_end = pd.Series(pd.DataFrame({"m": m}, index=idx).groupby("m").cumcount().values, index=idx)
    cnt = pd.Series(m, index=idx).groupby(m).transform("size")
    last3 = (cnt.values - from_end.values) <= 3
    rows = []
    months = sorted(set(m))
    for mm in months:
        sel = m == mm
        if sel.sum() < 10:
            continue
        spy_m = float((1 + ret["SPY"][sel].fillna(0)).prod() - 1)
        tlt_m = float((1 + ret["TLT"][sel].fillna(0)).prod() - 1)
        l3 = sel & last3
        # month-to-date before last 3 days
        pre = sel & ~last3
        rows.append({"month": str(mm), "rel_pre": float((1 + ret["SPY"][pre].fillna(0)).prod() - (1 + ret["TLT"][pre].fillna(0)).prod()),
                     "spy_last3": float((1 + ret["SPY"][l3].fillna(0)).prod() - 1),
                     "tlt_last3": float((1 + ret["TLT"][l3].fillna(0)).prod() - 1)})
    md = pd.DataFrame(rows)
    md["oos"] = md["month"] >= "2021-01"
    reb = {}
    for label, sub in (("IS", md[~md["oos"]]), ("OOS", md[md["oos"]])):
        reb[label] = {"n_months": int(len(sub)),
                      "corr_relpre_vs_spy_last3": float(sub["rel_pre"].corr(sub["spy_last3"])),
                      "corr_relpre_vs_tlt_last3": float(sub["rel_pre"].corr(sub["tlt_last3"])),
                      "spy_last3_mean_bps_after_equity_outperf": float(sub[sub["rel_pre"] > 0]["spy_last3"].mean() * 1e4),
                      "spy_last3_mean_bps_after_equity_underperf": float(sub[sub["rel_pre"] <= 0]["spy_last3"].mean() * 1e4)}
    results["D"]["day_diagnostic"] = diag
    results["D"]["rebalance_diagnostic"] = reb

    yearly = {}
    sel = {"A": vA[bestA][:2], "B": vB[bestB][:2], "C": vC[results["C"]["selected"]], "D": vD[bestD][:2]}
    for nm, (g, tr) in sel.items():
        net = apply_costs(g, tr, 2.0)
        yearly[nm] = {int(yr): float((1 + net[net.index.year == yr]).prod() - 1) for yr in range(2015, 2027)}
    yearly["SPY"] = {int(yr): float((1 + spy[spy.index.year == yr].fillna(0)).prod() - 1) for yr in range(2015, 2027)}
    yearly["TBILL"] = {int(yr): float((1 + rf[rf.index.year == yr]).prod() - 1) for yr in range(2015, 2027)}
    results["yearly_net_2bp"] = yearly

    results["meta"]["runtime_s"] = time.time() - t0
    OUT_JSON.write_text(json.dumps(results, indent=1, default=float))
    print(json.dumps({"selected": {"A": bestA, "B": bestB, "Brev": bestB_rev, "Bts": bestB_ts,
                                   "C": results["C"]["selected"], "D": bestD},
                      "runtime_s": results["meta"]["runtime_s"]}, indent=1))


if __name__ == "__main__":
    main()
