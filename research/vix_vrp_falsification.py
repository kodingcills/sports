#!/usr/bin/env python3
"""VIX term-structure / volatility risk premium (VRP) harvest falsification.

$0 offline study. Data: Yahoo Finance public chart JSON (daily OHLCV + adjclose) for
^VIX, ^VIX3M, ^VVIX, SVXY, SVIX, VIXY, VXX, SPY, TLT, SHY; FRED DGS3MO reused from
data/spl101/. Cached under data/spl103/ (gitignored).

Protocol
- Signals computed at the close of day t from data through t only.
- Execution: NEXT-CLOSE (trade at close t+1) and NEXT-OPEN (trade at open t+1), both tested.
- Parameter selection strictly on 2015-03-02 .. 2020-12-31 (net Sharpe at 5 bp round trip,
  next-close execution). Held-out OOS 2021-01-04 .. 2026-12-24.
- SVIX (launched 2022-03-30) tested 2022-03-31 .. 2026-12-24 with pre-registered rules only.
- Costs 5 and 15 bp round trip on traded notional. 10-day circular block bootstrap, 2000 resamples.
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
CACHE = ROOT / "data" / "spl103"
OUT_JSON = CACHE / "results.json"

TICKERS = ["^VIX", "^VIX3M", "^VVIX", "SVXY", "SVIX", "VIXY", "VXX", "SPY", "TLT", "SHY"]
START = "2015-01-01"
END = "2026-12-26"
IS_EVAL_START = "2015-03-02"
IS_END = "2020-12-31"
OOS_START = "2021-01-01"
SVIX_START = "2022-03-31"
SVXY_HALF_DATE = "2018-02-28"   # first session after the -1x -> -0.5x change (Feb 27, 2018 close)
ANN = 252
N_BOOT = 2000
BLOCK = 10
SEED = 20261227


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def load():
    CACHE.mkdir(parents=True, exist_ok=True)
    p1 = int(pd.Timestamp(START, tz="UTC").timestamp())
    p2 = int(pd.Timestamp("2026-12-28", tz="UTC").timestamp())
    calls = 0
    raw = {}
    for t in TICKERS:
        f = CACHE / ("yahoo_" + t + ".json")
        if not f.exists():
            f.write_bytes(_get("https://query1.finance.yahoo.com/v8/finance/chart/" + urllib.request.quote(t) +
                               "?period1=%d&period2=%d&interval=1d&events=div%%2Csplit" % (p1, p2)))
            calls += 1
            time.sleep(0.4)
        d = json.loads(f.read_text())["chart"]["result"][0]
        q = d["indicators"]["quote"][0]
        idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
        df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
                           "adjclose": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx)
        df = df[~df.index.duplicated(keep="last")]
        raw[t] = df[(df.index >= START) & (df.index <= END)]
    ff = CACHE / "DGS3MO.csv"
    if not ff.exists():
        ff.write_bytes(_get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO"))
        calls += 1
    tb = pd.read_csv(ff, na_values=["."])
    tb.columns = ["date", "rate"]
    tb["date"] = pd.to_datetime(tb["date"])
    tb = tb.set_index("date")["rate"].astype(float)
    return raw, tb, calls


def panel(raw, tb):
    cal = raw["SPY"].dropna(subset=["close"]).index
    P = {}
    for t in TICKERS:
        df = raw[t].reindex(cal)
        P[t] = df
    ac = pd.DataFrame({t: P[t]["adjclose"] for t in TICKERS})
    ao = pd.DataFrame({t: P[t]["open"] * P[t]["adjclose"] / P[t]["close"] for t in TICKERS})
    # indices: forward-fill isolated missing closes causally (VVIX has 8 gaps)
    for t in ["^VIX", "^VIX3M", "^VVIX"]:
        ac[t] = ac[t].ffill()
    y = tb.reindex(cal.union(tb.index)).ffill().reindex(cal)
    rf = ((y.shift(1) / 100.0) / ANN).bfill()
    return cal, ac, ao, rf, y


# ------------------------------------------------------------------ signals
def build_signals(ac):
    vix = ac["^VIX"]
    vix3m = ac["^VIX3M"]
    vvix = ac["^VVIX"]
    spy_r = ac["SPY"].pct_change()
    rv21 = spy_r.rolling(21, min_periods=21).std(ddof=1) * math.sqrt(ANN) * 100.0
    s = pd.DataFrame(index=ac.index)
    s["vix"] = vix
    s["vix3m"] = vix3m
    s["vvix"] = vvix
    s["ratio"] = vix / vix3m
    s["rv21"] = rv21
    s["vrp"] = vix - rv21
    s["vvix_vix"] = vvix / vix
    return s


def risk_on_series(sig, rule):
    """Boolean risk-on flag decided at close t. NaN inputs -> risk-off."""
    kind = rule[0]
    if kind == "bh":
        on = pd.Series(True, index=sig.index)
    elif kind == "ratio":
        on = sig["ratio"] < rule[1]
    elif kind == "ratio_vrp":
        on = (sig["ratio"] < rule[1]) & (sig["vrp"] > rule[2])
    elif kind == "ratio_vix":
        on = (sig["ratio"] < rule[1]) & (sig["vix"] < rule[2])
    elif kind == "ratio_vvix":
        on = (sig["ratio"] < rule[1]) & (sig["vvix"] < rule[2])
    elif kind == "vix":
        on = sig["vix"] < rule[1]
    else:
        raise ValueError(rule)
    if kind == "bh":
        return on.astype(float)
    valid = sig[["ratio", "vrp", "vvix"]].notna().all(axis=1)
    return (on & valid).astype(float)


# ------------------------------------------------------------------ execution
def simulate(target, ac, ao, rf, mode):
    """target: DataFrame of weights decided at close t (columns = risky assets, rest in T-bills).
    Returns gross daily return and traded notional per day.
    NEXT-CLOSE: trade at close t+1 -> weights decided at t are held close t+1 .. close t+2.
    NEXT-OPEN: trade at open t+1 -> overnight into t+1 held by weights decided at t-1,
               open t+1 .. close t+1 held by weights decided at t.
    """
    cols = list(target.columns)
    T = target.fillna(0.0)
    cc = ac[cols].pct_change(fill_method=None).fillna(0.0)
    on = (ao[cols] / ac[cols].shift(1) - 1.0).fillna(0.0)
    intr = (ac[cols] / ao[cols] - 1.0).fillna(0.0)
    if mode == "close":
        W = T.shift(2).fillna(0.0)
        gross = (W * cc).sum(axis=1) + (1.0 - W.sum(axis=1)) * rf
        traded = (T.shift(1) - T.shift(2)).abs().sum(axis=1).fillna(0.0)
    elif mode == "open":
        W_on = T.shift(2).fillna(0.0)
        W_in = T.shift(1).fillna(0.0)
        half = rf / 2.0
        r_on = (W_on * on).sum(axis=1) + (1.0 - W_on.sum(axis=1)) * half
        r_in = (W_in * intr).sum(axis=1) + (1.0 - W_in.sum(axis=1)) * half
        gross = (1.0 + r_on) * (1.0 + r_in) - 1.0
        traded = (W_in - W_on).abs().sum(axis=1).fillna(0.0)
    else:
        raise ValueError(mode)
    return gross, traded


def make_target(on_flag, short_asset, off_alloc, idx):
    cols = sorted(set([short_asset, "SPY", "TLT"]))
    T = pd.DataFrame(0.0, index=idx, columns=cols)
    T[short_asset] = on_flag
    off = 1.0 - on_flag
    if off_alloc == "TBILL":
        pass
    elif off_alloc == "TLT":
        T["TLT"] += off
    elif off_alloc == "SPY":
        T["SPY"] += off
    elif off_alloc == "BLEND":
        T["SPY"] += 0.5 * off
        T["TLT"] += 0.5 * off
    else:
        raise ValueError(off_alloc)
    return T


def simulate_same_close(target, ac, rf):
    """NON-EXECUTABLE diagnostic ceiling: trade at the close t that produced the signal.
    Weights decided at close t are held close t .. close t+1. Not attainable in practice
    (the VIX close is only final after the equity close, and MOC orders must be in earlier)."""
    cols = list(target.columns)
    T = target.fillna(0.0)
    cc = ac[cols].pct_change(fill_method=None).fillna(0.0)
    W = T.shift(1).fillna(0.0)
    gross = (W * cc).sum(axis=1) + (1.0 - W.sum(axis=1)) * rf
    traded = (T - T.shift(1)).abs().sum(axis=1).shift(1).fillna(0.0)
    return gross, traded


def apply_costs(gross, traded, rt_bps):
    return gross - traded * (rt_bps / 2.0) / 1e4


# ------------------------------------------------------------------ metrics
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
    dstd = math.sqrt((np.minimum(ex, 0) ** 2).sum() / n) * math.sqrt(ANN)
    sortino = float(ex.mean() * ANN / dstd) if dstd > 0 else float("nan")
    eq = (1 + r).cumprod()
    mdd = float((eq / eq.cummax() - 1).min())
    s = spy.reindex(r.index)
    sx = s - rf_
    if r.std() > 0 and sx.std() > 0:
        beta, alpha = np.polyfit(sx.values, ex.values, 1)
        corr = float(np.corrcoef(r.values, s.values)[0, 1])
    else:
        beta, alpha, corr = 0.0, float(ex.mean()), float("nan")
    out = {"n_days": n, "cagr": cagr, "tbill_cagr": rf_cagr, "excess_cagr_vs_tbill": cagr - rf_cagr,
           "vol": vol, "sharpe": sharpe, "sortino": sortino, "max_dd": mdd,
           "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
           "alpha_vs_spy_ann": float(alpha * ANN), "beta_vs_spy": float(beta), "spy_corr": corr,
           "skew": float(r.skew()), "worst_day": float(r.min())}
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
    sh, al = [], []
    for _ in range(N_BOOT):
        ii = block_indices(n, rng)
        sh.append(_sharpe(ex[ii]))
        b, a = np.polyfit(sx[ii], ex[ii], 1)
        al.append(a * ANN)
    q = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return {"sharpe_ci": q(sh), "alpha_ci": q(al)}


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
    return {"diff": float(_sharpe(e1) - _sharpe(e2)), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def breakeven_rt_bps(gross, traded, rf, mask):
    ex0 = (gross[mask] - rf[mask]).mean() * ANN
    drag = traded[mask].mean() * ANN / 1e4 / 2.0
    if drag <= 0:
        return None
    return float(ex0 / drag)


def cum(r):
    return float((1 + r.fillna(0)).prod() - 1)


def evaluate(gross, traded, rf, spy, mask, full_ci=True):
    out = {}
    for c in (5.0, 15.0):
        net = apply_costs(gross, traded, c)
        p = perf(net[mask], rf, spy, traded)
        if full_ci:
            p.update(boot_ci(net[mask], rf, spy))
            p["sharpe_diff_vs_spy"] = boot_diff_sharpe(net[mask], spy[mask], rf)
        out["rt%d" % int(c)] = p
    g0 = perf(gross[mask], rf, spy, traded)
    out["rt0"] = {k: g0[k] for k in ("cagr", "sharpe", "max_dd")}
    out["breakeven_rt_bps_vs_tbill"] = breakeven_rt_bps(gross, traded, rf, mask)
    return out


def window_ret(series_by_cost, a, b):
    return {k: cum(v.loc[a:b]) for k, v in series_by_cost.items()}


def main():
    t0 = time.time()
    raw, tb, calls = load()
    cal, ac, ao, rf, y = panel(raw, tb)
    sig = build_signals(ac)
    idx = cal
    spy = ac["SPY"].pct_change()
    is_mask = (idx >= IS_EVAL_START) & (idx <= IS_END)
    oos_mask = idx >= OOS_START
    svix_mask = idx >= SVIX_START
    res = {"meta": {"download_calls": calls, "calendar_start": str(idx[0].date()), "calendar_end": str(idx[-1].date()),
                    "n_days": int(len(idx)), "is": [IS_EVAL_START, IS_END, int(is_mask.sum())],
                    "oos": [str(idx[oos_mask][0].date()), str(idx[-1].date()), int(oos_mask.sum())],
                    "svix_window": [str(idx[svix_mask][0].date()), str(idx[-1].date()), int(svix_mask.sum())]}}

    # data diagnostics
    vixy_r = ac["VIXY"].pct_change()
    lev = {}
    for asset in ("SVXY", "SVIX"):
        rr = ac[asset].pct_change()
        lev[asset] = {}
        for yr in range(2015, 2027):
            m = (idx.year == yr) & rr.notna() & vixy_r.notna()
            if m.sum() > 20:
                lev[asset][yr] = float(np.cov(vixy_r[m], rr[m])[0, 1] / np.var(vixy_r[m], ddof=1))
    res["leverage_beta_vs_vixy"] = lev
    res["signal_summary"] = {
        "share_backwardation_ratio_ge_1": {lab: float((sig["ratio"][m] >= 1).mean()) for lab, m in
                                           (("IS", is_mask), ("OOS", oos_mask))},
        "mean_vrp": {lab: float(sig["vrp"][m].mean()) for lab, m in (("IS", is_mask), ("OOS", oos_mask))},
        "share_vrp_positive": {lab: float((sig["vrp"][m] > 0).mean()) for lab, m in (("IS", is_mask), ("OOS", oos_mask))},
    }

    # benchmarks
    bench = {}
    for b in ("SPY", "TLT", "SHY", "SVXY", "VIXY"):
        r = ac[b].pct_change()
        bench[b] = {lab: perf(r[m], rf, spy) for lab, m in (("IS", is_mask), ("OOS", oos_mask))}
        bench[b]["SVIXWIN"] = perf(r[svix_mask], rf, spy)
    r = ac["SVIX"].pct_change()
    bench["SVIX"] = {"SVIXWIN": perf(r[svix_mask], rf, spy)}
    bench["SVIX"]["SVIXWIN"].update(boot_ci(r[svix_mask], rf, spy))
    for b in ("SPY",):
        for lab, m in (("IS", is_mask), ("OOS", oos_mask), ("SVIXWIN", svix_mask)):
            bench[b][lab].update(boot_ci(spy[m], rf, spy))
    for lab, m in (("IS", is_mask), ("OOS", oos_mask), ("SVIXWIN", svix_mask)):
        bench.setdefault("TBILL", {})[lab] = {"cagr": float((1 + rf[m]).prod() ** (ANN / m.sum()) - 1)}
    res["benchmarks"] = bench

    # ---------------- SVXY variant grid
    rules = [("bh",)]
    rules += [("ratio", t) for t in (0.85, 0.90, 0.95, 1.00, 1.05, 1.10)]
    rules += [("ratio_vrp", 1.00, k) for k in (0.0, 2.0, 4.0)]
    rules += [("ratio_vix", 1.00, k) for k in (20.0, 25.0, 30.0)]
    rules += [("ratio_vvix", 1.00, k) for k in (100.0, 120.0)]
    rules += [("vix", k) for k in (20.0, 25.0, 30.0)]
    offs = ["TBILL", "TLT", "SPY", "BLEND"]
    modes = ["close", "open"]

    runs = {}
    for rule in rules:
        on = risk_on_series(sig, rule)
        for off in offs:
            if rule == ("bh",) and off != "TBILL":
                continue
            T = make_target(on, "SVXY", off, idx)
            for mode in modes:
                g, tr = simulate(T, ac, ao, rf, mode)
                runs[(rule, off, mode)] = (g, tr, on)

    def rname(rule):
        return "_".join(str(x) for x in rule)

    grid = {}
    for (rule, off, mode), (g, tr, on) in runs.items():
        net = apply_costs(g, tr, 5.0)
        p_is = perf(net[is_mask], rf, spy, tr)
        grid["%s|%s|%s" % (rname(rule), off, mode)] = {
            "is_sharpe_5bp": p_is["sharpe"], "is_cagr_5bp": p_is["cagr"], "is_max_dd": p_is["max_dd"],
            "risk_on_share_is": float(on[is_mask].mean()), "risk_on_share_oos": float(on[oos_mask].mean())}
    res["grid"] = grid

    # selection on IS, next-close, 5 bp
    def pick(pred):
        cands = {k: v for k, v in grid.items() if pred(k)}
        return max(cands, key=lambda k: cands[k]["is_sharpe_5bp"])

    sel = {
        "b_contango_tbill": pick(lambda k: k.split("|")[0].startswith("ratio") and k.split("|")[1] == "TBILL" and k.endswith("|close")),
        "b_ratio_only_tbill": pick(lambda k: k.split("|")[0].startswith("ratio_") and not k.split("|")[0].startswith("ratio_v") and k.split("|")[1] == "TBILL" and k.endswith("|close")),
        "c_contango_offrisk": pick(lambda k: k.split("|")[0].startswith("ratio") and k.split("|")[1] in ("TLT", "SPY", "BLEND") and k.endswith("|close")),
        "any_filter_tbill": pick(lambda k: k.split("|")[1] == "TBILL" and k.endswith("|close") and not k.startswith("bh")),
        "b_contango_tbill_open_selected": pick(lambda k: k.split("|")[0].startswith("ratio") and k.split("|")[1] == "TBILL" and k.endswith("|open")),
    }
    res["selected"] = sel

    # full evaluation of every SVXY variant (compact) OOS
    allev = {}
    for (rule, off, mode), (g, tr, on) in runs.items():
        key = "%s|%s|%s" % (rname(rule), off, mode)
        net5 = apply_costs(g, tr, 5.0)
        net15 = apply_costs(g, tr, 15.0)
        p5 = perf(net5[oos_mask], rf, spy, tr)
        p15 = perf(net15[oos_mask], rf, spy, tr)
        allev[key] = {"oos_cagr_5": p5["cagr"], "oos_sharpe_5": p5["sharpe"], "oos_mdd_5": p5["max_dd"],
                      "oos_cagr_15": p15["cagr"], "oos_sharpe_15": p15["sharpe"],
                      "is_sharpe_5": grid[key]["is_sharpe_5bp"]}
    res["all_variants_oos"] = allev

    # detailed evaluation for headline strategies
    headline = {"a_bh_svxy": (("bh",), "TBILL")}
    for nm in ("b_contango_tbill", "b_ratio_only_tbill", "c_contango_offrisk", "any_filter_tbill"):
        rn, off, _ = sel[nm].split("|")
        rule = None
        for rr in rules:
            if rname(rr) == rn:
                rule = rr
        headline[nm] = (rule, off)
    # pre-registered plain contango (ratio<1.0) references
    headline["prereg_ratio1_tbill"] = (("ratio", 1.00), "TBILL")
    headline["prereg_ratio1_tlt"] = (("ratio", 1.00), "TLT")
    headline["prereg_ratio1_blend"] = (("ratio", 1.00), "BLEND")

    detail = {}
    stress = {
        "volmageddon_feb2018": ("2018-02-01", "2018-02-09"),
        "volmageddon_peak_to_trough": ("2018-01-26", "2018-02-08"),
        "q4_2018": ("2018-10-01", "2018-12-24"),
        "covid_feb_mar_2020": ("2020-02-19", "2020-03-23"),
        "covid_2020_full": ("2020-01-02", "2020-12-31"),
        "aug2024_yen_carry": ("2024-07-31", "2024-08-09"),
        "apr2025_tariffs": ("2025-04-02", "2025-04-10"),
        "year_2022": ("2022-01-03", "2022-12-30"),
    }
    for nm, (rule, off) in headline.items():
        detail[nm] = {"rule": rname(rule), "off": off}
        for mode in modes:
            g, tr, on = runs[(rule, off, mode)]
            d = {"IS": evaluate(g, tr, rf, spy, is_mask), "OOS": evaluate(g, tr, rf, spy, oos_mask)}
            for lab, (a, b) in (("OOS_2021_2022", ("2021-01-01", "2022-12-31")), ("OOS_2023_2026", ("2023-01-01", "2026-12-31"))):
                m = (idx >= a) & (idx <= b)
                net5 = apply_costs(g, tr, 5.0)
                d[lab] = {k: v for k, v in perf(net5[m], rf, spy, tr).items() if k in ("cagr", "sharpe", "max_dd")}
            sbc = {"gross": g, "net5": apply_costs(g, tr, 5.0), "net15": apply_costs(g, tr, 15.0)}
            d["stress"] = {k: window_ret(sbc, a, b) for k, (a, b) in stress.items()}
            d["yearly_net5"] = {int(yr): cum(sbc["net5"][idx.year == yr]) for yr in range(2015, 2027)}
            detail[nm][mode] = d
    res["headline"] = detail

    # ---------------- SVIX pre-registered (2022-2026)
    svix_rules = {
        "bh_svix": (("bh",), "TBILL"),
        "prereg_ratio1_tbill": (("ratio", 1.00), "TBILL"),
        "prereg_ratio1_tlt": (("ratio", 1.00), "TLT"),
        "prereg_ratio1_blend": (("ratio", 1.00), "BLEND"),
        "prereg_ratio095_tbill": (("ratio", 0.95), "TBILL"),
        "prereg_ratio1_vrp0_tbill": (("ratio_vrp", 1.00, 0.0), "TBILL"),
    }
    sv = {}
    for nm, (rule, off) in svix_rules.items():
        on = risk_on_series(sig, rule)
        T = make_target(on, "SVIX", off, idx)
        sv[nm] = {"rule": rname(rule), "off": off, "risk_on_share": float(on[svix_mask].mean())}
        for mode in modes:
            g, tr = simulate(T, ac, ao, rf, mode)
            d = {"SVIXWIN": evaluate(g, tr, rf, spy, svix_mask)}
            sbc = {"gross": g, "net5": apply_costs(g, tr, 5.0), "net15": apply_costs(g, tr, 15.0)}
            d["stress"] = {k: window_ret(sbc, a, b) for k, (a, b) in stress.items() if a >= "2022"}
            d["yearly_net5"] = {int(yr): cum(sbc["net5"][(idx.year == yr) & svix_mask]) for yr in range(2022, 2027)}
            sv[nm][mode] = d
    # SVXY over the same SVIX window for apples-to-apples
    for nm in ("a_bh_svxy", "prereg_ratio1_tbill", "b_contango_tbill"):
        rule, off = headline[nm]
        for mode in modes:
            g, tr, on = runs[(rule, off, mode)]
            sv.setdefault("SVXY_same_window", {})[nm + "|" + mode] = evaluate(g, tr, rf, spy, svix_mask, full_ci=False)
    res["svix"] = sv

    # benchmark stress windows and yearly
    bs = {}
    for b in ("SPY", "TLT", "SVXY", "SVIX", "VIXY"):
        rr = ac[b].pct_change()
        bs[b] = {k: cum(rr.loc[a:bb]) for k, (a, bb) in stress.items()}
        bs[b]["yearly"] = {int(yr): cum(rr[idx.year == yr]) for yr in range(2015, 2027)}
    bs["TBILL"] = {k: cum(rf.loc[a:bb]) for k, (a, bb) in stress.items()}
    res["benchmark_stress"] = bs

    # ---------------- execution-lag anatomy around stress events
    anat = {}
    events = {"feb2018": ("2018-01-30", "2018-02-09"), "covid2020": ("2020-02-19", "2020-03-25"),
              "aug2024": ("2024-07-25", "2024-08-09"), "apr2025": ("2025-03-28", "2025-04-10")}
    for ev, (a, b) in events.items():
        rows = pd.DataFrame(index=idx[(idx >= a) & (idx <= b)])
        for c in ("vix", "vix3m", "ratio", "vrp", "vvix"):
            rows[c] = sig[c].reindex(rows.index)
        for asset in ("SVXY", "SVIX"):
            rows[asset + "_on"] = (ao[asset] / ac[asset].shift(1) - 1.0).reindex(rows.index)
            rows[asset + "_cc"] = ac[asset].pct_change().reindex(rows.index)
        rows["SPY_cc"] = spy.reindex(rows.index)
        for nm in ("b_contango_tbill", "prereg_ratio1_tbill"):
            rule, off = headline[nm]
            rows[nm + "_signal_on"] = risk_on_series(sig, rule).reindex(rows.index)
            for mode in modes:
                g, tr, on = runs[(rule, off, mode)]
                rows[nm + "_" + mode + "_gross"] = g.reindex(rows.index)
        anat[ev] = {str(k.date()): {c: (None if pd.isna(v) else float(v)) for c, v in row.items()} for k, row in rows.iterrows()}
    res["stress_anatomy"] = anat

    # gap decomposition: how much of SVXY/SVIX losses on the worst days happened overnight
    worst = {}
    for asset in ("SVXY", "SVIX"):
        rr = ac[asset].pct_change().dropna()
        onr = (ao[asset] / ac[asset].shift(1) - 1.0)
        for dt in rr.nsmallest(8).index:
            worst["%s %s" % (asset, dt.date())] = {"cc": float(rr[dt]), "overnight": float(onr[dt]),
                                                  "intraday": float(ac[asset][dt] / ao[asset][dt] - 1.0),
                                                  "ratio_prev_close": float(sig["ratio"].shift(1)[dt])}
    res["worst_days_gap_decomposition"] = worst


    # ---------------- non-executable same-close ceiling diagnostic
    ceil = {}
    ceil_specs = []
    for nm, (rule, off) in headline.items():
        ceil_specs.append(("SVXY|" + nm, "SVXY", rule, off, oos_mask))
    for nm, (rule, off) in svix_rules.items():
        ceil_specs.append(("SVIX|" + nm, "SVIX", rule, off, svix_mask))
    for key, asset, rule, off, m in ceil_specs:
        on = risk_on_series(sig, rule)
        T = make_target(on, asset, off, idx)
        g, tr = simulate_same_close(T, ac, rf)
        e = evaluate(g, tr, rf, spy, m)
        ceil[key] = {"rule": rname(rule), "off": off,
                     "rt5": {k: e["rt5"][k] for k in ("cagr", "excess_cagr_vs_tbill", "sharpe", "sharpe_ci", "max_dd", "calmar",
                                                     "alpha_vs_spy_ann", "alpha_ci", "sharpe_diff_vs_spy")},
                     "rt15": {k: e["rt15"][k] for k in ("cagr", "sharpe", "max_dd")}}
        ceil[key]["stress_net5"] = {k: cum(apply_costs(g, tr, 5.0).loc[a:b]) for k, (a, b) in stress.items() if (asset == "SVXY" or a >= "2022")}
    res["same_close_ceiling_non_executable"] = ceil

    # forward SVXY return by VIX/VIX3M bucket (diagnostic of regime flip)
    bk = pd.cut(sig["ratio"], [0, 0.85, 0.9, 0.95, 1.0, 1.05, 10])
    fwd = {}
    for lag, lab_l in ((1, "next_day_t+1"), (2, "next_close_aligned_t+2")):
        fr = ac["SVXY"].pct_change().shift(-lag)
        fwd[lab_l] = {lab: {str(k): {"mean_bps": float(fr[mm & (bk == k)].mean() * 1e4), "n": int((mm & (bk == k)).sum())}
                            for k in bk.cat.categories} for lab, mm in (("IS", is_mask), ("OOS", oos_mask))}
    res["forward_svxy_by_ratio_bucket"] = fwd
    res["ratio_quantiles"] = {lab: {str(q): float(sig["ratio"][mm].quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
                             for lab, mm in (("IS", is_mask), ("OOS", oos_mask))}

    res["meta"]["runtime_s"] = time.time() - t0
    OUT_JSON.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"selected": sel, "runtime_s": res["meta"]["runtime_s"], "calls": calls}, indent=1))


if __name__ == "__main__":
    main()
