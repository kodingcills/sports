#!/usr/bin/env python3
"""Adversarial executability audit of the 147efcf G10+EM FX carry CONDITIONAL lead.

Checks
  1. Real US-listed ETF total-return replication (CEW / EMLC / ELD vs FXY / FXF / FXE / UUP),
     net of short borrow fees, spreads and with DGS3MO collateral accounting; CEW vs the
     synthetic onshore-rate EM basket (MXN+BRL+ZAR) leakage.
  2. Brazil T-bill rate sensitivity, EM broker / NDF cost-stress sweep with break-even
     financing haircuts, and the US-retail-tradable subset (ex-BRL, ex-KRW).
  3. Full-cycle 2000-2026 regime / crash audit and 10% inverse-vol targeting.

$0 offline study. Reuses data/spl125 (FRED), data/spl117 (DGS3MO, SPY) and Yahoo daily
adjclose for currency / EM local-debt ETFs cached in data/spl126.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/fx_carry_executability_audit.py
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D125 = ROOT / "data" / "spl125"
D126 = ROOT / "data" / "spl126"
OUT = D126 / "results.json"
ANN = 252
SEED = 20261228
N_BOOT = 2000
START = pd.Timestamp("2000-01-03")
IS_END = pd.Timestamp("2020-12-31")
OOS_START = pd.Timestamp("2021-01-04")

spec = importlib.util.spec_from_file_location("fx125", ROOT / "research" / "fx_carry_momentum_falsification.py")
fx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fx)

sharpe, cagr, maxdd, ann_vol = fx.sharpe, fx.cagr, fx.maxdd, fx.ann_vol


def boot(r, seed=SEED):
    rng = np.random.default_rng(seed)
    sh, mu = fx.block_boot(r, rng, n_boot=N_BOOT, block=20)
    return {"sharpe_ci": [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))],
            "p_one_sided_mean_gt0": float((mu <= 0).mean())}


def stats(r, with_boot=True):
    r = pd.Series(r).dropna()
    out = {"n_days": int(len(r)), "start": str(r.index[0].date()), "end": str(r.index[-1].date()),
           "sharpe": sharpe(r), "cagr": cagr(r), "ann_ret": float(r.mean() * ANN), "vol": ann_vol(r), "maxdd": maxdd(r)}
    if with_boot and len(r) > 60:
        out.update(boot(r))
    return out


def split(r):
    r = pd.Series(r).dropna()
    return {"IS": stats(r[r.index <= IS_END]), "OOS": stats(r[r.index >= OOS_START]), "FULL": stats(r[r.index >= START])}


def yearly(r):
    r = pd.Series(r).dropna()
    return {str(y): float((1 + g).prod() - 1) for y, g in r.groupby(r.index.year)}


def window(r, a, b):
    x = pd.Series(r).dropna()
    x = x[(x.index >= a) & (x.index <= b)]
    if len(x) == 0:
        return None
    eq = (1 + x).cumprod()
    return {"ret": float(eq.iloc[-1] - 1), "maxdd_in_window": float((eq / eq.cummax() - 1).min()),
            "start": str(x.index[0].date()), "end": str(x.index[-1].date())}


CRASH = {
    "GFC_2008_08_to_2009_03": ("2008-08-01", "2009-03-31"),
    "EM_bear_2011_2015": ("2011-01-01", "2015-12-31"),
    "COVID_2020_02_15_to_2020_04_30": ("2020-02-15", "2020-04-30"),
    "JPY_unwind_2024_07_15_to_2024_08_15": ("2024-07-15", "2024-08-15"),
}


def crashes(r):
    return {k: window(r, a, b) for k, (a, b) in CRASH.items()}


# ------------------------------------------------------------------ synthetic FX carry (147efcf engine)
def build_fx(brl_series=None):
    spots, meta, partial = fx.load_spots()
    cal = spots.index
    rates, notes = fx.build_rates(cal)
    if brl_series is not None:
        rates["BRL"] = fx.asof(fx.monthly_available(brl_series), cal) / 100.0
        notes["BRL"] = brl_series + " (Brazil T-bill, 45d lag)"
    dt = pd.Series(cal, index=cal).diff().dt.days.fillna(0)
    spot_ret = spots.pct_change(fill_method=None)
    carry_acc = rates.shift(1).sub(rates["USD"].shift(1), axis=0).mul(dt / 365.0, axis=0)
    total_ret = spot_ret + carry_acc[spots.columns]
    vol60 = total_ret.rolling(60, min_periods=40).std() * math.sqrt(ANN)
    return dict(spots=spots, cal=cal, rates=rates, notes=notes, dt=dt, spot_ret=spot_ret,
                carry_acc=carry_acc, total_ret=total_ret, vol60=vol60)


def carry_returns(fxd, universe, cost_bps=0.0, haircut_bp=0.0, scale=None, k=3):
    reb = fx.period_end_mask(fxd["cal"], "M")
    W = fx.ls_weights(fxd["rates"][universe], universe, reb, "EW", fxd["vol60"], k=k)
    r, info = fx.simulate(W, reb, fxd["total_ret"], fxd["dt"], cost_bps, haircut_bp, scale=scale)
    return r[r.index >= START], info, W


def run_pair(fxd, universe, cost_bps, k=3):
    """Returns at haircut 0 and the per-bp haircut drag series (haircut is linear, weights unaffected)."""
    r0, info, W = carry_returns(fxd, universe, cost_bps, 0.0, k=k)
    r100, _, _ = carry_returns(fxd, universe, cost_bps, 100.0, k=k)
    drag = (r0 - r100) / 100.0
    return r0, drag, info, W


def breakeven(r0, drag, period, criterion, lo=-200.0, hi=2000.0):
    """Smallest haircut (bps/yr) at which criterion(series) becomes False. None if never true at lo / always true at hi."""
    def ok(h):
        r = r0 - drag * h
        x = r[r.index <= IS_END] if period == "IS" else r[r.index >= OOS_START] if period == "OOS" else r[r.index >= START]
        return criterion(x)
    if not ok(lo):
        return None
    if ok(hi):
        return float("inf")
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 1)


def ci_low_pos(x):
    return boot(x)["sharpe_ci"][0] > 0


def cagr_pos(x):
    return cagr(x) > 0


def sharpe_pos(x):
    return sharpe(x) > 0


# ------------------------------------------------------------------ ETFs
def yahoo(t):
    d = json.loads(gzip.open(D126 / f"yahoo_{t}.json.gz").read())["chart"]["result"]
    if not d:
        return None
    d = d[0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    s = pd.Series(d["indicators"]["adjclose"][0]["adjclose"], index=idx, dtype=float).dropna()
    return s[~s.index.duplicated(keep="last")]


def load_tbill():
    x = pd.read_csv(ROOT / "data" / "spl117" / "DGS3MO.csv.gz", na_values=["."], index_col=0, parse_dates=True).iloc[:, 0]
    return x.astype(float).sort_index()


def etf_sim(rets, target, borrow_bp, spread_bps, rf_daily, short_proceeds_earn_rf=False):
    """Monthly rebalanced ETF portfolio. target: dict ticker -> weight (fraction of equity).
    Excess-over-cash convention (comparable to 147efcf): a fully collateralised long/short ETF book
    earns rf on equity + short proceeds and pays rf to finance the long leg, so net rf credit =
    rf * (1 + short - long) = 0 when long == short == 1. If short proceeds earn no rebate, the
    credit is rf * (1 - long). Borrow fee charged on short notional; spread on turnover."""
    cols = list(rets.columns)
    R = rets[cols].fillna(0.0).values
    idx = rets.index
    reb = fx.period_end_mask(idx, "M")
    tgt = np.array([target.get(c, 0.0) for c in cols])
    h = np.zeros(len(cols))
    out = np.zeros(len(idx))
    turn = 0.0
    long_notional = sum(v for v in target.values() if v > 0)
    short_notional = -sum(v for v in target.values() if v < 0)
    rf = rf_daily.reindex(idx).fillna(0.0).values
    for t in range(len(idx) - 1):
        cost = 0.0
        if reb[t] or t == 0:
            traded = np.abs(tgt - h).sum()
            cost = traded * spread_bps / 1e4
            turn += traded
            h = tgt.copy()
        pnl = float(np.dot(h, R[t + 1]))
        short_now = -h[h < 0].sum()
        long_now = h[h > 0].sum()
        borrow = short_now * borrow_bp / 1e4 / ANN
        # excess-over-cash: credit = rf * (short - long); = 0 for L/S with rebate, -rf for long-only
        if short_proceeds_earn_rf:
            credit = rf[t + 1] * (min(1.0 - long_now, 0.0) - 1.0)  # short proceeds idle, no rebate
        else:
            credit = rf[t + 1] * (short_now - long_now)
        out[t + 1] = pnl - cost - borrow + credit
        h = h * (1 + R[t + 1]) / (1 + pnl) if (1 + pnl) > 0 else h
    s = pd.Series(out, index=idx).iloc[1:]
    return s, {"turnover_per_yr": turn / (len(idx) / ANN), "long_notional": long_notional, "short_notional": short_notional}


def dynamic_etf(rets, rate_map, borrow_bp, spread_bps, rf_daily, k=2):
    """Each month-end rank available ETFs by the 45d-lagged short rate of the currency they hold;
    long top-k equal weight, short bottom-k equal weight (1x each side)."""
    cols = list(rets.columns)
    idx = rets.index
    R = rets[cols].fillna(0.0).values
    avail = rets[cols].notna().values
    reb = fx.period_end_mask(idx, "M")
    S = rate_map[cols].reindex(idx).values
    h = np.zeros(len(cols))
    out = np.zeros(len(idx))
    rf = rf_daily.reindex(idx).fillna(0.0).values
    holdings = []
    for t in range(len(idx) - 1):
        cost = 0.0
        if reb[t] or t == 0:
            ok = avail[t] & np.isfinite(S[t])
            names = [c for c, o in zip(cols, ok) if o]
            if len(names) >= 2 * k:
                order = sorted(names, key=lambda c: S[t][cols.index(c)])
                tgt = np.zeros(len(cols))
                for c in order[-k:]:
                    tgt[cols.index(c)] = 1.0 / k
                for c in order[:k]:
                    tgt[cols.index(c)] = -1.0 / k
                cost = np.abs(tgt - h).sum() * spread_bps / 1e4
                h = tgt
                holdings.append({"date": str(idx[t].date()), "long": order[-k:], "short": order[:k]})
        pnl = float(np.dot(h, R[t + 1]))
        short_now = -h[h < 0].sum()
        long_now = h[h > 0].sum()
        borrow = short_now * borrow_bp / 1e4 / ANN
        credit = rf[t + 1] * (short_now - long_now)
        out[t + 1] = pnl - cost - borrow + credit
        h = h * (1 + R[t + 1]) / (1 + pnl) if (1 + pnl) > 0 else h
    return pd.Series(out, index=idx).iloc[1:], holdings


def corr_spy(r, spy_ret):
    j = pd.concat([pd.Series(r), spy_ret], axis=1, join="inner").dropna()
    return float(j.corr().iloc[0, 1]) if len(j) > 10 else np.nan


def beta_alpha(y, x):
    j = pd.concat([y, x], axis=1, join="inner").dropna()
    j.columns = ["y", "x"]
    b, a = np.polyfit(j["x"], j["y"], 1)
    resid = j["y"] - a - b * j["x"]
    return {"beta": float(b), "alpha_ann": float(a * ANN), "r2": float(j.corr().iloc[0, 1] ** 2),
            "resid_vol": float(resid.std() * math.sqrt(ANN)), "corr": float(j.corr().iloc[0, 1]), "n": int(len(j))}


# ------------------------------------------------------------------ main
def main():
    res = {}
    fxd = build_fx()
    cal = fxd["cal"]
    spy = fx.load_spy()
    spy_ret = spy.pct_change(fill_method=None)

    # ---- reproduce 147efcf base sleeve
    base, base_info, base_W = carry_returns(fxd, fx.G10 + fx.EM, 5.0, 50.0)
    res["reproduction_carry_G10EM_M_EW_5bps_50bp"] = split(base)
    res["reproduction_carry_G10EM_M_EW_5bps_50bp"]["oos_years"] = yearly(base[base.index >= OOS_START])

    # =================================================================== 2. Brazil T-bill & cost stress
    fxb = build_fx("INTGSTBRM193N")
    G10EM = fx.G10 + fx.EM
    RETAIL_SUB = fx.G10 + ["MXN", "ZAR"]
    variants = {
        "base_overnight_BRL": (fxd, G10EM, 3),
        "tbill_BRL": (fxb, G10EM, 3),
        "retail_subset_exBRL_exKRW": (fxd, RETAIL_SUB, 3),
        "retail_subset_tbill_irrelevant_same": None,
    }
    variants.pop("retail_subset_tbill_irrelevant_same")
    stress = {}
    for vname, (fd, uni, k) in variants.items():
        stress[vname] = {}
        for sb in (5, 15, 25):
            r0, drag, info, W = run_pair(fd, uni, sb, k=k)
            grid = {}
            for hc in (0, 50, 100, 150, 200, 300, 400):
                r = r0 - drag * hc
                sp = split(r)
                grid[str(hc)] = {p: {kk: sp[p][kk] for kk in ("sharpe", "cagr", "maxdd", "sharpe_ci")} for p in ("IS", "OOS", "FULL")}
            be = {
                "oos_sharpe_ci_low_crosses_0": breakeven(r0, drag, "OOS", ci_low_pos),
                "full_sharpe_ci_low_crosses_0": breakeven(r0, drag, "FULL", ci_low_pos),
                "is_sharpe_ci_low_crosses_0": breakeven(r0, drag, "IS", ci_low_pos),
                "oos_cagr_crosses_0": breakeven(r0, drag, "OOS", cagr_pos),
                "full_cagr_crosses_0": breakeven(r0, drag, "FULL", cagr_pos),
                "oos_sharpe_crosses_0": breakeven(r0, drag, "OOS", sharpe_pos),
            }
            stress[vname][f"spot_{sb}bps"] = {"grid": grid, "breakeven_haircut_bps": be,
                                              "turnover_per_yr": info["turnover_per_yr"], "avg_gross": info["avg_gross"]}
        # primary-cost detail
        r, _, W = carry_returns(fd, uni, 5.0, 50.0, k=k)
        d = split(r)
        d["oos_years"] = yearly(r[r.index >= OOS_START])
        d["crashes"] = crashes(r)
        d["corr_spy_oos"] = corr_spy(r[r.index >= OOS_START], spy_ret)
        # holdings frequency OOS
        Wo = W[(W.index >= OOS_START)].dropna(how="all")
        d["oos_long_share"] = {c: float((Wo[c] > 0).mean()) for c in uni}
        d["oos_short_share"] = {c: float((Wo[c] < 0).mean()) for c in uni}
        stress[vname]["primary_5bps_50bp"] = d
    # BRL rate comparison
    rb_on = fxd["rates"]["BRL"]
    rb_tb = fxb["rates"]["BRL"]
    res["brl_rate_diff_tbill_minus_overnight_pp"] = {
        p: float((rb_tb - rb_on)[a:b].mean() * 100) for p, a, b in (("2000_2020", "2000", "2020"), ("2021_2026", "2021", "2026"))}
    res["stress"] = stress

    # =================================================================== 3. full cycle & vol targeting
    full = {}
    for label, cb, hc in (("gross_0bps_0bp", 0.0, 0.0), ("retail_5bps_50bp", 5.0, 50.0), ("retail_5bps_100bp", 5.0, 100.0),
                          ("em_stress_15bps_200bp", 15.0, 200.0), ("em_stress_25bps_300bp", 25.0, 300.0)):
        r, _, _ = carry_returns(fxd, G10EM, cb, hc)
        e = split(r)
        e["crashes"] = crashes(r)
        e["years"] = yearly(r)
        # 10% inverse-vol targeting, 60d trailing vol of the net strategy return, lag 1 day, cap 3x
        vol = r.rolling(60, min_periods=40).std() * math.sqrt(ANN)
        lev = (0.10 / vol).clip(upper=3.0).shift(1)
        rv = (r * lev).dropna()
        e["voltarget10"] = split(rv)
        e["voltarget10"]["crashes"] = crashes(rv)
        e["voltarget10"]["avg_leverage"] = {p: float(lev[lev.index <= IS_END].mean()) if p == "IS" else float(lev[lev.index >= OOS_START].mean()) for p in ("IS", "OOS")}
        full[label] = e
    # vol-targeted with leverage-change turnover cost approx: charge 5bp on |d lev| * gross(2)
    r, _, _ = carry_returns(fxd, G10EM, 5.0, 50.0)
    vol = r.rolling(60, min_periods=40).std() * math.sqrt(ANN)
    lev = (0.10 / vol).clip(upper=3.0).shift(1)
    lev_turn_cost = lev.diff().abs().fillna(0) * 2.0 * 5.0 / 1e4
    rv = (r * lev - lev_turn_cost).dropna()
    full["retail_5bps_50bp"]["voltarget10_with_leverage_turnover_cost"] = split(rv)
    res["full_cycle"] = full

    # =================================================================== 1. ETF replication
    tick = ["CEW", "EMLC", "ELD", "FXY", "FXF", "FXE", "UUP", "FXA", "FXB", "FXC"]
    px = {t: yahoo(t) for t in tick}
    res["dbv_status"] = "Yahoo chart API: 'No data found, symbol may be delisted'; Invesco DB G10 Currency Harvest liquidated 2023-03-10 (SEC post-effective amendment)"
    res["etf_coverage"] = {t: {"first": str(s.index[0].date()), "last": str(s.index[-1].date()), "n": int(len(s))} for t, s in px.items()}
    P = pd.DataFrame(px).sort_index()
    P = P[P.index.day_of_week < 5]
    etf_ret = P.pct_change(fill_method=None)
    tb = load_tbill()
    # daily rf accrual using calendar days between rows
    dcal = pd.Series(P.index, index=P.index).diff().dt.days.fillna(1)
    rf_lvl = tb.reindex(tb.index.union(P.index)).ffill().reindex(P.index).shift(1) / 100.0
    rf_daily = rf_lvl * dcal / 365.0

    ports = {
        "CEW_vs_FXY_FXF": {"CEW": 1.0, "FXY": -0.5, "FXF": -0.5},
        "EMLC_vs_FXY_FXF": {"EMLC": 1.0, "FXY": -0.5, "FXF": -0.5},
        "ELD_vs_FXY_FXF": {"ELD": 1.0, "FXY": -0.5, "FXF": -0.5},
        "CEW_vs_FXY_FXF_FXE": {"CEW": 1.0, "FXY": -1 / 3, "FXF": -1 / 3, "FXE": -1 / 3},
        "CEW_vs_UUP": {"CEW": 1.0, "UUP": -1.0},
        "CEW_long_only": {"CEW": 1.0},
        "EMLC_long_only": {"EMLC": 1.0},
    }
    etf_res = {}
    series_store = {}
    for pname, tgt in ports.items():
        legs = list(tgt)
        sub = etf_ret[legs].dropna()
        sub = sub[sub.index > sub.index[0]]
        etf_res[pname] = {"legs": tgt, "first_date": str(sub.index[0].date())}
        for bps in (50, 100, 200):
            s, info = etf_sim(sub, tgt, bps, 5.0, rf_daily)
            series_store[(pname, bps)] = s
            e = split(s)
            e["oos_years"] = yearly(s[s.index >= OOS_START])
            e["is_years"] = yearly(s[s.index <= IS_END])
            e["crashes"] = crashes(s)
            e["corr_spy_oos"] = corr_spy(s[s.index >= OOS_START], spy_ret)
            e["corr_spy_full"] = corr_spy(s, spy_ret)
            e["turnover_per_yr"] = info["turnover_per_yr"]
            # total-return view: add DGS3MO on equity
            tr = s + rf_daily.reindex(s.index).fillna(0)
            e["total_return_incl_tbill"] = {p: {"cagr": cagr(x)} for p, x in
                                            (("IS", tr[tr.index <= IS_END]), ("OOS", tr[tr.index >= OOS_START]), ("FULL", tr))}
            etf_res[pname][f"borrow_{bps}bp"] = e
        # pessimistic: short proceeds earn no rebate (cash-funded long, proceeds idle)
        if any(v < 0 for v in tgt.values()):
            s, _ = etf_sim(sub, tgt, 100, 5.0, rf_daily, short_proceeds_earn_rf=True)
            etf_res[pname]["borrow_100bp_no_short_rebate"] = split(s)
    # dynamic causal ETF carry
    ccy_etf = {"FXE": "EUR", "FXY": "JPY", "FXF": "CHF", "FXA": "AUD", "FXB": "GBP", "FXC": "CAD", "UUP": "USD"}
    rmap = pd.DataFrame({t: fxd["rates"][c] for t, c in ccy_etf.items()})
    em_avg = fxd["rates"][["MXN", "BRL", "ZAR"]].mean(axis=1)
    for kk in (1, 2):
        for with_cew in (True, False):
            cols = list(ccy_etf) + (["CEW"] if with_cew else [])
            rm = rmap.copy()
            if with_cew:
                rm["CEW"] = em_avg
            sub = etf_ret[cols]
            sub = sub[sub.index >= "2007-03-02"]
            for bps in (50, 100, 200):
                s, hold = dynamic_etf(sub, rm, bps, 5.0, rf_daily, k=kk)
                name = f"dyn_etf_carry_k{kk}_{'with' if with_cew else 'no'}CEW"
                e = split(s)
                e["oos_years"] = yearly(s[s.index >= OOS_START])
                e["crashes"] = crashes(s)
                e["corr_spy_oos"] = corr_spy(s[s.index >= OOS_START], spy_ret)
                if bps == 100:
                    ho = pd.DataFrame(hold)
                    ho = ho[ho["date"] >= "2021-01-01"]
                    e["oos_long_counts"] = pd.Series([x for l in ho["long"] for x in l]).value_counts().to_dict()
                    e["oos_short_counts"] = pd.Series([x for l in ho["short"] for x in l]).value_counts().to_dict()
                etf_res.setdefault(name, {})[f"borrow_{bps}bp"] = e
    res["etf"] = etf_res

    # ---- CEW vs synthetic EM basket leakage
    synth_em = fxd["total_ret"][["MXN", "BRL", "ZAR"]].mean(axis=1)  # excess over USD cash (spot + rate diff)
    synth_em_spot = fxd["spot_ret"][["MXN", "BRL", "ZAR"]].mean(axis=1)
    synth_tb = fxb["total_ret"][["MXN", "BRL", "ZAR"]].mean(axis=1)
    cew = etf_ret["CEW"]
    leak = {}
    for per, a, b in (("IS_2009_2020", "2009-06-03", "2020-12-31"), ("OOS_2021_2026", "2021-01-04", "2026-12-18"),
                      ("FULL_2009_2026", "2009-06-03", "2026-12-18")):
        j = pd.concat([cew, synth_em, synth_em_spot, synth_tb, rf_daily], axis=1, join="inner").dropna()
        j.columns = ["cew", "synth", "synth_spot", "synth_tb", "rf"]
        j = j[a:b]
        # CEW excess over T-bills (CEW holds T-bills as collateral, so its TR ~ T-bill + EM carry + EM spot - fees)
        cew_ex = j["cew"] - j["rf"]
        yrs = len(j) / ANN
        leak[per] = {
            "n": int(len(j)),
            "cew_total_cagr": cagr(j["cew"]), "cew_excess_cagr": cagr(cew_ex),
            "synth_em_excess_cagr": cagr(j["synth"]), "synth_em_tbill_excess_cagr": cagr(j["synth_tb"]),
            "synth_em_spot_only_cagr": cagr(j["synth_spot"]),
            "tbill_cagr": cagr(j["rf"]),
            "leakage_ann_arith_synth_minus_cew_excess": float((j["synth"] - cew_ex).mean() * ANN),
            "leakage_cagr_diff": cagr(j["synth"]) - cagr(cew_ex),
            "cew_excess_sharpe": sharpe(cew_ex), "synth_sharpe": sharpe(j["synth"]),
            "cew_vol": ann_vol(j["cew"]), "synth_vol": ann_vol(j["synth"]),
            "beta_cew_on_synth": beta_alpha(j["cew"], j["synth"]),
            "corr_cew_synth": float(j[["cew", "synth"]].corr().iloc[0, 1]),
            "yearly_cew_excess": yearly(cew_ex), "yearly_synth": yearly(j["synth"]),
        }
    # broader EM basket incl KRW and CEW-like diversified basket: compare to equal weight of all 4 EM
    synth4 = fxd["total_ret"][["MXN", "BRL", "ZAR", "KRW"]].mean(axis=1)
    j = pd.concat([cew, synth4, rf_daily], axis=1, join="inner").dropna()
    j = j["2021-01-04":"2026-12-18"]
    leak["OOS_2021_2026_vs_4EM_incl_KRW"] = {"synth4_excess_cagr": cagr(j.iloc[:, 1]), "cew_excess_cagr": cagr(j.iloc[:, 0] - j.iloc[:, 2]),
                                             "corr": float(j.iloc[:, [0, 1]].corr().iloc[0, 1])}
    res["cew_vs_synth"] = leak

    # leg decomposition and CEW exposure (monthly betas avoid the FRED-noon vs ETF-close timing mismatch)
    dec = {}
    Pm = pd.DataFrame(px)
    Mm = pd.concat([Pm.resample("ME").last().pct_change(fill_method=None),
                    fxd["spots"][["MXN", "BRL", "ZAR", "KRW"]].resample("ME").last().pct_change(fill_method=None).add_prefix("s_")], axis=1, sort=True)
    for per, a, b in (("IS_2009_2020", "2009-06-05", "2020-12-31"), ("OOS_2021_2026", "2021-01-04", "2026-12-18")):
        j = pd.concat([etf_ret[["CEW", "EMLC", "ELD", "FXY", "FXF", "FXE", "UUP"]], rf_daily.rename("rf"),
                       fxd["spot_ret"].add_prefix("spot_"), fxd["total_ret"].add_prefix("tot_")], axis=1, sort=True)
        j = j.dropna(subset=["CEW", "FXY", "FXF"])[a:b]
        d = {"etf_tr_cagr": {t: cagr(j[t].dropna()) for t in ["CEW", "EMLC", "ELD", "FXY", "FXF", "FXE", "UUP"]},
             "etf_excess_cagr": {t: cagr((j[t] - j["rf"]).dropna()) for t in ["CEW", "EMLC", "ELD", "FXY", "FXF", "FXE", "UUP"]},
             "tbill_cagr": cagr(j["rf"]),
             "spot_cagr": {cc: cagr(j["spot_" + cc]) for cc in ["JPY", "CHF", "EUR", "MXN", "BRL", "ZAR"]},
             "fx_total_excess_cagr": {cc: cagr(j["tot_" + cc]) for cc in ["JPY", "CHF", "EUR", "MXN", "BRL", "ZAR"]}}
        short = -0.5 * j["FXY"] - 0.5 * j["FXF"]
        syn = j[["tot_MXN", "tot_BRL", "tot_ZAR"]].mean(axis=1) - 0.5 * j["tot_JPY"] - 0.5 * j["tot_CHF"]
        d["short_half_FXY_half_FXF"] = {"cagr": cagr(short), "sum_arith_ann": float(short.mean() * ANN)}
        d["etf_gross_CEW_short_FXY_FXF"] = {"cagr": cagr(j["CEW"] + short), "sharpe": sharpe(j["CEW"] + short)}
        d["synth_long_MXNBRLZAR_short_JPYCHF"] = {"cagr": cagr(syn), "sharpe": sharpe(syn)}
        mb = {}
        jm = Mm[a[:7]:b[:7]].dropna(subset=["CEW", "s_MXN"])
        for e in ["CEW", "EMLC", "ELD"]:
            jj = jm.dropna(subset=[e])
            X1 = np.column_stack([np.ones(len(jj)), jj[["s_MXN", "s_BRL", "s_ZAR", "s_KRW"]].values])
            y = jj[e].values
            bcoef = np.linalg.lstsq(X1, y, rcond=None)[0]
            fit = X1 @ bcoef
            mb[e] = {"betas": dict(zip(["MXN", "BRL", "ZAR", "KRW"], [float(v) for v in bcoef[1:]])),
                     "beta_sum": float(bcoef[1:].sum()),
                     "r2": float(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                     "vol_ratio_vs_ew_MXNBRLZAR": float(jj[e].std() / jj[["s_MXN", "s_BRL", "s_ZAR"]].mean(axis=1).std())}
        d["monthly_betas_on_em_spot"] = mb
        dec[per] = d
    res["etf_leg_decomposition"] = dec

    # synthetic L/S sleeve vs ETF L/S on the same OOS window
    comp = {}
    b_oos = base[base.index >= OOS_START]
    for pname in ("CEW_vs_FXY_FXF", "EMLC_vs_FXY_FXF", "ELD_vs_FXY_FXF"):
        s = series_store[(pname, 100)]
        j = pd.concat([b_oos, s], axis=1, join="inner").dropna()
        comp[pname] = {"synthetic_sharpe_same_days": sharpe(j.iloc[:, 0]), "etf_sharpe_borrow100": sharpe(j.iloc[:, 1]),
                       "corr": float(j.corr().iloc[0, 1]), "n": int(len(j)),
                       "synthetic_cagr": cagr(j.iloc[:, 0]), "etf_cagr": cagr(j.iloc[:, 1])}
    res["synthetic_vs_etf_oos"] = comp

    # ---- static long-EM-ETF / short-low-yielder with 10% vol target (does sizing rescue ETFs?)
    vt = {}
    for pname in ("CEW_vs_FXY_FXF", "EMLC_vs_FXY_FXF"):
        s = series_store[(pname, 100)]
        v = s.rolling(60, min_periods=40).std() * math.sqrt(ANN)
        lev = (0.10 / v).clip(upper=3.0).shift(1)
        rv = (s * lev).dropna()
        vt[pname] = split(rv)
    res["etf_voltarget10_borrow100"] = vt

    OUT.write_text(json.dumps(res, indent=1, default=str))

    # ---- console summary
    rp = res["reproduction_carry_G10EM_M_EW_5bps_50bp"]
    print("REPRO OOS", round(rp["OOS"]["sharpe"], 3), rp["OOS"]["sharpe_ci"], "IS", round(rp["IS"]["sharpe"], 3), "FULL", round(rp["FULL"]["sharpe"], 3), rp["FULL"]["sharpe_ci"])
    print("BRL diff", res["brl_rate_diff_tbill_minus_overnight_pp"])
    for v, sv in stress.items():
        d = sv["primary_5bps_50bp"]
        print(f"\n== {v}: primary IS {d['IS']['sharpe']:.2f} {np.round(d['IS']['sharpe_ci'],2)} OOS {d['OOS']['sharpe']:.2f} {np.round(d['OOS']['sharpe_ci'],2)} FULL {d['FULL']['sharpe']:.2f} {np.round(d['FULL']['sharpe_ci'],2)} OOScagr {d['OOS']['cagr']:.3%}")
        print("   oos years", {k: round(x, 3) for k, x in d["oos_years"].items()})
        print("   longs", {k: round(x, 2) for k, x in d["oos_long_share"].items() if x > 0})
        for sb in (5, 15, 25):
            g = sv[f"spot_{sb}bps"]
            row = " | ".join(f"{hc}:{g['grid'][str(hc)]['OOS']['sharpe']:.2f}/{g['grid'][str(hc)]['FULL']['sharpe']:.2f}" for hc in (0, 50, 100, 150, 200, 300, 400))
            print(f"   spot {sb}: OOS/FULL sharpe by haircut  {row}")
            print("   breakeven", g["breakeven_haircut_bps"])
    for label, e in full.items():
        print(f"\nFULLCYCLE {label}: FULL {e['FULL']['sharpe']:.2f} {np.round(e['FULL']['sharpe_ci'],2)} cagr {e['FULL']['cagr']:.2%} mdd {e['FULL']['maxdd']:.1%} | IS {e['IS']['sharpe']:.2f} | VT FULL {e['voltarget10']['FULL']['sharpe']:.2f} {np.round(e['voltarget10']['FULL']['sharpe_ci'],2)} VT IS {e['voltarget10']['IS']['sharpe']:.2f} VT OOS {e['voltarget10']['OOS']['sharpe']:.2f}")
        print("   crashes", {k: (round(v["ret"], 3), round(v["maxdd_in_window"], 3)) for k, v in e["crashes"].items()})
        print("   vt crashes", {k: (round(v["ret"], 3), round(v["maxdd_in_window"], 3)) for k, v in e["voltarget10"]["crashes"].items()})
    print("\nETF coverage", res["etf_coverage"])
    for pname, e in etf_res.items():
        for bps in (50, 100, 200):
            x = e.get(f"borrow_{bps}bp")
            if x is None:
                continue
            f = lambda p: f"{x[p]['sharpe']:.2f} [{x[p]['sharpe_ci'][0]:.2f},{x[p]['sharpe_ci'][1]:.2f}] cagr {x[p]['cagr']:.2%} mdd {x[p]['maxdd']:.1%}"
            print(f"{pname} borrow {bps}: IS({x['IS']['start']}) {f('IS')} | OOS {f('OOS')} | FULL {f('FULL')} | corrSPY oos {x['corr_spy_oos']:.2f}")
            if bps == 100:
                print("    oos years", {k: round(v, 3) for k, v in x["oos_years"].items()}, " is years", {k: round(v, 3) for k, v in x.get("is_years", {}).items()})
                print("    crashes", {k: (round(v["ret"], 3), round(v["maxdd_in_window"], 3)) if v else None for k, v in x["crashes"].items()})
                if "oos_long_counts" in x:
                    print("    dyn longs", x["oos_long_counts"], "shorts", x["oos_short_counts"])
        if "borrow_100bp_no_short_rebate" in e:
            x = e["borrow_100bp_no_short_rebate"]
            print(f"    no rebate: IS {x['IS']['sharpe']:.2f} OOS {x['OOS']['sharpe']:.2f}")
    print("\nLEAK", json.dumps(leak, indent=0, default=str))
    print("\nDECOMP", json.dumps(dec, indent=0, default=str))
    print("\nCOMP", json.dumps(comp, indent=0))
    for k, v in vt.items():
        print("VT ETF", k, "IS", round(v["IS"]["sharpe"], 2), "OOS", round(v["OOS"]["sharpe"], 2), np.round(v["OOS"]["sharpe_ci"], 2))


if __name__ == "__main__":
    main()
