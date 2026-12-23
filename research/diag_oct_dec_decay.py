#!/usr/bin/env python3
"""Diagnose why d0_00z_rev (h5_stack) edge weakened in Oct and Dec 1-18 (06h+10h, >=8c / >=10c).

Read-only offline diagnostic. $0 BigQuery, $0 live capital. Reads local parquet only.
Writes ONLY data/diag_oct_dec_decay.json. Locked holdout guard: climate_date <= 2026-12-18.

Trade construction = step2b_full_year_econ.build_book_trades + dedupe_first_contract
(same as sim_d0_rev_policy.py), reproduced against data/sim_d0_rev_policy.json monthly table.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import step2b_full_year_econ as E  # noqa: E402
import train_wn3_d0_00z as TR  # noqa: E402  (loader only; main() not called)

EVAL_END = dt.date(2026, 12, 18)
OUT = REPO / "data" / "diag_oct_dec_decay.json"
H5 = "d0_rev_h5_stack"
H2 = "d0_rev_h2_eqlog_mkt"
HEADS = {
    "emos_plus": "d0_00z_p_emos_plus",  # EMOS+ reused identically by the rev arm
    "lgbm_residual": "d0_rev_p_lgbm_residual",
    "catboost_residual": "d0_rev_p_catboost_residual",
    "mlx_dist_net": "d0_rev_p_mlx_dist_net",
    "hurdle_bqn": "d0_rev_p_hurdle_bqn",
}
MODELS = {"h5_stack": H5, "h2_eqlog_mkt": H2, **{f"head_{k}": v for k, v in HEADS.items()},
          "d1_17z_h5_stack": "wn3_h5_stack", "base_h5_stack": "base_h5_stack",
          "d0_native_h5_stack": "d0_00z_h5_stack"}
N_BOOT = 2000
RNG = np.random.default_rng(20261221)
t0 = time.time()


def r(x, n=4):
    if x is None:
        return None
    try:
        x = float(x)
    except Exception:
        return x
    return round(x, n) if np.isfinite(x) else None


def ll_bin(p, y):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def boot_ci(vals, dates, block_len=1, n_boot=N_BOOT):
    vals = np.asarray(vals, float)
    dates = np.asarray(dates)
    if len(vals) == 0:
        return [None, None]
    ud, inv = np.unique(dates, return_inverse=True)
    s = np.bincount(inv, weights=vals, minlength=len(ud))
    c = np.bincount(inv, minlength=len(ud)).astype(float)
    nd = len(ud)
    if nd < 2:
        return [None, None]
    nb = int(math.ceil(nd / block_len))
    out = np.empty(n_boot)
    for b in range(n_boot):
        if block_len == 1:
            idx = RNG.integers(0, nd, nd)
        else:
            starts = RNG.integers(0, nd, nb)
            idx = ((starts[:, None] + np.arange(block_len)[None, :]) % nd).ravel()[:nd]
        cc = c[idx].sum()
        out[b] = s[idx].sum() / cc if cc > 0 else np.nan
    return [r(np.nanpercentile(out, 2.5)), r(np.nanpercentile(out, 97.5))]


def period_of(d: dt.date) -> str:
    if d < dt.date(2026, 10, 1):
        return "Mar-Sep"
    if d.month == 10:
        return "Oct"
    if d.month == 11:
        return "Nov"
    return "Dec1-18"


def month_of(d):
    return f"{d.year}-{d.month:02d}"


# ---------------------------------------------------------------- load
M = pd.read_parquet(REPO / "data" / "train_wn3_d0_00z_preds.parquet")
M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
assert M["climate_date"].max() <= EVAL_END, "holdout violation"
M = M[M["climate_date"] <= EVAL_END].copy()
M["month"] = [month_of(d) for d in M.climate_date]
M["period"] = [period_of(d) for d in M.climate_date]
MONTHS = [f"2026-{m:02d}" for m in range(3, 13)]
PERIODS = ["Mar-Sep", "Oct", "Nov", "Dec1-18", "Oct-Dec"]
ref_pol = json.loads((REPO / "data" / "sim_d0_rev_policy.json").read_text())

MM = M[M.local_hour.isin([6, 10])].copy()  # morning slice

res: dict = {"created_local": dt.datetime.now().isoformat(timespec="seconds"),
             "eval_end_guard": str(M.climate_date.max()),
             "notes": {"h5_stack_nan": "d0_rev_h5_stack is NaN before 2026-03-20 (stack warm-up); March = Mar 20-31",
                       "emos": "d0_00z_p_emos_plus is the EMOS+ head reused by d0_00z_rev (identical to base EMOS+)"}}


def pmask(df, per):
    if per == "Oct-Dec":
        return df.period != "Mar-Sep"
    return df.period == per


# ---------------------------------------------------------------- trades
def trades_for(col, thr):
    T = E.build_book_trades(M, col)
    T = T[T.local_hour.isin([6, 10])]
    T = T[(T.model_ev > 0) & (T.abs_edge >= thr - 1e-12)]
    d = E.dedupe_first_contract(T).copy()
    d["month"] = [month_of(x) for x in d.climate_date]
    d["period"] = [period_of(x) for x in d.climate_date]
    return d


TRD = {(m, thr): trades_for(col, thr) for m, col in MODELS.items() for thr in (0.08, 0.10)}

# reproduction vs policy monthly table
repro = {}
for thr, key in ((0.08, "ge8c"), (0.10, "ge10c")):
    d = TRD[("h5_stack", thr)]
    for mth in MONTHS:
        g = d[d.month == mth]
        exp = ref_pol["sec2_stability"]["monthly"][key]["by_month"][mth]
        repro[f"{key}|{mth}"] = {"n": int(len(g)), "ref_n": exp["n_trades"],
                                 "mean_c": r(g.pnl.mean() * 100, 3), "ref_mean_c": exp["mean_pnl_c"],
                                 "match": bool(len(g) == exp["n_trades"] and abs(g.pnl.mean() * 100 - exp["mean_pnl_c"]) < 2e-3)}
assert all(v["match"] for v in repro.values()), json.dumps({k: v for k, v in repro.items() if not v["match"]})
res["baseline_reproduction_monthly"] = {"all_match": True, "n_checks": len(repro)}


def tstats(g):
    if len(g) == 0:
        return {"n_trades": 0}
    cost = (g.price + g.fee).sum()
    return {"n_trades": int(len(g)), "n_dates": int(g.climate_date.nunique()),
            "mean_pnl_c": r(g.pnl.mean() * 100, 3), "total_pnl_usd": r(g.pnl.sum(), 2),
            "roi_pct": r(100 * g.pnl.sum() / cost, 2), "win_rate": r((g.pnl > 0).mean(), 4),
            "mean_ev_c": r(g.model_ev.mean() * 100, 3),
            "ci95_blk3": boot_ci(g.pnl.to_numpy() * 100, g.climate_date.to_numpy(), 3)}


# =====================================================================
# HYPOTHESIS A: market sharpening / structural alpha decay
# =====================================================================
def ll_block(sub):
    out = {}
    s20 = sub[(sub.p_market >= 0.20) & (sub.p_market <= 0.80)]
    win = sub[sub.y == 1.0]
    out["n_20_80"] = int(len(s20))
    out["n_events_B1"] = int(len(win))
    out["market_ll_20_80"] = r(ll_bin(s20.p_market, s20.y).mean(), 5)
    out["market_ll_B1"] = r((-np.log(np.clip(win.p_market, 1e-4, 1))).mean(), 5)
    out["ptemp_ll_20_80"] = r(ll_bin(s20.p_temp, s20.y).mean(), 5)
    out["ptemp_ll_B1"] = r((-np.log(np.clip(win.p_temp, 1e-4, 1))).mean(), 5)
    out["market_brier_20_80"] = r(((s20.p_market - s20.y) ** 2).mean(), 5)
    out["market_mean_abs_outcome_certainty"] = r(np.abs(s20.p_market - 0.5).mean(), 4)
    for name, col in MODELS.items():
        ok20 = s20[s20[col].notna()]
        okw = win[win[col].notna() & win.p_temp.notna()]
        if len(ok20) == 0:
            out[name] = None
            continue
        d_m20 = ll_bin(ok20[col], ok20.y) - ll_bin(ok20.p_market, ok20.y)
        d_t20 = ll_bin(ok20[col], ok20.y) - ll_bin(ok20.p_temp, ok20.y)
        f = lambda s: -np.log(np.clip(s, 1e-4, 1))
        d_mB1 = f(okw[col]) - f(okw.p_market)
        d_tB1 = f(okw[col]) - f(okw.p_temp)
        out[name] = {
            "ll_20_80": r(ll_bin(ok20[col], ok20.y).mean(), 5),
            "dll_vs_market_20_80": r(d_m20.mean(), 5),
            "dll_vs_market_20_80_ci95_blk3": boot_ci(d_m20, ok20.climate_date.to_numpy(), 3, 1000),
            "dll_vs_ptemp_20_80": r(d_t20.mean(), 5),
            "dll_vs_market_B1": r(d_mB1.mean(), 5),
            "dll_vs_market_B1_ci95_blk3": boot_ci(d_mB1, okw.climate_date.to_numpy(), 3, 1000),
            "dll_vs_ptemp_B1": r(d_tB1.mean(), 5),
            "market_ll_20_80_same_rows": r(ll_bin(ok20.p_market, ok20.y).mean(), 5),
        }
    # market microstructure
    q = sub[sub.two_sided.fillna(False).astype(bool)]
    out["mean_spread_c_all_two_sided"] = r(q.spread.mean() * 100, 3)
    q2080 = q[(q.p_market >= 0.20) & (q.p_market <= 0.80)]
    out["mean_spread_c_20_80"] = r(q2080.spread.mean() * 100, 3)
    out["median_spread_c_20_80"] = r(q2080.spread.median() * 100, 3)
    out["mean_volume_20_80"] = r(q2080.volume.mean(), 1)
    out["median_quote_age_min_20_80"] = r(q2080.quote_age_min.median(), 2)
    out["share_two_sided"] = r(sub.two_sided.fillna(False).astype(bool).mean(), 4)
    nd = sub.climate_date.nunique()
    for thr in (0.08, 0.10):
        d = TRD[("h5_stack", thr)]
        dd = d[d.climate_date.isin(sub.climate_date.unique())]
        out[f"signals_per_day_ge{int(thr*100)}c"] = r(len(dd) / nd, 3)
        out[f"mean_abs_edge_c_of_trades_ge{int(thr*100)}c"] = r(dd.abs_edge.mean() * 100, 3) if len(dd) else None
    # model-market disagreement overall (all 20-80 rows)
    ok = s20[s20[H5].notna()]
    out["mean_abs_h5_minus_market_c_20_80"] = r((ok[H5] - ok.p_market).abs().mean() * 100, 3) if len(ok) else None
    return out


A = {"by_month": {}, "by_period": {}}
for mth in MONTHS:
    A["by_month"][mth] = ll_block(MM[MM.month == mth])
for per in PERIODS:
    A["by_period"][per] = ll_block(MM[pmask(MM, per)])

# standalone forecast skill by month (station-day x hour, 06h & 10h pooled and separate)
F, audit = TR.load_unified_with_d0_00z_and_rev()
F = F[(F.climate_date >= dt.date(2026, 3, 6)) & (F.climate_date <= EVAL_END)]
ev = F.drop_duplicates(subset=["station_id", "climate_date", "local_hour"]).copy()
ev = ev[ev.local_hour.isin([6, 10]) & ev.label_f.notna()]
ev["month"] = [month_of(d) for d in ev.climate_date]
ev["period"] = [period_of(d) for d in ev.climate_date]
# d-1 p10/p90 from raw file
d1raw = pd.read_parquet(REPO / "data" / "wn3_24stn_d1.parquet")[["station_id", "climate_date", "wn3_tmax_p10_f", "wn3_tmax_p90_f"]]
d1raw["climate_date"] = pd.to_datetime(d1raw.climate_date).dt.date
d1raw = d1raw.rename(columns={"wn3_tmax_p10_f": "d1_p10", "wn3_tmax_p90_f": "d1_p90"})
ev = ev.merge(d1raw, on=["station_id", "climate_date"], how="left")

Z80 = norm.ppf(0.9)


def fc_stats(sub):
    o = {"n_station_snapshots": int(len(sub))}
    spec = [("wn3_d0_00z", "wn3_tmax_mean_f", "wn3_tmax_p10_f", "wn3_tmax_p90_f"),
            ("wn3_d1_17z", "wn3_tmax_mean_f_d1", "d1_p10", "d1_p90"),
            ("nbm", "nbm_tmax_f", None, None),
            ("hrrr", "hrrr_day_max_f", None, None),
            ("nws_nbs", "nbs_tmax_f", None, None)]
    for name, col, lo, hi in spec:
        ok = sub[col].notna()
        if ok.sum() == 0:
            continue
        err = (sub.loc[ok, col] - sub.loc[ok, "label_f"]).to_numpy(float)
        rec = {"n": int(ok.sum()), "rmse": r(np.sqrt(np.mean(err ** 2)), 3), "mae": r(np.mean(np.abs(err)), 3),
               "bias_fc_minus_obs": r(np.mean(err), 3)}
        if lo is not None:
            k = ok & sub[lo].notna() & sub[hi].notna()
            rec["p10_p90_coverage"] = r(((sub.loc[k, "label_f"] >= sub.loc[k, lo]) & (sub.loc[k, "label_f"] <= sub.loc[k, hi])).mean(), 4)
            rec["mean_p10_p90_width_f"] = r((sub.loc[k, hi] - sub.loc[k, lo]).mean(), 3)
        elif name == "nbm":
            k = ok & sub.nbm_sd_f.notna()
            sd = sub.loc[k, "nbm_sd_f"].clip(lower=0.1)
            rec["p10_p90_coverage_gauss_nbm_sd"] = r(((sub.loc[k, "label_f"] >= sub.loc[k, col] - Z80 * sd) & (sub.loc[k, "label_f"] <= sub.loc[k, col] + Z80 * sd)).mean(), 4)
        o[name] = rec
    o["obs_mean_tmax_f"] = r(sub.label_f.mean(), 2)
    o["obs_sd_tmax_within_station_f"] = r(sub.groupby("station_id").label_f.transform(lambda s: s - s.mean()).std(), 2)
    # market implied mean error
    k = sub.mkt_mean.notna()
    if k.sum():
        e = (sub.loc[k, "mkt_mean"] - sub.loc[k, "label_f"]).to_numpy(float)
        o["market_implied_mean"] = {"n": int(k.sum()), "rmse": r(np.sqrt(np.mean(e ** 2)), 3), "bias": r(np.mean(e), 3)}
    return o


A["standalone_forecasts"] = {"by_month": {}, "by_period": {}, "by_month_06h": {}, "by_month_10h": {}}
for mth in MONTHS:
    A["standalone_forecasts"]["by_month"][mth] = fc_stats(ev[ev.month == mth])
    A["standalone_forecasts"]["by_month_06h"][mth] = fc_stats(ev[(ev.month == mth) & (ev.local_hour == 6)])
    A["standalone_forecasts"]["by_month_10h"][mth] = fc_stats(ev[(ev.month == mth) & (ev.local_hour == 10)])
for per in PERIODS:
    A["standalone_forecasts"]["by_period"][per] = fc_stats(ev[pmask(ev, per)])
res["hypA_market_sharpening"] = A

# =====================================================================
# HYPOTHESIS B: calibration / overconfidence / head mix / YES-NO
# =====================================================================
def calib_logit(p, y):
    """Fit y ~ a + b*logit(p); slope b<1 => overconfident."""
    x = logit(p)
    y = np.asarray(y, float)

    def nll(th):
        z = th[0] + th[1] * x
        return np.sum(np.logaddexp(0, z) - y * z)
    rr = minimize(nll, np.array([0.0, 1.0]), method="BFGS")
    return float(rr.x[0]), float(rr.x[1])


def brier_decomp(p, y, bins=10):
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ybar = y.mean()
    rel = res_ = 0.0
    n = len(p)
    for k in range(bins):
        m = idx == k
        nk = m.sum()
        if nk == 0:
            continue
        rel += nk * (p[m].mean() - y[m].mean()) ** 2
        res_ += nk * (y[m].mean() - ybar) ** 2
    return {"brier": r(np.mean((p - y) ** 2), 5), "reliability": r(rel / n, 5), "resolution": r(res_ / n, 5),
            "uncertainty": r(ybar * (1 - ybar), 5)}


def rel_table(p, y, edges=(0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001)):
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b)
        if m.sum():
            out.append({"bin": f"[{a:.1f},{min(b,1):.1f})", "n": int(m.sum()), "mean_pred": r(p[m].mean(), 4), "obs_freq": r(y[m].mean(), 4)})
    return out


B = {"trades": {}, "prob_calibration": {}, "heads": {}, "ev_buckets": {}}
for thr in (0.08, 0.10):
    key = f"ge{int(thr*100)}c"
    B["trades"][key] = {}
    d_all = TRD[("h5_stack", thr)]
    for per in PERIODS + MONTHS:
        g = d_all[d_all.month == per] if per.startswith("2026") else d_all[pmask(d_all, per)]
        if len(g) == 0:
            continue
        rec = tstats(g)
        ev_c = g.model_ev.to_numpy() * 100
        pn_c = g.pnl.to_numpy() * 100
        rec["realized_over_predicted_ev"] = r(pn_c.mean() / ev_c.mean(), 3) if ev_c.mean() != 0 else None
        if len(g) > 5 and np.std(ev_c) > 1e-9:
            b, a = np.polyfit(ev_c, pn_c, 1)
            rec["pnl_on_ev_slope"] = r(b, 3)
            rec["pnl_on_ev_intercept_c"] = r(a, 3)
        # side-probability calibration of traded contracts
        p_side = np.where(g.buy_yes, g.p, 1 - g.p)
        win = (g.pnl > 0).astype(float).to_numpy()
        try:
            ic, sl = calib_logit(p_side, win)
            rec["traded_side_calib_intercept"] = r(ic, 3)
            rec["traded_side_calib_slope"] = r(sl, 3)
        except Exception:
            pass
        rec["mean_pred_win_prob"] = r(p_side.mean(), 4)
        rec["mean_cost_incl_fee"] = r((g.price + g.fee).mean(), 4)
        sides = {}
        for side, msk in (("YES", g.buy_yes.astype(bool)), ("NO", ~g.buy_yes.astype(bool))):
            gs = g[msk]
            sides[side] = {"n": int(len(gs)), "share": r(len(gs) / len(g), 3),
                           "mean_pnl_c": r(gs.pnl.mean() * 100, 3) if len(gs) else None,
                           "total_pnl_usd": r(gs.pnl.sum(), 2),
                           "mean_ev_c": r(gs.model_ev.mean() * 100, 3) if len(gs) else None,
                           "win_rate": r((gs.pnl > 0).mean(), 4) if len(gs) else None,
                           "mean_price": r(gs.price.mean(), 3) if len(gs) else None}
        rec["by_side"] = sides
        # by hour
        rec["by_hour"] = {f"{h:02d}h": {"n": int((g.local_hour == h).sum()),
                                        "mean_pnl_c": r(g[g.local_hour == h].pnl.mean() * 100, 3) if (g.local_hour == h).any() else None}
                          for h in (6, 10)}
        # price buckets
        pb = {}
        for a_, b_ in ((0, .35), (.35, .5), (.5, .65), (.65, 1.01)):
            gp = g[(g.price >= a_) & (g.price < b_)]
            pb[f"[{a_:.2f},{b_:.2f})"] = {"n": int(len(gp)), "mean_pnl_c": r(gp.pnl.mean() * 100, 3) if len(gp) else None}
        rec["by_entry_price"] = pb
        B["trades"][key][per] = rec

    # disjoint EV buckets: does the same predicted EV realize differently?
    B["ev_buckets"][key] = {}
    for per in PERIODS:
        g = d_all[pmask(d_all, per)]
        bb = {}
        for a_, b_ in ((0, .05), (.05, .10), (.10, .15), (.15, .25), (.25, 9)):
            gb = g[(g.model_ev >= a_) & (g.model_ev < b_)]
            bb[f"ev[{a_:.2f},{b_ if b_ < 1 else 'inf'})"] = {"n": int(len(gb)), "mean_ev_c": r(gb.model_ev.mean() * 100, 2) if len(gb) else None,
                                                             "mean_pnl_c": r(gb.pnl.mean() * 100, 2) if len(gb) else None}
        B["ev_buckets"][key][per] = bb

# probability calibration on all 20-80c morning rows (not trade-selected)
for name, col in {"h5_stack": H5, "h2_eqlog_mkt": H2, **{f"head_{k}": v for k, v in HEADS.items()}, "market": "p_market"}.items():
    B["prob_calibration"][name] = {}
    for per in PERIODS:
        sub = MM[pmask(MM, per)]
        sub = sub[(sub.p_market >= .2) & (sub.p_market <= .8) & sub[col].notna()]
        ic, sl = calib_logit(sub[col], sub.y)
        B["prob_calibration"][name][per] = {"n": int(len(sub)), "intercept": r(ic, 3), "slope": r(sl, 3),
                                            "mean_pred": r(sub[col].mean(), 4), "obs_rate": r(sub.y.mean(), 4),
                                            **brier_decomp(sub[col], sub.y)}

# per-head breakdown
for per in ["Mar-Sep", "Oct", "Nov", "Dec1-18", "Oct-Dec"]:
    B["heads"][per] = {}
    for name in ["h5_stack", "h2_eqlog_mkt"] + [f"head_{k}" for k in HEADS] + ["d1_17z_h5_stack", "base_h5_stack", "d0_native_h5_stack"]:
        rec = {}
        src = A["by_period"][per][name]
        if src:
            rec.update({k: src[k] for k in ("dll_vs_market_20_80", "dll_vs_market_B1", "dll_vs_ptemp_20_80", "dll_vs_ptemp_B1")})
        for thr in (0.08, 0.10):
            d = TRD[(name, thr)]
            g = d[pmask(d, per)]
            rec[f"ge{int(thr*100)}c"] = {"n": int(len(g)), "mean_pnl_c": r(g.pnl.mean() * 100, 3) if len(g) else None,
                                         "total_pnl_usd": r(g.pnl.sum(), 2),
                                         "ci95_blk3": boot_ci(g.pnl.to_numpy() * 100, g.climate_date.to_numpy(), 3, 1000) if len(g) else None}
        B["heads"][per][name] = rec
B["heads_by_month"] = {}
for mth in MONTHS:
    B["heads_by_month"][mth] = {}
    for name in ["h5_stack", "h2_eqlog_mkt"] + [f"head_{k}" for k in HEADS]:
        src = A["by_month"][mth][name]
        d = TRD[(name, 0.08)]
        g = d[d.month == mth]
        d10 = TRD[(name, 0.10)]
        g10 = d10[d10.month == mth]
        B["heads_by_month"][mth][name] = {"dll_vs_market_20_80": src["dll_vs_market_20_80"] if src else None,
                                          "dll_vs_market_B1": src["dll_vs_market_B1"] if src else None,
                                          "ge8c_n": int(len(g)), "ge8c_mean_c": r(g.pnl.mean() * 100, 2) if len(g) else None,
                                          "ge10c_n": int(len(g10)), "ge10c_mean_c": r(g10.pnl.mean() * 100, 2) if len(g10) else None}
res["hypB_calibration"] = B

# =====================================================================
# HYPOTHESIS C: small-sample noise / specific dates or cities
# =====================================================================
C = {}
for thr in (0.08, 0.10):
    key = f"ge{int(thr*100)}c"
    d = TRD[("h5_stack", thr)]
    base = d[d.period == "Mar-Sep"]
    base_mean = base.pnl.mean() * 100
    # daily per-trade mean series for baseline variability
    daily_base = base.groupby("climate_date").pnl.mean() * 100
    out = {"mar_sep_mean_c": r(base_mean, 3), "mar_sep_n": int(len(base)),
           "mar_sep_daily_mean_sd_c": r(daily_base.std(ddof=1), 3)}
    for per in ["Oct", "Nov", "Dec1-18", "Oct-Dec"]:
        g = d[pmask(d, per)]
        daily = g.groupby("climate_date").pnl.mean() * 100
        # cluster (date) SE of mean per-trade pnl via block bootstrap sd
        vals = g.pnl.to_numpy() * 100
        dts = g.climate_date.to_numpy()
        ud, inv = np.unique(dts, return_inverse=True)
        # cluster-robust SE: sum over dates of (sum_i (x_i - mean))^2 / n^2
        dev = pd.Series(vals - vals.mean()).groupby(inv).sum().to_numpy()
        se_cl = math.sqrt((dev ** 2).sum()) / len(vals) * math.sqrt(len(ud) / max(len(ud) - 1, 1))
        # two-sample: difference vs Mar-Sep with cluster SE of base
        bv = base.pnl.to_numpy() * 100
        binv = pd.factorize(base.climate_date)[0]
        bdev = pd.Series(bv - bv.mean()).groupby(binv).sum().to_numpy()
        se_b = math.sqrt((bdev ** 2).sum()) / len(bv) * math.sqrt(len(bdev) / max(len(bdev) - 1, 1))
        diff = vals.mean() - base_mean
        se_diff = math.sqrt(se_cl ** 2 + se_b ** 2)
        z = diff / se_diff
        # null: same mean as Mar-Sep, but also test mean>0
        out[per] = {"n_trades": int(len(g)), "n_days": int(len(ud)), "mean_pnl_c": r(vals.mean(), 3),
                    "trade_sd_c": r(vals.std(ddof=1), 2), "daily_mean_sd_c": r(daily.std(ddof=1), 2),
                    "cluster_se_c": r(se_cl, 3),
                    "z_vs_zero": r(vals.mean() / se_cl, 2),
                    "diff_vs_mar_sep_c": r(diff, 3), "se_diff_c": r(se_diff, 3), "z_vs_mar_sep": r(z, 2),
                    "p_two_sided_vs_mar_sep": r(2 * norm.sf(abs(z)), 4),
                    "p_one_sided_worse_than_mar_sep": r(norm.sf(-z), 4),
                    "losing_days": int((g.groupby("climate_date").pnl.sum() < 0).sum())}
    # worst days / cities in Oct-Dec
    od = d[d.period != "Mar-Sep"]
    dd = od.groupby("climate_date").agg(n=("pnl", "size"), pnl=("pnl", "sum"), mean=("pnl", "mean")).sort_values("pnl")
    out["worst5_days_oct_dec"] = [{"date": str(k), "n": int(v.n), "pnl_usd": r(v.pnl, 2), "mean_c": r(v["mean"] * 100, 2)} for k, v in dd.head(5).iterrows()]
    out["best5_days_oct_dec"] = [{"date": str(k), "n": int(v.n), "pnl_usd": r(v.pnl, 2), "mean_c": r(v["mean"] * 100, 2)} for k, v in dd.tail(5).iloc[::-1].iterrows()]
    for per in ["Oct", "Dec1-18"]:
        gp = d[d.period == per]
        ddp = gp.groupby("climate_date").agg(n=("pnl", "size"), pnl=("pnl", "sum")).sort_values("pnl")
        worst = list(ddp.head(3).index)
        out[f"{per}_worst3_days"] = [{"date": str(k), "n": int(v.n), "pnl_usd": r(v.pnl, 2)} for k, v in ddp.head(3).iterrows()]
        rest = gp[~gp.climate_date.isin(worst)]
        out[f"{per}_mean_c_excl_worst3_days"] = r(rest.pnl.mean() * 100, 3)
        out[f"{per}_n_excl_worst3_days"] = int(len(rest))
        cc = gp.groupby("station_id").agg(n=("pnl", "size"), pnl=("pnl", "sum"), mean=("pnl", "mean")).sort_values("pnl")
        out[f"{per}_worst5_cities"] = [{"city": str(k), "n": int(v.n), "pnl_usd": r(v.pnl, 2), "mean_c": r(v["mean"] * 100, 2)} for k, v in cc.head(5).iterrows()]
        wc = list(cc.head(2).index)
        out[f"{per}_mean_c_excl_worst2_cities"] = r(gp[~gp.station_id.isin(wc)].pnl.mean() * 100, 3)
        out[f"{per}_mean_c_excl_worst3_days_and_worst2_cities"] = r(gp[~gp.station_id.isin(wc) & ~gp.climate_date.isin(worst)].pnl.mean() * 100, 3)
    cc = od.groupby("station_id").agg(n=("pnl", "size"), pnl=("pnl", "sum"), mean=("pnl", "mean")).sort_values("pnl")
    out["worst5_cities_oct_dec"] = [{"city": str(k), "n": int(v.n), "pnl_usd": r(v.pnl, 2), "mean_c": r(v["mean"] * 100, 2)} for k, v in cc.head(5).iterrows()]
    # city x period mean
    piv = d.pivot_table(index="station_id", columns="period", values="pnl", aggfunc=["mean", "size"])
    out["city_by_period_mean_c"] = {str(s): {p: r(piv[("mean", p)].get(s, np.nan) * 100, 2) for p in ["Mar-Sep", "Oct", "Nov", "Dec1-18"]}
                                    for s in piv.index}
    # days with large forecast errors (synoptic busts): mean abs WN3 d0 error across stations per day, 06h
    e6 = ev[ev.local_hour == 6].copy()
    e6["ae"] = (e6.wn3_tmax_mean_f - e6.label_f).abs()
    e6["me"] = e6.mkt_mean - e6.label_f
    day_err = e6.groupby("climate_date").agg(wn3_mae=("ae", "mean"), wn3_bias=("wn3_tmax_mean_f", "mean"), mkt_mae=("me", lambda s: s.abs().mean()))
    dp = od.groupby("climate_date").pnl.sum().to_frame("pnl").join(day_err)
    out["oct_dec_daily_pnl_corr_with_wn3_mae"] = r(dp.pnl.corr(dp.wn3_mae), 3)
    hi_err = dp[dp.wn3_mae >= dp.wn3_mae.quantile(0.8)]
    lo_err = dp[dp.wn3_mae < dp.wn3_mae.quantile(0.8)]
    out["oct_dec_days_top20pct_wn3_mae"] = {"n_days": int(len(hi_err)), "pnl_usd": r(hi_err.pnl.sum(), 2), "mean_wn3_mae": r(hi_err.wn3_mae.mean(), 2)}
    out["oct_dec_days_other"] = {"n_days": int(len(lo_err)), "pnl_usd": r(lo_err.pnl.sum(), 2), "mean_wn3_mae": r(lo_err.wn3_mae.mean(), 2)}
    wd = []
    for k, v in dd.head(5).iterrows():
        wd.append({"date": str(k), "wn3_d0_mae_f": r(day_err.wn3_mae.get(k, np.nan), 2), "mkt_mean_mae_f": r(day_err.mkt_mae.get(k, np.nan), 2)})
    out["worst5_days_forecast_errors"] = wd
    # Mar-Sep top-20% error days for comparison
    bm = base.groupby("climate_date").pnl.sum().to_frame("pnl").join(day_err)
    thr_mae = day_err.wn3_mae.quantile(0.8)
    out["mar_sep_mean_daily_pnl_usd_top20pct_wn3_mae_days"] = r(bm[bm.wn3_mae >= thr_mae].pnl.mean(), 3)
    out["mar_sep_mean_daily_pnl_usd_other_days"] = r(bm[bm.wn3_mae < thr_mae].pnl.mean(), 3)
    C[key] = out
res["hypC_noise_concentration"] = C

# =====================================================================
# HYPOTHESIS D: strictly causal trailing recalibration toward market
# =====================================================================
# For each climate_date t, fit on OOF rows with climate_date in [t-embargo-W, t-embargo] (embargo=3d).
# Variants:
#   shrink:  logit(p') = w*logit(p_model) + (1-w)*logit(p_market)               (w grid 0..1.5)
#   affine:  logit(p') = a + b*logit(p_model) + c*logit(p_market)               (unconstrained recal)
# Fit objective: binary log-loss on 20-80c rows, all hours (more data) -- plus a 06h+10h-only fit variant.
all_dates = sorted(M.climate_date.unique())


def fit_shrink(lm, lk, y):
    best, bw = np.inf, 1.0
    for w in np.arange(0.0, 1.5001, 0.025):
        v = ll_bin(sig(w * lm + (1 - w) * lk), y).mean()
        if v < best:
            best, bw = v, float(w)
    return bw


def fit_affine(lm, lk, y):
    X = np.column_stack([np.ones_like(lm), lm, lk])

    def nll(th):
        z = X @ th
        return np.mean(np.logaddexp(0, z) - y * z)
    rr = minimize(nll, np.array([0.0, 0.5, 0.5]), method="BFGS")
    return rr.x


D = {"design": "causal trailing fit on OOF rows dated [t-3-W, t-3]; objective = 20-80c binary LL; "
               "shrink w grid 0..1.5 step .025; affine = intercept + b*logit(model) + c*logit(market)"}
Mc = M[(M.p_market >= 0.2) & (M.p_market <= 0.8)].copy()
for model_name, col in (("h5_stack", H5), ("h2_eqlog_mkt", H2)):
    Mc[f"lm_{model_name}"] = logit(Mc[col])
Mc["lk"] = logit(Mc.p_market)
for fit_hours, fh_name in ((None, "fit_all_hours"), ((6, 10), "fit_06h10h")):
    for W in (30, 60):
        params = {}
        pool = Mc if fit_hours is None else Mc[Mc.local_hour.isin(fit_hours)]
        for model_name in ("h5_stack", "h2_eqlog_mkt"):
            pp = pool[pool[f"lm_{model_name}"].notna()]
            dts = np.array(pp.climate_date)
            for t in all_dates:
                lo = t - dt.timedelta(days=3 + W)
                hi = t - dt.timedelta(days=3)
                m = (dts >= lo) & (dts <= hi)
                if m.sum() < 500:
                    params[(model_name, t)] = None
                    continue
                lm = pp.loc[m, f"lm_{model_name}"].to_numpy()
                lk = pp.loc[m, "lk"].to_numpy()
                y = pp.loc[m, "y"].to_numpy(float)
                params[(model_name, t)] = (fit_shrink(lm, lk, y), fit_affine(lm, lk, y), int(m.sum()))
        for model_name, col in (("h5_stack", H5), ("h2_eqlog_mkt", H2)):
            Mw = M.copy()
            lm_all = logit(Mw[col])
            lk_all = logit(Mw.p_market)
            ws = np.array([params[(model_name, t)][0] if params[(model_name, t)] else np.nan for t in Mw.climate_date])
            aff = np.array([params[(model_name, t)][1] if params[(model_name, t)] else [np.nan] * 3 for t in Mw.climate_date])
            Mw[f"{col}__shrink"] = sig(ws * lm_all + (1 - ws) * lk_all)
            Mw[f"{col}__affine"] = sig(aff[:, 0] + aff[:, 1] * lm_all + aff[:, 2] * lk_all)
            for var in ("shrink", "affine"):
                ncol = f"{col}__{var}"
                Mw.loc[Mw[col].isna(), ncol] = np.nan
                T = E.build_book_trades(Mw, ncol)
                T = T[T.local_hour.isin([6, 10])]
                T = T[(T.model_ev > 0)]
                rec = {"weights_by_month": {}}
                for mth in MONTHS:
                    ps = [params[(model_name, t)] for t in all_dates if month_of(t) == mth and params[(model_name, t)]]
                    if ps:
                        if var == "shrink":
                            rec["weights_by_month"][mth] = {"mean_w_model": r(np.mean([p[0] for p in ps]), 3)}
                        else:
                            rec["weights_by_month"][mth] = {"a": r(np.mean([p[1][0] for p in ps]), 3),
                                                            "b_model": r(np.mean([p[1][1] for p in ps]), 3),
                                                            "c_market": r(np.mean([p[1][2] for p in ps]), 3)}
                # LL comparison on morning 20-80 rows where calibrated exists
                sub = Mw[Mw.local_hour.isin([6, 10]) & (Mw.p_market >= .2) & (Mw.p_market <= .8) & Mw[ncol].notna() & Mw[col].notna()]
                rec["dll_cal_minus_raw"] = {}
                rec["econ"] = {}
                for per in PERIODS + MONTHS:
                    s = sub[sub.month == per] if per.startswith("2026") else sub[pmask(sub.assign(period=[period_of(x) for x in sub.climate_date]), per)]
                    if len(s) == 0:
                        continue
                    d_ = ll_bin(s[ncol], s.y) - ll_bin(s[col], s.y)
                    dm = ll_bin(s[col], s.y) - ll_bin(s.p_market, s.y)
                    dc = ll_bin(s[ncol], s.y) - ll_bin(s.p_market, s.y)
                    rec["dll_cal_minus_raw"][per] = {"n": int(len(s)), "cal_minus_raw": r(d_.mean(), 5),
                                                     "ci95_blk3": boot_ci(d_, s.climate_date.to_numpy(), 3, 1000),
                                                     "raw_vs_market": r(dm.mean(), 5), "cal_vs_market": r(dc.mean(), 5)}
                for thr in (0.05, 0.08, 0.10):
                    dd = E.dedupe_first_contract(T[T.abs_edge >= thr - 1e-12]).copy()
                    dd["month"] = [month_of(x) for x in dd.climate_date]
                    dd["period"] = [period_of(x) for x in dd.climate_date]
                    raw = TRD.get((model_name, thr))
                    if raw is None:
                        raw = trades_for(col, thr)
                    ek = {}
                    for per in PERIODS + MONTHS:
                        g = dd[dd.month == per] if per.startswith("2026") else dd[pmask(dd, per)]
                        gr = raw[raw.month == per] if per.startswith("2026") else raw[pmask(raw, per)]
                        ek[per] = {"cal_n": int(len(g)), "cal_mean_c": r(g.pnl.mean() * 100, 3) if len(g) else None,
                                   "cal_total_usd": r(g.pnl.sum(), 2),
                                   "cal_ci95_blk3": boot_ci(g.pnl.to_numpy() * 100, g.climate_date.to_numpy(), 3, 1000) if len(g) else None,
                                   "raw_n": int(len(gr)), "raw_mean_c": r(gr.pnl.mean() * 100, 3) if len(gr) else None,
                                   "raw_total_usd": r(gr.pnl.sum(), 2)}
                    rec["econ"][f"ge{int(thr*100)}c"] = ek
                D[f"{fh_name}|W{W}|{model_name}|{var}"] = rec
res["hypD_causal_recalibration"] = D

res["wall_s"] = round(time.time() - t0, 1)
OUT.write_text(json.dumps(res, indent=1, default=str))
print("DONE", OUT, res["wall_s"])

