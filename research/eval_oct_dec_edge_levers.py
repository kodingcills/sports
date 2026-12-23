#!/usr/bin/env python3
"""SPL: head pruning / 06h-vs-10h / 3 causal signal filters on d0_00z_rev (+ disk audit stored separately).

Read-only offline evaluation. $0 BigQuery, $0 live capital. Reads local parquet/json only.
Writes ONLY data/eval_oct_dec_edge_levers.json. Locked holdout guard: climate_date <= 2026-12-18.

Trade construction = step2b_full_year_econ.build_book_trades + dedupe_first_contract (filter first,
then 1 contract per market_ticker at first qualifying signal), same as sim_d0_rev_policy.py /
diag_oct_dec_decay.py. Baseline h5_stack monthly >=8c/>=10c reproduced against sim_d0_rev_policy.json.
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

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import step2b_full_year_econ as E  # noqa: E402
import train_wn3_d0_00z as TR  # noqa: E402  (loader only)
import gate2a_dev_ablation as G  # noqa: E402
from sports.models.stack import HybridStack, StackConfig  # noqa: E402

EVAL_END = dt.date(2026, 12, 18)
OUT = REPO / "data" / "eval_oct_dec_edge_levers.json"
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


def boot_diff_ci(va, da, vb, db, block_len=3, n_boot=N_BOOT):
    """CI of mean(a) - mean(b), resampling dates jointly (same date draws for both groups)."""
    va, vb = np.asarray(va, float), np.asarray(vb, float)
    if len(va) == 0 or len(vb) == 0:
        return [None, None]
    ud = np.unique(np.concatenate([np.asarray(da), np.asarray(db)]))
    nd = len(ud)
    ia = np.searchsorted(ud, np.asarray(da)); ib = np.searchsorted(ud, np.asarray(db))
    sa = np.bincount(ia, weights=va, minlength=nd); ca = np.bincount(ia, minlength=nd).astype(float)
    sb = np.bincount(ib, weights=vb, minlength=nd); cb = np.bincount(ib, minlength=nd).astype(float)
    nb = int(math.ceil(nd / block_len))
    out = np.empty(n_boot)
    for b in range(n_boot):
        starts = RNG.integers(0, nd, nb)
        idx = ((starts[:, None] + np.arange(block_len)[None, :]) % nd).ravel()[:nd]
        A = sa[idx].sum() / ca[idx].sum() if ca[idx].sum() > 0 else np.nan
        B = sb[idx].sum() / cb[idx].sum() if cb[idx].sum() > 0 else np.nan
        out[b] = A - B
    return [r(np.nanpercentile(out, 2.5)), r(np.nanpercentile(out, 97.5))]


# ---------------------------------------------------------------- load
M = pd.read_parquet(REPO / "data" / "train_wn3_d0_00z_preds.parquet")
M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
assert M["climate_date"].max() <= EVAL_END, "holdout violation"
M = M[M["climate_date"] <= EVAL_END].copy()
ref_pol = json.loads((REPO / "data" / "sim_d0_rev_policy.json").read_text())
l2 = json.loads((REPO / "data" / "sim_l2_book_walk.json").read_text())

MONTHS = [f"2026-{m:02d}" for m in range(3, 13)]
WINDOWS = {
    "full_year": (dt.date(2026, 3, 6), EVAL_END),
    "fall_winter": (dt.date(2026, 9, 17), EVAL_END),
    "oct_dec": (dt.date(2026, 10, 1), EVAL_END),
    "dec1_18": (dt.date(2026, 12, 1), EVAL_END),
    "mar_sep": (dt.date(2026, 3, 6), dt.date(2026, 9, 30)),
}


def inwin(df, w):
    a, b = WINDOWS[w]
    return (df.climate_date >= a) & (df.climate_date <= b)


# ---------------------------------------------------------------- build combinations
S = M[["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour", "p_market", "y"]].copy()
S["p_emos_plus"] = M["d0_00z_p_emos_plus"].to_numpy()
for h in ("lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn"):
    S[f"p_{h}"] = M[f"d0_rev_p_{h}"].to_numpy()

pre_blocks = G.make_blocks(G.OOF_START, dt.date(2026, 8, 20), G.BLOCK_DAYS)
eval_blocks = G.make_blocks(G.EVAL_START, G.EVAL_END, G.BLOCK_DAYS)
all_blocks = pre_blocks + eval_blocks
assert len(all_blocks) == 21

cols5 = ["p_market", "p_emos_plus", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn"]
cols4 = ["p_market", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn"]
S["h4_no_emos_eqlog_mkt"] = E.equal_logpool(S, cols4)
S["h3_tree_mlx_eqlog_mkt"] = E.equal_logpool(S, ["p_market", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net"])
S["h2_recomputed"] = E.equal_logpool(S, ["p_market", "p_lgbm_residual", "p_catboost_residual"])
S["h5_stack_refit"] = np.nan
S["h4_no_emos_stack"] = np.nan
stack_w = {}
for idx, (W, W_end) in enumerate(all_blocks, 1):
    cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
    tr_s = S[S["climate_date"] <= cutoff]
    m_te = (S["climate_date"] >= W) & (S["climate_date"] <= W_end)
    if len(tr_s) > 0 and tr_s[G.KEY].drop_duplicates().shape[0] >= 100:
        st5 = HybridStack(cols5, StackConfig()).fit(tr_s)
        S.loc[m_te, "h5_stack_refit"] = st5.predict(S[m_te])
        st4 = HybridStack(cols4, StackConfig()).fit(tr_s)
        S.loc[m_te, "h4_no_emos_stack"] = st4.predict(S[m_te])
        stack_w[f"block{idx}_{W}"] = {"h5_refit": st5.weights(), "h4_no_emos": st4.weights(),
                                      "train_max_date": str(tr_s.climate_date.max()), "cutoff": str(cutoff)}

both = S["h5_stack_refit"].notna() & M["d0_rev_h5_stack"].notna()
h5_refit_diff = float(np.max(np.abs(S.loc[both, "h5_stack_refit"] - M.loc[both, "d0_rev_h5_stack"])))
nan_mismatch = int((S["h5_stack_refit"].isna() != M["d0_rev_h5_stack"].isna()).sum())
h2_diff = float(np.nanmax(np.abs(S["h2_recomputed"] - M["d0_rev_h2_eqlog_mkt"])))
print(f"stack refit check: max|diff|={h5_refit_diff:.2e}, nan mismatch={nan_mismatch}; h2 diff={h2_diff:.2e}", flush=True)

M["h5_stack"] = M["d0_rev_h5_stack"]
M["h4_no_emos_eqlog_mkt"] = S["h4_no_emos_eqlog_mkt"].to_numpy()
M["h3_tree_mlx_eqlog_mkt"] = S["h3_tree_mlx_eqlog_mkt"].to_numpy()
M["h2_eqlog_mkt"] = M["d0_rev_h2_eqlog_mkt"]
M["h4_no_emos_stack"] = S["h4_no_emos_stack"].to_numpy()
MODELS = ["h5_stack", "h4_no_emos_eqlog_mkt", "h3_tree_mlx_eqlog_mkt", "h2_eqlog_mkt", "h4_no_emos_stack"]

# common evaluation mask: rows where h5_stack exists (stack warm-up ends ~Mar 20) and all models defined
common = M["h5_stack"].notna()
for m in MODELS:
    common &= M[m].notna()
MC = M[common].copy()

res: dict = {
    "created_local": dt.datetime.now().isoformat(timespec="seconds"),
    "eval_end_guard": str(M.climate_date.max()),
    "cost": {"bigquery_usd": 0, "live_capital_usd": 0},
    "checks": {
        "h5_stack_refit_max_abs_diff_vs_saved": h5_refit_diff,
        "h5_stack_refit_nan_mismatch_rows": nan_mismatch,
        "h2_eqlog_recomputed_max_abs_diff": h2_diff,
        "common_rows": int(len(MC)), "total_rows": int(len(M)),
        "common_first_date": str(MC.climate_date.min()),
    },
}


def tstats(g):
    if len(g) == 0:
        return {"n_trades": 0}
    cost = (g.price + g.fee).sum()
    pnl_c = g.pnl.to_numpy() * 100
    return {"n_trades": int(len(g)), "n_dates": int(g.climate_date.nunique()),
            "mean_pnl_c": r(pnl_c.mean(), 3), "total_pnl_usd": r(g.pnl.sum(), 2),
            "roi_pct": r(100 * g.pnl.sum() / cost, 2), "win_rate": r((g.pnl > 0).mean(), 4),
            "ci95_daily": boot_ci(pnl_c, g.climate_date.to_numpy(), 1),
            "ci95_blk3": boot_ci(pnl_c, g.climate_date.to_numpy(), 3)}


def slip_stats(g, s):
    if len(g) == 0:
        return {"n_trades": 0}
    v = g.pnl.to_numpy() * 100 - s * 100
    return {"mean_pnl_c": r(v.mean(), 3), "total_pnl_usd": r(v.sum() / 100, 2),
            "ci95_blk3": boot_ci(v, g.climate_date.to_numpy(), 3)}


RAW = {m: E.build_book_trades(M, m) for m in MODELS}


def trades(m, hours, thr, extra_mask_fn=None):
    T = RAW[m]
    T = T[T.local_hour.isin(hours)]
    T = T[(T.model_ev > 0) & (T.abs_edge >= thr - 1e-12)]
    if extra_mask_fn is not None:
        T = T[extra_mask_fn(T)]
    return E.dedupe_first_contract(T).copy()


TRD = {(m, hs, thr): trades(m, hs, thr)
       for m in MODELS for hs in ((6,), (10,), (6, 10)) for thr in (0.08, 0.10)}

# reproduction vs policy monthly table (h5_stack, 06h+10h)
repro = {}
for thr in (0.08, 0.10):
    d = TRD[("h5_stack", (6, 10), thr)]
    for mth in MONTHS:
        g = d[[f"{x.year}-{x.month:02d}" == mth for x in d.climate_date]]
        exp = ref_pol["sec2_stability"]["monthly"][f"ge{int(thr*100)}c"]["by_month"][mth]
        repro[f"ge{int(thr*100)}c|{mth}"] = bool(len(g) == exp["n_trades"] and abs(g.pnl.mean() * 100 - exp["mean_pnl_c"]) < 2e-3)
assert all(repro.values()), json.dumps(repro)
res["checks"]["baseline_reproduction_monthly_h5"] = {"all_match": True, "n_checks": len(repro)}

# ================================================================ 1. head pruning
HS = {"06h": (6,), "10h": (10,), "06h_10h": (6, 10)}
sec1 = {"logloss": {}, "pnl": {}, "oct_dec_slippage": {}, "stack_weights_last_block": None}
for w in ("full_year", "fall_winter", "oct_dec", "dec1_18"):
    sub = MC[inwin(MC, w)]
    s20 = sub[(sub.p_market >= 0.20) & (sub.p_market <= 0.80)]
    win = sub[sub.y == 1.0]
    blk = {"n_rows_20_80": int(len(s20)), "n_events_B1": int(len(win))}
    for m in MODELS + ["market"]:
        col = "p_market" if m == "market" else m
        d20 = ll_bin(s20[col], s20.y) - ll_bin(s20.p_market, s20.y)
        f = lambda s: -np.log(np.clip(s, 1e-4, 1))
        dB1 = f(win[col]) - f(win.p_market)
        e = {"dll_vs_market_20_80": r(d20.mean(), 5), "dll_20_80_ci95_blk3": boot_ci(d20, s20.climate_date.to_numpy(), 3),
             "dll_vs_market_B1": r(dB1.mean(), 5), "dll_B1_ci95_blk3": boot_ci(dB1, win.climate_date.to_numpy(), 3)}
        if m not in ("market", "h5_stack"):
            e["dll_minus_h5_20_80"] = r((ll_bin(s20[col], s20.y) - ll_bin(s20.h5_stack, s20.y)).mean(), 5)
            e["dll_minus_h5_20_80_ci95_blk3"] = boot_ci(ll_bin(s20[col], s20.y) - ll_bin(s20.h5_stack, s20.y), s20.climate_date.to_numpy(), 3)
            e["dll_minus_h5_B1"] = r((f(win[col]) - f(win.h5_stack)).mean(), 5)
        blk[m] = e
    # by hour
    blk["by_hour_dll_20_80"] = {}
    for hn, hs in HS.items():
        sh = s20[s20.local_hour.isin(hs)]
        blk["by_hour_dll_20_80"][hn] = {m: r((ll_bin(sh[m], sh.y) - ll_bin(sh.p_market, sh.y)).mean(), 5) for m in MODELS}
    sec1["logloss"][w] = blk

for w in ("full_year", "fall_winter", "oct_dec", "dec1_18"):
    sec1["pnl"][w] = {}
    for hn, hs in HS.items():
        sec1["pnl"][w][hn] = {}
        for thr in (0.08, 0.10):
            k = f"ge{int(thr*100)}c"
            sec1["pnl"][w][hn][k] = {}
            base_t = TRD[("h5_stack", hs, thr)]
            for m in MODELS:
                d = TRD[(m, hs, thr)]
                g = d[inwin(d, w)]
                st = tstats(g)
                if m != "h5_stack":
                    gb = base_t[inwin(base_t, w)]
                    st["total_usd_minus_h5"] = r(g.pnl.sum() - gb.pnl.sum(), 2)
                sec1["pnl"][w][hn][k][m] = st

for hn, hs in HS.items():
    sec1["oct_dec_slippage"][hn] = {}
    for thr in (0.08, 0.10):
        k = f"ge{int(thr*100)}c"
        sec1["oct_dec_slippage"][hn][k] = {}
        for m in MODELS:
            d = TRD[(m, hs, thr)]
            g = d[inwin(d, "oct_dec")]
            sec1["oct_dec_slippage"][hn][k][m] = {"slip0": slip_stats(g, 0.0), "slip2c": slip_stats(g, 0.02), "slip3c": slip_stats(g, 0.03)}
sec1["stack_weights_last_block"] = stack_w[sorted(stack_w)[-1]] if stack_w else None
# EMOS+ weight in h5 vs others: average weight across blocks at 06h/10h
wm = {"emos_plus": [], "h4_emos": []}
for b, v in stack_w.items():
    for hh in ("6", "10"):
        if hh in v["h5_refit"]:
            wm["emos_plus"].append(v["h5_refit"][hh].get("p_emos_plus"))
sec1["h5_emos_weight_06_10_across_blocks"] = {"mean": r(np.mean(wm["emos_plus"]), 4), "min": r(np.min(wm["emos_plus"]), 4),
                                             "max": r(np.max(wm["emos_plus"]), 4)} if wm["emos_plus"] else None
res["sec1_head_pruning"] = sec1

# best non-EMOS+ pool: chosen on FULL YEAR 06h+10h >=8c mean pnl (not on Oct-Dec, to avoid picking on the decay window)
ne = [m for m in MODELS if m != "h5_stack"]
fy = sec1["pnl"]["full_year"]["06h_10h"]["ge8c"]
best_ne = max(ne, key=lambda m: fy[m]["mean_pnl_c"])
best_ne_ll = min(ne, key=lambda m: sec1["logloss"]["full_year"][m]["dll_vs_market_20_80"])
res["sec1_head_pruning"]["best_non_emos_choice"] = {
    "by_full_year_06h10h_ge8c_pnl": best_ne, "by_full_year_dll_20_80": best_ne_ll,
    "candidates_fy_pnl_c": {m: fy[m]["mean_pnl_c"] for m in ne}}
print("best non-emos:", best_ne, best_ne_ll, flush=True)

# ================================================================ 2. 06h vs 10h by month
sec2 = {"monthly": {}, "windows": {}}
for m in ("h5_stack", best_ne):
    sec2["monthly"][m] = {}
    for thr in (0.08, 0.10):
        k = f"ge{int(thr*100)}c"
        sec2["monthly"][m][k] = {}
        for mth in MONTHS:
            row = {}
            for hn, hs in HS.items():
                d = TRD[(m, hs, thr)]
                g = d[[f"{x.year}-{x.month:02d}" == mth for x in d.climate_date]]
                row[hn] = {"n": int(len(g)), "mean_pnl_c": r(g.pnl.mean() * 100, 3) if len(g) else None,
                           "total_usd": r(g.pnl.sum(), 2)}
            sec2["monthly"][m][k][mth] = row
    sec2["windows"][m] = {}
    for w in ("full_year", "fall_winter", "oct_dec", "dec1_18", "mar_sep"):
        sec2["windows"][m][w] = {}
        for thr in (0.08, 0.10):
            k = f"ge{int(thr*100)}c"
            sec2["windows"][m][w][k] = {}
            for hn, hs in HS.items():
                d = TRD[(m, hs, thr)]
                g = d[inwin(d, w)]
                st = tstats(g)
                st["slip2c"] = slip_stats(g, 0.02)
                st["slip3c"] = slip_stats(g, 0.03)
                sec2["windows"][m][w][k][hn] = st
            # 06h minus 10h difference CI
            d6 = TRD[(m, (6,), thr)]; d6 = d6[inwin(d6, w)]
            d10 = TRD[(m, (10,), thr)]; d10 = d10[inwin(d10, w)]
            sec2["windows"][m][w][k]["diff_06h_minus_10h_c"] = r((d6.pnl.mean() - d10.pnl.mean()) * 100, 3) if len(d6) and len(d10) else None
            sec2["windows"][m][w][k]["diff_06h_minus_10h_ci95_blk3"] = boot_diff_ci(d6.pnl * 100, d6.climate_date, d10.pnl * 100, d10.climate_date, 3)

# ---- L2 fixed-capital capacity (copied from sim_d0_rev_policy.py) ----
bw = l2["book_walk"]
KNOTS = np.array([1, 5, 15, 30, 50, 100, 200], dtype="float64")
GRID = np.arange(0, 201, dtype="float64")


def get_curve(stn, hr, grp):
    cands = [(f"city_{stn}_{hr:02d}h", "city_hour"), (f"city_{stn}", "city")]
    if stn == "KSAN":
        cands = []
    cands += [(f"{hr:02d}h", "hour_overall"), ("overall_06_10", "overall")]
    for key, lvl in cands:
        v = bw.get(key)
        if v and v.get("n_book_sides", 0) > 0 and "sizes" in v:
            sz = v["sizes"]
            fill_k = [1.0] + [float(sz[str(int(k))]["mean_fill_frac"]) for k in KNOTS[1:]]
            slip_k = [0.0] + [float(sz[str(int(k))]["slip_c_vwap_weighted_all"]) / 100.0 for k in KNOTS[1:]]
            fill = np.interp(GRID, KNOTS, fill_k)
            slip = np.interp(GRID, KNOTS, slip_k)
            fill[0] = 1.0
            slip[0] = 0.0
            return fill, slip, lvl
    raise KeyError(stn)


fee_fn = E.kalshi_taker_fee


def trade_arrays(row, mult):
    fill, slip, lvl = get_curve(str(row.station_id), int(row.local_hour), str(row.group))
    filled = np.minimum(GRID * fill, GRID)
    s = slip * mult
    vwap = np.minimum(float(row.price) + s, 0.99)
    cost_cum = filled * vwap
    dcost = np.diff(cost_cum, prepend=0.0)
    dfill = np.diff(filled, prepend=0.0)
    marg = np.where(dfill > 1e-9, dcost / np.maximum(dfill, 1e-9), vwap)
    marg = np.maximum.accumulate(marg)
    return filled, vwap, marg, lvl


def simulate(trades_, bank0, policy, mult, w_dates, city_cap=0.05, day_cap=0.25, kelly_frac=0.25):
    bank = bank0
    daily_pnl, daily_deploy = [], []
    peak, maxdd, maxdd_pct = bank0, 0.0, 0.0
    n_orders = 0; slip_paid_w = 0.0; contr_tot = 0.0
    by_date = {d: g for d, g in trades_.groupby("climate_date")}
    for d in w_dates:
        b0 = bank0  # fixed capital (non-compounding)
        dep_day = 0.0; dep_city = {}; pnl_day = 0.0
        g = by_date.get(d)
        if g is not None and b0 > 1.0:
            g = g.sort_values(["as_of_ts", "model_ev"], ascending=[True, False], kind="mergesort")
            for row in g.itertuples(index=False):
                filled, vwap, marg, _ = trade_arrays(row, mult)
                pw = float(row.p) if bool(row.buy_yes) else 1.0 - float(row.p)
                buf = policy["buffer"]
                nmax = 0
                for N in range(1, 201):
                    mp = marg[N]
                    if mp + float(fee_fn(np.array([mp]))[0]) <= pw - buf:
                        nmax = N
                    else:
                        break
                if policy.get("edge_min") is not None and float(row.abs_edge) < policy["edge_min"]:
                    nmax = 0
                if nmax <= 0:
                    continue
                c1 = float(row.price) + float(row.fee)
                f_kelly = max(0.0, (pw - c1) / max(1e-9, 1.0 - c1))
                k_stake = kelly_frac * f_kelly * b0
                city_left = city_cap * b0 - dep_city.get(row.station_id, 0.0)
                day_left = day_cap * b0 - dep_day
                budget = min(k_stake, city_left, day_left)
                if budget <= 0:
                    continue
                N = 0
                for k in range(1, nmax + 1):
                    cst = filled[k] * (vwap[k] + float(fee_fn(np.array([vwap[k]]))[0]))
                    if cst <= budget + 1e-12:
                        N = k
                    else:
                        break
                if N <= 0:
                    continue
                f_ct = filled[N]; px = vwap[N]
                fee = float(fee_fn(np.array([px]))[0])
                stake = f_ct * (px + fee)
                win = (float(row.pnl) + float(row.price) + float(row.fee))
                pnl_day += f_ct * (win - px - fee)
                dep_day += stake
                dep_city[row.station_id] = dep_city.get(row.station_id, 0.0) + stake
                n_orders += 1
                slip_paid_w += f_ct * (px - float(row.price)); contr_tot += f_ct
        bank += pnl_day
        daily_pnl.append(pnl_day); daily_deploy.append(dep_day)
        peak = max(peak, bank)
        dd = peak - bank
        if dd > maxdd:
            maxdd, maxdd_pct = dd, 100 * dd / peak
    nd = len(w_dates)
    dp = np.array(daily_pnl)
    return {"profit_usd": r(bank - bank0, 2), "profit_usd_per_day": r((bank - bank0) / nd, 3),
            "max_drawdown_usd": r(maxdd, 2), "max_drawdown_pct": r(maxdd_pct, 2),
            "avg_daily_capital_deployed_usd": r(np.mean(daily_deploy), 2),
            "losing_days": int((dp < 0).sum()), "worst_day_usd": r(dp.min(), 2),
            "n_orders": n_orders, "avg_walk_slip_c": r(100 * slip_paid_w / contr_tot, 3) if contr_tot > 0 else None,
            "n_days": nd,
            "daily_pnl_ci95_blk3": boot_ci(dp, np.asarray(w_dates), 3)}


POL = {"type": "tiered", "buffer": 0.03, "edge_min": 0.08}
cap = {}
for m in ("h5_stack", best_ne):
    cap[m] = {}
    for w in ("full_year", "fall_winter", "oct_dec", "mar_sep"):
        a, b = WINDOWS[w]
        ad = np.sort(M.loc[(M.climate_date >= a) & (M.climate_date <= b), "climate_date"].unique())
        cap[m][w] = {}
        for hn, hs in HS.items():
            T = RAW[m]
            q = T[T.local_hour.isin(hs) & (T.model_ev > 0) & (T.abs_edge >= 0.08 - 1e-12)]
            c0 = E.dedupe_first_contract(q).copy()
            cw = c0[(c0.climate_date >= a) & (c0.climate_date <= b)]
            cap[m][w][hn] = {f"slip_x{mult}": simulate(cw, 5000.0, POL, mult, ad) for mult in (1.0, 1.5)}
    print(f"capacity {m} done {time.time()-t0:.0f}s", flush=True)
# reproduction of prior $5k FW number
fw_ref = ref_pol["sec4_bankroll_l2"]["results_noncompounding"]["fall_winter"]["tiered_buf3c_ge8c"]
cap["reproduction_h5_fall_winter_06h10h_B5000"] = {
    s: {"new": cap["h5_stack"]["fall_winter"]["06h_10h"][s]["profit_usd_per_day"],
        "ref": fw_ref[s]["B5000"]["profit_usd_per_day"]} for s in ("slip_x1.0", "slip_x1.5")}
sec2["l2_capacity_B5000_fixed_tiered_buf3c_ge8c"] = cap
res["sec2_06h_vs_10h"] = sec2

# ================================================================ 3. causal filters
F, audit = TR.load_unified_with_d0_00z_and_rev()
F = F[F.climate_date <= EVAL_END]
rev = F[["snapshot_id", "wn3_rev_mean", "wn3_rev_prob", "wn3_rev_spread", "strike_type", "floor_strike", "cap_strike"]].drop_duplicates("snapshot_id")
heads = M[["snapshot_id", "d0_rev_p_lgbm_residual", "d0_rev_p_catboost_residual", "p_market"]].rename(columns={"p_market": "q_m"})


def enrich(d):
    d = d.merge(heads.drop(columns=["q_m"]), on="snapshot_id", how="left").merge(rev, on="snapshot_id", how="left")
    sgn = np.where(d.buy_yes.astype(bool), 1.0, -1.0)
    d["trade_sign"] = sgn
    d["lgbm_dir_edge"] = sgn * (d.d0_rev_p_lgbm_residual - d.q)
    d["cat_dir_edge"] = sgn * (d.d0_rev_p_catboost_residual - d.q)
    d["rev_prob_dir"] = sgn * d.wn3_rev_prob
    return d


sec3 = {"revision_feature_audit": audit,
        "definitions": {
            "a_direction": "LGBM and CatBoost both on the trade's side of p_market: sign(p_head - q) == trade side for both",
            "a_edge5c": "both heads show >= 5c edge in the trade direction: sign*(p_head - q) >= 0.05 for both",
            "b_spread": "entry spread = yes_ask - yes_bid <= 4c / <= 6c",
            "c_revision": "wn3_rev_prob = bracket prob under d0 00Z minus under d-1 17Z; agree if sign*(rev_prob) > 0, against if < 0, neutral if == 0",
            "filter_application": "filter applied to candidate signals BEFORE first-signal dedupe (a live trader would skip filtered signals and could take a later qualifying snapshot)"}}


def grp_stats(g):
    st = tstats(g)
    if len(g):
        st["slip2c"] = slip_stats(g, 0.02)
        st["slip3c"] = slip_stats(g, 0.03)
    return st


for m in ("h5_stack", best_ne):
    sec3[m] = {}
    for thr in (0.08, 0.10):
        k = f"ge{int(thr*100)}c"
        sec3[m][k] = {}
        base_all = enrich(TRD[(m, (6, 10), thr)])
        for w in ("mar_sep", "oct_dec", "full_year"):
            b = base_all[inwin(base_all, w)]
            out = {"unfiltered": grp_stats(b)}
            # (a)
            agree_dir = (b.lgbm_dir_edge > 0) & (b.cat_dir_edge > 0)
            agree_5 = (b.lgbm_dir_edge >= 0.05 - 1e-12) & (b.cat_dir_edge >= 0.05 - 1e-12)
            out["a_head_direction"] = {"agree": grp_stats(b[agree_dir]), "disagree": grp_stats(b[~agree_dir]),
                                       "agree_minus_disagree_c": r((b[agree_dir].pnl.mean() - b[~agree_dir].pnl.mean()) * 100, 3) if (~agree_dir).any() and agree_dir.any() else None,
                                       "diff_ci95_blk3": boot_diff_ci(b[agree_dir].pnl * 100, b[agree_dir].climate_date, b[~agree_dir].pnl * 100, b[~agree_dir].climate_date, 3)}
            out["a_head_edge5c"] = {"both_ge5c": grp_stats(b[agree_5]), "not_both": grp_stats(b[~agree_5]),
                                    "diff_c": r((b[agree_5].pnl.mean() - b[~agree_5].pnl.mean()) * 100, 3) if (~agree_5).any() and agree_5.any() else None,
                                    "diff_ci95_blk3": boot_diff_ci(b[agree_5].pnl * 100, b[agree_5].climate_date, b[~agree_5].pnl * 100, b[~agree_5].climate_date, 3)}
            # (b) spread: split + re-deduped filtered policy
            out["b_spread"] = {}
            for cap_s in (0.04, 0.06):
                keep = b.spread <= cap_s + 1e-9
                fd = trades(m, (6, 10), thr, lambda T, c=cap_s: T.spread <= c + 1e-9)
                fd = enrich(fd) if len(fd) else fd
                fdw = fd[inwin(fd, w)] if len(fd) else fd
                out["b_spread"][f"le{int(cap_s*100)}c"] = {
                    "kept_split": grp_stats(b[keep]), "excluded_split": grp_stats(b[~keep]),
                    "kept_minus_excluded_ci95_blk3": boot_diff_ci(b[keep].pnl * 100, b[keep].climate_date, b[~keep].pnl * 100, b[~keep].climate_date, 3),
                    "filtered_policy_rededup": grp_stats(fdw)}
            # (c) revision
            ag = b.rev_prob_dir > 1e-12; agn = b.rev_prob_dir < -1e-12; neu = ~(ag | agn)
            out["c_revision"] = {"agree": grp_stats(b[ag]), "against": grp_stats(b[agn]), "neutral_zero_rev": grp_stats(b[neu]),
                                 "missing_rev": int(b.rev_prob_dir.isna().sum()),
                                 "agree_minus_against_c": r((b[ag].pnl.mean() - b[agn].pnl.mean()) * 100, 3) if ag.any() and agn.any() else None,
                                 "diff_ci95_blk3": boot_diff_ci(b[ag].pnl * 100, b[ag].climate_date, b[agn].pnl * 100, b[agn].climate_date, 3)}
            # mean-revision variant (station-level): does 00Z mean move toward the side? only meaningful via bracket; skip
            sec3[m][k][w] = out
    print(f"filters {m} done {time.time()-t0:.0f}s", flush=True)
res["sec3_filters"] = sec3

res["wall_s"] = round(time.time() - t0, 1)
OUT.write_text(json.dumps(res, indent=1, default=str))
print("wrote", OUT, res["wall_s"], "s")
