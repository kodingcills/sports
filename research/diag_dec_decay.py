#!/usr/bin/env python3
"""Diagnose why the frozen KXHIGH champion d0_00z_rev weakened in Dec 1-18 (dev dates <= 2026-12-18 only).

Read-only offline diagnostic. $0 BigQuery, $0 live capital, 0 Kalshi REST calls.
Reads local parquet/json only; writes ONLY data/diag_dec_decay.json.
Locked holdout guard: every input is filtered to climate_date <= 2026-12-18 and asserted.

Scoring conventions = research/track1_eval_multinwp.py / eval_holdout_d0_rev.py:
morning 06h+10h, >=8c, dedupe first qualifying signal per market_ticker, 3-day WS L2 curves,
quarter-Kelly $5k fixed, Kalshi taker fee, 1.0x / 1.5x slippage.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import eval_holdout_d0_rev as H  # noqa: E402
import step2b_full_year_econ as E  # noqa: E402
import train_wn3_d0_00z as TR  # noqa: E402  (loader only; filters <= 2026-12-18 internally)

DEV_END = dt.date(2026, 12, 18)
OUT = REPO / "data" / "diag_dec_decay.json"
L2 = REPO / "data" / "sim_l2_book_walk_3day.json"
CH = "d0_rev_h5_stack"
HEADS = {
    "emos_plus": "d0_00z_p_emos_plus",
    "lgbm_residual": "d0_rev_p_lgbm_residual",
    "catboost_residual": "d0_rev_p_catboost_residual",
    "mlx_dist_net": "d0_rev_p_mlx_dist_net",
    "hurdle_bqn": "d0_rev_p_hurdle_bqn",
}
WINDOWS = {
    "full_year": (dt.date(2026, 3, 6), DEV_END),
    "mar_sep": (dt.date(2026, 3, 6), dt.date(2026, 9, 30)),
    "oct_nov": (dt.date(2026, 10, 1), dt.date(2026, 11, 30)),
    "oct_dec": (dt.date(2026, 10, 1), DEV_END),
    "dec1_18": (dt.date(2026, 12, 1), DEV_END),
}
EPS = 1e-6
N_BOOT = 2000
t0 = time.time()


def logit(p):
    p = np.clip(np.asarray(p, dtype="float64"), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def ll(p, y):
    return H.ll_bin(np.asarray(p, float), np.asarray(y, float))


def r(x, n=4):
    if x is None:
        return None
    try:
        x = float(x)
    except Exception:
        return x
    return round(x, n) if np.isfinite(x) else None


def ci(vals, dates, block=1, n_boot=N_BOOT):
    vals = np.asarray(vals, float)
    if len(vals) < 3:
        return [None, None]
    return [r(v, 5) for v in E.boot_mean(vals, np.asarray(dates), block_len=block, n_boot=n_boot)["ci95"]]


def calib(p, y):
    """Logistic recalibration: y ~ a + b*logit(p). b<1 => overconfident."""
    z = logit(p)
    y = np.asarray(y, float)

    def nll(w):
        q = np.clip(sig(w[0] + w[1] * z), 1e-12, 1 - 1e-12)
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))

    res = minimize(nll, np.array([0.0, 1.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def calib_ci(p, y, dates, n_boot=500):
    rng = np.random.default_rng(7)
    dates = np.asarray(dates)
    ud = np.unique(dates)
    idx_by = {d: np.where(dates == d)[0] for d in ud}
    bs, as_ = [], []
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    for _ in range(n_boot):
        pick = rng.choice(ud, size=len(ud), replace=True)
        ii = np.concatenate([idx_by[d] for d in pick])
        try:
            a, b = calib(p[ii], y[ii])
            as_.append(a)
            bs.append(b)
        except Exception:
            pass
    return {"slope_ci95": [r(np.percentile(bs, 2.5), 3), r(np.percentile(bs, 97.5), 3)],
            "intercept_ci95": [r(np.percentile(as_, 2.5), 3), r(np.percentile(as_, 97.5), 3)]}


# ---------------------------------------------------------------- L2 engine with per-order records
def simulate_orders(curves, trades_, thr, mult, w_dates, bank0=5000.0):
    fee_fn = E.kalshi_taker_fee
    bank = bank0
    daily = []
    orders = []
    by_date = {d: g for d, g in trades_.groupby("climate_date")}
    peak, maxdd = bank0, 0.0
    for d in w_dates:
        b0 = bank0
        dep_day, dep_city, pnl_day = 0.0, {}, 0.0
        g = by_date.get(d)
        if g is not None and b0 > 1.0:
            g = g.sort_values(["as_of_ts", "model_ev"], ascending=[True, False], kind="mergesort")
            for row in g.itertuples(index=False):
                filled, vwap, marg = H.trade_arrays(curves, row, mult, fee_fn)
                pw = float(row.p) if bool(row.buy_yes) else 1.0 - float(row.p)
                nmax = 0
                for N in range(1, 201):
                    mp = marg[N]
                    if mp + float(fee_fn(np.array([mp]))[0]) <= pw - 0.03:
                        nmax = N
                    else:
                        break
                if float(row.abs_edge) < thr:
                    nmax = 0
                if nmax <= 0:
                    continue
                c1 = float(row.price) + float(row.fee)
                k_stake = 0.25 * max(0.0, (pw - c1) / max(1e-9, 1.0 - c1)) * b0
                budget = min(k_stake, 0.05 * b0 - dep_city.get(row.station_id, 0.0), 0.25 * b0 - dep_day)
                if budget <= 0:
                    continue
                N = 0
                for k in range(1, nmax + 1):
                    if filled[k] * (vwap[k] + float(fee_fn(np.array([vwap[k]]))[0])) <= budget + 1e-12:
                        N = k
                    else:
                        break
                if N <= 0:
                    continue
                f_ct, px = filled[N], vwap[N]
                fee = float(fee_fn(np.array([px]))[0])
                stake = f_ct * (px + fee)
                win = float(row.pnl) + float(row.price) + float(row.fee)
                pnl = f_ct * (win - px - fee)
                pnl_day += pnl
                dep_day += stake
                dep_city[row.station_id] = dep_city.get(row.station_id, 0.0) + stake
                orders.append({"climate_date": d, "station_id": row.station_id, "market_ticker": row.market_ticker,
                               "snapshot_id": row.snapshot_id, "local_hour": int(row.local_hour),
                               "buy_yes": bool(row.buy_yes), "contracts": float(f_ct), "stake": stake, "pnl": pnl})
        bank += pnl_day
        daily.append(pnl_day)
        peak = max(peak, bank)
        maxdd = max(maxdd, 100 * (peak - bank) / peak)
    return np.array(daily), pd.DataFrame(orders), maxdd


def signals(X, col, thr):
    T = E.build_book_trades(X, col)
    Th = T[T.local_hour.isin((6, 10))]
    q = Th[(Th.model_ev > 0) & (Th.abs_edge >= thr - 1e-12)]
    return E.dedupe_first_contract(q)


def window_dates(X, a, b):
    return np.sort(X.loc[(X.climate_date >= a) & (X.climate_date <= b), "climate_date"].unique())


# ---------------------------------------------------------------- data
def load():
    M = pd.read_parquet(H.DEV_PREDS, filters=[("climate_date", "<=", pd.Timestamp(DEV_END))])
    M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
    assert M["climate_date"].max() <= DEV_END
    df, _ = TR.load_unified_with_d0_00z_and_rev()
    df["climate_date"] = pd.to_datetime(df["climate_date"]).dt.date
    assert df["climate_date"].max() <= DEV_END
    fcols = ["snapshot_id", "label_f", "wn3_tmax_mean_f", "wn3_tmax_mean_f_d1", "nbm_tmax_f", "hrrr_day_max_f",
             "wn3_rev_mean", "wn3_rev_prob", "mkt_mean", "b_is_lower_tail", "b_is_upper_tail", "strike_type",
             "volume", "open_interest", "cons_std_f", "nbm_sd_f"]
    F = df[[c for c in fcols if c in df.columns]].drop_duplicates("snapshot_id")
    X = M.merge(F, on="snapshot_id", how="left")
    assert len(X) == len(M)
    X["month"] = pd.to_datetime(X["climate_date"]).dt.strftime("%Y-%m")
    X["tail"] = X["b_is_lower_tail"].fillna(False).astype(bool) | X["b_is_upper_tail"].fillna(False).astype(bool)
    return X


# ---------------------------------------------------------------- part 1: monthly trajectory
def monthly(X):
    out = {}
    base = X[X[CH].notna() & X.y.notna() & X.p_market.notna()]
    for m, G in base.groupby("month"):
        o = {"n_days": int(G.climate_date.nunique()), "n_stations": int(G.station_id.nunique())}
        M6 = G[G.local_hour.isin((6, 10))]
        C = M6[(M6.p_market >= 0.2) & (M6.p_market <= 0.8)]
        ts = M6.two_sided.fillna(False).astype(bool)
        o["market"] = {
            "ll_all_hours": r(ll(G.p_market, G.y).mean(), 5),
            "brier_all_hours": r(np.mean((G.p_market - G.y) ** 2), 5),
            "ll_06h10h": r(ll(M6.p_market, M6.y).mean(), 5),
            "brier_06h10h": r(np.mean((M6.p_market - M6.y) ** 2), 5),
            "ll_contested": r(ll(C.p_market, C.y).mean(), 5),
            "brier_contested": r(np.mean((C.p_market - C.y) ** 2), 5),
            "n_contested": int(len(C)),
            "share_contested_06h10h": r((len(C)) / max(1, len(M6)), 4),
            "mean_spread_c_06h10h_two_sided": r(100 * M6.loc[ts, "spread"].mean(), 3),
            "mean_spread_c_contested": r(100 * C.loc[C.two_sided.fillna(False).astype(bool), "spread"].mean(), 3),
            "median_spread_c_contested": r(100 * C.loc[C.two_sided.fillna(False).astype(bool), "spread"].median(), 3),
            "share_two_sided_06h10h": r(ts.mean(), 4),
            "mean_volume_contested": r(C.volume.mean(), 1) if "volume" in C else None,
            "mean_oi_contested": r(C.open_interest.mean(), 1) if "open_interest" in C else None,
        }
        a_m, b_m = calib(C.p_market, C.y)
        o["market"]["calib_contested_intercept"], o["market"]["calib_contested_slope"] = r(a_m, 3), r(b_m, 3)
        mo = {}
        for k, L in (("all_hours", G), ("06h", G[G.local_hour == 6]), ("10h", G[G.local_hour == 10]),
                     ("all_06h10h", M6), ("contested", C)):
            d = ll(L[CH], L.y) - ll(L.p_market, L.y)
            mo[k] = {"n": int(len(L)), "ll": r(ll(L[CH], L.y).mean(), 5), "brier": r(np.mean((L[CH] - L.y) ** 2), 5),
                     "dll_vs_mkt": r(d.mean(), 5), "dll_ci95_date": ci(d, L.climate_date)}
        a_c, b_c = calib(M6[CH], M6.y)
        mo["calib_06h10h_all"] = {"intercept": r(a_c, 3), "slope": r(b_c, 3)}
        a_k, b_k = calib(C[CH], C.y)
        mo["calib_contested"] = {"intercept": r(a_k, 3), "slope": r(b_k, 3)}
        # incremental information: y ~ a + b*logit(model) + c*logit(market) on contested rows
        mo["incremental_logit_contested"] = incr_fit(C[CH], C.p_market, C.y)
        o["model"] = mo
        # forecast skill at 06h station-day
        S = G[(G.local_hour == 6)].drop_duplicates(["station_id", "climate_date"])
        fs = {}
        for nm, c in (("wn3_d0_00z", "wn3_tmax_mean_f"), ("wn3_d1_17z", "wn3_tmax_mean_f_d1"), ("nbm", "nbm_tmax_f"),
                      ("hrrr", "hrrr_day_max_f"), ("market_implied", "mkt_mean")):
            if c not in S:
                continue
            ok = S[c].notna() & S.label_f.notna()
            e = (S.loc[ok, c] - S.loc[ok, "label_f"]).to_numpy(float)
            fs[nm] = {"n": int(ok.sum()), "mae": r(np.mean(np.abs(e)), 3), "bias_fc_minus_obs": r(np.mean(e), 3),
                      "rmse": r(np.sqrt(np.mean(e ** 2)), 3)}
        o["forecast_06h"] = fs
        # revision signal
        R = M6[M6.wn3_rev_prob.notna()]
        Rc = C[C.wn3_rev_prob.notna()]
        rv = {}
        for k, L in (("all_06h10h", R), ("contested", Rc)):
            if len(L) > 10:
                res = (L.y - L.p_market).to_numpy(float)
                x = L.wn3_rev_prob.to_numpy(float)
                rv[f"corr_rev_prob_vs_y_minus_mkt_{k}"] = r(np.corrcoef(x, res)[0, 1], 4)
                rv[f"spearman_rev_prob_{k}"] = r(spearmanr(x, res)[0], 4)
                rv[f"n_{k}"] = int(len(L))
                # slope of residual on rev_prob with date bootstrap CI
                rv[f"slope_resid_on_rev_prob_{k}"] = r(np.polyfit(x, res, 1)[0], 4) if np.std(x) > 0 else None
        Se = S[S.wn3_rev_mean.notna() & S.mkt_mean.notna() & S.label_f.notna()]
        if len(Se) > 10:
            rv["corr_rev_mean_vs_settled_minus_mktmean_06h"] = r(
                np.corrcoef(Se.wn3_rev_mean, Se.label_f - Se.mkt_mean)[0, 1], 4)
            rv["n_station_days"] = int(len(Se))
            rv["mean_abs_rev_mean_f"] = r(Se.wn3_rev_mean.abs().mean(), 3)
        # model-market disagreement vs outcome: how much of (model - market) is realized
        dm = (C[CH] - C.p_market).to_numpy(float)
        rr = (C.y - C.p_market).to_numpy(float)
        rv["slope_y_minus_mkt_on_model_minus_mkt_contested"] = r(np.polyfit(dm, rr, 1)[0], 4)
        o["revision"] = rv
        # trades
        out[m] = o
    return out


def incr_fit(p, m, y):
    Z = np.column_stack([np.ones(len(p)), logit(p), logit(m)])
    y = np.asarray(y, float)

    def nll(w):
        q = np.clip(sig(Z @ w), 1e-12, 1 - 1e-12)
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))

    res = minimize(nll, np.zeros(3), method="BFGS")
    return {"a": r(res.x[0], 3), "b_model": r(res.x[1], 3), "c_market": r(res.x[2], 3)}


# ---------------------------------------------------------------- part 2: decomposition
def decomp(X, curves):
    out = {}
    sg = signals(X, CH, 0.08)
    a, b = WINDOWS["dec1_18"]
    D = sg[(sg.climate_date >= a) & (sg.climate_date <= b)].copy()
    wd = window_dates(X, a, b)
    dp1, o1, _ = simulate_orders(curves, D, 0.08, 1.0, wd)
    dp15, o15, _ = simulate_orders(curves, D, 0.08, 1.5, wd)
    out["dec_signals"] = int(len(D))
    out["dec_l2_profit_1x"] = r(dp1.sum(), 2)
    out["dec_l2_profit_1_5x"] = r(dp15.sum(), 2)
    # attach bracket type and outcome info
    info = X.set_index("snapshot_id")
    D["tail"] = info.loc[D.snapshot_id, "tail"].to_numpy()
    D["y"] = info.loc[D.snapshot_id, "y"].to_numpy()
    D["win"] = D.pnl + D.price + D.fee
    D["side_p"] = np.where(D.buy_yes, D.p, 1 - D.p)
    D["side_q"] = np.where(D.buy_yes, D.q, 1 - D.q)

    def per_city_dll(stn, aa, bb):
        L = X[(X.station_id == stn) & (X.climate_date >= aa) & (X.climate_date <= bb) & X.local_hour.isin((6, 10))
              & (X.p_market >= 0.2) & (X.p_market <= 0.8) & X[CH].notna()]
        if not len(L):
            return None, None, 0
        d = ll(L[CH], L.y) - ll(L.p_market, L.y)
        return r(d.mean(), 5), ci(d, L.climate_date), int(len(L))

    rows = []
    tot1 = float(o1.pnl.sum())
    for stn, g in D.groupby("station_id"):
        l1 = float(o1.loc[o1.station_id == stn, "pnl"].sum())
        l15 = float(o15.loc[o15.station_id == stn, "pnl"].sum())
        dd, dci, n = per_city_dll(stn, a, b)
        rows.append({"station": stn, "n_signals": int(len(g)), "win_rate": r(g.win.mean(), 3),
                     "avg_abs_edge_c": r(100 * g.abs_edge.mean(), 2), "avg_model_ev_c": r(100 * g.model_ev.mean(), 2),
                     "pnl_1lot_c_mean": r(100 * g.pnl.mean(), 2), "pnl_1lot_usd": r(g.pnl.sum(), 2),
                     "l2_pnl_1x": r(l1, 2), "l2_pnl_1_5x": r(l15, 2),
                     "share_of_dec_l2_profit_1x": r(l1 / tot1, 3) if tot1 else None,
                     "contested_dll_vs_mkt": dd, "contested_dll_ci95": dci, "n_contested": n})
    rows.sort(key=lambda z: -z["l2_pnl_1x"])
    out["per_station_dec"] = rows
    pos = sum(z["l2_pnl_1x"] for z in rows if z["l2_pnl_1x"] > 0)
    out["per_station_note"] = {"sum_positive_city_pnl_1x": r(pos, 2), "net_1x": r(tot1, 2),
                               "top_city_share_of_net": r(rows[0]["l2_pnl_1x"] / tot1, 3) if tot1 else None,
                               "top_city_share_of_positive_sum": r(rows[0]["l2_pnl_1x"] / pos, 3) if pos else None}
    # station history: same stations' 1-lot edge earlier
    hist = []
    for stn in sorted(D.station_id.unique()):
        h = {"station": stn}
        for w in ("mar_sep", "oct_nov", "dec1_18"):
            aa, bb = WINDOWS[w]
            g = sg[(sg.station_id == stn) & (sg.climate_date >= aa) & (sg.climate_date <= bb)]
            dd, _, _ = per_city_dll(stn, aa, bb)
            h[w] = {"n": int(len(g)), "pnl_1lot_c": r(100 * g.pnl.mean(), 2) if len(g) else None, "contested_dll": dd}
        hist.append(h)
    out["station_history"] = hist

    # per-head quality
    heads = {}
    for w in ("mar_sep", "oct_nov", "oct_dec", "dec1_18"):
        aa, bb = WINDOWS[w]
        L0 = X[(X.climate_date >= aa) & (X.climate_date <= bb) & X.local_hour.isin((6, 10)) & X[CH].notna()
               & X.y.notna()]
        C = L0[(L0.p_market >= 0.2) & (L0.p_market <= 0.8)]
        hh = {"market_contested_ll": r(ll(C.p_market, C.y).mean(), 5), "champion_contested_ll": r(ll(C[CH], C.y).mean(), 5)}
        for nm, c in HEADS.items():
            Lc = C[C[c].notna()]
            d = ll(Lc[c], Lc.y) - ll(Lc.p_market, Lc.y)
            dc = ll(Lc[c], Lc.y) - ll(Lc[CH], Lc.y)
            hh[nm] = {"n_contested": int(len(Lc)), "ll_contested": r(ll(Lc[c], Lc.y).mean(), 5),
                      "brier_contested": r(np.mean((Lc[c] - Lc.y) ** 2), 5),
                      "dll_vs_mkt_contested": r(d.mean(), 5), "dll_vs_mkt_ci95": ci(d, Lc.climate_date),
                      "dll_vs_champion_contested": r(dc.mean(), 5),
                      "ll_all_06h10h": r(ll(L0[c].dropna(), L0.loc[L0[c].notna(), "y"]).mean(), 5)}
        # head agreement with champion trades: heads' own 1-lot pnl on their own >=8c signals
        for nm, c in HEADS.items():
            s_h = signals(X, c, 0.08)
            s_h = s_h[(s_h.climate_date >= aa) & (s_h.climate_date <= bb)]
            hh[nm]["own_ge8c_n"] = int(len(s_h))
            hh[nm]["own_ge8c_pnl_1lot_c"] = r(100 * s_h.pnl.mean(), 2) if len(s_h) else None
        heads[w] = hh
    out["per_head"] = heads
    # monthly per-head contested dll
    mh = {}
    base = X[X[CH].notna() & X.local_hour.isin((6, 10)) & (X.p_market >= 0.2) & (X.p_market <= 0.8)]
    for m, G in base.groupby("month"):
        mh[m] = {nm: r((ll(G[c], G.y) - ll(G.p_market, G.y)).mean(), 5) for nm, c in HEADS.items()}
        mh[m]["champion"] = r((ll(G[CH], G.y) - ll(G.p_market, G.y)).mean(), 5)
    out["per_head_monthly_contested_dll"] = mh

    # breakdowns (1-lot and L2) in Dec vs earlier windows
    def brk(g, o1_, key):
        res = {}
        for k, gg in g.groupby(key):
            oo = o1_[o1_.market_ticker.isin(gg.market_ticker)]
            res[str(k)] = {"n": int(len(gg)), "win_rate": r(gg.win.mean(), 3),
                           "avg_model_ev_c": r(100 * gg.model_ev.mean(), 2),
                           "realized_1lot_c": r(100 * gg.pnl.mean(), 2),
                           "ci95_1lot_c": [r(100 * v, 2) if v is not None else None for v in ci(gg.pnl, gg.climate_date)],
                           "l2_pnl_1x": r(oo.pnl.sum(), 2), "l2_orders": int(len(oo))}
        return res

    bds = {}
    for w in ("mar_sep", "oct_nov", "oct_dec", "dec1_18"):
        aa, bb = WINDOWS[w]
        g = sg[(sg.climate_date >= aa) & (sg.climate_date <= bb)].copy()
        g["tail"] = info.loc[g.snapshot_id, "tail"].to_numpy()
        g["win"] = g.pnl + g.price + g.fee
        g["side"] = np.where(g.buy_yes, "YES", "NO")
        g["edge_bucket"] = pd.cut(g.abs_edge, [0.08 - 1e-9, 0.12, 0.18, 1.0], labels=["8-12c", "12-18c", "18c+"])
        g["bracket"] = np.where(g.tail, "tail", "interior")
        _, oo, _ = simulate_orders(curves, g, 0.08, 1.0, window_dates(X, aa, bb))
        b_ = {"all": {"n": int(len(g)), "realized_1lot_c": r(100 * g.pnl.mean(), 2),
                      "avg_model_ev_c": r(100 * g.model_ev.mean(), 2), "l2_pnl_1x": r(oo.pnl.sum(), 2)}}
        for key in ("local_hour", "side", "edge_bucket", "bracket"):
            b_[key] = brk(g, oo, key)
        # overconfidence on traded side
        b_["traded_side_calibration"] = {
            "mean_side_model_prob": r(np.where(g.buy_yes, g.p, 1 - g.p).mean(), 4),
            "mean_side_market_mid": r(np.where(g.buy_yes, g.q, 1 - g.q).mean(), 4),
            "mean_side_price_paid": r(g.price.mean(), 4),
            "realized_win_rate": r(g.win.mean(), 4),
            "realized_minus_model": r(g.win.mean() - np.where(g.buy_yes, g.p, 1 - g.p).mean(), 4),
            "realized_minus_model_ci95": ci(g.win.to_numpy() - np.where(g.buy_yes, g.p, 1 - g.p), g.climate_date),
            "realized_minus_price_paid": r(g.win.mean() - g.price.mean(), 4),
            "mean_model_ev_c": r(100 * g.model_ev.mean(), 2),
            "realized_1lot_c": r(100 * g.pnl.mean(), 2),
            "realized_over_predicted_ev": r(g.pnl.mean() / g.model_ev.mean(), 3),
        }
        bds[w] = b_
    out["breakdowns"] = bds
    # daily Dec series (L2 1x)
    out["dec_daily_l2_1x"] = {str(d): r(v, 2) for d, v in zip(wd, dp1)}
    return out, sg


# ---------------------------------------------------------------- part 3: causal fixes
def wf_recal(X, mode, W=60, purge=3, refit_days=7):
    """Causal trailing recalibration of champion vs market.
    mode 'temp': p' = sigmoid(logit(p)/T), T fit on trailing W days (temperature scaling).
    mode 'affine': p' = sigmoid(a + b*logit(p) + c*logit(market)).
    Fit rows: contested? no -- all 06h+10h rows with valid quotes, climate_date in [t-purge-W, t-purge].
    Refit every refit_days starting 2026-04-03 (before that p' = p)."""
    out = X[CH].to_numpy(float).copy()
    dates = pd.to_datetime(X["climate_date"])
    ok = (X[CH].notna() & X.y.notna() & X.p_market.notna() & X.local_hour.isin((6, 10))).to_numpy()
    lp, lm, y = logit(X[CH]), logit(X["p_market"]), X["y"].to_numpy(float)
    fits = {}

    def nll_factory(lp_, lm_, y_):
        def f_t(w):
            q = np.clip(sig(lp_ / np.exp(w[0])), 1e-12, 1 - 1e-12)
            return -np.mean(y_ * np.log(q) + (1 - y_) * np.log(1 - q))

        def f_a(w):
            q = np.clip(sig(w[0] + w[1] * lp_ + w[2] * lm_), 1e-12, 1 - 1e-12)
            return -np.mean(y_ * np.log(q) + (1 - y_) * np.log(1 - q))
        return f_t, f_a

    start = pd.Timestamp("2026-04-03")
    while start <= pd.Timestamp(DEV_END):
        stop = start + pd.Timedelta(days=refit_days - 1)
        lo = start - pd.Timedelta(days=purge + W)
        hi = start - pd.Timedelta(days=purge)
        tr = ok & (dates >= lo).to_numpy() & (dates <= hi).to_numpy()
        te = (X[CH].notna()).to_numpy() & (dates >= start).to_numpy() & (dates <= stop).to_numpy()
        if tr.sum() > 500 and te.sum():
            f_t, f_a = nll_factory(lp[tr], lm[tr], y[tr])
            if mode == "temp":
                res = minimize(f_t, np.array([0.0]), method="BFGS")
                T = float(np.exp(res.x[0]))
                out[te] = sig(lp[te] / T)
                fits[str(start.date())] = {"T": r(T, 3), "train_rows": int(tr.sum())}
            else:
                res = minimize(f_a, np.array([0.0, 1.0, 0.0]), method="BFGS")
                a_, b_, c_ = res.x
                out[te] = sig(a_ + b_ * lp[te] + c_ * lm[te])
                fits[str(start.date())] = {"a": r(a_, 3), "b": r(b_, 3), "c": r(c_, 3), "train_rows": int(tr.sum())}
        start = stop + pd.Timedelta(days=1)
    return out, fits


def evaluate_variant(X, curves, col, thr, label):
    sg = signals(X, col, thr)
    res = {}
    daily = {}
    for w in ("full_year", "oct_dec", "dec1_18"):
        a, b = WINDOWS[w]
        wd = window_dates(X, a, b)
        g = sg[(sg.climate_date >= a) & (sg.climate_date <= b)]
        e = {"n_signals": int(len(g)), "pnl_1lot_c": r(100 * g.pnl.mean(), 2) if len(g) else None,
             "pnl_1lot_ci95": [r(100 * v, 2) if v is not None else None for v in ci(g.pnl, g.climate_date)] if len(g) else None}
        for mult, tag in ((1.0, "1x"), (1.5, "1_5x")):
            dp, oo, mdd = simulate_orders(curves, g, thr, mult, wd)
            daily[(w, tag)] = (wd, dp)
            e[f"usd_day_{tag}"] = r(dp.mean(), 2)
            e[f"usd_day_ci95_{tag}"] = [r(v, 2) for v in E.boot_mean(dp, wd, block_len=3, n_boot=2000)["ci95"]]
            e[f"profit_{tag}"] = r(dp.sum(), 2)
            e[f"maxdd_{tag}"] = r(mdd, 2)
            cp = oo.groupby("station_id").pnl.sum() if len(oo) else pd.Series(dtype=float)
            e[f"top_city_share_{tag}"] = r(cp.max() / oo.pnl.sum(), 3) if len(oo) and oo.pnl.sum() > 0 else None
        L = X[(X.climate_date >= a) & (X.climate_date <= b) & X.local_hour.isin((6, 10)) & X[col].notna() & X.y.notna()]
        C = L[(L.p_market >= 0.2) & (L.p_market <= 0.8)]
        d = ll(C[col], C.y) - ll(C.p_market, C.y)
        e["contested_ll"] = r(ll(C[col], C.y).mean(), 5)
        e["contested_mkt_ll"] = r(ll(C.p_market, C.y).mean(), 5)
        e["contested_dll_vs_mkt"] = r(d.mean(), 5)
        e["contested_dll_ci95"] = ci(d, C.climate_date)
        res[w] = e
    return res, daily


def paired(daily_a, daily_b):
    out = {}
    for k in daily_a:
        wd, va = daily_a[k]
        _, vb = daily_b[k]
        diff = va - vb
        out[f"{k[0]}|{k[1]}"] = {"mean_diff_usd_day": r(diff.mean(), 2), "ci95_date": [r(v, 2) for v in
                                E.boot_mean(diff, wd, block_len=1, n_boot=4000)["ci95"]],
                                 "ci95_blk3": [r(v, 2) for v in E.boot_mean(diff, wd, block_len=3, n_boot=4000)["ci95"]]}
    return out


def noise_check(X, curves, sg):
    """Is Dec 1-18 unusual vs other 18-day stretches? L2 $/day and 1-lot c/contract distributions."""
    a, b = WINDOWS["full_year"]
    wd = window_dates(X, a, b)
    dp, _, _ = simulate_orders(curves, sg, 0.08, 1.0, wd)
    dp15, _, _ = simulate_orders(curves, sg, 0.08, 1.5, wd)
    s = pd.Series(dp, index=pd.to_datetime(wd))
    s15 = pd.Series(dp15, index=pd.to_datetime(wd))
    roll = s.rolling(18).sum() / 18
    roll15 = s15.rolling(18).sum() / 18
    dec = float(s[s.index >= "2026-12-01"].mean())
    prior = roll[roll.index < "2026-12-01"].dropna()
    # 1-lot per contract
    g = sg.copy()
    daily1 = g.groupby("climate_date").pnl.agg(["sum", "count"])
    daily1.index = pd.to_datetime(daily1.index)
    daily1 = daily1.reindex(pd.to_datetime(wd)).fillna(0)
    rc = daily1["sum"].rolling(18).sum() / daily1["count"].rolling(18).sum()
    dec_g = g[g.climate_date >= dt.date(2026, 12, 1)]
    dec_c = float(dec_g.pnl.mean())
    prior_c = rc[rc.index < "2026-12-01"].dropna()
    # contested dll rolling 18d
    L = X[X.local_hour.isin((6, 10)) & (X.p_market >= 0.2) & (X.p_market <= 0.8) & X[CH].notna()]
    dl = pd.Series(ll(L[CH], L.y) - ll(L.p_market, L.y), index=pd.to_datetime(L.climate_date)).groupby(level=0).mean()
    dl = dl.reindex(pd.to_datetime(wd))
    rd = dl.rolling(18, min_periods=15).mean()
    dec_d = float(dl[dl.index >= "2026-12-01"].mean())
    prior_d = rd[rd.index < "2026-12-01"].dropna()
    return {
        "dec_usd_day_1x": r(dec, 2),
        "dec_usd_day_1_5x": r(float(s15[s15.index >= "2026-12-01"].mean()), 2),
        "rolling18_usd_day_1x_prior": {"n": int(len(prior)), "min": r(prior.min(), 2), "p05": r(prior.quantile(0.05), 2),
                                       "p25": r(prior.quantile(0.25), 2), "median": r(prior.median(), 2),
                                       "frac_le_dec": r((prior <= dec).mean(), 3),
                                       "worst5": {str(k.date()): r(v, 2) for k, v in prior.nsmallest(5).items()}},
        "rolling18_usd_day_1_5x_prior": {"min": r(prior15 := roll15[roll15.index < "2026-12-01"].dropna().min(), 2),
                                         "median": r(roll15[roll15.index < "2026-12-01"].median(), 2),
                                         "frac_le_dec": r((roll15[roll15.index < "2026-12-01"].dropna()
                                                           <= float(s15[s15.index >= "2026-12-01"].mean())).mean(), 3)},
        "dec_1lot_c": r(100 * dec_c, 2),
        "rolling18_1lot_c_prior": {"min": r(100 * prior_c.min(), 2), "p05": r(100 * prior_c.quantile(0.05), 2),
                                   "median": r(100 * prior_c.median(), 2), "frac_le_dec": r((prior_c <= dec_c).mean(), 3)},
        "dec_contested_dll": r(dec_d, 5),
        "rolling18_contested_dll_prior": {"max": r(prior_d.max(), 5), "p95": r(prior_d.quantile(0.95), 5),
                                          "median": r(prior_d.median(), 5),
                                          "frac_ge_dec": r((prior_d >= dec_d).mean(), 3),
                                          "worst5": {str(k.date()): r(v, 5) for k, v in prior_d.nlargest(5).items()}},
        "rolling18_usd_day_1x_series_monthly_min": {m: r(v, 2) for m, v in roll.groupby(roll.index.strftime("%Y-%m")).min().items()},
    }

# ---------------------------------------------------------------- extras: trend tests, Houston check, liquidity-matched PnL
TREND_METRICS = {
    "mkt_contested_ll": lambda o: o["market"]["ll_contested"],
    "mkt_contested_spread_c": lambda o: o["market"]["mean_spread_c_contested"],
    "mkt_share_two_sided": lambda o: o["market"]["share_two_sided_06h10h"],
    "mkt_oi_contested": lambda o: o["market"]["mean_oi_contested"],
    "champ_contested_dll": lambda o: o["model"]["contested"]["dll_vs_mkt"],
    "champ_06h10h_dll": lambda o: o["model"]["all_06h10h"]["dll_vs_mkt"],
    "slope_realized_on_model_minus_mkt": lambda o: o["revision"]["slope_y_minus_mkt_on_model_minus_mkt_contested"],
    "wn3_mae": lambda o: o["forecast_06h"]["wn3_d0_00z"]["mae"],
    "nbm_mae": lambda o: o["forecast_06h"]["nbm"]["mae"],
    "mkt_implied_mae": lambda o: o["forecast_06h"]["market_implied"]["mae"],
    "corr_rev_mean": lambda o: o["revision"].get("corr_rev_mean_vs_settled_minus_mktmean_06h"),
}


def trend_tests(mon):
    months = sorted(mon)
    t = np.arange(len(months), dtype=float)
    out = {}
    for k, fn in TREND_METRICS.items():
        v = np.array([fn(mon[m]) for m in months], dtype=float)
        rho, p = spearmanr(t, v)
        out[k] = {"by_month": {m: r(x, 5) for m, x in zip(months, v)}, "spearman_vs_month": r(rho, 3),
                  "spearman_p": r(p, 4)}
    return out


def houston_and_liquidity(X, curves, sg):
    out = {}
    L = X[X.local_hour.isin((6, 10)) & (X.p_market >= 0.2) & (X.p_market <= 0.8) & X[CH].notna()].copy()
    L["dl"] = ll(L[CH], L.y) - ll(L.p_market, L.y)
    a, b = WINDOWS["dec1_18"]
    dec = (L.climate_date >= a) & (L.climate_date <= b)
    loo = {}
    for stn in sorted(L.loc[dec, "station_id"].unique()):
        s = L[dec & (L.station_id != stn)]
        loo[stn] = {"dll_excl": r(s.dl.mean(), 5), "ci95": ci(s.dl, s.climate_date)}
    s2 = L[dec & ~L.station_id.isin(["KHOU", "KSEA"])]
    s3 = L[dec & ~L.station_id.isin(["KHOU", "KSEA", "KSDF"])]
    out["dec_contested_dll"] = r(L[dec].dl.mean(), 5)
    out["dec_leave_one_station_out"] = loo
    out["dec_excl_KHOU_KSEA"] = {"dll": r(s2.dl.mean(), 5), "ci95": ci(s2.dl, s2.climate_date)}
    out["dec_excl_KHOU_KSEA_KSDF"] = {"dll": r(s3.dl.mean(), 5), "ci95": ci(s3.dl, s3.climate_date)}
    per = {}
    for w, (aa, bb) in WINDOWS.items():
        s = L[(L.climate_date >= aa) & (L.climate_date <= bb)]
        per[w] = {"dll": r(s.dl.mean(), 5), "dll_excl_KHOU": r(s[s.station_id != "KHOU"].dl.mean(), 5),
                  "KHOU_dll": r(s[s.station_id == "KHOU"].dl.mean(), 5),
                  "KHOU_ci95": ci(s[s.station_id == "KHOU"].dl, s[s.station_id == "KHOU"].climate_date)}
    out["by_window"] = per
    st_on = L[(L.climate_date >= dt.date(2026, 10, 1)) & (L.climate_date <= dt.date(2026, 11, 30))].groupby("station_id").dl.mean()
    st_dec = L[dec].groupby("station_id").dl.mean()
    st_ms = L[L.climate_date <= dt.date(2026, 9, 30)].groupby("station_id").dl.mean()
    out["station_dll_persistence"] = {
        "corr_oct_nov_vs_dec": r(np.corrcoef(st_on, st_dec.loc[st_on.index])[0, 1], 3),
        "corr_mar_sep_vs_dec": r(np.corrcoef(st_ms, st_dec.loc[st_ms.index])[0, 1], 3)}
    # KHOU traded signals in Dec
    Dh = sg[(sg.station_id == "KHOU") & (sg.climate_date >= a)].copy()
    info = X.set_index("snapshot_id")
    rows = []
    for t in Dh.itertuples(index=False):
        i = info.loc[t.snapshot_id]
        rows.append({"date": str(t.climate_date), "ticker": t.market_ticker, "hour": int(t.local_hour),
                     "strike_type": i.strike_type, "q_mid": r(t.q, 3), "p_model": r(t.p, 3),
                     "side": "YES" if t.buy_yes else "NO", "abs_edge_c": r(100 * t.abs_edge, 1),
                     "pnl_1lot_c": r(100 * t.pnl, 1), "settled_f": r(i.label_f, 1), "wn3_f": r(i.wn3_tmax_mean_f, 1),
                     "nbm_f": r(i.nbm_tmax_f, 1), "mkt_mean_f": r(i.mkt_mean, 1)})
    out["khou_dec_signals"] = rows
    out["khou_dec_days_traded"] = int(Dh.climate_date.nunique())
    out["khou_dec_wins"] = int((Dh.pnl > 0).sum())
    # monthly economics + liquidity
    mon = {}
    X["month"] = pd.to_datetime(X.climate_date).dt.strftime("%Y-%m")
    for m in sorted(X.month.unique()):
        wd = np.sort(X.loc[X.month == m, "climate_date"].unique())
        g = sg[pd.to_datetime(sg.climate_date).dt.strftime("%Y-%m") == m]
        dp1, o1, _ = simulate_orders(curves, g, 0.08, 1.0, wd)
        dp15, _, _ = simulate_orders(curves, g, 0.08, 1.5, wd)
        cp = o1.groupby("station_id").pnl.sum().sort_values() if len(o1) else pd.Series(dtype=float)
        mon[m] = {"n_days": int(len(wd)), "n_signals": int(len(g)), "signals_per_day": r(len(g) / len(wd), 2),
                  "pnl_1lot_c": r(100 * g.pnl.mean(), 2),
                  "pnl_1lot_ci95": [r(100 * v, 2) if v is not None else None for v in ci(g.pnl, g.climate_date)],
                  "usd_day_1x": r(dp1.mean(), 2), "usd_day_1x_ci95_blk3": [r(v, 2) for v in
                                                                        E.boot_mean(dp1, wd, block_len=3, n_boot=2000)["ci95"]],
                  "usd_day_1_5x": r(dp15.mean(), 2),
                  "top_city": str(cp.index[-1]) if len(cp) else None,
                  "top_city_share": r(cp.iloc[-1] / dp1.sum(), 3) if len(cp) and dp1.sum() > 0 else None,
                  "worst_city": str(cp.index[0]) if len(cp) else None, "worst_city_l2_usd": r(cp.iloc[0], 1) if len(cp) else None,
                  "mean_spread_c_on_signals": r(100 * g.spread.mean(), 2), "mean_abs_edge_c": r(100 * g.abs_edge.mean(), 2),
                  "avg_contracts_per_order": r(o1.contracts.mean(), 1) if len(o1) else None}
    out["monthly_econ"] = mon
    return out


def main():
    X = load()
    l2 = json.loads(L2.read_text())
    curves = H.Curves(l2)
    rep = {"created_local": dt.datetime.now().isoformat(timespec="seconds"), "eval_end_guard": str(DEV_END),
           "max_climate_date_loaded": str(X.climate_date.max()), "bigquery_usd": 0, "live_capital_usd": 0,
           "kalshi_rest_calls": 0}
    rep["monthly"] = monthly(X)
    print("monthly done", round(time.time() - t0), flush=True)
    dec, sg = decomp(X, curves)
    rep["decomp"] = dec
    print("decomp done", round(time.time() - t0), flush=True)
    rep["noise_check"] = noise_check(X, curves, sg)
    print("noise done", round(time.time() - t0), flush=True)

    variants = {}
    X["p_temp60"], fits_t = wf_recal(X, "temp")
    X["p_affine60"], fits_a = wf_recal(X, "affine")
    specs = {
        "champ_ge8": (CH, 0.08),
        "champ_ge10": (CH, 0.10),
        "champ_ge12": (CH, 0.12),
        "wf_temp60_ge8": ("p_temp60", 0.08),
        "wf_affine60_ge8": ("p_affine60", 0.08),
        "h2_eqlog_mkt_ge8": ("d0_rev_h2_eqlog_mkt", 0.08),
        "mlx_head_ge8": ("d0_rev_p_mlx_dist_net", 0.08),
    }
    dailies = {}
    for nm, (col, thr) in specs.items():
        variants[nm], dailies[nm] = evaluate_variant(X, curves, col, thr, nm)
        print("variant", nm, round(time.time() - t0), flush=True)
    rep["fixes"] = {"variants": variants,
                    "paired_vs_champ_ge8": {nm: paired(dailies[nm], dailies["champ_ge8"]) for nm in specs if nm != "champ_ge8"},
                    "fits_temp60": fits_t, "fits_affine60": fits_a,
                    "design": "wf recalibration: trailing 60 days ending t-3, refit every 7 days from 2026-04-03; "
                              "before that the recalibrated prob equals the champion. Fixed specs, no tuning."}
    rep["trend_tests"] = trend_tests(rep["monthly"])
    rep["houston_liquidity"] = houston_and_liquidity(X, curves, sg)
    print("extras done", round(time.time() - t0), flush=True)
    rep["wall_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(rep, indent=1, default=str))
    print("wrote", OUT, rep["wall_s"])


if __name__ == "__main__":
    main()
