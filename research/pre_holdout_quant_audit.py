#!/usr/bin/env python3
"""Pre-holdout quant audit for frozen d0_00z_rev.

Three $0 checks on dev data only (climate_date <= 2026-12-18):
  1. Zero-weather market-only placebo (p_temp) vs d0_00z_rev: log loss / Brier on all, contested and
     traded 06h+10h rows; $5k 1/4-Kelly L2 PnL of the placebo; Deflated Sharpe Ratio (N=29, N=50).
  2. WN3 00Z availability: local lag-log inventory (BigQuery metadata handled separately, $0).
  3. Edge-threshold / disjoint-bucket decomposition on the 4-day L2 curves.

Hard rules: reads dev predictions with a climate_date <= 2026-12-18 predicate and asserts it; no holdout
rows, no BigQuery, no Kalshi REST, no src/ edits. Outputs go to data/pre_holdout_audit/ (gitignored).

Usage: OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python research/pre_holdout_quant_audit.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import kurtosis, skew

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
sys.path.insert(0, str(REPO / "src"))
import step2b_full_year_econ as E  # noqa: E402
import gate2a_dev_ablation as G  # noqa: E402
import eval_holdout_d0_rev as H  # noqa: E402
from sports.backtest import dsr as DSR  # noqa: E402  (read-only import)

DEV_END = dt.date(2026, 12, 18)
PCOL = "d0_rev_h5_stack"
L2_4DAY = REPO / "data/spl78/sim_l2_book_walk_4day.json"
OUT = REPO / "data/pre_holdout_audit"
WINDOWS = {"full_year": (dt.date(2026, 3, 6), DEV_END),
           "oct_dec": (dt.date(2026, 10, 1), DEV_END),
           "dec1_18": (dt.date(2026, 12, 1), DEV_END)}
N_BOOT = 2000
SEED = 20261225


def r(x, n=4):
    try:
        return None if x is None or not np.isfinite(float(x)) else round(float(x), n)
    except Exception:
        return None


def ll_bin(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------ placebo fits
def fit_logistic(x, y):
    """Binary logistic calibration: p = sigmoid(a + b * logit(p_market))."""
    def nll(th):
        z = th[0] + th[1] * x
        return float(np.sum(np.logaddexp(0.0, z) - y * z))
    res = minimize(nll, np.array([0.0, 1.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def build_placebos(M: pd.DataFrame, blocks, purge_days: int) -> tuple[pd.DataFrame, list[dict]]:
    M = M.copy()
    M["p_plac_logit"] = np.nan
    M["p_plac_tau"] = np.nan
    log = []
    for W, W_end in blocks:
        cutoff = W - dt.timedelta(days=purge_days)
        tr = M[(M.climate_date <= cutoff) & M.p_market.notna() & M.y.notna()]
        te_mask = (M.climate_date >= W) & (M.climate_date <= W_end)
        te = M[te_mask]
        if len(te) == 0:
            continue
        if len(tr) == 0:
            # first block has no prior dev rows: placebo falls back to the raw market price
            M.loc[te_mask, "p_plac_logit"] = te.p_market.to_numpy(float)
            M.loc[te_mask, "p_plac_tau"] = te.p_market.to_numpy(float)
            log.append({"block_start": str(W), "block_end": str(W_end), "train_rows": 0,
                        "note": "no prior rows; placebo = raw p_market"})
            continue
        assert tr.climate_date.max() <= cutoff
        a, b = fit_logistic(logit(tr.p_market), tr.y.to_numpy(float))
        M.loc[te_mask, "p_plac_logit"] = sigmoid(a + b * logit(te.p_market))
        tau = G.fit_tau_scalar(tr)
        M.loc[te_mask, "p_plac_tau"] = G.softmax_temp(te.p_market.to_numpy(float), G.event_codes(te), tau)
        log.append({"block_start": str(W), "block_end": str(W_end), "train_max_date": str(tr.climate_date.max()),
                    "train_rows": int(len(tr)), "intercept_a": r(a, 5), "slope_b": r(b, 5), "tau": r(tau, 5)})
    return M, log


# ------------------------------------------------------------------ simulation with order log
def simulate(curves, trades_, policy, mult, w_dates, bank0=5000.0):
    fee_fn = E.kalshi_taker_fee
    bank = bank0
    daily, orders = [], []
    peak, maxdd_pct = bank0, 0.0
    maxdd_usd, pct_at_maxdd_usd = 0.0, 0.0
    by_date = {d: g for d, g in trades_.groupby("climate_date")}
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
                    if mp + float(fee_fn(np.array([mp]))[0]) <= pw - policy["buffer"]:
                        nmax = N
                    else:
                        break
                if policy.get("edge_min") is not None and float(row.abs_edge) < policy["edge_min"]:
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
                               "abs_edge": float(row.abs_edge), "contracts": float(f_ct), "stake": stake,
                               "pnl": pnl, "won": win > 0.5})
        bank += pnl_day
        daily.append(pnl_day)
        peak = max(peak, bank)
        maxdd_pct = max(maxdd_pct, 100 * (peak - bank) / peak)
        if peak - bank > maxdd_usd:  # reference convention: pct recorded at the largest dollar drawdown
            maxdd_usd, pct_at_maxdd_usd = peak - bank, 100 * (peak - bank) / peak
    return np.array(daily), pd.DataFrame(orders), (maxdd_pct, maxdd_usd, pct_at_maxdd_usd)


def select(T, hours, lo, hi=None):
    Th = T[T.local_hour.isin(hours)]
    q = Th[(Th.model_ev > 0) & (Th.abs_edge >= lo - 1e-12)]
    if hi is not None:
        q = q[q.abs_edge < hi - 1e-12]
    return E.dedupe_first_contract(q)


def cluster_ci(vals, dates, n_boot=N_BOOT):
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return [None, None]
    res = G.date_bootstrap_diff(vals, None, np.asarray(dates), n_boot=n_boot, block_len=1, seed=SEED)
    return [r(v, 5) for v in res["ci95"]]


def paired_daily_ci(a, b, n_boot=N_BOOT):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(axis=1)
    return [r(v, 3) for v in np.quantile(bs, [0.025, 0.975])]


def inwin(df, a, b):
    return df[(df.climate_date >= a) & (df.climate_date <= b)]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    M = pd.read_parquet(H.DEV_PREDS, filters=[("climate_date", "<=", pd.Timestamp(DEV_END))])
    M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
    assert M.climate_date.max() <= DEV_END, "holdout guard tripped"
    l2 = json.loads(L2_4DAY.read_text())
    curves = H.Curves(l2)
    blocks = G.make_blocks(G.OOF_START, dt.date(2026, 8, 20), G.BLOCK_DAYS) + G.make_blocks(G.EVAL_START, G.EVAL_END, G.BLOCK_DAYS)
    assert len(blocks) == 21

    res: dict = {"created_local": dt.datetime.now().isoformat(timespec="seconds"),
                 "dev_rows": int(len(M)), "dev_max_climate_date": str(M.climate_date.max()),
                 "holdout_rows_read": 0, "l2_curves": str(L2_4DAY)}

    # ---------------- placebos
    M2, log2 = build_placebos(M, blocks, purge_days=2)
    M3, log3 = build_placebos(M, blocks, purge_days=3)
    res["placebo_fit_log_purge_le_Dminus2"] = log2
    res["placebo_fit_log_purge_le_Dminus3"] = log3
    # agreement of stored p_temp with the D-3 tau refit
    ok = M3.p_plac_tau.notna() & M3.p_temp.notna()
    res["stored_p_temp_vs_refit_tau_Dminus3_maxabs"] = r(np.max(np.abs(M3.loc[ok, "p_plac_tau"] - M3.loc[ok, "p_temp"])), 8)
    M = M2
    M["p_plac_tau_dm3"] = M3["p_plac_tau"].to_numpy()
    M["p_plac_logit_dm3"] = M3["p_plac_logit"].to_numpy()

    preds = {"d0_00z_rev": PCOL, "p_temp_logit_dm2": "p_plac_logit", "p_temp_tau_dm2": "p_plac_tau",
             "p_temp_stored": "p_temp", "market": "p_market"}
    trades = {k: E.build_book_trades(M, c) for k, c in preds.items() if k != "market"}

    # ---------------- check 1a: LL / Brier
    champ_sig = select(trades["d0_00z_rev"], (6, 10), 0.08)
    traded_ids = set(champ_sig.snapshot_id)
    base = M[M.local_hour.isin((6, 10)) & M[PCOL].notna() & M.y.notna() & M.p_plac_logit.notna()]
    subsets = {
        "all_06h10h": base,
        "contested_06h10h_20_80": base[(base.p_market >= 0.20) & (base.p_market <= 0.80)],
        "traded_by_champion_06h10h_ge8c": base[base.snapshot_id.isin(traded_ids)],
    }
    ll = {}
    comps = [("d0_00z_rev", "market"), ("p_temp_logit_dm2", "market"), ("p_temp_tau_dm2", "market"),
             ("p_temp_stored", "market"), ("d0_00z_rev", "p_temp_logit_dm2"), ("d0_00z_rev", "p_temp_tau_dm2"),
             ("d0_00z_rev", "p_temp_stored")]
    for sn, S in subsets.items():
        ll[sn] = {}
        for wn, (a, b) in WINDOWS.items():
            Sw = inwin(S, a, b)
            cell = {"n_rows": int(len(Sw)), "n_dates": int(Sw.climate_date.nunique())}
            for k, c in preds.items():
                cell[f"ll_{k}"] = r(ll_bin(Sw[c], Sw.y).mean(), 5)
                cell[f"brier_{k}"] = r(np.mean((Sw[c].to_numpy(float) - Sw.y.to_numpy(float)) ** 2), 5)
            for m, ref in comps:
                d = ll_bin(Sw[preds[m]], Sw.y) - ll_bin(Sw[preds[ref]], Sw.y)
                db = (Sw[preds[m]].to_numpy(float) - Sw.y.to_numpy(float)) ** 2 - (Sw[preds[ref]].to_numpy(float) - Sw.y.to_numpy(float)) ** 2
                cell[f"dll_{m}_minus_{ref}"] = {"mean": r(d.mean(), 5), "ci95_date_cluster": cluster_ci(d, Sw.climate_date)}
                cell[f"dbrier_{m}_minus_{ref}"] = {"mean": r(db.mean(), 5), "ci95_date_cluster": cluster_ci(db, Sw.climate_date)}
            ll[sn][wn] = cell
    res["check1a_logloss_brier"] = ll

    # ---------------- simulations
    sims: dict = {}

    def run(name, tr, lo, hi=None, edge_min=None):
        sel = select(tr, (6, 10), lo, hi)
        out = {"signals": sel}
        for wn, (a, b) in WINDOWS.items():
            wd = np.sort(M.loc[(M.climate_date >= a) & (M.climate_date <= b), "climate_date"].unique())
            cw = inwin(sel, a, b)
            out[wn] = {"cw": cw, "dates": wd}
            for m in (1.0, 1.5):
                daily, orders, dd = simulate(curves, cw, {"buffer": 0.03, "edge_min": edge_min}, m, wd)
                out[wn][m] = {"daily": daily, "orders": orders, "maxdd": dd}
        sims[name] = out
        return out

    run("champ_ge8", trades["d0_00z_rev"], 0.08, edge_min=0.08)
    run("champ_ge10", trades["d0_00z_rev"], 0.10, edge_min=0.10)
    run("champ_ge12", trades["d0_00z_rev"], 0.12, edge_min=0.12)
    run("champ_b8_10", trades["d0_00z_rev"], 0.08, 0.10, edge_min=0.08)
    run("champ_b10_12", trades["d0_00z_rev"], 0.10, 0.12, edge_min=0.10)
    for k in ("p_temp_logit_dm2", "p_temp_tau_dm2", "p_temp_stored"):
        run(f"{k}_ge8", trades[k], 0.08, edge_min=0.08)
    # sensitivity: placebo with the project's 3-day embargo
    for k, col in (("p_temp_logit_dm3", "p_plac_logit_dm3"), ("p_temp_tau_dm3", "p_plac_tau_dm3")):
        trades[k] = E.build_book_trades(M, col)
        run(f"{k}_ge8", trades[k], 0.08, edge_min=0.08)

    def summarize(name, wn, m):
        s = sims[name][wn][m]
        daily = s["daily"]
        orders = s["orders"]
        nd = len(daily)
        city = orders.groupby("station_id").pnl.sum() if len(orders) else pd.Series(dtype=float)
        return {"usd_per_day": r(daily.sum() / nd, 3), "total_usd": r(daily.sum(), 2),
                "ci95_date_cluster": paired_daily_ci(daily, np.zeros_like(daily)),
                "max_dd_pct_true": r(s["maxdd"][0], 2), "max_dd_usd": r(s["maxdd"][1], 2),
                "max_dd_usd_pct_of_5k": r(100 * s["maxdd"][1] / 5000.0, 2),
                "max_dd_pct_ref_convention": r(s["maxdd"][2], 2), "n_orders": int(len(orders)),
                "contracts": r(orders.contracts.sum(), 1) if len(orders) else 0,
                "worst_day_usd": r(daily.min(), 2),
                "worst_day_date": str(sims[name][wn]["dates"][int(np.argmin(daily))]),
                "worst_city": (str(city.idxmin()) if len(city) else None),
                "worst_city_usd": r(city.min(), 2) if len(city) else None,
                "best_city": (str(city.idxmax()) if len(city) else None),
                "best_city_usd": r(city.max(), 2) if len(city) else None,
                "top_city_share_of_net": r(city.max() / daily.sum(), 3) if len(city) and daily.sum() > 0 else None,
                "losing_days": int((daily < 0).sum()), "n_days": nd}

    # reproduction check vs 4-day report
    repro = {wn: {str(m): summarize("champ_ge8", wn, m)["usd_per_day"] for m in (1.0, 1.5)} for wn in WINDOWS}
    res["reproduction_champ_ge8_4day_curves"] = repro

    # check 1b placebo PnL
    pb = {}
    for name in [n for n in sims if n.startswith("p_temp")] + ["champ_ge8"]:
        pb[name] = {}
        for wn in WINDOWS:
            pb[name][wn] = {"n_signals_1lot": int(len(sims[name][wn]["cw"]))}
            cw = sims[name][wn]["cw"]
            if len(cw):
                pb[name][wn]["ev_1lot_c"] = r(cw.pnl.mean() * 100, 3)
                pb[name][wn]["win_rate_1lot"] = r(((cw.pnl + cw.price + cw.fee) > 0.5).mean(), 4)
            for m in (1.0, 1.5):
                s = summarize(name, wn, m)
                if name != "champ_ge8":
                    cd = sims["champ_ge8"][wn][m]["daily"]
                    s["paired_delta_vs_champ_usd_per_day"] = r((sims[name][wn][m]["daily"] - cd).mean(), 3)
                    s["paired_delta_ci95"] = paired_daily_ci(sims[name][wn][m]["daily"], cd)
                    s["share_of_champ_usd_per_day"] = r(s["usd_per_day"] / (cd.sum() / len(cd)), 3) if cd.sum() != 0 else None
                pb[name][wn][str(m)] = s
    # overlap of placebo signals with champion signals
    ov = {}
    for k in ("p_temp_logit_dm2", "p_temp_tau_dm2", "p_temp_stored"):
        a = set(sims["champ_ge8"]["full_year"]["cw"].market_ticker)
        b = set(sims[f"{k}_ge8"]["full_year"]["cw"].market_ticker)
        ov[k] = {"champ_markets": len(a), "placebo_markets": len(b), "intersection": len(a & b),
                 "jaccard": r(len(a & b) / max(1, len(a | b)), 3)}
    res["check1b_placebo_pnl"] = pb
    res["check1b_signal_overlap_full_year"] = ov

    # ---------------- DSR
    # cross-trial variance: daily Sharpe across the strategy variants simulated here
    dsr_out = {}
    for wn in ("full_year", "oct_dec"):
        for m in (1.0, 1.5):
            srs = {n: DSR.sharpe(sims[n][wn][m]["daily"]) for n in sims}
            var_cross = float(np.var(list(srs.values()), ddof=1))
            daily = sims["champ_ge8"][wn][m]["daily"]
            T = len(daily)
            cell = {"T_days": T, "sharpe_daily": r(DSR.sharpe(daily), 4),
                    "sharpe_annualized_sqrt365": r(DSR.sharpe(daily) * np.sqrt(365), 3),
                    "skew": r(skew(daily, bias=False), 3),
                    "kurtosis_nonexcess": r(kurtosis(daily, fisher=False, bias=False), 3),
                    "trial_sharpes_this_audit": {k: r(v, 4) for k, v in srs.items()},
                    "var_sr_cross_variants": r(var_cross, 5), "var_sr_null": r(1.0 / (T - 1), 5)}
            for N in (1, 29, 50):
                for vn, v in (("cross", var_cross), ("null", 1.0 / (T - 1))):
                    if N == 1:
                        cell["psr_vs_0"] = r(DSR.probabilistic_sharpe(daily, 0.0), 4)
                        break
                    dd = DSR.deflated_sharpe(daily, N, v)
                    cell[f"N{N}_{vn}"] = {"sr0": r(dd["sr0_expected_max"], 4), "dsr": r(dd["dsr"], 4)}
            dsr_out[f"{wn}|{m}"] = cell
    res["check1_dsr"] = dsr_out

    # ---------------- check 3: thresholds and buckets
    dec = {}
    names = ["champ_ge8", "champ_b8_10", "champ_b10_12", "champ_ge10", "champ_ge12"]
    for wn in WINDOWS:
        dec[wn] = {}
        for name in names:
            cw = sims[name][wn]["cw"]
            won = (cw.pnl + cw.price + cw.fee) > 0.5
            cell = {"n_signals_1lot": int(len(cw)), "win_rate_1lot": r(won.mean(), 4) if len(cw) else None,
                    "ev_1lot_c": r(cw.pnl.mean() * 100, 3) if len(cw) else None,
                    "ev_1lot_ci95_date_cluster": cluster_ci(cw.pnl.to_numpy(float) * 100, cw.climate_date) if len(cw) else None,
                    "avg_price": r(cw.price.mean(), 4) if len(cw) else None,
                    "avg_p1mp": r((cw.price * (1 - cw.price)).mean(), 4) if len(cw) else None,
                    "avg_fee_c": r(cw.fee.mean() * 100, 3) if len(cw) else None,
                    "avg_half_spread_c": r(cw.half_spread_paid.mean() * 100, 3) if len(cw) else None,
                    "avg_abs_edge_c": r(cw.abs_edge.mean() * 100, 3) if len(cw) else None,
                    "avg_model_ev_c": r(cw.model_ev.mean() * 100, 3) if len(cw) else None}
            for m in (1.0, 1.5):
                s = summarize(name, wn, m)
                o = sims[name][wn][m]["orders"]
                s["fill_rate_orders_per_signal"] = r(len(o) / len(cw), 3) if len(cw) else None
                s["avg_contracts_per_order"] = r(o.contracts.mean(), 2) if len(o) else None
                s["order_win_rate"] = r(o.won.mean(), 4) if len(o) else None
                if name != "champ_ge8":
                    cd = sims["champ_ge8"][wn][m]["daily"]
                    s["paired_delta_vs_ge8_usd_per_day"] = r((sims[name][wn][m]["daily"] - cd).mean(), 3)
                    s["paired_delta_ci95"] = paired_daily_ci(sims[name][wn][m]["daily"], cd)
                cell[str(m)] = s
            dec[wn][name] = cell
        # attribution inside the champion >=8c run: orders by edge bucket
        att = {}
        for m in (1.0, 1.5):
            o = sims["champ_ge8"][wn][m]["orders"]
            nd = len(sims["champ_ge8"][wn][m]["daily"])
            rows = {}
            for bn, lo, hi in (("8_10", 0.08, 0.10), ("10_12", 0.10, 0.12), ("ge12", 0.12, 9)):
                ob = o[(o.abs_edge >= lo - 1e-12) & (o.abs_edge < hi - 1e-12)]
                city = ob.groupby("station_id").pnl.sum() if len(ob) else pd.Series(dtype=float)
                rows[bn] = {"orders": int(len(ob)), "contracts": r(ob.contracts.sum(), 1) if len(ob) else 0,
                            "pnl_usd": r(ob.pnl.sum(), 2) if len(ob) else 0.0,
                            "pnl_usd_per_day": r(ob.pnl.sum() / nd, 3) if len(ob) else 0.0,
                            "pnl_per_contract_c": r(100 * ob.pnl.sum() / ob.contracts.sum(), 3) if len(ob) else None,
                            "order_win_rate": r(ob.won.mean(), 4) if len(ob) else None,
                            "worst_city": str(city.idxmin()) if len(city) else None,
                            "worst_city_usd": r(city.min(), 2) if len(city) else None}
            att[str(m)] = rows
        dec[wn]["attribution_within_champ_ge8_run"] = att
    res["check3_threshold_decomposition"] = dec

    res["wall_s"] = round(time.time() - t0, 1)
    (OUT / "pre_holdout_quant_audit.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"repro": repro, "wall_s": res["wall_s"]}, indent=1))


if __name__ == "__main__":
    main()
