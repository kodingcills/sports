#!/usr/bin/env python3
"""Track 1: score multi-NWP arms vs frozen d0_00z_rev on <= 2026-12-18 with the exact holdout-harness
scoring core (research/eval_holdout_d0_rev.score_window): morning 06h+10h, 3-day WS L2 curves,
quarter-Kelly $5k fixed, Kalshi taker fee, 1.0x/1.5x slippage.

Adds (vs the earlier draft): log loss + Brier overall / 06h / 10h / contested(20-80c), true max %
drawdown, date-cluster (block_len=1) bootstrap CIs on paired daily PnL deltas vs the frozen champion,
and saved-prediction stacks (logit-average of champion + physical arms, and an expanding-window
walk-forward logistic stack) that need no retraining.
Reads dev rows only (climate_date <= 2026-12-18). $0 BigQuery, $0 capital, 0 network calls.
"""
from __future__ import annotations
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import eval_holdout_d0_rev as H  # noqa: E402
import step2b_full_year_econ as E  # noqa: E402

OUT = REPO / "data/track1_multinwp"
DEV_END = dt.date(2026, 12, 18)
L2 = REPO / "data/sim_l2_book_walk_3day.json"
WINDOWS = {"full_year": (dt.date(2026, 3, 6), DEV_END), "apr17_dec18": (dt.date(2026, 4, 17), DEV_END), "oct_dec": (dt.date(2026, 10, 1), DEV_END),
           "dec1_18": (dt.date(2026, 12, 1), DEV_END)}
ARMS = ["repro_champ", "phys_disk", "phys_multi", "champ_multi", "champ_multi_d1"]
EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype="float64"), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def load_base() -> pd.DataFrame:
    M = pd.read_parquet(H.DEV_PREDS, filters=[("climate_date", "<=", pd.Timestamp(DEV_END))])
    M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
    assert M["climate_date"].max() <= DEV_END
    return M


def attach(M: pd.DataFrame, arm: str) -> pd.DataFrame:
    P = pd.read_parquet(OUT / f"preds_{arm}.parquet")
    P["climate_date"] = pd.to_datetime(P["climate_date"]).dt.date
    assert P["climate_date"].max() <= DEV_END
    col = f"{arm}_h5_stack"
    X = M.merge(P[["snapshot_id", col]].rename(columns={col: f"p_{arm}"}), on="snapshot_id", how="left")
    assert len(X) == len(M)
    return X


def walkforward_stack(X: pd.DataFrame, cols: list[str], block_days: int = 14, purge: int = 3) -> np.ndarray:
    """Expanding-window logistic stack on logit of saved OOS preds (+ logit market). For each block,
    fit on rows with climate_date <= block_start - purge and non-null preds; blocks start 2026-04-17."""
    out = np.full(len(X), np.nan)
    dates = pd.to_datetime(X["climate_date"])
    ok = X[cols + ["y"]].notna().all(axis=1).to_numpy() & X["p_market"].notna().to_numpy()
    Z = np.column_stack([np.ones(len(X))] + [logit(X[c]) for c in cols] + [logit(X["p_market"])])
    y = X["y"].to_numpy(dtype="float64")

    def fit(Zt, yt, l2=1.0):
        w = np.zeros(Zt.shape[1])
        reg = l2 * np.eye(Zt.shape[1]); reg[0, 0] = 0.0
        for _ in range(50):
            p = sig(Zt @ w)
            g = Zt.T @ (p - yt) + reg @ w
            Hm = (Zt * (p * (1 - p))[:, None]).T @ Zt + reg
            step = np.linalg.solve(Hm, g)
            w -= step
            if np.max(np.abs(step)) < 1e-9:
                break
        return w

    start = pd.Timestamp("2026-04-17")
    end = pd.Timestamp(DEV_END)
    while start <= end:
        stop = start + pd.Timedelta(days=block_days - 1)
        tr = ok & (dates <= start - pd.Timedelta(days=purge)).to_numpy()
        te = ok & ((dates >= start) & (dates <= stop)).to_numpy()
        if tr.sum() > 500 and te.sum():
            w = fit(Z[tr], y[tr])
            out[te] = sig(Z[te] @ w)
        start = stop + pd.Timedelta(days=1)
    return out


def score(X: pd.DataFrame, col: str) -> dict:
    l2 = json.loads(L2.read_text())
    old = H.PCOL
    H.PCOL = col
    try:
        return {w: H.score_window(X, l2, a, b) for w, (a, b) in WINDOWS.items()}
    finally:
        H.PCOL = old


def daily_pnl(X: pd.DataFrame, col: str, a: dt.date, b: dt.date, mult: float):
    l2 = json.loads(L2.read_text())
    curves = H.Curves(l2)
    T = E.build_book_trades(X, col)
    Th = T[T.local_hour.isin((6, 10))]
    q = Th[(Th.model_ev > 0) & (Th.abs_edge >= 0.08 - 1e-12)]
    c0 = E.dedupe_first_contract(q)
    cw = c0[(c0.climate_date >= a) & (c0.climate_date <= b)].copy()
    dates = np.sort(X.loc[(X.climate_date >= a) & (X.climate_date <= b), "climate_date"].unique())
    vals = []
    for d in dates:
        r = H.simulate(curves, E, cw[cw.climate_date == d], {"type": "tiered", "buffer": 0.03, "edge_min": 0.08},
                       mult, np.array([d]))
        vals.append(r["profit_usd"] or 0.0)
    return dates, np.array(vals)


def true_maxdd(dp: np.ndarray, bank0=5000.0) -> float:
    bank = bank0 + np.concatenate([[0.0], np.cumsum(dp)])
    peak = np.maximum.accumulate(bank)
    return float(np.max(100 * (peak - bank) / peak))


def paired(va, vb, dates):
    diff = va - vb
    ci1 = E.boot_mean(diff, dates, block_len=1, n_boot=4000)["ci95"]
    ci3 = E.boot_mean(diff, dates, block_len=3, n_boot=4000)["ci95"]
    return {"mean_diff_usd_day": round(float(diff.mean()), 2),
            "ci95_date_cluster": [round(float(x), 2) for x in ci1],
            "ci95_blk3": [round(float(x), 2) for x in ci3],
            "days_arm_better": int((diff > 0).sum()), "days_arm_worse": int((diff < 0).sum()),
            "n_days": int(len(diff)),
            "arm_sharpe": round(float(va.mean() / va.std() * np.sqrt(365)), 2) if va.std() > 0 else None}


def prob_metrics(X: pd.DataFrame, col: str, a: dt.date, b: dt.date) -> dict:
    base = X[(X.climate_date >= a) & (X.climate_date <= b) & X[col].notna() & X.y.notna() & X.p_market.notna()]
    out = {}
    slices = {"all_hours": base, "06h": base[base.local_hour == 6], "10h": base[base.local_hour == 10],
              "contested_06h10h": base[base.local_hour.isin((6, 10)) & (base.p_market >= 0.2) & (base.p_market <= 0.8)],
              "all_06h10h": base[base.local_hour.isin((6, 10))]}
    for k, L in slices.items():
        if not len(L):
            continue
        p, y, m = L[col].to_numpy(float), L.y.to_numpy(float), L.p_market.to_numpy(float)
        out[k] = {"n": int(len(L)), "ll": round(float(H.ll_bin(p, y).mean()), 5),
                  "brier": round(float(np.mean((p - y) ** 2)), 5),
                  "mkt_ll": round(float(H.ll_bin(m, y).mean()), 5),
                  "mkt_brier": round(float(np.mean((m - y) ** 2)), 5)}
    return out


def prob_pair(Xa, ca, Xb, cb, a, b):
    def sel(X, c):
        L = X[(X.climate_date >= a) & (X.climate_date <= b) & X.local_hour.isin((6, 10))
              & X[c].notna() & X.y.notna()]
        return L.set_index("snapshot_id")
    A, B = sel(Xa, ca), sel(Xb, cb)
    idx = A.index.intersection(B.index)
    res = {}
    for k, sub in (("all_06h10h", idx), ("contested_06h10h",
                                         idx[(A.loc[idx, "p_market"] >= 0.2) & (A.loc[idx, "p_market"] <= 0.8)])):
        y = A.loc[sub, "y"].to_numpy(float)
        dl = H.ll_bin(A.loc[sub, ca], y) - H.ll_bin(B.loc[sub, cb], y)
        db = (A.loc[sub, ca].to_numpy(float) - y) ** 2 - (B.loc[sub, cb].to_numpy(float) - y) ** 2
        dts = A.loc[sub, "climate_date"].to_numpy()
        res[k] = {"n": int(len(sub)), "dll_arm_minus_champ": round(float(dl.mean()), 5),
                  "dll_ci95_date": [round(float(v), 5) for v in E.boot_mean(dl, dts, block_len=1, n_boot=4000)["ci95"]],
                  "dbrier_arm_minus_champ": round(float(db.mean()), 5),
                  "dbrier_ci95_date": [round(float(v), 5) for v in E.boot_mean(db, dts, block_len=1, n_boot=4000)["ci95"]]}
    return res


def main():
    M = load_base()
    X = M.copy()
    present = []
    for arm in ARMS:
        if (OUT / f"preds_{arm}.parquet").exists():
            X = attach(X, arm)
            present.append(arm)
    models = {"champ_frozen": "d0_rev_h5_stack"}
    for arm in present:
        models[arm] = f"p_{arm}"
    # saved-prediction stacks (no retraining)
    stacks = {}
    if "phys_multi" in present:
        stacks["avg_champ_physmulti"] = ["d0_rev_h5_stack", "p_phys_multi"]
    if "phys_disk" in present:
        stacks["avg_champ_physdisk"] = ["d0_rev_h5_stack", "p_phys_disk"]
    if "champ_multi" in present:
        stacks["avg_champ_champmulti"] = ["d0_rev_h5_stack", "p_champ_multi"]
    for name, cols in stacks.items():
        X[f"p_{name}"] = sig(np.mean([logit(X[c]) for c in cols], axis=0))
        X.loc[X[cols].isna().any(axis=1), f"p_{name}"] = np.nan
        models[name] = f"p_{name}"
    wf = {}
    if "phys_multi" in present:
        wf["wf_stack_champ_physmulti"] = ["d0_rev_h5_stack", "p_phys_multi"]
    if "champ_multi" in present:
        wf["wf_stack_champ_champmulti"] = ["d0_rev_h5_stack", "p_champ_multi"]
    if "phys_multi" in present and "champ_multi" in present:
        wf["wf_stack_champ_physmulti_champmulti"] = ["d0_rev_h5_stack", "p_phys_multi", "p_champ_multi"]
    wf["wf_stack_champ_only"] = ["d0_rev_h5_stack"]  # control: same recalibration applied to champion alone
    for name, cols in wf.items():
        X[f"p_{name}"] = walkforward_stack(X, cols)
        models[name] = f"p_{name}"

    results, daily = {}, {}
    for name, col in models.items():
        sc = score(X, col)
        results[name] = {"prob": {}, "econ": {}}
        for w, (a, b) in WINDOWS.items():
            results[name]["prob"][w] = prob_metrics(X, col, a, b)
            c8 = sc[w]["policies"]["06h_10h|ge8c"]
            e = {}
            for mult, tag in ((1.0, "1x"), (1.5, "1_5x")):
                s = c8[f"l2_B5000_slip_x{mult}"]
                dts, dp = daily_pnl(X, col, a, b, mult)
                daily[(name, w, tag)] = (dts, dp)
                e[f"usd_day_{tag}"] = s["profit_usd_per_day"]
                e[f"profit_{tag}"] = s["profit_usd"]
                e[f"ci95_blk3_{tag}"] = s["profit_usd_per_day_ci95_blk3"]
                e[f"locked_dd_{tag}"] = s["max_drawdown_pct"]
                e[f"true_maxdd_{tag}"] = round(true_maxdd(dp), 2)
                e[f"check_daily_sum_{tag}"] = round(float(dp.sum()), 2)
            e["n_sig_ge8"] = c8["n_signals_1lot"]
            e["ev_ge8_c"] = c8.get("per_contract_ev_c_1lot")
            e["ev_ge8_ci"] = c8.get("per_contract_ev_ci95_blk3")
            e["breadth"] = c8.get("city_breadth_1lot", {}).get("share_positive")
            cp = c8["l2_B5000_slip_x1.0"].get("city_pnl_usd", {})
            tot = c8["l2_B5000_slip_x1.0"].get("profit_usd") or 0
            e["top_city_share"] = round(max(cp.values()) / tot, 3) if cp and tot > 0 else None
            results[name]["econ"][w] = e
        print("scored", name, flush=True)

    comps = {}
    for name in models:
        if name == "champ_frozen":
            continue
        comps[name] = {}
        for w in WINDOWS:
            c = {}
            for tag in ("1x", "1_5x"):
                dts, va = daily[(name, w, tag)]
                _, vb = daily[("champ_frozen", w, tag)]
                c[f"paired_{tag}"] = paired(va, vb, dts)
            a, b = WINDOWS[w]
            c["prob_vs_champ"] = prob_pair(X, models[name], X, "d0_rev_h5_stack", a, b)
            comps[name][w] = c
    # incremental: champ_multi vs repro, phys_multi vs phys_disk
    incr = {}
    for a_name, b_name in (("champ_multi", "repro_champ"), ("phys_multi", "phys_disk"), ("champ_multi_d1", "champ_multi"),
                           ("phys_disk", "repro_champ"), ("phys_multi", "repro_champ")):
        if a_name in models and b_name in models:
            incr[f"{a_name}_minus_{b_name}"] = {}
            for w in WINDOWS:
                c = {}
                for tag in ("1x", "1_5x"):
                    dts, va = daily[(a_name, w, tag)]
                    _, vb = daily[(b_name, w, tag)]
                    c[f"paired_{tag}"] = paired(va, vb, dts)
                aa, bb = WINDOWS[w]
                c["prob"] = prob_pair(X, models[a_name], X, models[b_name], aa, bb)
                incr[f"{a_name}_minus_{b_name}"][w] = c

    repro = None
    if "repro_champ" in present:
        d = (X["p_repro_champ"] - X["d0_rev_h5_stack"]).abs()
        repro = {"max_abs_diff": float(np.nanmax(d)), "n_null_repro": int(X["p_repro_champ"].isna().sum()),
                 "n_null_frozen": int(X["d0_rev_h5_stack"].isna().sum())}
    rep = {"models_present": list(models), "repro_check": repro, "results": results,
           "comparisons_vs_frozen_champ": comps, "incremental": incr,
           "l2_curves": str(L2), "bigquery_usd": 0, "live_capital_usd": 0, "kalshi_rest_calls": 0}
    (OUT / "track1_eval.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({"repro": repro, "models": list(models)}))


if __name__ == "__main__":
    main()
