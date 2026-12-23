#!/usr/bin/env python3
"""Offline SPL-44: pruned 2-head (LGBM+CatBoost) rolling 24-station stack vs full 5-head Arm 2,
plus per-city / edge-bucket economic reality check against Day-1 WS microstructure. $0 capital.

Reuses research/gate2a_dev_ablation.py helpers verbatim (data load, feature sets, blocks, Arm 0
p_temp, scoring/bootstrap). Strict train <= block_start - 3d purge on every base + stack fit.
Writes only data/ablation_2head_preds.parquet and data/ablation_2head_and_econ.json.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

THREADS = int(os.environ.get("SPL44_THREADS", "2"))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))

import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import gate2a_dev_ablation as G  # noqa: E402

from sports.models.emos_plus import EmosPlusConfig, fit_emos_plus, predict_markets  # noqa: E402
from sports.models.gbm import CatBoostResidual, GbmConfig, LgbmResidual  # noqa: E402
from sports.models.hurdle_bqn import AciConfig, AciTemperature, HurdleBqn, HurdleConfig, temper  # noqa: E402
from sports.models.mlx_net import MlxConfig, MlxDistNet  # noqa: E402
from sports.models.stack import HybridStack, StackConfig  # noqa: E402
from sports.models.common import P_FLOOR, event_codes  # noqa: E402

KEY = G.KEY
OUT_JSON = REPO / "data" / "ablation_2head_and_econ.json"
OUT_PREDS = REPO / "data" / "ablation_2head_preds.parquet"
GATE1_JSON = REPO / "data" / "ws_l2_tape" / "gate1_preview_2026-12-21.json"
HEADS5 = ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn")
HEADS2 = ("lgbm_residual", "catboost_residual")
log = G.log


def rolling_heads(df: pd.DataFrame, all_blocks, heads: tuple[str, ...], tag: str):
    """Rolling base-head fits with strict t-3 purge. Returns OOF base preds + timing diag."""
    t_arm = time.time()
    cpu0 = time.process_time()
    emos_cfg = EmosPlusConfig(city_intercepts=False)
    gbm_cfg = GbmConfig(feature_set="gate2a_arm2", threads=THREADS)
    mlx_cfg = MlxConfig(feature_set="gate2a_arm2")
    hurdle_cfg = HurdleConfig(feature_set="gate2a_arm2")
    preds, diags = [], []
    for idx, (W, W_end) in enumerate(all_blocks, 1):
        t0 = time.time()
        cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
        tr = df[df["climate_date"] <= cutoff]
        te = df[(df["climate_date"] >= W) & (df["climate_date"] <= W_end)]
        assert tr["climate_date"].max() <= cutoff and te["climate_date"].min() >= W
        out = te[["snapshot_id"]].copy()
        diag = {"block_start": W.isoformat(), "train_max_date": tr["climate_date"].max().isoformat(),
                "train_rows": int(len(tr)), "test_rows": int(len(te))}
        if "emos_plus" in heads:
            t = time.time()
            ev_tr = tr.drop_duplicates(KEY)
            em = fit_emos_plus(ev_tr, ev_tr["label_f"].to_numpy(dtype="float64"), emos_cfg)
            out["p_emos_plus"] = predict_markets(em, te.drop_duplicates(KEY), te).to_numpy()
            diag["emos_s"] = round(time.time() - t, 2)
        trm = tr[tr["p_market"].notna()]
        tem = te["p_market"].notna().to_numpy()
        for name, cls, kw in (("lgbm_residual", LgbmResidual, gbm_cfg),
                              ("catboost_residual", CatBoostResidual, gbm_cfg),
                              ("mlx_dist_net", MlxDistNet, mlx_cfg),
                              ("hurdle_bqn_raw", HurdleBqn, hurdle_cfg)):
            base = name.replace("_raw", "")
            if base not in heads:
                continue
            t = time.time()
            mdl = cls(kw).fit(trm)
            p = np.full(len(te), np.nan)
            if tem.any():
                p[tem] = mdl.predict(te[tem])
            out[f"p_{name}"] = p
            diag[f"{name}_s"] = round(time.time() - t, 2)
        diag["total_s"] = round(time.time() - t0, 2)
        preds.append(out)
        diags.append(diag)
        log(f"[{tag}] block {idx:2d}/{len(all_blocks)} {W}..{W_end} {diag['total_s']:.1f}s (elapsed {time.time()-t_arm:.0f}s)")
    base = pd.concat(preds, ignore_index=True)
    meta = ["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour", "p_market", "y"]
    oof = df[meta].merge(base, on="snapshot_id", how="inner").reset_index(drop=True)

    if "hurdle_bqn" in heads:
        aci = AciTemperature(AciConfig())
        p_cal = pd.Series(np.nan, index=oof.index)
        done = set()
        for W, W_end in all_blocks:
            cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
            pending = sorted(d for d in oof.loc[p_cal.notna(), "climate_date"].unique() if d <= cutoff and d not in done)
            for d in pending:
                day = oof[(oof["climate_date"] == d) & p_cal.notna()]
                if not day.empty:
                    aci.update_day(str(d), p_cal.loc[day.index].to_numpy(), event_codes(day), day["y"].to_numpy())
                done.add(d)
            blk = oof[(oof["climate_date"] >= W) & (oof["climate_date"] <= W_end) & oof["p_hurdle_bqn_raw"].notna()]
            if not blk.empty:
                ok = blk.groupby(KEY)["p_hurdle_bqn_raw"].transform(lambda s: s.notna().all()).to_numpy(dtype=bool)
                b = blk[ok]
                if not b.empty:
                    p_cal.loc[b.index] = temper(b["p_hurdle_bqn_raw"].to_numpy(), event_codes(b), aci.tau)
        oof["p_hurdle_bqn"] = p_cal.to_numpy()
    timing = {"tag": tag, "heads": list(heads), "threads": THREADS,
              "wall_s": round(time.time() - t_arm, 1), "cpu_s": round(time.process_time() - cpu0, 1),
              "blocks": diags}
    return oof, timing


def renorm(df: pd.DataFrame, p: np.ndarray) -> np.ndarray:
    codes = event_codes(df)
    s = np.bincount(codes, weights=np.nan_to_num(p), minlength=int(codes.max()) + 1)
    return p / s[codes]


def equal_logpool(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = np.log(np.clip(df[cols].to_numpy(dtype="float64"), P_FLOOR, 1.0))
    z = X.mean(axis=1)
    codes = event_codes(df)
    n = int(codes.max()) + 1
    zmax = np.full(n, -np.inf)
    np.maximum.at(zmax, codes, z)
    e = np.exp(z - zmax[codes])
    s = np.bincount(codes, weights=e, minlength=n)
    out = e / s[codes]
    ok = df[cols].notna().all(axis=1).groupby([df["event_ticker"], df["as_of_ts"]]).transform("all").to_numpy()
    out[~ok] = np.nan
    return out


def rolling_stacks(oof: pd.DataFrame, eval_blocks, heads: tuple[str, ...], tag: str) -> tuple[pd.DataFrame, list]:
    stack_cols = ["p_market"] + [f"p_{h}" for h in heads]
    outs, diags = [], []
    for W, W_end in eval_blocks:
        cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
        tr_s = oof[oof["climate_date"] <= cutoff]
        te_s = oof[(oof["climate_date"] >= W) & (oof["climate_date"] <= W_end)].copy()
        assert tr_s["climate_date"].max() <= cutoff
        st = HybridStack(stack_cols, StackConfig()).fit(tr_s)
        te_s[f"{tag}_stack"] = st.predict(te_s)
        te_s[f"{tag}_eqlog_heads"] = equal_logpool(te_s, [f"p_{h}" for h in heads])
        te_s[f"{tag}_eqlog_mkt_heads"] = equal_logpool(te_s, stack_cols)
        te_s[f"{tag}_avg_heads"] = renorm(te_s, te_s[[f"p_{h}" for h in heads]].mean(axis=1).to_numpy())
        outs.append(te_s[["snapshot_id", f"{tag}_stack", f"{tag}_eqlog_heads", f"{tag}_eqlog_mkt_heads", f"{tag}_avg_heads"]])
        diags.append({"block_start": W.isoformat(), "train_max_date": tr_s["climate_date"].max().isoformat(),
                      "train_events": int(st.n_events), "fitted": bool(st.fitted),
                      "weights": {str(int(h)): {c: round(float(w), 4) for c, w in zip(stack_cols, st.W[i])}
                                  for i, h in enumerate(st.hours_)}})
    res = pd.concat(outs, ignore_index=True)
    for h in heads:
        pass
    return res, diags


def kalshi_taker_fee(price: np.ndarray) -> np.ndarray:
    """Per-contract taker fee in dollars: ceil to cent of 0.07*P*(1-P) (1-lot order, conservative)."""
    raw = 0.07 * price * (1.0 - price)
    return np.ceil(np.round(raw * 100.0, 9)) / 100.0


def boot_mean(vals, dates, block_len=1, n_boot=G.N_BOOT, seed=G.BOOT_SEED):
    vals = np.asarray(vals, dtype="float64")
    if len(vals) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    r = G.date_bootstrap_diff(vals, None, np.asarray(dates), n_boot=n_boot, block_len=block_len, seed=seed)
    return {"mean": r["mean"], "ci95": r["ci95"], "n": int(len(vals)), "n_dates": r["n_dates"]}


def calib_slope(p, y):
    """OLS slope of y on p (1.0 = calibrated)."""
    p = np.asarray(p, float); y = np.asarray(y, float)
    v = np.var(p)
    return float(np.cov(p, y, bias=True)[0, 1] / v) if v > 0 else None


def edge_slope(p, q, y):
    """OLS slope of (y - q) on (p - q): 1.0 = model disagreement fully realized."""
    d = np.asarray(p, float) - np.asarray(q, float)
    r = np.asarray(y, float) - np.asarray(q, float)
    v = np.var(d)
    return float(np.mean((d - d.mean()) * (r - r.mean())) / v) if v > 0 else None


def group_label(stn):
    if stn in G.L13_STATIONS: return "L13"
    if stn in G.DEV5_STATIONS: return "dev5"
    return "new6"


def slice_econ(s: pd.DataFrame, pcol: str) -> dict:
    """20-80c economics for one slice."""
    q = s["p_market"].to_numpy(float); p = s[pcol].to_numpy(float); y = s["y"].to_numpy(float)
    pt = s["p_temp"].to_numpy(float); d = s["climate_date"].to_numpy()
    ll_m = G.binary_ll(p, y); ll_ref = G.binary_ll(pt, y)
    br_m = (np.clip(p, 1e-4, 1 - 1e-4) - y) ** 2; br_q = (q - y) ** 2; br_t = (np.clip(pt, 1e-4, 1 - 1e-4) - y) ** 2
    e = p - q
    out = {
        "n_20_80": int(len(s)), "n_dates": int(s["climate_date"].nunique()),
        "dll_20_80_vs_ptemp": G.date_bootstrap_diff(ll_m - ll_ref, None, d),
        "dll_20_80_vs_ptemp_blk3": G.date_bootstrap_diff(ll_m - ll_ref, None, d, block_len=3),
        "brier_model": round(float(br_m.mean()), 6), "brier_q": round(float(br_q.mean()), 6),
        "brier_ptemp": round(float(br_t.mean()), 6),
        "brier_skill_vs_q": round(float(1 - br_m.mean() / br_q.mean()), 5) if br_q.mean() > 0 else None,
        "dbrier_vs_ptemp": boot_mean(br_m - br_t, d),
        "calib_slope_model": round(calib_slope(p, y), 4),
        "calib_slope_q": round(calib_slope(q, y), 4),
        "edge_realization_slope": round(edge_slope(p, q, y), 4),
        "mean_abs_p_minus_q_c": round(float(np.mean(np.abs(e)) * 100), 3),
        "mean_p_minus_q_c": round(float(np.mean(e) * 100), 3),
    }
    # realized directional edge at |p-q| thresholds (hold to settlement, mid-price, no costs)
    thr_out = {}
    for thr in (0.02, 0.03, 0.05, 0.07, 0.10):
        m = np.abs(e) >= thr
        if m.sum() == 0:
            thr_out[f"{int(thr*100)}c"] = {"n": 0}
            continue
        side = np.sign(e[m])
        realized_mid_c = side * (y[m] - q[m]) * 100  # gross vs mid
        claimed_c = np.abs(e[m]) * 100
        thr_out[f"{int(thr*100)}c"] = {
            "n": int(m.sum()), "frac_of_slice": round(float(m.mean()), 4),
            "mean_claimed_edge_c": round(float(claimed_c.mean()), 3),
            "realized_edge_vs_mid_c": boot_mean(realized_mid_c, d[m]),
            "hit_rate": round(float(np.mean(side * (y[m] - q[m]) > 0)), 4),
        }
    out["edge_thresholds_mid"] = thr_out
    return out


def taker_trades(s: pd.DataFrame, pcol: str, mode: str, hs: float | None = None) -> pd.DataFrame:
    """Build candidate taker crossings. mode='book' uses historical yes_bid/yes_ask;
    mode='synth' uses q +/- hs. Picks the side with positive net model EV; returns per-row trades."""
    q = s["p_market"].to_numpy(float); p = s[pcol].to_numpy(float); y = s["y"].to_numpy(float)
    if mode == "book":
        ask_yes = s["yes_ask"].to_numpy(float)
        ask_no = 1.0 - s["yes_bid"].to_numpy(float)
        valid = s["two_sided"].astype(bool).to_numpy() & (ask_yes > 0) & (ask_yes < 1) & (ask_no > 0) & (ask_no < 1) \
            & (s["yes_ask"].to_numpy(float) > s["yes_bid"].to_numpy(float))
    else:
        ask_yes = np.clip(q + hs, 0.01, 0.99)
        ask_no = np.clip(1.0 - q + hs, 0.01, 0.99)
        valid = np.ones(len(s), dtype=bool)
    fee_yes = kalshi_taker_fee(ask_yes); fee_no = kalshi_taker_fee(ask_no)
    ev_yes = p - ask_yes - fee_yes
    ev_no = (1.0 - p) - ask_no - fee_no
    buy_yes = ev_yes >= ev_no
    ev = np.where(buy_yes, ev_yes, ev_no)
    price = np.where(buy_yes, ask_yes, ask_no)
    fee = np.where(buy_yes, fee_yes, fee_no)
    win = np.where(buy_yes, y, 1.0 - y)
    pnl = win - price - fee
    gross_mid = np.where(buy_yes, y - q, q - y)
    t = pd.DataFrame({
        "snapshot_id": s["snapshot_id"].to_numpy(), "climate_date": s["climate_date"].to_numpy(),
        "station_id": s["station_id"].to_numpy(), "event_ticker": s["event_ticker"].to_numpy(),
        "as_of_ts": s["as_of_ts"].to_numpy(), "local_hour": s["local_hour"].to_numpy(),
        "q": q, "p": p, "abs_edge": np.abs(p - q), "buy_yes": buy_yes, "price": price, "fee": fee,
        "model_ev": ev, "pnl": pnl, "gross_mid": gross_mid, "valid": valid,
        "half_spread_paid": np.where(buy_yes, ask_yes - q, q - (1.0 - ask_no)),
    })
    return t[t["valid"]].reset_index(drop=True)


def first_per_event_bracket(t: pd.DataFrame) -> pd.DataFrame:
    return t.sort_values(["climate_date", "event_ticker", "snapshot_id", "as_of_ts"], kind="mergesort") \
            .drop_duplicates(["event_ticker", "snapshot_id"], keep="first")


def summarize_trades(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n_trades": 0}
    d = t["climate_date"].to_numpy()
    pnl_c = t["pnl"].to_numpy() * 100
    cost = (t["price"] + t["fee"]).to_numpy()
    tt = first_per_event_bracket(t)
    return {
        "n_trades": int(len(t)), "n_dates": int(t["climate_date"].nunique()),
        "n_station_days": int(t[["station_id", "climate_date"]].drop_duplicates().shape[0]),
        "n_events": int(t["event_ticker"].nunique()),
        "mean_price": round(float(t["price"].mean()), 4), "mean_fee_c": round(float(t["fee"].mean() * 100), 3),
        "mean_half_spread_paid_c": round(float(t["half_spread_paid"].mean() * 100), 3),
        "mean_model_ev_c": round(float(t["model_ev"].mean() * 100), 3),
        "mean_gross_vs_mid_c": round(float(t["gross_mid"].mean() * 100), 3),
        "pnl_c_per_contract": boot_mean(pnl_c, d),
        "pnl_c_per_contract_blk3": boot_mean(pnl_c, d, block_len=3),
        "roi_on_cost": round(float(t["pnl"].sum() / cost.sum()), 5),
        "total_pnl_usd_1lot": round(float(t["pnl"].sum()), 2),
        "total_cost_usd_1lot": round(float(cost.sum()), 2),
        "win_rate": round(float(np.mean(t["pnl"] > 0)), 4),
        "first_snapshot_only": {
            "n_trades": int(len(tt)),
            "pnl_c_per_contract": boot_mean(tt["pnl"].to_numpy() * 100, tt["climate_date"].to_numpy()),
            "roi_on_cost": round(float(tt["pnl"].sum() / (tt["price"] + tt["fee"]).sum()), 5),
            "total_pnl_usd_1lot": round(float(tt["pnl"].sum()), 2),
        },
    }


def pair_delta(s: pd.DataFrame, c_new: str, c_old: str) -> dict:
    m = (s["p_market"] >= 0.20) & (s["p_market"] <= 0.80)
    s20 = s[m]
    y20 = s20["y"].to_numpy(float); d20 = s20["climate_date"].to_numpy()
    dd = G.binary_ll(s20[c_new].to_numpy(float), y20) - G.binary_ll(s20[c_old].to_numpy(float), y20)
    win = s[s["y"] == 1.0]
    db = -np.log(np.clip(win[c_new].to_numpy(float), 1e-4, 1)) + np.log(np.clip(win[c_old].to_numpy(float), 1e-4, 1))
    return {"dll_20_80_unw": G.date_bootstrap_diff(dd, None, d20),
            "dll_20_80_unw_blk3": G.date_bootstrap_diff(dd, None, d20, block_len=3),
            "dll_b1": G.date_bootstrap_diff(db, None, win["climate_date"].to_numpy()),
            "dll_b1_blk3": G.date_bootstrap_diff(db, None, win["climate_date"].to_numpy(), block_len=3)}


def main() -> None:
    t_start = time.time()
    log(f"Power: {G.check_ac_power().splitlines()[0]}")
    G.register_feature_sets()
    df = G.load_unified_dataset()
    pre_blocks = G.make_blocks(G.OOF_START, dt.date(2026, 8, 20), G.BLOCK_DAYS)
    eval_blocks = G.make_blocks(G.EVAL_START, G.EVAL_END, G.BLOCK_DAYS)
    all_blocks = pre_blocks + eval_blocks
    assert len(all_blocks) == 21, len(all_blocks)

    arm0_df, tau_log = G.fit_predict_arm0_null(df, eval_blocks)
    log("Arm 0 done")

    stage = os.environ.get("SPL44_STAGE", "all")
    if OUT_PREDS.exists() and stage == "score":
        M = pd.read_parquet(OUT_PREDS)
        timing = json.loads((REPO / "data" / "ablation_2head_timing.json").read_text())
    else:
        oof5, t5 = rolling_heads(df, all_blocks, HEADS5, "5head")
        s5, d5 = rolling_stacks(oof5, eval_blocks, HEADS5, "h5")
        oof2, t2 = rolling_heads(df, all_blocks, HEADS2, "2head")
        s2, d2 = rolling_stacks(oof2, eval_blocks, HEADS2, "h2")
        t5["stack"] = d5; t2["stack"] = d2

        cols = ["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour", "p_market", "y",
                "p_hybrid_stack", "market_ticker"]
        ev = df[(df["climate_date"] >= G.EVAL_START) & (df["climate_date"] <= G.EVAL_END)]
        base = ev[[c for c in cols if c in ev.columns]].copy()
        h5 = oof5[["snapshot_id"] + [c for c in oof5.columns if c.startswith("p_") and c != "p_market"]].copy()
        h5 = h5.rename(columns={c: "h5_" + c for c in h5.columns if c != "snapshot_id"})
        h2 = oof2[["snapshot_id", "p_lgbm_residual", "p_catboost_residual"]].rename(
            columns={"p_lgbm_residual": "h2_p_lgbm_residual", "p_catboost_residual": "h2_p_catboost_residual"})
        M = base.merge(arm0_df, on="snapshot_id", how="inner").merge(h5, on="snapshot_id", how="inner") \
                .merge(s5, on="snapshot_id", how="inner").merge(h2, on="snapshot_id", how="inner") \
                .merge(s2, on="snapshot_id", how="inner")
        req = ["p_market", "p_temp", "p_hybrid_stack", "h5_stack", "h2_stack", "y"]
        M = M[M[req].notna().all(axis=1)].copy()
        M = M[M.groupby(KEY)["y"].transform("sum") == 1.0].reset_index(drop=True)

        # quotes
        PT = G.PT_ROOT; O = G.OOS17_DIR
        qs = []
        for ep in [PT / "data/placetime/dev5/eval.parquet", PT / "data/placetime/p13/eval.parquet",
                   PT / "data/placetime/phllax/eval.parquet", O / "eval_oos17.parquet"]:
            qs.append(pd.read_parquet(ep, columns=["snapshot_id", "yes_bid", "yes_ask", "spread", "two_sided",
                                                   "raw_mid", "quote_age_min", "volume"]))
        Q = pd.concat(qs, ignore_index=True).drop_duplicates("snapshot_id")
        M = M.merge(Q, on="snapshot_id", how="left")
        M["group"] = M["station_id"].map(group_label)
        M.to_parquet(OUT_PREDS, index=False)
        timing = {"5head": t5, "2head": t2}
        (REPO / "data" / "ablation_2head_timing.json").write_text(json.dumps(timing, indent=1, default=str))
    log(f"Eval rows {len(M):,}; quotes missing {int(M['yes_bid'].isna().sum())}")

    # ---------- Part 1: stack comparison ----------
    model_cols = {
        "raw_q": "p_market",
        "arm1_frozen_m3": "p_hybrid_stack",
        "h5_stack": "h5_stack",
        "h5_eqlog_heads": "h5_eqlog_heads",
        "h5_eqlog_mkt_heads": "h5_eqlog_mkt_heads",
        "h5_avg_heads": "h5_avg_heads",
        "h2_stack": "h2_stack",
        "h2_eqlog_heads": "h2_eqlog_heads",
        "h2_eqlog_mkt_heads": "h2_eqlog_mkt_heads",
        "h2_avg_heads": "h2_avg_heads",
        "h5_lgbm": "h5_p_lgbm_residual", "h5_catboost": "h5_p_catboost_residual",
        "h5_emos_plus": "h5_p_emos_plus", "h5_mlx": "h5_p_mlx_dist_net", "h5_hurdle_bqn": "h5_p_hurdle_bqn",
        "h2_lgbm": "h2_p_lgbm_residual", "h2_catboost": "h2_p_catboost_residual",
    }
    slices = {"all24": M, "L13": M[M.group == "L13"], "dev5": M[M.group == "dev5"], "new6": M[M.group == "new6"]}
    for h in (6, 10, 14, 17):
        slices[f"hour_{h:02d}"] = M[M["local_hour"] == h]
    scored = {}
    for sn, sdf in slices.items():
        sc = G.score_slice(sdf, model_cols, ref_col="p_temp")
        sc["pairwise"] = {
            "h2_stack_minus_h5_stack": pair_delta(sdf, "h2_stack", "h5_stack"),
            "h2_eqlog_heads_minus_h5_stack": pair_delta(sdf, "h2_eqlog_heads", "h5_stack"),
            "h2_eqlog_mkt_heads_minus_h5_stack": pair_delta(sdf, "h2_eqlog_mkt_heads", "h5_stack"),
            "h2_avg_heads_minus_h5_stack": pair_delta(sdf, "h2_avg_heads", "h5_stack"),
            "h2_stack_minus_h2_eqlog_mkt_heads": pair_delta(sdf, "h2_stack", "h2_eqlog_mkt_heads"),
        }
        scored[sn] = sc
        log(f"scored {sn}")

    # reproducibility vs saved Gate 2A Arm 2
    repro = {}
    try:
        g2 = json.loads(G.OUT_JSON.read_text())
        for sn in ("all24", "L13", "dev5", "new6"):
            a = g2["slices"][sn]["models"]["arm2_rolling24_nophys"]["dll_20_80_unw_vs_ptemp"]["mean"]
            b = scored[sn]["models"]["h5_stack"]["dll_20_80_unw_vs_ptemp"]["mean"]
            repro[sn] = {"gate2a_arm2": a, "rerun_h5_stack": b, "diff": round(b - a, 6),
                         "gate2a_n20": g2["slices"][sn]["n_rows_20_80"], "rerun_n20": scored[sn]["n_rows_20_80"]}
    except Exception as ex:
        repro["error"] = str(ex)

    # head agreement between the two runs (same fits, should be identical)
    agree = {h: float(np.nanmax(np.abs(M[f"h5_p_{h}"] - M[f"h2_p_{h}"]))) for h in HEADS2}

    # timing
    def head_secs(t):
        tot = {}
        for b in t["blocks"]:
            for k, v in b.items():
                if k.endswith("_s") and k != "total_s":
                    tot[k] = tot.get(k, 0) + v
        return {k: round(v, 1) for k, v in tot.items()}
    timing_summary = {
        "5head_wall_s": timing["5head"]["wall_s"], "2head_wall_s": timing["2head"]["wall_s"],
        "5head_cpu_s": timing["5head"]["cpu_s"], "2head_cpu_s": timing["2head"]["cpu_s"],
        "5head_head_secs": head_secs(timing["5head"]), "2head_head_secs": head_secs(timing["2head"]),
        "threads": THREADS,
    }
    timing_summary["wall_saving_frac"] = round(1 - timing["2head"]["wall_s"] / timing["5head"]["wall_s"], 4)

    # ---------- Part 2: economics ----------
    core = M[(M["p_market"] >= 0.20) & (M["p_market"] <= 0.80)].copy()
    econ_models = ["h5_stack", "h2_stack", "h2_eqlog_mkt_heads"]
    econ = {"by_group": {}, "by_city": {}, "by_hour": {}, "by_group_hour": {}}
    for pm in econ_models:
        econ["by_group"][pm] = {g: slice_econ(core[core.group == g] if g != "all24" else core, pm)
                                for g in ("all24", "L13", "dev5", "new6")}
        econ["by_city"][pm] = {st: slice_econ(core[core.station_id == st], pm) for st in sorted(core.station_id.unique())}
        econ["by_hour"][pm] = {str(h): slice_econ(core[core.local_hour == h], pm) for h in (6, 10, 14, 17)}
        econ["by_group_hour"][pm] = {f"{g}|{h}": slice_econ(core[(core.group == g) & (core.local_hour == h)], pm)
                                    for g in ("L13", "dev5", "new6") for h in (6, 10, 14, 17)}
    log("econ slices done")

    # historical spread stats in core band
    spread_stats = {}
    for g in ("all24", "L13", "dev5", "new6"):
        c = core if g == "all24" else core[core.group == g]
        ts = c["two_sided"].astype(bool)
        spread_stats[g] = {"n": int(len(c)), "two_sided_frac": round(float(ts.mean()), 4),
                           "mean_spread_c_two_sided": round(float(c.loc[ts, "spread"].mean() * 100), 3),
                           "median_spread_c_two_sided": round(float(c.loc[ts, "spread"].median() * 100), 3),
                           "p90_spread_c_two_sided": round(float(c.loc[ts, "spread"].quantile(0.9) * 100), 3)}
    spread_stats["by_city_median_spread_c"] = {st: round(float(core[(core.station_id == st) & core.two_sided.astype(bool)]["spread"].median() * 100), 2)
                                              for st in sorted(core.station_id.unique())}

    # taker simulations
    g1 = json.loads(GATE1_JSON.read_text())
    taker = {}
    modes = [("book", None), ("synth", 0.0165), ("synth", 0.0230)]
    for pm in ("h5_stack", "h2_stack"):
        taker[pm] = {}
        for mode, hs in modes:
            mname = "hist_book" if mode == "book" else f"synth_hs_{hs*100:.2f}c"
            T = taker_trades(core, pm, mode, hs)
            res = {"n_candidates": int(len(T)),
                   "disagree_gt_halfspread_plus_fee": summarize_trades(T[T["model_ev"] > 0]),
                   "disagree_gt_halfspread_plus_fee_frac": round(float((T["model_ev"] > 0).mean()), 4)}
            for thr in (0.03, 0.05, 0.07, 0.10):
                sel = T[(T["abs_edge"] >= thr) & (T["model_ev"] > 0)]
                r = summarize_trades(sel)
                r["by_group"] = {g: summarize_trades(sel[sel.station_id.map(group_label) == g]) for g in ("L13", "dev5", "new6")}
                r["by_hour"] = {str(h): summarize_trades(sel[sel.local_hour == h]) for h in (6, 10, 14, 17)}
                if thr in (0.05, 0.07):
                    r["by_city"] = {st: summarize_trades(sel[sel.station_id == st]) for st in sorted(core.station_id.unique())}
                res[f"abs_edge_ge_{int(thr*100)}c"] = r
            # threshold on |p-q| only (no EV>0 filter) for reference
            taker[pm][mname] = res
            log(f"taker {pm} {mname} done")

    # ---------- passive making check ----------
    fifo = g1["fifo_maker_bounds_core_20_80"]
    passive_ref = {k: {h: {"front_net_c": fifo[k][h]["optimistic_front"]["mean_net_maker_markout_c"],
                          "back_net_c": fifo[k][h]["pessimistic_back"]["mean_net_maker_markout_c"],
                          "front_adv_sel_c": fifo[k][h]["optimistic_front"]["mean_adverse_selection_c"],
                          "back_adv_sel_c": fifo[k][h]["pessimistic_back"]["mean_adverse_selection_c"],
                          "front_half_spread_c": fifo[k][h]["optimistic_front"]["mean_half_spread_at_post_c"],
                          "front_fill_rate": fifo[k][h]["optimistic_front"]["fill_rate"],
                          "back_fill_rate": fifo[k][h]["pessimistic_back"]["fill_rate"]}
                       for h in ("1m", "5m", "15m")}
                   for k in ("window=quiet", "window=print_50_55", "all")}
    # model-conditioned passive: join at historical bid (buy YES) / ask (sell YES = buy NO at 1-ask), zero maker fee assumed
    passive = {}
    for pm in ("h5_stack", "h2_stack"):
        c = core[core["two_sided"].astype(bool) & (core["yes_ask"] > core["yes_bid"])].copy()
        bid = c["yes_bid"].to_numpy(float); ask = c["yes_ask"].to_numpy(float)
        p = c[pm].to_numpy(float); y = c["y"].to_numpy(float); q = c["p_market"].to_numpy(float)
        ev_bid = p - bid            # post YES bid, filled, hold to settlement
        ev_ask = ask - p            # post YES ask (equiv. buy NO at 1-ask)
        side_bid = ev_bid >= ev_ask
        ev = np.where(side_bid, ev_bid, ev_ask)
        pnl = np.where(side_bid, y - bid, ask - y)
        c = c.assign(pev=ev, ppnl=pnl, pside_bid=side_bid, edge_mid=np.where(side_bid, y - q, q - y))
        out = {}
        for lab, sel in (("all_two_sided_core", c),) + tuple(
                (f"model_passive_ev_ge_{int(t*100)}c", c[c.pev >= t]) for t in (0.0, 0.02, 0.03, 0.05)):
            o = {"n": int(len(sel))}
            if len(sel):
                o["settlement_pnl_c_per_fill_no_fee"] = boot_mean(sel.ppnl.to_numpy() * 100, sel.climate_date.to_numpy())
                o["realized_edge_vs_mid_c"] = boot_mean(sel.edge_mid.to_numpy() * 100, sel.climate_date.to_numpy())
                o["mean_half_spread_c"] = round(float(((sel.yes_ask - sel.yes_bid) / 2).mean() * 100), 3)
                o["by_group"] = {g: {"n": int((sel.group == g).sum()),
                                     "pnl_c": boot_mean(sel.loc[sel.group == g, "ppnl"].to_numpy() * 100,
                                                        sel.loc[sel.group == g, "climate_date"].to_numpy())}
                                 for g in ("L13", "dev5", "new6")}
                o["by_city"] = {st: {"n": int((sel.station_id == st).sum()),
                                     "pnl_c": boot_mean(sel.loc[sel.station_id == st, "ppnl"].to_numpy() * 100,
                                                        sel.loc[sel.station_id == st, "climate_date"].to_numpy())}
                                for st in sorted(sel.station_id.unique())}
            out[lab] = o
        passive[pm] = out
    log("passive done")

    result = {
        "evaluation_type": "offline dev falsification (pre-Dec-18 late-2026 window), SPL-44 2-head prune + economics",
        "capital_risked_usd": 0,
        "generated_at_et": dt.datetime.now().isoformat(timespec="seconds"),
        "config": {"embargo_days": G.EMBARGO_DAYS, "blocks_total": len(all_blocks), "eval_blocks": len(eval_blocks),
                    "feature_set": "gate2a_arm2 (no physiography, no city dummies)", "threads": THREADS,
                    "taker_fee": "ceil_to_cent(0.07*P*(1-P)) per 1-lot contract",
                    "station_groups": {"L13": G.L13_STATIONS, "dev5": G.DEV5_STATIONS, "new6": G.NEW6_STATIONS}},
        "n_eval_rows": int(len(M)), "n_core_rows": int(len(core)),
        "reproduction_check_vs_gate2a_arm2": repro,
        "head_max_abs_diff_between_runs": agree,
        "timing": timing_summary,
        "stack_weights": {"h5_last": timing["5head"]["stack"][-1], "h2_last": timing["2head"]["stack"][-1]},
        "slices": scored,
        "economics": econ,
        "historical_spreads_core": spread_stats,
        "taker": taker,
        "gate1_day1_passive_reference": passive_ref,
        "gate1_day1_spreads": {k: g1["quoted_spreads"].get(k) for k in ("band=core_20_80", "band=core_20_80|window=quiet",
                                                                      "band=core_20_80|window=print_50_55")},
        "passive_model_conditioned_settlement": passive,
        "total_runtime_s": round(time.time() - t_start, 1),
    }
    OUT_JSON.write_text(json.dumps(result, indent=1, default=str) + "\n")
    log(f"wrote {OUT_JSON} in {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
