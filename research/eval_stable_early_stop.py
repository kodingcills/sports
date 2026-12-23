#!/usr/bin/env python3
"""Early-stopping stability audit across the 21 rolling blocks of d0_00z_rev.

Read-only offline research on local parquet/json only. $0 BigQuery, $0 live capital.
Writes ONLY data/eval_stable_early_stop.json and data/eval_stable_early_stop_preds.parquet.
Locked holdout guard: climate_date <= 2026-12-18.

Arms (all strictly causal, training rows climate_date <= block_start - 3d):
  baseline        : saved d0_rev_h5_stack; base heads refit with production settings to log rounds/epochs.
  stable_val      : same classes, internal validation = most recent 30% of training dates,
                    LightGBM/CatBoost patience 200, MLX/Hurdle epoch = argmin of 3-epoch smoothed
                    validation curve with floor 4 epochs.
  causal_med_iters: each head refit on 100% of train_df for the median round/epoch count of the
                    previous up-to-5 blocks' baseline early-stopped counts (floors LightGBM 250,
                    CatBoost 120, MLX 4, Hurdle 4); block 1 falls back to baseline.
Scoring conventions follow eval_dec_anatomy_and_recency.py / sim_d0_rev_policy.py.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import train_wn3_d0_00z as T  # noqa: E402
import step2b_full_year_econ as E  # noqa: E402
import gate2a_dev_ablation as G  # noqa: E402

from sports.models.common import event_codes, logit, time_val_split  # noqa: E402
from sports.models.gbm import CatBoostResidual, GbmConfig, LgbmResidual, _cat_frame, _lgb_params, CAT_FEATURES, residual_features  # noqa: E402
from sports.models.hurdle_bqn import AciConfig, AciTemperature, HurdleBqn, HurdleConfig, event_tensors as hurdle_tensors, temper  # noqa: E402
from sports.models.mlx_net import MlxConfig, MlxDistNet, _event_tensors as mlx_tensors  # noqa: E402
from sports.models.stack import HybridStack, StackConfig  # noqa: E402

EVAL_END = dt.date(2026, 12, 18)
OUT = REPO / "data" / "eval_stable_early_stop.json"
OUT_PREDS = REPO / "data" / "eval_stable_early_stop_preds.parquet"
FS = "step2b_arm2_wn3_rev"
THREADS = 2
KEY = G.KEY
N_BOOT = 2000
RNG = np.random.default_rng(20261221)
t0 = time.time()

SV_VAL_FRAC = 0.30
SV_PATIENCE = 200
SV_NN_FLOOR = 4
SV_NN_SMOOTH = 3
MED_LOOKBACK = 5
MED_FLOOR = {"lgbm_residual": 250, "catboost_residual": 120, "mlx_dist_net": 4, "hurdle_bqn_raw": 4}
HEADS = ("lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn_raw")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


# ------------------------------------------------------------------ data
T.G.register_feature_sets()
T.S2B.register_feature_sets()
T.register_rev_feature_set()
df, audit = T.load_unified_with_d0_00z_and_rev()
df["climate_date"] = pd.to_datetime(df["climate_date"]).dt.date
df = df[df["climate_date"] <= EVAL_END].copy()
assert df["climate_date"].max() <= EVAL_END
M = pd.read_parquet(REPO / "data" / "train_wn3_d0_00z_preds.parquet")
M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
assert M["climate_date"].max() <= EVAL_END
M = M[M["climate_date"] <= EVAL_END].copy()
log(f"df rows={len(df):,} preds rows={len(M):,}")

pre_blocks = G.make_blocks(G.OOF_START, dt.date(2026, 8, 20), G.BLOCK_DAYS)
eval_blocks = G.make_blocks(G.EVAL_START, G.EVAL_END, G.BLOCK_DAYS)
all_blocks = pre_blocks + eval_blocks
assert len(all_blocks) == 21

gbm_base = GbmConfig(feature_set=FS, threads=THREADS)
gbm_sv = dataclasses.replace(gbm_base, val_frac=SV_VAL_FRAC, early_stop=SV_PATIENCE)
mlx_base = MlxConfig(feature_set=FS)
mlx_sv = dataclasses.replace(mlx_base, val_frac=SV_VAL_FRAC)
hur_base = HurdleConfig(feature_set=FS)
hur_sv = dataclasses.replace(hur_base, val_frac=SV_VAL_FRAC)


def val_slice_info(trm, frac):
    v = time_val_split(trm["climate_date"], frac)
    d = trm.loc[v, "climate_date"]
    return {"val_days": int(d.nunique()), "val_rows": int(v.sum()), "val_start": str(d.min()) if len(d) else None,
            "train_days_total": int(trm["climate_date"].nunique())}


# ------------------------------------------------------------------ fixed-iteration refits on 100% of train
def fit_lgb_fixed(trm, cfg, n):
    import lightgbm as lgb
    m = LgbmResidual(cfg)
    X = trm[residual_features(cfg.feature_set)]
    init = logit(trm["p_market"].to_numpy())
    m.booster = lgb.train(_lgb_params(cfg, cfg.lgbm_residual), lgb.Dataset(X, trm["y"].to_numpy(), init_score=init), int(n))
    m.n_rounds = int(n)
    return m


def fit_cat_fixed(trm, cfg, n):
    from catboost import Pool
    m = CatBoostResidual(cfg)
    X = _cat_frame(trm, cfg.feature_set)
    base = logit(trm["p_market"].to_numpy())
    m.model = m._model(int(n), False).fit(Pool(X, trm["y"].to_numpy().astype(int), cat_features=CAT_FEATURES, baseline=base))
    m.n_rounds = int(n)
    return m


def _nn_prepare(trm):
    trm = trm[trm["p_market"].notna() & trm["y"].notna()]
    ok = trm.groupby(["event_ticker", "as_of_ts"])["y"].transform("sum") == 1
    return trm[ok]


def fit_nn_fixed(trm, cfg, n, kind):
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    mdl = MlxDistNet(cfg) if kind == "mlx" else HurdleBqn(cfg)
    tr = _nn_prepare(trm)
    k_max = int(tr.groupby(["event_ticker", "as_of_ts"]).size().max())
    t, _, _, _ = (mlx_tensors if kind == "mlx" else hurdle_tensors)(tr, k_max, cfg.feature_set)
    t = mdl._standardize(t, fit=True)
    mdl.epochs = int(n)
    mdl._train(t, int(n))
    mdl.n_rounds = int(n)
    return mdl


def smooth(curve, k):
    c = np.asarray(curve, float)
    if len(c) < k:
        return c
    pad = k // 2
    cp = np.concatenate([np.full(pad, c[0]), c, np.full(pad, c[-1])])
    return np.convolve(cp, np.ones(k) / k, mode="valid")


def fit_nn_stable(trm, cfg, kind):
    """Wider val; epoch = argmin of smoothed val curve, floored."""
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    mdl = MlxDistNet(cfg) if kind == "mlx" else HurdleBqn(cfg)
    tr = _nn_prepare(trm)
    k_max = int(tr.groupby(["event_ticker", "as_of_ts"]).size().max())
    tf = mlx_tensors if kind == "mlx" else hurdle_tensors
    val = time_val_split(tr["climate_date"], cfg.val_frac)
    raw_best = cfg.fallback_epochs
    chosen = cfg.fallback_epochs
    curve = None
    if val.any() and (~val).any():
        ta, _, _, _ = tf(tr[~val], k_max, cfg.feature_set)
        tv, _, _, _ = tf(tr[val], k_max, cfg.feature_set)
        ta = mdl._standardize(ta, fit=True)
        tv = mdl._standardize(tv, fit=False)
        losses = mdl._train(ta, cfg.max_epochs, tv)
        curve = [float(x) for x in losses]
        raw_best = int(np.argmin(losses)) + 1
        chosen = int(np.argmin(smooth(losses, SV_NN_SMOOTH))) + 1
    chosen = max(chosen, SV_NN_FLOOR)
    t, _, _, _ = tf(tr, k_max, cfg.feature_set)
    t = mdl._standardize(t, fit=True)
    mdl._train(t, chosen)
    mdl.epochs = chosen
    mdl.n_rounds = chosen
    return mdl, {"raw_argmin_epoch": raw_best, "chosen_epoch": chosen, "val_curve": [r(x, 5) for x in curve] if curve else None}


def predict_into(mdl, te):
    p = np.full(len(te), np.nan)
    tem = te["p_market"].notna().to_numpy()
    if tem.any():
        p[tem] = mdl.predict(te[tem])
    return p


# ------------------------------------------------------------------ rolling fits
ARMS = ("baseline_refit", "stable_val", "causal_med_iters")
preds = {a: [] for a in ARMS}
blocks_log = []
base_counts = {h: [] for h in HEADS}

for idx, (W, W_end) in enumerate(all_blocks, 1):
    cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
    tr = df[df["climate_date"] <= cutoff]
    te = df[(df["climate_date"] >= W) & (df["climate_date"] <= W_end)]
    assert tr["climate_date"].max() <= cutoff and te["climate_date"].min() >= W
    trm = tr[tr["p_market"].notna()]
    bl = {"block": idx, "block_start": str(W), "block_end": str(W_end), "train_cutoff": str(cutoff),
          "train_rows": int(len(tr)), "test_rows": int(len(te)),
          "val_slice_baseline_15pct": val_slice_info(trm, 0.15), "val_slice_stable_30pct": val_slice_info(trm, SV_VAL_FRAC)}
    outs = {a: te[["snapshot_id"]].copy() for a in ARMS}

    # baseline refit (production settings) -> counts used causally by causal_med_iters of later blocks
    bl["baseline_refit"] = {}
    for h in HEADS:
        ts = time.time()
        if h == "lgbm_residual":
            mdl = LgbmResidual(gbm_base).fit(trm)
        elif h == "catboost_residual":
            mdl = CatBoostResidual(gbm_base).fit(trm)
        elif h == "mlx_dist_net":
            mdl = MlxDistNet(mlx_base).fit(trm)
        else:
            mdl = HurdleBqn(hur_base).fit(trm)
        n = int(mdl.n_rounds)
        base_counts[h].append(n)
        e = {"rounds": n, "s": round(time.time() - ts, 1)}
        if hasattr(mdl, "val_curve"):
            vc = [float(x) for x in mdl.val_curve]
            e["val_curve"] = [r(x, 5) for x in vc]
            e["val_loss_ep1_minus_best"] = r(vc[0] - min(vc), 5)
            e["best_within_0p1pct_of_ep1"] = bool(vc[0] - min(vc) < 0.001 * abs(vc[0]))
        bl["baseline_refit"][h] = e
        outs["baseline_refit"][f"p_{h}"] = predict_into(mdl, te)
        del mdl

    # variant 1: stable_val
    bl["stable_val"] = {}
    for h in HEADS:
        ts = time.time()
        if h == "lgbm_residual":
            mdl = LgbmResidual(gbm_sv).fit(trm)
            e = {"rounds": int(mdl.n_rounds)}
        elif h == "catboost_residual":
            mdl = CatBoostResidual(gbm_sv).fit(trm)
            e = {"rounds": int(mdl.n_rounds)}
        else:
            mdl, e = fit_nn_stable(trm, mlx_sv if h == "mlx_dist_net" else hur_sv, "mlx" if h == "mlx_dist_net" else "hurdle")
            e["rounds"] = int(mdl.n_rounds)
        e["s"] = round(time.time() - ts, 1)
        bl["stable_val"][h] = e
        outs["stable_val"][f"p_{h}"] = predict_into(mdl, te)
        del mdl

    # variant 2: causal rolling-median counts, refit on 100% of train_df
    bl["causal_med_iters"] = {}
    for h in HEADS:
        ts = time.time()
        prev = base_counts[h][max(0, idx - 1 - MED_LOOKBACK): idx - 1]
        if not prev:
            n = base_counts[h][idx - 1]
            src = "fallback_baseline_block1"
        else:
            n = int(max(MED_FLOOR[h], round(float(np.median(prev)))))
            src = f"median_prev_{len(prev)}"
        if h == "lgbm_residual":
            mdl = fit_lgb_fixed(trm, gbm_base, n)
        elif h == "catboost_residual":
            mdl = fit_cat_fixed(trm, gbm_base, n)
        else:
            mdl = fit_nn_fixed(trm, mlx_base if h == "mlx_dist_net" else hur_base, n, "mlx" if h == "mlx_dist_net" else "hurdle")
        bl["causal_med_iters"][h] = {"rounds": int(n), "source": src, "prev_counts": prev, "s": round(time.time() - ts, 1)}
        outs["causal_med_iters"][f"p_{h}"] = predict_into(mdl, te)
        del mdl

    for a in ARMS:
        preds[a].append(outs[a])
    blocks_log.append(bl)
    log(f"block {idx:2d} {W}..{W_end} base=" + ",".join(str(bl['baseline_refit'][h]['rounds']) for h in HEADS)
        + " sv=" + ",".join(str(bl['stable_val'][h]['rounds']) for h in HEADS)
        + " med=" + ",".join(str(bl['causal_med_iters'][h]['rounds']) for h in HEADS)
        + f" ({time.time()-t0:.0f}s)")

del df

meta = ["snapshot_id", "climate_date", "station_id", "group", "event_ticker", "market_ticker", "as_of_ts", "local_hour",
        "p_market", "y", "yes_bid", "yes_ask", "spread", "two_sided"]
B = M[meta].copy()
B["p_emos_plus"] = M["d0_00z_p_emos_plus"].to_numpy()
for h in ("lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn"):
    B[f"saved_{h}"] = M[f"d0_rev_p_{h}"].to_numpy()
B["baseline"] = M["d0_rev_h5_stack"].to_numpy()

for a in ARMS:
    o = pd.concat(preds[a], ignore_index=True).rename(columns={f"p_{h}": f"{a}_{h}" for h in HEADS})
    B = B.merge(o, on="snapshot_id", how="left")
    assert len(B) == len(M)


# ------------------------------------------------------------------ causal ACI on raw hurdle (as in rolling_5heads)
def aci_calibrate(oof, raw_col, out_col):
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
        blk = oof[(oof["climate_date"] >= W) & (oof["climate_date"] <= W_end) & oof[raw_col].notna()]
        if not blk.empty:
            ok = blk.groupby(KEY)[raw_col].transform(lambda s: s.notna().all()).to_numpy(dtype=bool)
            b = blk[ok]
            if not b.empty:
                p_cal.loc[b.index] = temper(b[raw_col].to_numpy(), event_codes(b), aci.tau)
    oof[out_col] = p_cal.to_numpy()


for a in ARMS:
    aci_calibrate(B, f"{a}_hurdle_bqn_raw", f"{a}_hurdle_bqn")
log("ACI done")

# ------------------------------------------------------------------ h5 stack per arm (baseline stack refit for check)
STACK_ARMS = {"baseline_refit": "baseline_refit_stack", "stable_val": "stable_val", "causal_med_iters": "causal_med_iters"}
for a, col in STACK_ARMS.items():
    B[col] = np.nan
    B[f"{a}_p_emos_plus"] = B["p_emos_plus"]
    cols5 = ["p_market", f"{a}_p_emos_plus", f"{a}_lgbm_residual", f"{a}_catboost_residual", f"{a}_mlx_dist_net", f"{a}_hurdle_bqn"]
    for idx, (W, W_end) in enumerate(all_blocks, 1):
        cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
        tr_s = B[B["climate_date"] <= cutoff]
        m_te = (B["climate_date"] >= W) & (B["climate_date"] <= W_end)
        if len(tr_s) > 0 and tr_s[KEY].drop_duplicates().shape[0] >= 100:
            st = HybridStack(cols5, StackConfig()).fit(tr_s)
            B.loc[m_te, col] = st.predict(B[m_te])
    log(f"stack {a} done ({time.time()-t0:.0f}s)")

checks = {}
for h, sv in (("lgbm_residual", "saved_lgbm_residual"), ("catboost_residual", "saved_catboost_residual"),
              ("mlx_dist_net", "saved_mlx_dist_net")):
    ok = B[f"baseline_refit_{h}"].notna() & B[sv].notna()
    checks[f"baseline_refit_{h}_vs_saved_max_abs_diff"] = float(np.max(np.abs(B.loc[ok, f"baseline_refit_{h}"] - B.loc[ok, sv])))
ok = B["baseline_refit_hurdle_bqn"].notna() & B["saved_hurdle_bqn"].notna()
checks["baseline_refit_hurdle_aci_vs_saved_max_abs_diff"] = float(np.max(np.abs(B.loc[ok, "baseline_refit_hurdle_bqn"] - B.loc[ok, "saved_hurdle_bqn"])))
ok = B["baseline_refit_stack"].notna() & B["baseline"].notna()
checks["baseline_refit_stack_vs_saved_max_abs_diff"] = float(np.max(np.abs(B.loc[ok, "baseline_refit_stack"] - B.loc[ok, "baseline"])))
checks["baseline_stack_nan_mismatch"] = int((B["baseline_refit_stack"].isna() != B["baseline"].isna()).sum())
log("checks " + json.dumps(checks))

MODELS = ["baseline", "stable_val", "causal_med_iters"]

# ------------------------------------------------------------------ per-block disagreement / counts
def block_of(d):
    for i, (W, W_end) in enumerate(all_blocks, 1):
        if W <= d <= W_end:
            return i
    return None


B["block"] = [block_of(d) for d in B.climate_date]
RAW = {m: E.build_book_trades(B, m) for m in MODELS}


def trades(m, hours, thr):
    Tt = RAW[m]
    Tt = Tt[Tt.local_hour.isin(hours)]
    Tt = Tt[(Tt.model_ev > 0) & (Tt.abs_edge >= thr - 1e-12)]
    return E.dedupe_first_contract(Tt).copy()


HS = {"06h_10h": (6, 10), "06h": (6,)}
TRD = {(m, hs, thr): trades(m, hs, thr) for m in MODELS for hs in HS.values() for thr in (0.08, 0.10)}

for bl in blocks_log:
    i = bl["block"]
    g = B[(B.block == i) & B.local_hour.isin([6, 10]) & (B.p_market >= 0.2) & (B.p_market <= 0.8)]
    for m in MODELS:
        gg = g[g[m].notna()]
        d = {"n_rows_20_80_0610": int(len(gg))}
        if len(gg):
            d["mean_abs_p_minus_mkt"] = r(np.abs(gg[m] - gg.p_market).mean(), 5)
            d["dll_vs_market_20_80"] = r((ll_bin(gg[m], gg.y) - ll_bin(gg.p_market, gg.y)).mean(), 5)
        for thr in (0.08, 0.10):
            t = TRD[(m, (6, 10), thr)]
            t = t[t.climate_date.map(block_of) == i]
            d[f"ge{int(thr*100)}c_trades"] = int(len(t))
            d[f"ge{int(thr*100)}c_pnl_usd"] = r(t.pnl.sum(), 2) if len(t) else 0.0
        bl.setdefault("disagreement", {})[m] = d
    for h in ("lgbm_residual", "catboost_residual", "mlx_dist_net"):
        bl["disagreement"][f"head_{h}"] = {
            a: r(np.abs(g[f"{a}_{h}"] - g.p_market).mean(), 5) if g[f"{a}_{h}"].notna().any() else None for a in ARMS}

stability = {}
for m in MODELS:
    vals = [bl["disagreement"][m].get("mean_abs_p_minus_mkt") for bl in blocks_log if bl["disagreement"][m].get("mean_abs_p_minus_mkt") is not None]
    cnt = [bl["disagreement"][m]["ge8c_trades"] for bl in blocks_log if bl["disagreement"][m]["n_rows_20_80_0610"] > 0]
    stability[m] = {"abs_p_minus_mkt_std": r(np.std(vals, ddof=1), 5), "abs_p_minus_mkt_min": r(min(vals), 5),
                    "abs_p_minus_mkt_max": r(max(vals), 5), "abs_p_minus_mkt_cv": r(np.std(vals, ddof=1) / np.mean(vals), 4),
                    "ge8c_trades_std": r(np.std(cnt, ddof=1), 2), "ge8c_trades_min": int(min(cnt)), "ge8c_trades_max": int(max(cnt)),
                    "ge8c_trades_total": int(sum(cnt))}
rounds_stab = {}
for a in ("baseline_refit", "stable_val", "causal_med_iters"):
    rounds_stab[a] = {}
    for h in HEADS:
        v = [bl[a][h]["rounds"] for bl in blocks_log]
        rounds_stab[a][h] = {"counts": v, "median": float(np.median(v)), "min": int(min(v)), "max": int(max(v)),
                            "std": r(np.std(v, ddof=1), 2)}

# ------------------------------------------------------------------ baseline reproduction of trade stats
ref_pol = json.loads((REPO / "data" / "sim_d0_rev_policy.json").read_text())
repro = {}
for thr in (0.08, 0.10):
    d = TRD[("baseline", (6, 10), thr)]
    for mth in [f"2026-{m:02d}" for m in range(3, 13)]:
        g = d[[f"{x.year}-{x.month:02d}" == mth for x in d.climate_date]]
        exp = ref_pol["sec2_stability"]["monthly"][f"ge{int(thr*100)}c"]["by_month"][mth]
        repro[f"ge{int(thr*100)}c|{mth}"] = bool(len(g) == exp["n_trades"] and abs(g.pnl.mean() * 100 - exp["mean_pnl_c"]) < 2e-3)
checks["baseline_monthly_trade_reproduction"] = {"all_match": all(repro.values()), "n_checks": len(repro)}
log("trade repro " + json.dumps(checks["baseline_monthly_trade_reproduction"]))

WINDOWS = {
    "full_year": (dt.date(2026, 3, 6), EVAL_END),
    "mar_sep": (dt.date(2026, 3, 6), dt.date(2026, 9, 30)),
    "oct_dec": (dt.date(2026, 10, 1), EVAL_END),
    "dec1_18": (dt.date(2026, 12, 1), EVAL_END),
    "dec1_10": (dt.date(2026, 12, 1), dt.date(2026, 12, 10)),
    "dec11_18": (dt.date(2026, 12, 11), EVAL_END),
}


def inwin(d, w):
    a, b = WINDOWS[w]
    return (d.climate_date >= a) & (d.climate_date <= b)


common = B["baseline"].notna()
for m in MODELS:
    common &= B[m].notna()
MC = B[common]
checks["common_rows"] = int(len(MC))
checks["common_first_date"] = str(MC.climate_date.min())

sec = {"logloss": {}, "pnl": {}, "l2_B5000": {}}
for w in WINDOWS:
    sub = MC[inwin(MC, w)]
    s20 = sub[(sub.p_market >= 0.20) & (sub.p_market <= 0.80)]
    blk = {"n_rows_20_80": int(len(s20)), "market_ll_20_80": r(ll_bin(s20.p_market, s20.y).mean(), 5)}
    for m in MODELS:
        d20 = ll_bin(s20[m], s20.y) - ll_bin(s20.p_market, s20.y)
        e = {"ll_20_80": r(ll_bin(s20[m], s20.y).mean(), 5), "dll_vs_market_20_80": r(d20.mean(), 5),
             "dll_vs_market_ci95_blk3": boot_ci(d20, s20.climate_date.to_numpy(), 3),
             "mean_abs_p_minus_mkt": r(np.abs(s20[m] - s20.p_market).mean(), 5)}
        if m != "baseline":
            dh = ll_bin(s20[m], s20.y) - ll_bin(s20.baseline, s20.y)
            e["dll_minus_baseline_20_80"] = r(dh.mean(), 5)
            e["dll_minus_baseline_ci95_blk3"] = boot_ci(dh, s20.climate_date.to_numpy(), 3)
        blk[m] = e
    # per-head logloss too
    for h in ("lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn"):
        blk[f"heads_{h}"] = {a: r((ll_bin(s20[f"{a}_{h}"], s20.y) - ll_bin(s20.p_market, s20.y)).mean(), 5)
                             for a in ARMS if s20[f"{a}_{h}"].notna().all()}
    sec["logloss"][w] = blk


def tstats(g):
    if len(g) == 0:
        return {"n_trades": 0}
    pnl_c = g.pnl.to_numpy() * 100
    return {"n_trades": int(len(g)), "n_dates": int(g.climate_date.nunique()),
            "mean_pnl_c": r(pnl_c.mean(), 3), "total_pnl_usd": r(g.pnl.sum(), 2),
            "win_rate": r((g.pnl > 0).mean(), 4),
            "ci95_blk3": boot_ci(pnl_c, g.climate_date.to_numpy(), 3),
            "after_2c_slip_c": r(pnl_c.mean() - 2.0, 3), "after_2c_ci95_blk3": boot_ci(pnl_c - 2.0, g.climate_date.to_numpy(), 3),
            "after_3c_slip_c": r(pnl_c.mean() - 3.0, 3), "after_3c_ci95_blk3": boot_ci(pnl_c - 3.0, g.climate_date.to_numpy(), 3)}


for w in WINDOWS:
    sec["pnl"][w] = {}
    for hn, hs in HS.items():
        sec["pnl"][w][hn] = {}
        for thr in (0.08, 0.10):
            k = f"ge{int(thr*100)}c"
            sec["pnl"][w][hn][k] = {m: tstats(TRD[(m, hs, thr)][inwin(TRD[(m, hs, thr)], w)]) for m in MODELS}
log(f"pnl done {time.time()-t0:.0f}s")

# ---- L2 fixed-capital engine (copied from sim_d0_rev_policy.py non-compounding path) ----
l2 = json.loads((REPO / "data" / "sim_l2_book_walk.json").read_text())
bw = l2["book_walk"]
KNOTS = np.array([1, 5, 15, 30, 50, 100, 200], dtype="float64")
GRID = np.arange(0, 201, dtype="float64")


def get_curve(stn, hr):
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
    fill, slip, lvl = get_curve(str(row.station_id), int(row.local_hour))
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
    n_orders = 0
    by_date = {d: g for d, g in trades_.groupby("climate_date")}
    for d in w_dates:
        b0 = bank0
        dep_day = 0.0
        dep_city = {}
        pnl_day = 0.0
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
                for kk in range(1, nmax + 1):
                    cst = filled[kk] * (vwap[kk] + float(fee_fn(np.array([vwap[kk]]))[0]))
                    if cst <= budget + 1e-12:
                        N = kk
                    else:
                        break
                if N <= 0:
                    continue
                f_ct = filled[N]
                px = vwap[N]
                fee = float(fee_fn(np.array([px]))[0])
                stake = f_ct * (px + fee)
                win = (float(row.pnl) + float(row.price) + float(row.fee))
                pnl_day += f_ct * (win - px - fee)
                dep_day += stake
                dep_city[row.station_id] = dep_city.get(row.station_id, 0.0) + stake
                n_orders += 1
        bank += pnl_day
        daily_pnl.append(pnl_day)
        daily_deploy.append(dep_day)
        peak = max(peak, bank)
        dd = peak - bank
        if dd > maxdd:
            maxdd, maxdd_pct = dd, 100 * dd / peak
    nd = len(w_dates)
    dp = np.array(daily_pnl)
    return {"profit_usd": r(bank - bank0, 2), "profit_usd_per_day": r((bank - bank0) / nd, 3),
            "max_drawdown_usd": r(maxdd, 2), "max_drawdown_pct": r(maxdd_pct, 2),
            "avg_daily_capital_deployed_usd": r(np.mean(daily_deploy), 2),
            "losing_days": int((dp < 0).sum()), "worst_day_usd": r(dp.min(), 2), "n_orders": n_orders, "n_days": nd}


for w in ("full_year", "oct_dec", "dec1_18", "dec11_18"):
    a, b = WINDOWS[w]
    ad = np.sort(B.loc[(B.climate_date >= a) & (B.climate_date <= b), "climate_date"].unique())
    sec["l2_B5000"][w] = {}
    for hn, hs in HS.items():
        sec["l2_B5000"][w][hn] = {}
        for thr in (0.08, 0.10):
            k = f"ge{int(thr*100)}c"
            pol = {"type": "tiered", "buffer": 0.03, "edge_min": thr}
            sec["l2_B5000"][w][hn][k] = {}
            for m in MODELS:
                Tt = RAW[m]
                q = Tt[Tt.local_hour.isin(hs) & (Tt.model_ev > 0) & (Tt.abs_edge >= thr - 1e-12)]
                c0 = E.dedupe_first_contract(q).copy()
                cw = c0[(c0.climate_date >= a) & (c0.climate_date <= b)]
                sec["l2_B5000"][w][hn][k][m] = {f"slip_x{mult}": simulate(cw, 5000.0, pol, mult, ad) for mult in (1.0, 1.5)}
    log(f"l2 {w} done {time.time()-t0:.0f}s")

fw_ref = ref_pol["sec4_bankroll_l2"]["results_noncompounding"]["full_year"]["tiered_buf3c_ge8c"]
checks["l2_reproduction_full_year_ge8c_B5000_slip1.0"] = {
    "baseline_profit_per_day": sec["l2_B5000"]["full_year"]["06h_10h"]["ge8c"]["baseline"]["slip_x1.0"]["profit_usd_per_day"],
    "ref_profit_per_day": fw_ref["slip_x1.0"]["B5000"]["profit_usd_per_day"]}

res = {
    "created_local": dt.datetime.now().isoformat(timespec="seconds"),
    "eval_end_guard": str(EVAL_END),
    "max_climate_date": str(B.climate_date.max()),
    "cost": {"bigquery_usd": 0, "live_capital_usd": 0},
    "config": {
        "baseline": {"val_frac": 0.15, "gbm_patience": 100, "gbm_floor": 10, "nn_selection": "argmin of raw val curve over 30 epochs, no floor"},
        "stable_val": {"val_frac": SV_VAL_FRAC, "gbm_patience": SV_PATIENCE, "nn_selection": f"argmin of {SV_NN_SMOOTH}-epoch smoothed val curve, floor {SV_NN_FLOOR}"},
        "causal_med_iters": {"lookback_blocks": MED_LOOKBACK, "floors": MED_FLOOR, "fit": "100% of train_df, fixed rounds"},
    },
    "checks": checks,
    "blocks": blocks_log,
    "rounds_stability": rounds_stab,
    "disagreement_stability": stability,
    "scores": sec,
    "wall_s": round(time.time() - t0, 1),
}
OUT.write_text(json.dumps(res, indent=1, default=str))
keep = ["snapshot_id", "climate_date", "block", "p_market", "y"] + MODELS + \
       [f"{a}_{h}" for a in ARMS for h in ("lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn")]
B[keep].to_parquet(OUT_PREDS, index=False)
log(f"wrote {OUT} and {OUT_PREDS} ({OUT_PREDS.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.0f}s")
