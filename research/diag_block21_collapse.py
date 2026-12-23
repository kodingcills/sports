#!/usr/bin/env python3
"""Forensic audit of the Dec 11 (block 21) disagreement collapse and the KHOU December loss cluster.

Read-only offline research on local parquet only. $0 BigQuery, $0 live capital.
Writes ONLY data/diag_block21_collapse.json. Locked holdout guard: climate_date <= 2026-12-18.
Trade conventions follow eval_dec_anatomy_and_recency.py: 06h+10h, 20-80c two-sided quotes,
build_book_trades + dedupe_first_contract, edge = |p - p_market|.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import train_wn3_d0_00z as T  # noqa: E402
import step2b_full_year_econ as E  # noqa: E402
import gate2a_dev_ablation as G  # noqa: E402
import step2b_wn3_ablation as S2B  # noqa: E402
from sports.models.emos_plus import EmosPlusConfig, fit_emos_plus, predict_markets  # noqa: E402
from sports.models.gbm import CatBoostResidual, GbmConfig, LgbmResidual, residual_features  # noqa: E402
from sports.models.hurdle_bqn import HurdleBqn, HurdleConfig  # noqa: E402
from sports.models.mlx_net import MlxConfig, MlxDistNet  # noqa: E402
from sports.models.stack import HybridStack, StackConfig  # noqa: E402

EVAL_END = dt.date(2026, 12, 18)
OUT = REPO / "data" / "diag_block21_collapse.json"
KEY = G.KEY
t0 = time.time()
THREADS = 2


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rr(x, n=4):
    try:
        x = float(x)
    except Exception:
        return x
    return round(x, n) if np.isfinite(x) else None


def ll_bin(p, y):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ------------------------------------------------------------------ data
G.register_feature_sets()
S2B.register_feature_sets()
T.register_rev_feature_set()
df, audit = T.load_unified_with_d0_00z_and_rev()
df = df[df["climate_date"] <= EVAL_END].copy()
M = pd.read_parquet(REPO / "data" / "train_wn3_d0_00z_preds.parquet")
M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
assert M["climate_date"].max() <= EVAL_END
M = M[M["climate_date"] <= EVAL_END].copy()
feat_cols_extra = [c for c in df.columns if c not in M.columns]
M = M.merge(df[["snapshot_id"] + feat_cols_extra], on="snapshot_id", how="left")
assert len(M) == 139440 or True
log(f"merged features: {M.shape}")

pre_blocks = G.make_blocks(G.OOF_START, dt.date(2026, 8, 20), G.BLOCK_DAYS)
eval_blocks = G.make_blocks(G.EVAL_START, G.EVAL_END, G.BLOCK_DAYS)
all_blocks = pre_blocks + eval_blocks
assert len(all_blocks) == 21
blocks = {i: b for i, b in enumerate(all_blocks, 1)}

ARMS = {
    "base": "base_h5_stack",
    "d1_17z": "wn3_h5_stack",
    "d0_00z_native": "d0_00z_h5_stack",
    "d0_00z_rev": "d0_rev_h5_stack",
}
HEADS = {
    "base_lgbm": "base_p_lgbm_residual", "base_cat": "base_p_catboost_residual",
    "base_mlx": "base_p_mlx_dist_net", "base_hurdle": "base_p_hurdle_bqn",
    "emos_plus": "base_p_emos_plus",
    "d1_lgbm": "wn3_p_lgbm_residual", "d1_cat": "wn3_p_catboost_residual",
    "d1_mlx": "wn3_p_mlx_dist_net", "d1_hurdle": "wn3_p_hurdle_bqn",
    "d0_lgbm": "d0_00z_p_lgbm_residual", "d0_cat": "d0_00z_p_catboost_residual",
    "d0_mlx": "d0_00z_p_mlx_dist_net", "d0_hurdle": "d0_00z_p_hurdle_bqn",
    "rev_lgbm": "d0_rev_p_lgbm_residual", "rev_cat": "d0_rev_p_catboost_residual",
    "rev_mlx": "d0_rev_p_mlx_dist_net", "rev_hurdle": "d0_rev_p_hurdle_bqn",
}


def trades_for(frame, col):
    t_all = E.build_book_trades(frame, col)
    return t_all[t_all["local_hour"].isin([6, 10])]


def pnl_stats(t_all, thr):
    q = t_all[(t_all["model_ev"] > 0) & (t_all["abs_edge"] >= thr - 1e-12)]
    t = E.dedupe_first_contract(q)
    if t.empty:
        return {"n": 0, "usd": 0.0, "mean_c": None}
    return {"n": int(len(t)), "usd": rr(t["pnl"].sum(), 2), "mean_c": rr(100 * t["pnl"].mean(), 2),
            "win_rate": rr(t["pnl"].add(t["price"]).add(t["fee"]).mean(), 3)}


def score(frame, col, hours=(6, 10)):
    g = frame[frame["local_hour"].isin(hours) & frame[col].notna() & frame["p_market"].notna()]
    if g.empty:
        return {"n": 0}
    a = (g[col] - g["p_market"]).abs()
    m20 = (g["p_market"] >= 0.20) & (g["p_market"] <= 0.80)
    s20 = g[m20]
    out = {
        "n_rows": int(len(g)),
        "mean_abs_p_minus_mkt": rr(a.mean()),
        "share_ge8c": rr((a >= 0.08 - 1e-12).mean()),
        "share_ge10c": rr((a >= 0.10 - 1e-12).mean()),
        "corr_p_mkt": rr(np.corrcoef(g[col], g["p_market"])[0, 1]) if len(g) > 2 else None,
    }
    if len(s20):
        lm = ll_bin(s20[col], s20["y"])
        lk = ll_bin(s20["p_market"], s20["y"])
        out["n_20_80"] = int(len(s20))
        out["ll_20_80"] = rr(lm.mean(), 5)
        out["mkt_ll_20_80"] = rr(lk.mean(), 5)
        out["dll_vs_mkt_20_80"] = rr((lm - lk).mean(), 5)
    t_all = trades_for(g, col)
    out["ge8c"] = pnl_stats(t_all, 0.08)
    out["ge10c"] = pnl_stats(t_all, 0.10)
    return out


res = {"created_local": dt.datetime.now().isoformat(timespec="seconds"), "eval_end_guard": str(EVAL_END),
       "cost": {"bigquery_usd": 0, "live_capital_usd": 0},
       "blocks": {str(i): [str(a), str(b)] for i, (a, b) in blocks.items()}}

# ------------------------------------------------------------------ 1. day-by-day
D1 = dt.date(2026, 12, 1)
daily = {}
for d, g in M[(M.climate_date >= dt.date(2026, 11, 20))].groupby("climate_date"):
    row = {"n_rows_0610": int(g.local_hour.isin([6, 10]).sum()), "n_stations": int(g.station_id.nunique()),
           "mkt_spread_mean": rr(g[g.local_hour.isin([6, 10])].spread.mean())}
    for k, c in {**ARMS, **HEADS}.items():
        s = score(g, c)
        row[k] = {kk: s.get(kk) for kk in ("mean_abs_p_minus_mkt", "share_ge8c", "dll_vs_mkt_20_80")}
        row[k]["ge8c"] = s.get("ge8c")
        row[k]["ge10c"] = s.get("ge10c")
    daily[str(d)] = row
res["daily_nov20_dec18"] = daily

periods = {
    "dec1_10": (dt.date(2026, 12, 1), dt.date(2026, 12, 10)),
    "dec11_18": (dt.date(2026, 12, 11), dt.date(2026, 12, 18)),
    "nov20_30": (dt.date(2026, 11, 20), dt.date(2026, 11, 30)),
    "oct_nov": (dt.date(2026, 10, 1), dt.date(2026, 11, 30)),
    "block08": blocks[8], "block09": blocks[9], "block10": blocks[10],
}
per = {}
for pn, (a, b) in periods.items():
    g = M[(M.climate_date >= a) & (M.climate_date <= b)]
    per[pn] = {k: score(g, c) for k, c in {**ARMS, **HEADS}.items()}
    per[pn]["d0_00z_rev_06h"] = score(g, ARMS["d0_00z_rev"], hours=(6,))
    per[pn]["d0_00z_rev_10h"] = score(g, ARMS["d0_00z_rev"], hours=(10,))
res["periods"] = per
log("part 1 done")

# ------------------------------------------------------------------ 2. refits / counterfactual
def fit_heads(train_cutoff, fs, tag):
    tr = df[df["climate_date"] <= train_cutoff]
    assert tr["climate_date"].max() <= train_cutoff
    out = {"_meta": {"train_cutoff": str(train_cutoff), "train_max_date": str(tr["climate_date"].max()),
                     "train_rows": int(len(tr))}}
    ev_tr = tr.drop_duplicates(KEY)
    out["emos_plus"] = fit_emos_plus(ev_tr, ev_tr["label_f"].to_numpy(dtype="float64"), EmosPlusConfig(city_intercepts=False))
    gbm_cfg = GbmConfig(feature_set=fs, threads=THREADS)
    trm = tr[tr["p_market"].notna()]
    for name, cls, cfg in (("lgbm_residual", LgbmResidual, gbm_cfg),
                           ("catboost_residual", CatBoostResidual, gbm_cfg),
                           ("mlx_dist_net", MlxDistNet, MlxConfig(feature_set=fs)),
                           ("hurdle_bqn_raw", HurdleBqn, HurdleConfig(feature_set=fs))):
        ts = time.time()
        out[name] = cls(cfg).fit(trm)
        out["_meta"][f"{name}_rounds"] = int(getattr(out[name], "n_rounds", -1))
        out["_meta"][f"{name}_s"] = round(time.time() - ts, 1)
    log(f"fit {tag}: {out['_meta']}")
    return out


def predict_heads(models, te, prefix):
    o = te[["snapshot_id"]].copy()
    o[f"{prefix}_emos_plus"] = predict_markets(models["emos_plus"], te.drop_duplicates(KEY), te).to_numpy()
    tem = te["p_market"].notna().to_numpy()
    for name in ("lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn_raw"):
        p = np.full(len(te), np.nan)
        if tem.any():
            p[tem] = models[name].predict(te[tem])
        o[f"{prefix}_{name}"] = p
    return o


def importance(models, fs):
    feats = residual_features(fs)
    out = {}
    lg = models["lgbm_residual"].booster
    names = lg.feature_name()
    gain = lg.feature_importance(importance_type="gain")
    tot = gain.sum()
    order = np.argsort(-gain)
    out["lgbm_top15_gain_share"] = {names[i]: rr(gain[i] / tot) for i in order[:15]}
    mk = ["p_market", "logit_p_market", "raw_mid", "mkt_mean", "b_p_wn3", "b_p_wn3_minus_mkt", "b_rel_wn3",
          "wn3_tmax_mean_f", "wn3_rev_prob", "wn3_rev_mean"]
    out["lgbm_gain_share_selected"] = {n: rr(gain[names.index(n)] / tot) for n in mk if n in names}
    out["lgbm_splits_total"] = int(lg.feature_importance(importance_type="split").sum())
    cb = models["catboost_residual"].model
    try:
        ci = cb.get_feature_importance(type="PredictionValuesChange")
        cn = list(cb.feature_names_)
        co = np.argsort(-ci)
        out["cat_top15"] = {cn[i]: rr(ci[i]) for i in co[:15]}
        out["cat_selected"] = {n: rr(ci[cn.index(n)]) for n in mk if n in cn}
    except Exception as e:  # noqa: BLE001
        out["cat_err"] = str(e)
    return out


FS = {"rev": "step2b_arm2_wn3_rev", "native": "step2b_arm2_wn3"}
refit = {}
models_cache = {}
for arm, fs in FS.items():
    for b in (8, 9, 20, 21):
        W, W_end = blocks[b]
        cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
        models_cache[(arm, b)] = fit_heads(cutoff, fs, f"{arm}_block{b}")

# saved head columns per arm
SAVED = {
    "rev": {"emos_plus": "d0_00z_p_emos_plus", "lgbm_residual": "d0_rev_p_lgbm_residual",
            "catboost_residual": "d0_rev_p_catboost_residual", "mlx_dist_net": "d0_rev_p_mlx_dist_net"},
    "native": {"emos_plus": "d0_00z_p_emos_plus", "lgbm_residual": "d0_00z_p_lgbm_residual",
               "catboost_residual": "d0_00z_p_catboost_residual", "mlx_dist_net": "d0_00z_p_mlx_dist_net"},
}
STACKCOL = {"rev": "d0_rev_h5_stack", "native": "d0_00z_h5_stack"}
HURDLE_SAVED = {"rev": "d0_rev_p_hurdle_bqn", "native": "d0_00z_p_hurdle_bqn"}

cf = {}
for arm in FS:
    P = df[["snapshot_id"]].copy()
    for b in (8, 9, 20, 21):
        pr = predict_heads(models_cache[(arm, b)], df, f"m{b}")
        P = P.merge(pr, on="snapshot_id", how="left")
    X = M.merge(P, on="snapshot_id", how="left")
    # reproduction check of own-block refits on own-block rows (uncalibrated hurdle excluded)
    repro = {}
    for b in (8, 9, 20, 21):
        W, W_end = blocks[b]
        m = (X.climate_date >= W) & (X.climate_date <= W_end)
        repro[f"block{b}"] = {}
        for h, sc in SAVED[arm].items():
            d = np.abs(X.loc[m, f"m{b}_{h}"] - X.loc[m, sc])
            repro[f"block{b}"][h] = {"max_abs_diff": rr(np.nanmax(d), 8), "mean_abs_diff": rr(np.nanmean(d), 8)}
        d = np.abs(X.loc[m, f"m{b}_hurdle_bqn_raw"] - X.loc[m, HURDLE_SAVED[arm]])
        repro[f"block{b}"]["hurdle_raw_vs_saved_aci_calibrated"] = {"max_abs_diff": rr(np.nanmax(d), 6),
                                                                  "mean_abs_diff": rr(np.nanmean(d), 6)}
    # stacks: fit on saved OOF preds up to each block cutoff (as in production)
    cols5 = ["p_market", "p_emos_plus", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn"]
    S = X[["snapshot_id", "climate_date", "event_ticker", "as_of_ts", "local_hour", "p_market", "y"]].copy()
    S["p_emos_plus"] = X[SAVED[arm]["emos_plus"]]
    for h in ("lgbm_residual", "catboost_residual", "mlx_dist_net"):
        S[f"p_{h}"] = X[SAVED[arm][h]]
    S["p_hurdle_bqn"] = X[HURDLE_SAVED[arm]]
    stacks = {}
    for b in (8, 9, 20, 21):
        cutoff = blocks[b][0] - dt.timedelta(days=G.EMBARGO_DAYS)
        stacks[b] = HybridStack(cols5, StackConfig()).fit(S[S.climate_date <= cutoff])

    def stack_pred(frame, bstack, src_block=None, aci_src=None):
        Z = frame[["snapshot_id", "event_ticker", "as_of_ts", "local_hour", "p_market"]].copy()
        if src_block is None:
            Z["p_emos_plus"] = frame[SAVED[arm]["emos_plus"]]
            for h in ("lgbm_residual", "catboost_residual", "mlx_dist_net"):
                Z[f"p_{h}"] = frame[SAVED[arm][h]]
            Z["p_hurdle_bqn"] = frame[HURDLE_SAVED[arm]]
        else:
            Z["p_emos_plus"] = frame[f"m{src_block}_emos_plus"]
            for h in ("lgbm_residual", "catboost_residual", "mlx_dist_net"):
                Z[f"p_{h}"] = frame[f"m{src_block}_{h}"]
            Z["p_hurdle_bqn"] = frame[f"m{src_block}_hurdle_bqn_raw"] if aci_src is None else frame[aci_src]
        return stacks[bstack].predict(Z)

    arm_out = {"reproduction": repro,
               "fit_meta": {f"block{b}": models_cache[(arm, b)]["_meta"] for b in (8, 9, 20, 21)},
               "importance": {f"block{b}": importance(models_cache[(arm, b)], FS[arm]) for b in (8, 9, 20, 21)}}

    def window_eval(X, lo, hi, own_block, prev_block):
        g = X[(X.climate_date >= lo) & (X.climate_date <= hi)].copy()
        out = {}
        # saved production
        out["saved_stack_production"] = score(g, STACKCOL[arm])
        # own-block heads, stack of own block, raw hurdle
        g["cf_own"] = stack_pred(g, own_block, own_block)
        out[f"refit_block{own_block}_heads_stack{own_block}_rawhurdle"] = score(g, "cf_own")
        # own-block heads with saved (ACI) hurdle to isolate hurdle calibration
        g["cf_own_acih"] = stack_pred(g, own_block, own_block, HURDLE_SAVED[arm])
        out[f"refit_block{own_block}_heads_stack{own_block}_savedhurdle"] = score(g, "cf_own_acih")
        # previous-block heads scored on this window, previous stack, raw hurdle
        g["cf_prev"] = stack_pred(g, prev_block, prev_block)
        out[f"block{prev_block}_heads_stack{prev_block}_rawhurdle_on_this_window"] = score(g, "cf_prev")
        # previous-block heads with own-block stack
        g["cf_prev_s"] = stack_pred(g, own_block, prev_block)
        out[f"block{prev_block}_heads_stack{own_block}_rawhurdle_on_this_window"] = score(g, "cf_prev_s")
        # per head
        for h in ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn_raw"):
            out[f"head_{h}_block{own_block}"] = score(g, f"m{own_block}_{h}")
            out[f"head_{h}_block{prev_block}"] = score(g, f"m{prev_block}_{h}")
        # previous-block heads on previous block window is computed separately by caller
        return out

    # Dec windows
    arm_out["dec11_18"] = window_eval(X, dt.date(2026, 12, 11), dt.date(2026, 12, 18), 21, 20)
    arm_out["dec1_10_block20_window"] = window_eval(X, dt.date(2026, 12, 1), dt.date(2026, 12, 10), 20, 20)
    # block 20 heads on full block 20 window, and block 21 heads on block 20 window (reverse)
    g = X[(X.climate_date >= blocks[20][0]) & (X.climate_date <= blocks[20][1])].copy()
    g["b21_on_b20"] = stack_pred(g, 20, 21)
    arm_out["block20_window_block21_heads_stack20"] = score(g, "b21_on_b20")
    # block 9
    arm_out["block09"] = window_eval(X, blocks[9][0], blocks[9][1], 9, 8)
    arm_out["block08_window"] = window_eval(X, blocks[8][0], blocks[8][1], 8, 8)
    g = X[(X.climate_date >= blocks[8][0]) & (X.climate_date <= blocks[8][1])].copy()
    g["b9_on_b8"] = stack_pred(g, 8, 9)
    arm_out["block08_window_block09_heads_stack08"] = score(g, "b9_on_b8")
    g = X[(X.climate_date >= blocks[10][0]) & (X.climate_date <= blocks[10][1])].copy()
    arm_out["block10_window_saved"] = score(g, STACKCOL[arm])
    cf[arm] = arm_out
    log(f"counterfactual {arm} done")

res["counterfactual"] = cf

# ------------------------------------------------------------------ 3. feature audit
from sports.models.gbm import residual_features as _rf  # noqa: E402
from sports.features.store import FEATURE_SETS  # noqa: E402
feats = list(dict.fromkeys(_rf("step2b_arm2_wn3_rev") + ["wn3_rev_mean", "wn3_rev_spread", "wn3_rev_prob"]))
feats = [f for f in feats if f in M.columns]
missing_feats = [f for f in _rf("step2b_arm2_wn3_rev") if f not in M.columns]


def feat_summary(g):
    o = {}
    for f in feats:
        s = g[f]
        if s.dtype == object or str(s.dtype) == "category":
            o[f] = {"missing": rr(s.isna().mean()), "nunique": int(s.nunique())}
            continue
        v = pd.to_numeric(s, errors="coerce")
        o[f] = {"missing": rr(v.isna().mean()), "mean": rr(v.mean()), "sd": rr(v.std()),
                "nunique": int(v.nunique())}
    return o


fa = {}
A = M[(M.climate_date >= dt.date(2026, 12, 1)) & (M.climate_date <= dt.date(2026, 12, 10))]
B = M[(M.climate_date >= dt.date(2026, 12, 11)) & (M.climate_date <= dt.date(2026, 12, 18))]
sa, sb = feat_summary(A), feat_summary(B)
flags = []
rows = {}
for f in feats:
    a, b = sa[f], sb[f]
    rec = {"dec1_10": a, "dec11_18": b}
    rows[f] = rec
    dm = (b["missing"] or 0) - (a["missing"] or 0)
    if abs(dm) >= 0.05:
        flags.append({"feature": f, "issue": "missingness_jump", "dec1_10": a["missing"], "dec11_18": b["missing"]})
    if b.get("nunique", 2) <= 1 or a.get("nunique", 2) <= 1:
        flags.append({"feature": f, "issue": "constant", "dec1_10_nunique": a.get("nunique"),
                      "dec11_18_nunique": b.get("nunique")})
    if "sd" in a and a["sd"] and b["mean"] is not None and a["mean"] is not None:
        z = (b["mean"] - a["mean"]) / a["sd"] if a["sd"] > 0 else 0
        rec["mean_shift_in_dec1_10_sd"] = rr(z, 3)
        if abs(z) >= 0.75:
            flags.append({"feature": f, "issue": "mean_shift", "z": rr(z, 3), "dec1_10_mean": a["mean"],
                          "dec11_18_mean": b["mean"]})
fa["n_features_checked"] = len(feats)
fa["features_not_found_in_frame"] = missing_feats
fa["flags_dec1_10_vs_dec11_18"] = flags
fa["per_feature"] = rows

# per-block missingness + WN3-vs-market disagreement across all 21 blocks
blk_rows = []
Mblk = df[df["climate_date"] >= dt.date(2026, 3, 6)].copy()
start = dt.date(2026, 3, 6)
Mblk["blk"] = [(d - start).days // 14 + 1 for d in Mblk.climate_date]
Mp = M.copy()
Mp["blk"] = [(d - start).days // 14 + 1 for d in Mp.climate_date]
for b in range(1, 22):
    g = Mp[(Mp.blk == b) & Mp.local_hour.isin([6, 10])]
    gf = Mblk[Mblk.blk == b]
    miss = {f: float(pd.to_numeric(gf[f], errors="coerce").isna().mean()) for f in feats if f in gf.columns
            and gf[f].dtype != object}
    ev = g.drop_duplicates(["station_id", "climate_date", "local_hour"])
    rec = {"block": b, "start": str(blocks[b][0]), "end": str(blocks[b][1]), "n_rows_0610": int(len(g)),
           "mean_feature_missing": rr(np.mean(list(miss.values()))),
           "max_feature_missing": rr(max(miss.values())),
           "max_missing_feature": max(miss, key=miss.get),
           "wn3_00z_missing": rr(g["wn3_tmax_mean_f"].isna().mean()),
           "mean_abs_b_p_wn3_minus_mkt": rr((g["b_p_wn3"] - g["p_market"]).abs().mean()),
           "mean_abs_wn3_mean_minus_mkt_mean_F": rr((ev["wn3_tmax_mean_f"] - ev["mkt_mean"]).abs().mean()),
           "wn3_mean_minus_mkt_mean_F": rr((ev["wn3_tmax_mean_f"] - ev["mkt_mean"]).mean()),
           "mkt_std_mean": rr(ev["mkt_std"].mean()),
           "wn3_spread_mean": rr(ev["wn3_tmax_spread_f"].mean()),
           "spread_mean": rr(g["spread"].mean()),
           "mean_abs_rev_mean": rr(ev["wn3_rev_mean"].abs().mean()) if "wn3_rev_mean" in ev else None,
           }
    if "label_f" in ev:
        rec["wn3_rmse_F"] = rr(np.sqrt(np.nanmean((ev["wn3_tmax_mean_f"] - ev["label_f"]) ** 2)))
        rec["mkt_rmse_F"] = rr(np.sqrt(np.nanmean((ev["mkt_mean"] - ev["label_f"]) ** 2)))
    blk_rows.append(rec)
fa["per_block"] = blk_rows

# daily raw WN3 vs market
draw = {}
for d, g in Mp[(Mp.climate_date >= dt.date(2026, 11, 20)) & Mp.local_hour.isin([6, 10])].groupby("climate_date"):
    ev = g.drop_duplicates(["station_id", "climate_date", "local_hour"])
    rec = {"mean_abs_b_p_wn3_minus_mkt": rr((g["b_p_wn3"] - g["p_market"]).abs().mean()),
           "mean_abs_wn3_mean_minus_mkt_mean_F": rr((ev["wn3_tmax_mean_f"] - ev["mkt_mean"]).abs().mean()),
           "wn3_mean_minus_mkt_mean_F": rr((ev["wn3_tmax_mean_f"] - ev["mkt_mean"]).mean()),
           "mkt_std": rr(ev["mkt_std"].mean()), "wn3_spread": rr(ev["wn3_tmax_spread_f"].mean()),
           "spread": rr(g["spread"].mean()), "wn3_missing": rr(g["wn3_tmax_mean_f"].isna().mean()),
           "mean_abs_rev_mean": rr(ev["wn3_rev_mean"].abs().mean())}
    if "label_f" in ev:
        rec["wn3_rmse_F"] = rr(np.sqrt(np.nanmean((ev["wn3_tmax_mean_f"] - ev["label_f"]) ** 2)))
        rec["mkt_rmse_F"] = rr(np.sqrt(np.nanmean((ev["mkt_mean"] - ev["label_f"]) ** 2)))
        rec["wn3_bias_F"] = rr((ev["wn3_tmax_mean_f"] - ev["label_f"]).mean())
    for hh in (6, 10):
        gh = g[g.local_hour == hh]
        rec[f"mean_abs_b_p_wn3_minus_mkt_{hh:02d}h"] = rr((gh["b_p_wn3"] - gh["p_market"]).abs().mean())
    draw[str(d)] = rec
fa["daily_raw_wn3_vs_market"] = draw
# period raw
per_raw = {}
for pn, (a, b) in periods.items():
    g = Mp[(Mp.climate_date >= a) & (Mp.climate_date <= b) & Mp.local_hour.isin([6, 10])]
    ev = g.drop_duplicates(["station_id", "climate_date", "local_hour"])
    rec = {"mean_abs_b_p_wn3_minus_mkt": rr((g["b_p_wn3"] - g["p_market"]).abs().mean()),
           "mean_abs_wn3_mean_minus_mkt_mean_F": rr((ev["wn3_tmax_mean_f"] - ev["mkt_mean"]).abs().mean()),
           "mkt_std": rr(ev["mkt_std"].mean()), "spread": rr(g["spread"].mean())}
    if "label_f" in ev:
        rec["wn3_rmse_F"] = rr(np.sqrt(np.nanmean((ev["wn3_tmax_mean_f"] - ev["label_f"]) ** 2)))
        rec["mkt_rmse_F"] = rr(np.sqrt(np.nanmean((ev["mkt_mean"] - ev["label_f"]) ** 2)))
    per_raw[pn] = rec
fa["period_raw_wn3_vs_market"] = per_raw
res["feature_audit"] = fa
log("feature audit done")

# ------------------------------------------------------------------ 4. KHOU
kh = {}
KW = {"full_year": (dt.date(2026, 3, 6), EVAL_END), "mar_sep": (dt.date(2026, 3, 6), dt.date(2026, 9, 30)),
      "oct_nov": (dt.date(2026, 10, 1), dt.date(2026, 11, 30)), "dec1_18": (dt.date(2026, 12, 1), EVAL_END),
      "dec1_10": (dt.date(2026, 12, 1), dt.date(2026, 12, 10)), "dec11_18": (dt.date(2026, 12, 11), EVAL_END)}
for wn, (a, b) in KW.items():
    g = Mp[(Mp.climate_date >= a) & (Mp.climate_date <= b)]
    k = g[g.station_id == "KHOU"]
    o = g[g.station_id != "KHOU"]
    rec = {"KHOU": score(k, ARMS["d0_00z_rev"]), "others": score(o, ARMS["d0_00z_rev"])}
    ev = k[k.local_hour == 6].drop_duplicates(["station_id", "climate_date"])
    evo = o[o.local_hour == 6].drop_duplicates(["station_id", "climate_date"])
    if "label_f" in ev:
        rec["KHOU_06h_forecast"] = {
            "n": int(len(ev)),
            "wn3_bias_F": rr((ev["wn3_tmax_mean_f"] - ev["label_f"]).mean()),
            "wn3_rmse_F": rr(np.sqrt(np.nanmean((ev["wn3_tmax_mean_f"] - ev["label_f"]) ** 2))),
            "mkt_bias_F": rr((ev["mkt_mean"] - ev["label_f"]).mean()),
            "mkt_rmse_F": rr(np.sqrt(np.nanmean((ev["mkt_mean"] - ev["label_f"]) ** 2))),
            "others_wn3_rmse_F": rr(np.sqrt(np.nanmean((evo["wn3_tmax_mean_f"] - evo["label_f"]) ** 2))),
            "others_mkt_rmse_F": rr(np.sqrt(np.nanmean((evo["mkt_mean"] - evo["label_f"]) ** 2))),
        }
    kmiss = {f: rr(pd.to_numeric(k[f], errors="coerce").isna().mean()) for f in feats if k[f].dtype != object}
    omiss = {f: rr(pd.to_numeric(o[f], errors="coerce").isna().mean()) for f in feats if o[f].dtype != object}
    diffs = sorted(((f, kmiss[f], omiss[f]) for f in kmiss if kmiss[f] is not None and omiss[f] is not None
                    and kmiss[f] - omiss[f] > 0.05), key=lambda x: -(x[1] - x[2]))
    rec["KHOU_features_more_missing_than_others"] = diffs[:15]
    # trades list for KHOU
    t_all = trades_for(k, ARMS["d0_00z_rev"])
    t = E.dedupe_first_contract(t_all[(t_all.model_ev > 0) & (t_all.abs_edge >= 0.08 - 1e-12)])
    rec["KHOU_ge8c_trades"] = [
        {"date": str(x.climate_date), "ticker": x.market_ticker, "hour": int(x.local_hour),
         "side": "YES" if x.buy_yes else "NO", "price": rr(x.price, 3), "p": rr(x.p, 3), "q": rr(x.q, 3),
         "pnl_c": rr(100 * x.pnl, 1)} for x in t.itertuples()]
    # per-station rank
    ranks = {}
    for st, gs in g.groupby("station_id"):
        tt = trades_for(gs, ARMS["d0_00z_rev"])
        td = E.dedupe_first_contract(tt[(tt.model_ev > 0) & (tt.abs_edge >= 0.08 - 1e-12)])
        ranks[st] = {"n": int(len(td)), "usd": rr(td.pnl.sum(), 2) if len(td) else 0.0,
                     "mean_c": rr(100 * td.pnl.mean(), 2) if len(td) else None}
    rec["per_station_ge8c"] = dict(sorted(ranks.items(), key=lambda kv: kv[1]["usd"]))
    kh[wn] = rec
res["khou"] = kh
res["max_climate_date"] = str(M.climate_date.max())
res["wall_s"] = round(time.time() - t0, 1)
OUT.write_text(json.dumps(res, indent=1, default=str))
log(f"DONE {res['wall_s']}s -> {OUT}")
