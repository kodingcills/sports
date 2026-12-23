#!/usr/bin/env python3
"""Step 2B: WeatherNext 3 (0.05deg d-1) Standalone Accuracy & Single-Delta Rolling Ablation.

Compares:
  - Arm 0 (Null):     Causal p_temp = softmax(tau_t * log q), tau_t fit on train <= W - 3d
  - Arm 2 (Baseline): Rolling 2-head GBDT (lgbm_residual + catboost_residual) + HybridStack
                      on existing NOAA features (NO city dummies, NO physiography, NO AFD/QMD)
  - Arm 2 + WN3 d-1:  Exact Arm 2 + strictly causal d-1 (17Z) WeatherNext 3 0.05deg features

Evaluated on:
  1. Standalone forecast accuracy (RMSE, MAE, bias, p10-p90 coverage, orthogonal error corr)
     across all 2026-01-02..2026-09-16 station-days and the 2026-08-21..2026-09-16 late overlap.
  2. Full 2026 rolling walk-forward (2026-03-06..2026-09-16, 195 dates, 14 biweekly blocks)
     AND late-2026 24-station overlap (2026-08-21..2026-09-16, 27 dates, all 24 stations).

Hard rules:
  - Strict causal purge: train <= block_start - 3 days everywhere.
  - Strict causal WN3 availability: assert wn3_available_utc <= as_of_ts on 100% of rows.
  - Zero city dummies, zero physiography, zero AFD/QMD.
  - Read-only against src/ and existing stores; writes only data/step2b_wn3_ablation_results.json.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import erf

PT_ROOT = Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146")
OOS17_DIR = Path("/Users/tofuinparis/.t3/worktrees/sports/spatial-oos-17-cities-8a784f356ea3f0ee/data/spatial_oos17")
REPO_ROOT = Path("/Users/tofuinparis/Projects/sports")
WN3_PATH = REPO_ROOT / "data" / "wn3_24stn_d1.parquet"
OUT_JSON = REPO_ROOT / "data" / "step2b_wn3_ablation_results.json"

sys.path.insert(0, str(PT_ROOT / "src"))

from sports.features.store import FEATURE_SETS  # noqa: E402
from sports.models.common import P_FLOOR, event_codes  # noqa: E402
from sports.models.gbm import CatBoostResidual, GbmConfig, LgbmResidual  # noqa: E402
from sports.models.stack import HybridStack, StackConfig  # noqa: E402
from sports.v11.stations import (  # noqa: E402
    STATION_DESCRIPTORS,
    STATION_DESCRIPTORS_SPATIAL_OOS,
    STATION_DESCRIPTORS_SPATIAL_OOS17,
)

KEY = ["event_ticker", "as_of_ts"]
EMBARGO_DAYS = 3
OOF_START = dt.date(2026, 3, 6)
LATE_START = dt.date(2026, 8, 21)
EVAL_END = dt.date(2026, 9, 16)
BLOCK_DAYS = 14
SCORE_CLIP = 1e-4
N_BOOT = 2000
BOOT_SEED = 20261221

L13_STATIONS = sorted([
    "KATL", "KBOS", "KDCA", "KDFW", "KHOU", "KLAS", "KMSP", "KMSY", "KOKC", "KPHX", "KSAT", "KSEA", "KSFO"
])
DEV5_STATIONS = sorted(["KAUS", "KDEN", "KMDW", "KMIA", "KNYC"])
NEW6_STATIONS = sorted(["KEWR", "KLAX", "KPHL", "KSAN", "KSDF", "KTTN"])

AGN_DROP = ["city_code", "onshore", "onshore_component_kt"]
PHYSIO_ALL = [
    "stn_lat", "stn_lon", "stn_elev_m", "stn_water_logkm", "stn_water_w",
    "stn_nbm_bias_30d", "stn_nbm_err_sd_30d", "stn_tmax_mean_30d", "stn_tmax_sd_30d", "stn_dtr_30d",
    "stn_peak_hour_30d", "stn_anom_cons", "hours_to_stn_peak", "onshore_comp_generic",
]

WN3_EVENT_COLS = [
    "wn3_tmax_mean_f", "wn3_tmax_spread_f", "wn3_tmax_upper_skew_f", "wn3_tmax_lower_skew_f",
    "wn3_dtr_f", "wn3_peak_hour_lst", "wn3_minus_nbm", "wn3_minus_hrrr",
    "wn3_minus_temp_now", "wn3_spread_ratio_nbm",
]
WN3_BRACKET_COLS = ["b_rel_wn3", "b_p_wn3", "b_p_wn3_minus_mkt"]


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def load_unified_with_wn3() -> pd.DataFrame:
    stores = {
        "dev5": (PT_ROOT / "data/placetime/dev5/frame.parquet", PT_ROOT / "data/placetime/dev5/eval.parquet"),
        "p13": (PT_ROOT / "data/placetime/p13/frame.parquet", PT_ROOT / "data/placetime/p13/eval.parquet"),
        "phllax": (PT_ROOT / "data/placetime/phllax/frame.parquet", PT_ROOT / "data/placetime/phllax/eval.parquet"),
        "oos17": (OOS17_DIR / "frame_oos17.parquet", OOS17_DIR / "eval_oos17.parquet"),
    }
    frames, evals = [], []
    for name, (fp, ep) in stores.items():
        df = pd.read_parquet(fp)
        de = pd.read_parquet(ep)
        frames.append(df)
        evals.append(de)
    F = pd.concat(frames, ignore_index=True)
    E = pd.concat(evals, ignore_index=True)
    df = F.merge(E[["snapshot_id", "label_f", "y"]], on="snapshot_id", how="inner")
    df["climate_date"] = pd.to_datetime(df["climate_date"]).dt.date
    df["label_f"] = df["label_f"].astype("float64")
    df["y"] = df["y"].astype("float64")
    df["as_of_ts_utc"] = pd.to_datetime(df["as_of_ts"], utc=True)

    # Merge WN3 d-1
    wn3 = pd.read_parquet(WN3_PATH)
    wn3["climate_date"] = pd.to_datetime(wn3["climate_date"]).dt.date
    wn3["wn3_available_utc"] = pd.to_datetime(wn3["wn3_available_utc"], utc=True)
    df = df.merge(wn3, on=["station_id", "climate_date"], how="left")

    # Strict causal alignment assertion on all matched WN3 rows
    matched = df["wn3_available_utc"].notna()
    causal_ok = (df.loc[matched, "wn3_available_utc"] <= df.loc[matched, "as_of_ts_utc"]).all()
    min_lead_h = float(((df.loc[matched, "as_of_ts_utc"] - df.loc[matched, "wn3_available_utc"]).dt.total_seconds() / 3600.0).min())
    assert causal_ok, "CAUSAL VIOLATION: wn3_available_utc > as_of_ts!"
    log(f"Causal check PASSED: {int(matched.sum()):,} matched rows, min(as_of - wn3_avail) = +{min_lead_h:.2f} hours")

    # Derived WN3 event & bracket features
    df["wn3_minus_nbm"] = df["wn3_tmax_mean_f"] - df["nbm_tmax_f"]
    df["wn3_minus_hrrr"] = df["wn3_tmax_mean_f"] - df["hrrr_day_max_f"]
    df["wn3_minus_temp_now"] = df["wn3_tmax_mean_f"] - df["temp_now_f"]
    df["wn3_spread_ratio_nbm"] = df["wn3_tmax_spread_f"] / (2.563103 * df["nbm_sd_f"].clip(lower=0.5))

    sd_wn3 = (df["wn3_tmax_spread_f"] / 2.563103).clip(lower=0.75, upper=15.0).to_numpy(dtype="float64")
    mu_wn3 = df["wn3_tmax_mean_f"].to_numpy(dtype="float64")
    lo = df["floor_strike"].to_numpy(dtype="float64")
    hi = df["cap_strike"].to_numpy(dtype="float64")
    stype = df["strike_type"].astype(str).to_numpy()

    # Bracket midpoint & Gaussian probability under WN3
    mid = np.where(stype == "between", 0.5 * (lo + hi), np.where(stype == "greater", lo + 0.5, hi - 0.5))
    df["b_rel_wn3"] = (mid - mu_wn3) / sd_wn3

    # Continuous boundaries (NWS CLI integer rounding: [lo-0.5, hi+0.5] for between, > lo+0.5 for greater, < hi-0.5 for less)
    p_wn3 = np.full(len(df), np.nan, dtype="float64")
    m_bet = stype == "between"
    m_gt = stype == "greater"
    m_lt = stype == "less"
    p_wn3[m_bet] = norm_cdf((hi[m_bet] + 0.5 - mu_wn3[m_bet]) / sd_wn3[m_bet]) - norm_cdf((lo[m_bet] - 0.5 - mu_wn3[m_bet]) / sd_wn3[m_bet])
    p_wn3[m_gt] = 1.0 - norm_cdf((lo[m_gt] + 0.5 - mu_wn3[m_gt]) / sd_wn3[m_gt])
    p_wn3[m_lt] = norm_cdf((hi[m_lt] - 0.5 - mu_wn3[m_lt]) / sd_wn3[m_lt])
    df["b_p_wn3"] = np.clip(p_wn3, 1e-4, 1.0 - 1e-4)
    df["b_p_wn3_minus_mkt"] = df["b_p_wn3"] - df["p_market"]

    df = df.sort_values(["climate_date", "station_id", "event_ticker", "as_of_ts", "snapshot_id"], kind="mergesort").reset_index(drop=True)
    log(f"Loaded unified+WN3 dataset: {len(df):,} rows, dates {df['climate_date'].min()}..{df['climate_date'].max()}")
    return df


def compute_standalone_accuracy(df: pd.DataFrame) -> dict:
    """Compare standalone WN3 d-1 vs NBM/HRRR/NBS/NBE/GFSMOS on settled CLI high."""
    out = {}
    # Deduplicate to one row per (station_id, climate_date, local_hour)
    ev = df.drop_duplicates(subset=["station_id", "climate_date", "local_hour"]).copy()
    ev = ev[ev["wn3_tmax_mean_f"].notna() & ev["label_f"].notna()]

    def metrics_block(sub: pd.DataFrame) -> dict:
        y = sub["label_f"].to_numpy(dtype="float64")
        res = {"n_station_days": int(len(sub))}
        for name, col in [
            ("wn3_d1", "wn3_tmax_mean_f"),
            ("nbm", "nbm_tmax_f"),
            ("hrrr", "hrrr_day_max_f"),
            ("nbs", "nbs_tmax_f"),
            ("nbe", "nbe_tmax_f"),
            ("gfsmos", "gfsmos_tmax_f"),
        ]:
            if col not in sub.columns:
                continue
            v = sub[col].to_numpy(dtype="float64")
            ok = np.isfinite(v) & np.isfinite(y)
            if ok.sum() < 10:
                continue
            err = v[ok] - y[ok]
            res[name] = {
                "n": int(ok.sum()),
                "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
                "mae": round(float(np.mean(np.abs(err))), 4),
                "bias": round(float(np.mean(err)), 4),
            }
        # WN3 quantile calibration
        p10 = sub["wn3_tmax_p10_f"].to_numpy(dtype="float64")
        p90 = sub["wn3_tmax_p90_f"].to_numpy(dtype="float64")
        okq = np.isfinite(p10) & np.isfinite(p90) & np.isfinite(y)
        if okq.sum() >= 10:
            res["wn3_calibration"] = {
                "n": int(okq.sum()),
                "cov_p10_p90": round(float(np.mean((y[okq] >= p10[okq]) & (y[okq] <= p90[okq]))), 4),
                "below_p10": round(float(np.mean(y[okq] < p10[okq])), 4),
                "above_p90": round(float(np.mean(y[okq] > p90[okq])), 4),
                "mean_spread_f": round(float(np.mean(p90[okq] - p10[okq])), 3),
            }
        # Orthogonal signal test: corr(wn3 - nbm, label_f - nbm) & OLS blend [wn3, nbm, hrrr]
        ok3 = sub[["wn3_tmax_mean_f", "nbm_tmax_f", "hrrr_day_max_f", "label_f"]].notna().all(axis=1)
        s3 = sub[ok3]
        if len(s3) >= 30:
            d_wn3 = (s3["wn3_tmax_mean_f"] - s3["nbm_tmax_f"]).to_numpy()
            d_y = (s3["label_f"] - s3["nbm_tmax_f"]).to_numpy()
            corr_nbm = float(np.corrcoef(d_wn3, d_y)[0, 1]) if np.std(d_wn3) > 1e-9 else 0.0
            X = np.column_stack([
                np.ones(len(s3)),
                s3["wn3_tmax_mean_f"].to_numpy(),
                s3["nbm_tmax_f"].to_numpy(),
                s3["hrrr_day_max_f"].to_numpy(),
            ])
            yy = s3["label_f"].to_numpy()
            beta, _, _, _ = np.linalg.lstsq(X, yy, rcond=None)
            pred_blend = X @ beta
            # Compare against NBM+HRRR only
            X2 = np.column_stack([np.ones(len(s3)), s3["nbm_tmax_f"].to_numpy(), s3["hrrr_day_max_f"].to_numpy()])
            b2, _, _, _ = np.linalg.lstsq(X2, yy, rcond=None)
            pred_noaa = X2 @ b2
            res["orthogonal_signal"] = {
                "n": int(len(s3)),
                "corr_wn3_minus_nbm_vs_err": round(corr_nbm, 4),
                "ols_weights_wn3_nbm_hrrr": [round(float(x), 4) for x in beta[1:]],
                "rmse_nbm_hrrr_ols": round(float(np.sqrt(np.mean((pred_noaa - yy) ** 2))), 4),
                "rmse_wn3_nbm_hrrr_ols": round(float(np.sqrt(np.mean((pred_blend - yy) ** 2))), 4),
            }
        return res

    # Anchor 06h across full 2026 overlap vs late overlap
    for label, dmin, dmax in [
        ("full_2026_06h", dt.date(2026, 1, 2), EVAL_END),
        ("late_overlap_06h", LATE_START, EVAL_END),
    ]:
        sub = ev[(ev["climate_date"] >= dmin) & (ev["climate_date"] <= dmax) & (ev["local_hour"] == 6)]
        out[label] = {
            "all": metrics_block(sub),
            "L13": metrics_block(sub[sub["station_id"].isin(L13_STATIONS)]),
            "dev5": metrics_block(sub[sub["station_id"].isin(DEV5_STATIONS)]),
            "new6": metrics_block(sub[sub["station_id"].isin(NEW6_STATIONS)]),
        }

    # By anchor hour across full 2026 overlap
    out["by_anchor_hour_full_2026"] = {}
    for h in (6, 10, 14, 17):
        sub = ev[(ev["climate_date"] >= dt.date(2026, 1, 2)) & (ev["climate_date"] <= EVAL_END) & (ev["local_hour"] == h)]
        out["by_anchor_hour_full_2026"][str(h)] = metrics_block(sub)
    return out


def register_feature_sets() -> None:
    base_m3 = FEATURE_SETS["m3"]
    arm2_ev = [c for c in base_m3["event"] if c not in AGN_DROP and c not in PHYSIO_ALL]
    arm2_br = list(base_m3["bracket"])
    for c in arm2_ev + arm2_br:
        assert c != "city_code" and not c.startswith(("afd_", "qmd_"))
    FEATURE_SETS["step2b_arm2"] = {
        "event": arm2_ev, "bracket": arm2_br, "bracket_extra": [], "agnostic": True, "groups": ["agn_nophys"],
    }
    FEATURE_SETS["step2b_arm2_wn3"] = {
        "event": arm2_ev + WN3_EVENT_COLS,
        "bracket": arm2_br + WN3_BRACKET_COLS,
        "bracket_extra": [],
        "agnostic": True,
        "groups": ["agn_nophys_wn3"],
    }


def make_blocks(start: dt.date, end: dt.date, step_days: int = BLOCK_DAYS) -> list[tuple[dt.date, dt.date]]:
    blocks, cur = [], start
    while cur <= end:
        w_end = min(cur + dt.timedelta(days=step_days - 1), end)
        blocks.append((cur, w_end))
        cur = w_end + dt.timedelta(days=1)
    return blocks


def softmax_temp(p_market: np.ndarray, codes: np.ndarray, tau: float) -> np.ndarray:
    z = tau * np.log(np.clip(p_market, P_FLOOR, 1.0))
    n_ev = int(codes.max()) + 1 if len(codes) else 0
    zmax = np.full(n_ev, -np.inf)
    np.maximum.at(zmax, codes, z)
    e = np.exp(z - zmax[codes])
    s = np.bincount(codes, weights=e, minlength=n_ev)
    return e / s[codes]


def fit_tau_scalar(df_tr: pd.DataFrame) -> float:
    tr = df_tr[df_tr["p_market"].notna() & df_tr["y"].notna()]
    tr = tr[tr.groupby(KEY)["y"].transform("sum") == 1]
    q = np.clip(tr["p_market"].to_numpy(dtype="float64"), P_FLOOR, 1.0)
    logq = np.log(q)
    y = tr["y"].to_numpy(dtype="float64")
    codes = event_codes(tr)
    n_ev = int(codes.max()) + 1

    def nll(tau: float) -> float:
        z = tau * logq
        zmax = np.full(n_ev, -np.inf)
        np.maximum.at(zmax, codes, z)
        e = np.exp(z - zmax[codes])
        s = np.bincount(codes, weights=e, minlength=n_ev)
        return float(-np.sum(y * (z - zmax[codes] - np.log(s[codes]))) / n_ev)

    return float(minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded").x)


def run_rolling_2head(df: pd.DataFrame, fs_name: str, blocks: list[tuple[dt.date, dt.date]], label: str) -> pd.DataFrame:
    gbm_cfg = GbmConfig(feature_set=fs_name, threads=2)
    stack_cfg = StackConfig()
    oof_parts = []
    t_all = time.time()
    for i, (W, W_end) in enumerate(blocks, 1):
        cutoff = W - dt.timedelta(days=EMBARGO_DAYS)
        tr = df[df["climate_date"] <= cutoff]
        te = df[(df["climate_date"] >= W) & (df["climate_date"] <= W_end)]
        assert tr["climate_date"].max() <= cutoff, f"Leakage in {label} at {W}!"
        t0 = time.time()
        lgb = LgbmResidual(gbm_cfg).fit(tr)
        cb = CatBoostResidual(gbm_cfg).fit(tr)
        p_lgb = lgb.predict(te)
        p_cb = cb.predict(te)
        p_avg = 0.5 * (p_lgb + p_cb)
        out = te[["snapshot_id", "climate_date", "station_id", "local_hour", "event_ticker", "as_of_ts", "p_market", "y"]].copy()
        out["p_lgbm"] = p_lgb
        out["p_catboost"] = p_cb
        out["p_2head_avg"] = p_avg
        oof_parts.append(out)
        log(f"[{label}] block {i:02d}/{len(blocks):02d} {W}..{W_end} (tr={len(tr):,}, te={len(te):,}) in {time.time()-t0:.1f}s")

    oof = pd.concat(oof_parts, ignore_index=True)

    # Also fit causal HybridStack on OOF starting after first 3 blocks (needs OOF history)
    stack_cols = ["p_market", "p_lgbm", "p_catboost"]
    p_stack = np.full(len(oof), np.nan, dtype="float64")
    for W, W_end in blocks[3:]:
        cutoff = W - dt.timedelta(days=EMBARGO_DAYS)
        tr_s = oof[oof["climate_date"] <= cutoff]
        m_te = (oof["climate_date"] >= W) & (oof["climate_date"] <= W_end)
        if len(tr_s) < 500 or not m_te.any():
            continue
        st = HybridStack(stack_cols, stack_cfg).fit(tr_s)
        p_stack[m_te.to_numpy()] = st.predict(oof[m_te])
    oof["p_stack"] = p_stack
    log(f"[{label}] ALL {len(blocks)} blocks done in {time.time()-t_all:.1f}s")
    return oof


def bootstrap_diff(dates: np.ndarray, vals: np.ndarray, weights: np.ndarray | None = None, block_len: int = 1, n_boot: int = N_BOOT) -> dict:
    """Date-clustered (block_len=1) or 3-day block bootstrap of weighted mean."""
    u_dates = np.array(sorted(set(dates)))
    n_d = len(u_dates)
    if n_d < 3:
        return {"mean": round(float(np.average(vals, weights=weights)), 6), "ci95": [None, None], "p_lt_0": None, "n_dates": int(n_d)}
    w = np.ones_like(vals) if weights is None else weights
    # Pre-aggregate numerator & denominator per unique date
    date_to_idx = {d: i for i, d in enumerate(u_dates)}
    d_idx = np.array([date_to_idx[d] for d in dates], dtype=np.int64)
    num_d = np.bincount(d_idx, weights=vals * w, minlength=n_d)
    den_d = np.bincount(d_idx, weights=w, minlength=n_d)
    point = float(num_d.sum() / den_d.sum())

    rng = np.random.default_rng(BOOT_SEED)
    if block_len == 1:
        draws = rng.integers(0, n_d, size=(n_boot, n_d))
        num_b = num_d[draws].sum(axis=1)
        den_b = den_d[draws].sum(axis=1)
    else:
        n_blocks = int(math.ceil(n_d / block_len))
        starts = rng.integers(0, max(1, n_d - block_len + 1), size=(n_boot, n_blocks))
        offs = np.arange(block_len)[None, None, :]
        idx = (starts[:, :, None] + offs).reshape(n_boot, -1)[:, :n_d]
        num_b = num_d[idx].sum(axis=1)
        den_b = den_d[idx].sum(axis=1)
    b_means = num_b / np.clip(den_b, 1e-12, None)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    p_lt0 = float(np.mean(b_means >= 0.0))  # one-sided p-value for improvement (<0)
    return {
        "mean": round(point, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "p_ge_0": round(p_lt0, 4),
        "n_dates": int(n_d),
    }


def score_window(df_eval: pd.DataFrame, col_base: str, col_wn3: str) -> dict:
    """Compute 20-80c unweighted, q(1-q)-weighted, and full B1 ΔLL vs p_temp + pairwise WN3 - Base."""
    y = df_eval["y"].to_numpy(dtype="float64")
    q = df_eval["p_market"].to_numpy(dtype="float64")
    pt = np.clip(df_eval["p_temp"].to_numpy(dtype="float64"), SCORE_CLIP, 1.0 - SCORE_CLIP)
    pb = np.clip(df_eval[col_base].to_numpy(dtype="float64"), SCORE_CLIP, 1.0 - SCORE_CLIP)
    pw = np.clip(df_eval[col_wn3].to_numpy(dtype="float64"), SCORE_CLIP, 1.0 - SCORE_CLIP)

    ll_t = -(y * np.log(pt) + (1.0 - y) * np.log(1.0 - pt))
    ll_b = -(y * np.log(pb) + (1.0 - y) * np.log(1.0 - pb))
    ll_w = -(y * np.log(pw) + (1.0 - y) * np.log(1.0 - pw))

    dll_b = ll_b - ll_t
    dll_w = ll_w - ll_t
    dll_pair = ll_w - ll_b

    # Full-distribution B1 (negative log-likelihood of winning bracket per event)
    # Using y == 1 rows
    m_2080 = (q >= 0.20) & (q <= 0.80)
    m_win = y == 1.0
    dates = df_eval["climate_date"].to_numpy()
    w_q = q * (1.0 - q)

    def slice_stats(mask_sub: np.ndarray) -> dict:
        m2 = mask_sub & m_2080
        mw = mask_sub & m_win
        if m2.sum() < 10:
            return {"n_2080": int(m2.sum())}
        return {
            "n_2080": int(m2.sum()),
            "n_events": int(mw.sum()),
            "unw_2080": {
                "base_vs_ptemp": bootstrap_diff(dates[m2], dll_b[m2], block_len=1),
                "wn3_vs_ptemp": bootstrap_diff(dates[m2], dll_w[m2], block_len=1),
                "wn3_minus_base_d1": bootstrap_diff(dates[m2], dll_pair[m2], block_len=1),
                "wn3_minus_base_blk3": bootstrap_diff(dates[m2], dll_pair[m2], block_len=3),
            },
            "q1q_2080": {
                "base_vs_ptemp": bootstrap_diff(dates[m2], dll_b[m2], weights=w_q[m2], block_len=1),
                "wn3_vs_ptemp": bootstrap_diff(dates[m2], dll_w[m2], weights=w_q[m2], block_len=1),
                "wn3_minus_base_d1": bootstrap_diff(dates[m2], dll_pair[m2], weights=w_q[m2], block_len=1),
            },
            "full_b1": {
                "base_vs_ptemp": bootstrap_diff(dates[mw], (-np.log(pb[mw]) + np.log(pt[mw])), block_len=1),
                "wn3_vs_ptemp": bootstrap_diff(dates[mw], (-np.log(pw[mw]) + np.log(pt[mw])), block_len=1),
                "wn3_minus_base_d1": bootstrap_diff(dates[mw], (-np.log(pw[mw]) + np.log(pb[mw])), block_len=1),
            },
        }

    stns = df_eval["station_id"].to_numpy()
    hrs = df_eval["local_hour"].to_numpy()
    res = {
        "all": slice_stats(np.ones(len(df_eval), dtype=bool)),
        "L13": slice_stats(np.isin(stns, L13_STATIONS)),
        "dev5": slice_stats(np.isin(stns, DEV5_STATIONS)),
        "new6": slice_stats(np.isin(stns, NEW6_STATIONS)),
        "by_hour": {str(h): slice_stats(hrs == h) for h in (6, 10, 14, 17)},
    }
    return res


def main() -> None:
    t_start = time.time()
    register_feature_sets()
    df = load_unified_with_wn3()

    # 1. Standalone forecast accuracy
    log("Computing standalone WeatherNext 3 vs NOAA forecast accuracy...")
    standalone = compute_standalone_accuracy(df)

    # 2. Causal Arm 0 (p_temp) + Arm 2 + Arm 2+WN3 across 2026-03-06 .. 2026-09-16
    blocks = make_blocks(OOF_START, EVAL_END, BLOCK_DAYS)
    log(f"Running rolling 2-head GBDT across {len(blocks)} biweekly blocks ({OOF_START}..{EVAL_END})...")

    # Arm 0 causal p_temp
    pt_parts = []
    for W, W_end in blocks:
        cutoff = W - dt.timedelta(days=EMBARGO_DAYS)
        tr = df[df["climate_date"] <= cutoff]
        te = df[(df["climate_date"] >= W) & (df["climate_date"] <= W_end)]
        tau = fit_tau_scalar(tr)
        p_t = softmax_temp(te["p_market"].to_numpy(dtype="float64"), event_codes(te), tau)
        pt_parts.append(pd.DataFrame({"snapshot_id": te["snapshot_id"].to_numpy(), "p_temp": p_t}))
    df_pt = pd.concat(pt_parts, ignore_index=True)

    oof_base = run_rolling_2head(df, "step2b_arm2", blocks, "Arm2_Base")
    oof_wn3 = run_rolling_2head(df, "step2b_arm2_wn3", blocks, "Arm2_WN3")

    m = oof_base.merge(
        oof_wn3[["snapshot_id", "p_lgbm", "p_catboost", "p_2head_avg", "p_stack"]],
        on="snapshot_id",
        suffixes=("_base", "_wn3"),
    ).merge(df_pt, on="snapshot_id")

    # Score on (A) full 2026 walk-forward (2026-03-06..2026-09-16, 195 dates) and (B) late 24-station overlap (2026-08-21..2026-09-16, 27 dates)
    results = {
        "meta": {
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "elapsed_s": round(time.time() - t_start, 1),
            "wn3_coverage": f"{df.loc[df['wn3_tmax_mean_f'].notna(), 'climate_date'].min()}..{df.loc[df['wn3_tmax_mean_f'].notna(), 'climate_date'].max()}",
            "oof_window": f"{OOF_START}..{EVAL_END}",
            "late_window": f"{LATE_START}..{EVAL_END}",
        },
        "standalone_accuracy": standalone,
        "rolling_full_2026_2head_avg": score_window(m, "p_2head_avg_base", "p_2head_avg_wn3"),
        "rolling_full_2026_lgbm": score_window(m, "p_lgbm_base", "p_lgbm_wn3"),
        "rolling_full_2026_catboost": score_window(m, "p_catboost_base", "p_catboost_wn3"),
        "rolling_full_2026_stack": score_window(m[m["p_stack_base"].notna() & m["p_stack_wn3"].notna()], "p_stack_base", "p_stack_wn3"),
        "rolling_late_24stn_2head_avg": score_window(m[m["climate_date"] >= LATE_START], "p_2head_avg_base", "p_2head_avg_wn3"),
        "rolling_late_24stn_stack": score_window(m[(m["climate_date"] >= LATE_START) & m["p_stack_base"].notna()], "p_stack_base", "p_stack_wn3"),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    log(f"SAVED {OUT_JSON} in {time.time()-t_start:.1f}s")

    # Concise stdout summary
    print("\n=== STANDALONE ACCURACY (full_2026_06h, all) ===")
    print(json.dumps(standalone["full_2026_06h"]["all"], indent=2))
    print("\n=== ROLLING FULL 2026 (2026-03-06..2026-09-16, 2head_avg) ===")
    for k in ("all", "L13", "dev5", "new6"):
        s = results["rolling_full_2026_2head_avg"][k]
        if "unw_2080" in s:
            u = s["unw_2080"]
            print(f"  {k:5s} (n={s['n_2080']:5d}): base={u['base_vs_ptemp']['mean']:+.5f} wn3={u['wn3_vs_ptemp']['mean']:+.5f} | WN3-Base={u['wn3_minus_base_d1']['mean']:+.5f} CI={u['wn3_minus_base_d1']['ci95']} blk3={u['wn3_minus_base_blk3']['ci95']}")
    print("\n=== ROLLING LATE 24-STN (2026-08-21..2026-09-16, 2head_avg) ===")
    for k in ("all", "L13", "dev5", "new6"):
        s = results["rolling_late_24stn_2head_avg"][k]
        if "unw_2080" in s:
            u = s["unw_2080"]
            print(f"  {k:5s} (n={s['n_2080']:5d}): base={u['base_vs_ptemp']['mean']:+.5f} wn3={u['wn3_vs_ptemp']['mean']:+.5f} | WN3-Base={u['wn3_minus_base_d1']['mean']:+.5f} CI={u['wn3_minus_base_d1']['ci95']}")


if __name__ == "__main__":
    main()

