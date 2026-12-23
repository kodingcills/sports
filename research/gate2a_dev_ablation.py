#!/usr/bin/env python3
"""Offline Gate 2A Development Falsification Ablation (Pre-Dec-18 Dev Read, $0 Capital).

4-arm sequential single-delta ablation on the unified 24-station dataset (7,820 station-days
through 2026-12-18), evaluated on late-2026 (2026-08-21 .. 2026-12-18, 120 dates):

  Arm 0 (Null):   Causally fit p_temp = softmax(tau_t * log q), tau_t fit on train <= W - 3d
  Arm 1 (Ref):    Frozen M3 (d1_m3_agn trained on dev5 <= 2026-08-19) from eval.parquet
  Arm 2 (Delta 1): Rolling 24-station 5-head M3 stack (train <= W - 3d, NO physiography, NO city dummies)
  Arm 3 (Delta 2): Exact Arm 2 + zero-shot continuous physiography (lat/lon/elev/water + causal 30d stats)

Hard rules:
- Strict causal purge: train_date <= block_start - 3 days on EVERY base, ACI, stack, and tau_t fit.
- Zero per-city dummies: city_code dropped, CatBoost station_id dropped, EMOS+ city_intercepts=False.
- Zero 100%-missing late columns: AFD and NBM QMD excluded.
- No hyperparameter sweeps; uses repo M3 defaults verbatim across all arms.
- Read-only against all existing stores; writes only data/gate2a_dev_ablation_results.json.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

# Import city-agnostic M3 model implementations (read-only) from placetime worktree
PT_ROOT = Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146")
OOS17_DIR = Path("/Users/tofuinparis/.t3/worktrees/sports/spatial-oos-17-cities-8a784f356ea3f0ee/data/spatial_oos17")
REPO_ROOT = Path("/Users/tofuinparis/Projects/sports")
OUT_JSON = REPO_ROOT / "data" / "gate2a_dev_ablation_results.json"

sys.path.insert(0, str(PT_ROOT / "src"))

from sports.features.store import BRACKET_MARKET_FEATURES, FEATURE_SETS, MARKET_EVENT_FEATURES  # noqa: E402
from sports.models.common import P_FLOOR, event_codes  # noqa: E402
from sports.models.emos_plus import EmosPlusConfig, fit_emos_plus, predict_markets  # noqa: E402
from sports.models.gbm import CatBoostResidual, GbmConfig, LgbmResidual  # noqa: E402
from sports.models.hurdle_bqn import AciConfig, AciTemperature, HurdleBqn, HurdleConfig, temper  # noqa: E402
from sports.models.mlx_net import MlxConfig, MlxDistNet  # noqa: E402
from sports.models.stack import HybridStack, StackConfig  # noqa: E402
from sports.v11.stations import (  # noqa: E402
    STATION_DESCRIPTORS,
    STATION_DESCRIPTORS_SPATIAL_OOS,
    STATION_DESCRIPTORS_SPATIAL_OOS17,
)

KEY = ["event_ticker", "as_of_ts"]
EMBARGO_DAYS = 3
EVAL_START = dt.date(2026, 8, 21)
EVAL_END = dt.date(2026, 12, 18)
OOF_START = dt.date(2026, 3, 6)  # 12 biweekly blocks before 2026-08-21 -> clean OOF for HybridStack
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
PHYSIO_STATIC = ["stn_lat", "stn_lon", "stn_elev_m", "stn_water_logkm", "stn_water_w"]
PHYSIO_DYNAMIC = [
    "stn_nbm_bias_30d", "stn_nbm_err_sd_30d", "stn_tmax_mean_30d", "stn_tmax_sd_30d", "stn_dtr_30d",
    "stn_peak_hour_30d", "stn_anom_cons", "hours_to_stn_peak", "onshore_comp_generic",
]
PHYSIO_ALL = PHYSIO_STATIC + PHYSIO_DYNAMIC
M3_BASE_NAMES = ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn")


def log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def check_ac_power() -> str:
    out = subprocess.check_output(["pmset", "-g", "batt"], text=True).strip()
    if "AC Power" not in out:
        raise RuntimeError(f"Aborting: Mac is NOT on AC Power:\n{out}")
    return out


def register_feature_sets() -> tuple[list[str], list[str]]:
    base_m3 = FEATURE_SETS["m3"]
    arm2_ev = [c for c in base_m3["event"] if c not in AGN_DROP and c not in PHYSIO_ALL]
    arm2_br = list(base_m3["bracket"])
    arm3_ev = arm2_ev + [c for c in PHYSIO_ALL if c not in arm2_ev]
    arm3_br = list(arm2_br)

    # Sanity assertions: zero city_code, zero AFD/QMD
    for name, cols in (("arm2", arm2_ev + arm2_br), ("arm3", arm3_ev + arm3_br)):
        assert "city_code" not in cols, f"{name} contains city_code!"
        assert not any(c.startswith(("afd_", "qmd_")) or c in ("has_afd", "has_qmd", "b_p_qmd", "b_z_qmd") for c in cols), (
            f"{name} contains AFD/QMD!"
        )
    assert not any(c in arm2_ev for c in PHYSIO_ALL), "arm2 must exclude physiography!"

    FEATURE_SETS["gate2a_arm2"] = {
        "event": arm2_ev, "bracket": arm2_br, "bracket_extra": [], "agnostic": True, "groups": ["agn_nophys"],
    }
    FEATURE_SETS["gate2a_arm3"] = {
        "event": arm3_ev, "bracket": arm3_br, "bracket_extra": [], "agnostic": True, "groups": ["agn_phys"],
    }
    return arm2_ev, arm3_ev


def load_unified_dataset() -> pd.DataFrame:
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
        df["_store"] = name
        de["_store"] = name
        frames.append(df)
        evals.append(de)
    F = pd.concat(frames, ignore_index=True)
    E = pd.concat(evals, ignore_index=True)

    assert F["snapshot_id"].nunique() == len(F), "Duplicate snapshot_id in frames!"
    assert E["snapshot_id"].nunique() == len(E), "Duplicate snapshot_id in evals!"

    eval_cols = [
        "snapshot_id", "label_f", "y", "result", "quote_fresh",
        "p_emos_plus", "p_lgbm_residual", "p_catboost_residual",
        "p_mlx_dist_net", "p_hurdle_bqn", "p_hybrid_stack",
    ]
    df = F.merge(E[eval_cols], on="snapshot_id", how="inner")
    df["climate_date"] = pd.to_datetime(df["climate_date"]).dt.date
    df["label_f"] = df["label_f"].astype("float64")
    df["y"] = df["y"].astype("float64")

    # Attach exact static longitude for all 24 stations from v11/stations.py
    all_desc = {**STATION_DESCRIPTORS, **STATION_DESCRIPTORS_SPATIAL_OOS, **STATION_DESCRIPTORS_SPATIAL_OOS17}
    lon_map = {k: float(v["lon"]) for k, v in all_desc.items()}
    missing_stns = set(df["station_id"].unique()) - set(lon_map.keys())
    assert not missing_stns, f"Missing station lon for: {missing_stns}"
    df["stn_lon"] = df["station_id"].map(lon_map).astype("float64")

    # Verify 24 stations, 7,820 station-days in frames, zero missing physiography
    n_sd_raw = F[["station_id", "climate_date"]].drop_duplicates().shape[0]
    n_sd_m = df[["station_id", "climate_date"]].drop_duplicates().shape[0]
    n_stns = df["station_id"].nunique()
    assert n_stns == 24, f"Expected 24 stations, got {n_stns}"
    for c in PHYSIO_STATIC:
        assert df[c].notna().all(), f"Physiography col {c} has NaNs!"

    # Sort deterministically
    df = df.sort_values(["climate_date", "station_id", "event_ticker", "as_of_ts", "snapshot_id"], kind="mergesort").reset_index(drop=True)
    log(f"Loaded unified dataset: {len(df):,} rows ({n_sd_m:,} station-days; raw frames={n_sd_raw:,}), {n_stns} stations, "
        f"dates {df['climate_date'].min()} .. {df['climate_date'].max()}")
    return df


def make_blocks(start: dt.date, end: dt.date, step_days: int = BLOCK_DAYS) -> list[tuple[dt.date, dt.date]]:
    blocks = []
    cur = start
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
    ok = df_tr["p_market"].notna() & df_tr["y"].notna()
    tr = df_tr[ok]
    ev_ok = tr.groupby(KEY)["y"].transform("sum") == 1
    tr = tr[ev_ok]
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
        logp = z - zmax[codes] - np.log(s[codes])
        return float(-np.sum(y * logp) / n_ev)

    res = minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded")
    return float(res.x)


def fit_predict_arm0_null(df: pd.DataFrame, eval_blocks: list[tuple[dt.date, dt.date]]) -> tuple[pd.DataFrame, list[dict]]:
    rows = []
    tau_log = []
    for W, W_end in eval_blocks:
        cutoff = W - dt.timedelta(days=EMBARGO_DAYS)
        tr = df[df["climate_date"] <= cutoff]
        te = df[(df["climate_date"] >= W) & (df["climate_date"] <= W_end)]
        assert tr["climate_date"].max() <= cutoff, "Leakage in Arm 0!"
        assert te["climate_date"].min() >= W, "Block boundary error in Arm 0!"

        tau_global = fit_tau_scalar(tr)
        codes_te = event_codes(te)
        p_temp = softmax_temp(te["p_market"].to_numpy(dtype="float64"), codes_te, tau_global)

        # Also fit per-hour tau causally for reference
        p_temp_h = np.full(len(te), np.nan)
        tau_hours = {}
        for h in sorted(te["local_hour"].unique()):
            tr_h = tr[tr["local_hour"] == h]
            mask_h = (te["local_hour"] == h).to_numpy()
            th = fit_tau_scalar(tr_h)
            tau_hours[int(h)] = round(th, 5)
            p_temp_h[mask_h] = softmax_temp(te.loc[mask_h, "p_market"].to_numpy(dtype="float64"),
                                            event_codes(te.loc[mask_h]), th)

        out = pd.DataFrame({
            "snapshot_id": te["snapshot_id"].to_numpy(),
            "p_temp": p_temp,
            "p_temp_hour": p_temp_h,
        })
        rows.append(out)
        tau_log.append({
            "block_start": W.isoformat(), "block_end": W_end.isoformat(),
            "train_max_date": tr["climate_date"].max().isoformat(),
            "train_rows": int(len(tr)), "tau_global": round(tau_global, 5), "tau_by_hour": tau_hours,
        })
    return pd.concat(rows, ignore_index=True), tau_log


def run_rolling_arm(
    df: pd.DataFrame,
    feature_set: str,
    arm_name: str,
    all_blocks: list[tuple[dt.date, dt.date]],
) -> tuple[pd.DataFrame, dict]:
    """Run rolling 5-head M3 stack + causal ACI + causal HybridStack with strict t - 3 purge."""
    t_arm0 = time.time()
    emos_cfg = EmosPlusConfig(city_intercepts=False)
    gbm_cfg = GbmConfig(feature_set=feature_set, threads=4)
    mlx_cfg = MlxConfig(feature_set=feature_set)
    hurdle_cfg = HurdleConfig(feature_set=feature_set)
    aci_cfg = AciConfig()
    stack_cfg = StackConfig()

    base_preds = []
    block_diags = []

    for idx, (W, W_end) in enumerate(all_blocks, 1):
        t0 = time.time()
        cutoff = W - dt.timedelta(days=EMBARGO_DAYS)
        tr = df[df["climate_date"] <= cutoff]
        te = df[(df["climate_date"] >= W) & (df["climate_date"] <= W_end)]
        assert not tr.empty and not te.empty, f"Empty split at {W}"
        assert tr["climate_date"].max() <= cutoff, f"Leakage in {arm_name} at {W}!"
        assert te["climate_date"].min() >= W, f"Test boundary violation in {arm_name} at {W}!"

        out = te[["snapshot_id"]].copy()
        diag = {
            "block_start": W.isoformat(), "block_end": W_end.isoformat(),
            "train_max_date": tr["climate_date"].max().isoformat(),
            "train_rows": int(len(tr)), "train_events": int(tr[KEY].drop_duplicates().shape[0]),
            "train_stations": int(tr["station_id"].nunique()), "test_rows": int(len(te)),
        }

        # 1. EMOS+ (city-agnostic: city_intercepts=False)
        t = time.time()
        ev_tr = tr.drop_duplicates(KEY)
        em = fit_emos_plus(ev_tr, ev_tr["label_f"].to_numpy(dtype="float64"), emos_cfg)
        out["p_emos_plus"] = predict_markets(em, te.drop_duplicates(KEY), te).to_numpy()
        diag["emos_s"] = round(time.time() - t, 2)

        # 2-5. LGBM residual, CatBoost residual, MLX dist net, Hurdle-BQN
        trm = tr[tr["p_market"].notna()]
        tem = te["p_market"].notna().to_numpy()
        for name, cls, kw in (
            ("lgbm_residual", LgbmResidual, gbm_cfg),
            ("catboost_residual", CatBoostResidual, gbm_cfg),
            ("mlx_dist_net", MlxDistNet, mlx_cfg),
            ("hurdle_bqn_raw", HurdleBqn, hurdle_cfg),
        ):
            t = time.time()
            mdl = cls(kw).fit(trm)
            p = np.full(len(te), np.nan)
            if tem.any():
                p[tem] = mdl.predict(te[tem])
            out[f"p_{name}"] = p
            diag[f"{name}_s"] = round(time.time() - t, 2)

        diag["total_s"] = round(time.time() - t0, 2)
        base_preds.append(out)
        block_diags.append(diag)
        log(f"[{arm_name}] block {idx:2d}/{len(all_blocks)} {W}..{W_end} | "
            f"tr<={cutoff} ({diag['train_stations']} stns, {diag['train_events']} ev) | "
            f"{diag['total_s']:.1f}s (elapsed {time.time() - t_arm0:.0f}s)")

    base = pd.concat(base_preds, ignore_index=True)
    meta_cols = ["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour", "p_market", "y"]
    oof = df[meta_cols].merge(base, on="snapshot_id", how="inner").reset_index(drop=True)

    # Causal online ACI on hurdle_bqn_raw with strict t - 3 purge
    aci = AciTemperature(aci_cfg)
    p_hb_cal = pd.Series(np.nan, index=oof.index)
    done_dates: set[dt.date] = set()
    aci_taus = []
    for W, W_end in all_blocks:
        cutoff = W - dt.timedelta(days=EMBARGO_DAYS)
        pending = sorted(d for d in oof.loc[p_hb_cal.notna(), "climate_date"].unique() if d <= cutoff and d not in done_dates)
        for d in pending:
            day = oof[(oof["climate_date"] == d) & p_hb_cal.notna()]
            if not day.empty:
                aci.update_day(str(d), p_hb_cal.loc[day.index].to_numpy(), event_codes(day), day["y"].to_numpy())
            done_dates.add(d)
        blk = oof[(oof["climate_date"] >= W) & (oof["climate_date"] <= W_end) & oof["p_hurdle_bqn_raw"].notna()]
        if not blk.empty:
            ok = blk.groupby(KEY)["p_hurdle_bqn_raw"].transform(lambda s: s.notna().all()).to_numpy(dtype=bool)
            b = blk[ok]
            if not b.empty:
                p_hb_cal.loc[b.index] = temper(b["p_hurdle_bqn_raw"].to_numpy(), event_codes(b), aci.tau)
        aci_taus.append({"block_start": W.isoformat(), "tau": round(float(aci.tau), 5)})
    oof["p_hurdle_bqn"] = p_hb_cal.to_numpy()

    # Causal rolling HybridStack on eval_blocks (train on OOF with climate_date <= W - 3 days)
    stack_cols = ["p_market"] + [f"p_{m}" for m in M3_BASE_NAMES]
    eval_blocks = [b for b in all_blocks if b[0] >= EVAL_START]
    stack_preds = []
    stack_diags = []
    for W, W_end in eval_blocks:
        cutoff = W - dt.timedelta(days=EMBARGO_DAYS)
        tr_s = oof[oof["climate_date"] <= cutoff]
        te_s = oof[(oof["climate_date"] >= W) & (oof["climate_date"] <= W_end)]
        assert tr_s["climate_date"].max() <= cutoff, f"Stack leakage in {arm_name} at {W}!"
        st = HybridStack(stack_cols, stack_cfg).fit(tr_s)
        p_st = st.predict(te_s)
        out_s = te_s[["snapshot_id"] + [f"p_{m}" for m in M3_BASE_NAMES]].copy()
        out_s["p_hybrid_stack"] = p_st
        stack_preds.append(out_s)
        w_dict = {str(int(h)): {c: round(float(w), 4) for c, w in zip(stack_cols, st.W[i])}
                  for i, h in enumerate(st.hours_)}
        stack_diags.append({
            "block_start": W.isoformat(), "train_max_date": tr_s["climate_date"].max().isoformat(),
            "train_events": int(st.n_events), "fitted": bool(st.fitted), "weights": w_dict,
        })

    res = pd.concat(stack_preds, ignore_index=True)
    rename_map = {c: f"{arm_name}_{c}" for c in res.columns if c != "snapshot_id"}
    res = res.rename(columns=rename_map)
    return res, {
        "arm": arm_name, "feature_set": feature_set, "total_secs": round(time.time() - t_arm0, 1),
        "n_blocks_total": len(all_blocks), "n_blocks_eval": len(eval_blocks),
        "blocks": block_diags, "aci_taus": aci_taus, "stack": stack_diags,
    }


def binary_ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    pc = np.clip(p, SCORE_CLIP, 1.0 - SCORE_CLIP)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def date_bootstrap_diff(
    diff: np.ndarray,
    weights: np.ndarray | None,
    dates: np.ndarray,
    n_boot: int = N_BOOT,
    block_len: int = 1,
    seed: int = BOOT_SEED,
) -> dict:
    """Date-clustered bootstrap (block_len=1) or circular date-block bootstrap (block_len>1)."""
    uniq_dates = np.sort(np.unique(dates))
    n_d = len(uniq_dates)
    if n_d == 0 or len(diff) == 0:
        return {"mean": None, "ci95": [None, None], "p_le_0": None, "n_dates": 0, "n_rows": 0}

    date_to_idx = {d: i for i, d in enumerate(uniq_dates)}
    d_idx = np.array([date_to_idx[d] for d in dates], dtype=np.int64)
    w = np.ones_like(diff, dtype="float64") if weights is None else weights.astype("float64")

    # Pre-aggregate numerator & denominator per calendar date for fast, exact ratio bootstrap
    num_d = np.bincount(d_idx, weights=w * diff, minlength=n_d)
    den_d = np.bincount(d_idx, weights=w, minlength=n_d)
    point = float(num_d.sum() / den_d.sum())

    rng = np.random.default_rng(seed)
    if block_len <= 1:
        idx = rng.integers(0, n_d, size=(n_boot, n_d))
    else:
        n_blk = int(np.ceil(n_d / block_len))
        starts = rng.integers(0, n_d, size=(n_boot, n_blk))
        offsets = np.arange(block_len)[None, None, :]
        idx = ((starts[:, :, None] + offsets) % n_d).reshape(n_boot, -1)[:, :n_d]

    boot_num = num_d[idx].sum(axis=1)
    boot_den = den_d[idx].sum(axis=1)
    boot_vals = boot_num / boot_den
    lo, hi = np.quantile(boot_vals, [0.025, 0.975])
    return {
        "mean": round(point, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "ci_entirely_below_zero": bool(hi < 0.0),
        "p_ge_0": round(float(np.mean(boot_vals >= 0.0)), 4),
        "n_dates": int(n_d),
        "n_rows": int(len(diff)),
    }


def score_slice(df_s: pd.DataFrame, model_cols: dict[str, str], ref_col: str = "p_temp") -> dict:
    """Compute Gate 2 metrics on a slice: 20-80c unweighted & q(1-q)-weighted dLL, plus full B1 dLL."""
    out: dict = {
        "n_rows": int(len(df_s)),
        "n_events": int(df_s[KEY].drop_duplicates().shape[0]),
        "n_dates": int(df_s["climate_date"].nunique()),
        "n_stations": int(df_s["station_id"].nunique()),
    }
    if df_s.empty:
        return out

    # 20-80c bracket slice
    m2080 = (df_s["p_market"] >= 0.20) & (df_s["p_market"] <= 0.80)
    s20 = df_s[m2080]
    y20 = s20["y"].to_numpy(dtype="float64")
    q20 = s20["p_market"].to_numpy(dtype="float64")
    w20 = q20 * (1.0 - q20)
    d20 = s20["climate_date"].to_numpy()
    ll_ref_20 = binary_ll(s20[ref_col].to_numpy(dtype="float64"), y20)
    ll_rawq_20 = binary_ll(q20, y20)

    # Full-distribution B1 (event-level multi-bracket cross-entropy: winning bracket only)
    win = df_s[df_s["y"] == 1.0]
    d_win = win["climate_date"].to_numpy()
    b1_ref = -np.log(np.clip(win[ref_col].to_numpy(dtype="float64"), SCORE_CLIP, 1.0))
    b1_rawq = -np.log(np.clip(win["p_market"].to_numpy(dtype="float64"), SCORE_CLIP, 1.0))

    out["n_rows_20_80"] = int(len(s20))
    out["ref_20_80_ll_unw"] = round(float(ll_ref_20.mean()), 6)
    out["ref_20_80_ll_w"] = round(float(np.sum(w20 * ll_ref_20) / np.sum(w20)), 6)
    out["ref_b1_ll"] = round(float(b1_ref.mean()), 6)

    models_out = {}
    for label, col in model_cols.items():
        ll_m_20 = binary_ll(s20[col].to_numpy(dtype="float64"), y20)
        b1_m = -np.log(np.clip(win[col].to_numpy(dtype="float64"), SCORE_CLIP, 1.0))

        models_out[label] = {
            "ll_20_80_unw": round(float(ll_m_20.mean()), 6),
            "ll_20_80_w": round(float(np.sum(w20 * ll_m_20) / np.sum(w20)), 6),
            "b1_ll": round(float(b1_m.mean()), 6),
            "dll_20_80_unw_vs_ptemp": date_bootstrap_diff(ll_m_20 - ll_ref_20, None, d20, block_len=1),
            "dll_20_80_unw_vs_ptemp_blk3": date_bootstrap_diff(ll_m_20 - ll_ref_20, None, d20, block_len=3),
            "dll_20_80_w_vs_ptemp": date_bootstrap_diff(ll_m_20 - ll_ref_20, w20, d20, block_len=1),
            "dll_20_80_w_vs_ptemp_blk3": date_bootstrap_diff(ll_m_20 - ll_ref_20, w20, d20, block_len=3),
            "dll_b1_vs_ptemp": date_bootstrap_diff(b1_m - b1_ref, None, d_win, block_len=1),
            "dll_20_80_unw_vs_rawq": date_bootstrap_diff(ll_m_20 - ll_rawq_20, None, d20, block_len=1),
            "dll_b1_vs_rawq": date_bootstrap_diff(b1_m - b1_rawq, None, d_win, block_len=1),
        }
    out["models"] = models_out

    # Pairwise deltas between sequential arms
    pairs = [
        ("arm2_minus_arm1", "arm2_p_hybrid_stack", "p_hybrid_stack"),
        ("arm3_minus_arm2", "arm3_p_hybrid_stack", "arm2_p_hybrid_stack"),
        ("arm3_minus_arm1", "arm3_p_hybrid_stack", "p_hybrid_stack"),
    ]
    pair_out = {}
    for pname, c_new, c_old in pairs:
        if c_new in s20.columns and c_old in s20.columns:
            d_20 = binary_ll(s20[c_new].to_numpy(dtype="float64"), y20) - binary_ll(s20[c_old].to_numpy(dtype="float64"), y20)
            d_b1 = (-np.log(np.clip(win[c_new].to_numpy(dtype="float64"), SCORE_CLIP, 1.0))
                    + np.log(np.clip(win[c_old].to_numpy(dtype="float64"), SCORE_CLIP, 1.0)))
            pair_out[pname] = {
                "dll_20_80_unw": date_bootstrap_diff(d_20, None, d20, block_len=1),
                "dll_20_80_unw_blk3": date_bootstrap_diff(d_20, None, d20, block_len=3),
                "dll_20_80_w": date_bootstrap_diff(d_20, w20, d20, block_len=1),
                "dll_b1": date_bootstrap_diff(d_b1, None, d_win, block_len=1),
            }
    out["pairwise_deltas"] = pair_out
    return out


def main() -> None:
    t_start = time.time()
    batt = check_ac_power()
    log(f"Power check passed: {batt.splitlines()[0]}")

    arm2_ev, arm3_ev = register_feature_sets()
    log(f"Feature sets registered: arm2={len(arm2_ev)} ev + 20 br (+26 mkt), arm3={len(arm3_ev)} ev + 20 br (+26 mkt)")

    df = load_unified_dataset()

    # Build aligned biweekly blocks: OOF_START..2026-08-20 (12 blocks) + 2026-08-21..2026-12-18 (9 blocks)
    pre_blocks = make_blocks(OOF_START, dt.date(2026, 8, 20), BLOCK_DAYS)
    eval_blocks = make_blocks(EVAL_START, EVAL_END, BLOCK_DAYS)
    all_blocks = pre_blocks + eval_blocks
    log(f"Blocks: {len(pre_blocks)} pre-OOF ({pre_blocks[0][0]}..{pre_blocks[-1][1]}) + "
        f"{len(eval_blocks)} eval ({eval_blocks[0][0]}..{eval_blocks[-1][1]}) = {len(all_blocks)} total")

    # Arm 0: Causal Null p_temp = softmax(tau_t * log q)
    log("=== Running Arm 0: Causal Null p_temp = softmax(tau_t * log q) ===")
    arm0_df, tau_log = fit_predict_arm0_null(df, eval_blocks)
    taus = [x["tau_global"] for x in tau_log]
    log(f"Arm 0 done: tau_t range [{min(taus):.4f}, {max(taus):.4f}], mean={np.mean(taus):.4f}")

    # Arm 2: Rolling 24-station retraining, NO physiography
    log("=== Running Arm 2: Rolling 24-station 5-head M3 stack (NO physiography, NO city dummies) ===")
    arm2_df, arm2_diag = run_rolling_arm(df, "gate2a_arm2", "arm2", all_blocks)

    # Arm 3: Exact Arm 2 + zero-shot continuous physiography
    log("=== Running Arm 3: Rolling 24-station 5-head M3 stack (+ continuous physiography, NO city dummies) ===")
    arm3_df, arm3_diag = run_rolling_arm(df, "gate2a_arm3", "arm3", all_blocks)

    # Assemble common intersection on late-2026 (2026-08-21 .. 2026-12-18)
    eval_base = df[(df["climate_date"] >= EVAL_START) & (df["climate_date"] <= EVAL_END)][
        ["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour",
         "p_market", "y", "p_hybrid_stack", "p_emos_plus", "p_lgbm_residual",
         "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn"]
    ].copy()
    M = eval_base.merge(arm0_df, on="snapshot_id", how="inner") \
                 .merge(arm2_df, on="snapshot_id", how="inner") \
                 .merge(arm3_df, on="snapshot_id", how="inner")

    req_cols = ["p_market", "p_temp", "p_temp_hour", "p_hybrid_stack", "arm2_p_hybrid_stack", "arm3_p_hybrid_stack", "y"]
    ok_row = M[req_cols].notna().all(axis=1)
    M = M[ok_row].copy()
    ok_ev = M.groupby(KEY)["y"].transform("sum") == 1.0
    M = M[ok_ev].reset_index(drop=True)
    log(f"Common evaluation intersection: {len(M):,} rows ({M[KEY].drop_duplicates().shape[0]:,} events), "
        f"{M['climate_date'].nunique()} dates, {M['station_id'].nunique()} stations")

    model_cols = {
        "raw_q": "p_market",
        "arm0_ptemp_hour": "p_temp_hour",
        "arm1_frozen_m3": "p_hybrid_stack",
        "arm2_rolling24_nophys": "arm2_p_hybrid_stack",
        "arm3_rolling24_phys": "arm3_p_hybrid_stack",
        # Individual base heads for diagnostic attribution
        "arm2_emos_plus": "arm2_p_emos_plus",
        "arm2_lgbm_residual": "arm2_p_lgbm_residual",
        "arm2_catboost_residual": "arm2_p_catboost_residual",
        "arm2_mlx_dist_net": "arm2_p_mlx_dist_net",
        "arm2_hurdle_bqn": "arm2_p_hurdle_bqn",
        "arm3_emos_plus": "arm3_p_emos_plus",
        "arm3_lgbm_residual": "arm3_p_lgbm_residual",
        "arm3_catboost_residual": "arm3_p_catboost_residual",
        "arm3_mlx_dist_net": "arm3_p_mlx_dist_net",
        "arm3_hurdle_bqn": "arm3_p_hurdle_bqn",
    }

    slices = {
        "all24": M,
        "L13": M[M["station_id"].isin(L13_STATIONS)],
        "dev5": M[M["station_id"].isin(DEV5_STATIONS)],
        "new6": M[M["station_id"].isin(NEW6_STATIONS)],
        "hour_06": M[M["local_hour"] == 6],
        "hour_10": M[M["local_hour"] == 10],
        "hour_14": M[M["local_hour"] == 14],
        "hour_17": M[M["local_hour"] == 17],
    }

    log("=== Scoring all slices with 2,000 date-clustered & block-3 bootstrap resamples ===")
    scored = {}
    for sname, sdf in slices.items():
        scored[sname] = score_slice(sdf, model_cols, ref_col="p_temp")

    # Summary print to stdout
    for sname in ("L13", "all24", "dev5", "new6", "hour_06", "hour_10", "hour_14", "hour_17"):
        sc = scored[sname]
        log(f"\n--- SLICE {sname} (rows={sc['n_rows']}, 20-80c={sc['n_rows_20_80']}, dates={sc['n_dates']}, stns={sc['n_stations']}) ---")
        for m in ("raw_q", "arm1_frozen_m3", "arm2_rolling24_nophys", "arm3_rolling24_phys"):
            r = sc["models"][m]
            u = r["dll_20_80_unw_vs_ptemp"]
            w = r["dll_20_80_w_vs_ptemp"]
            b = r["dll_b1_vs_ptemp"]
            log(f"  {m:23s} | 20-80 unw dLL={u['mean']:+.6f} [{u['ci95'][0]:+.6f}, {u['ci95'][1]:+.6f}] "
                f"| w dLL={w['mean']:+.6f} [{w['ci95'][0]:+.6f}, {w['ci95'][1]:+.6f}] "
                f"| B1 dLL={b['mean']:+.6f} [{b['ci95'][0]:+.6f}, {b['ci95'][1]:+.6f}]")
        p32 = sc["pairwise_deltas"]["arm3_minus_arm2"]["dll_20_80_unw"]
        p21 = sc["pairwise_deltas"]["arm2_minus_arm1"]["dll_20_80_unw"]
        log(f"  Delta(Arm2 - Arm1) 20-80 unw = {p21['mean']:+.6f} [{p21['ci95'][0]:+.6f}, {p21['ci95'][1]:+.6f}]")
        log(f"  Delta(Arm3 - Arm2) 20-80 unw = {p32['mean']:+.6f} [{p32['ci95'][0]:+.6f}, {p32['ci95'][1]:+.6f}]")

    result = {
        "evaluation_type": "pre_dec18_development_falsification_read_NOT_locked_holdout",
        "capital_risked_usd": 0.0,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_runtime_secs": round(time.time() - t_start, 1),
        "config": {
            "embargo_days": EMBARGO_DAYS,
            "oof_start": OOF_START.isoformat(),
            "eval_start": EVAL_START.isoformat(),
            "eval_end": EVAL_END.isoformat(),
            "block_days": BLOCK_DAYS,
            "score_clip": SCORE_CLIP,
            "n_boot": N_BOOT,
            "m3_heads": list(M3_BASE_NAMES),
            "arm2_event_features": arm2_ev,
            "arm3_added_physio_features": PHYSIO_ALL,
            "dropped_city_features": AGN_DROP,
            "station_groups": {"L13": L13_STATIONS, "dev5": DEV5_STATIONS, "new6": NEW6_STATIONS},
        },
        "arm0_tau_log": tau_log,
        "arm2_diag": arm2_diag,
        "arm3_diag": arm3_diag,
        "slices": scored,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    log(f"\nWrote results to {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes) in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
