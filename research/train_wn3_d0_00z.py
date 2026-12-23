#!/usr/bin/env python3
"""Full-Year Native Rolling Training & Ablation for Same-Day d0 00Z WeatherNext 3.

Trains two native rolling 5-head (h5_stack) + 2-head (h2_eqlog_mkt) arms across all 21 blocks
(2026-03-06..2026-12-18) with strict t-3d embargo and causal ACI + HybridStack:
  - Arm C (d0_00z_native): Exact step2b_arm2_wn3 feature set populated with d0 00Z WN3 forecasts.
  - Arm D (d0_00z_rev):    d0 00Z WN3 features + 3 compact causal revision features vs d-1 17Z:
                           (wn3_rev_mean, wn3_rev_spread, wn3_rev_prob).

Reuses Base and d-1 17Z OOF predictions from data/step2b_full_year_preds.parquet (asserting
exact snapshot_id row alignment).

Scores all 4 arms (Base, d-1 17Z, d0_00z_native, d0_00z_rev) on Full Year and Fall/Winter:
  1. Standalone accuracy (00Z vs d-1 17Z vs NOAA NBM/HRRR).
  2. Fall/Winter 10h check: 00Z-only native vs 06Z/00Z-mix zero-shot (eval_wn3_d0_fall_preds).
  3. 20-80c dLL & B1 dLL (all, L13, 06h, 10h, 06h+10h, 14h, 17h) with d1 & blk3 95% CIs.
  4. Real-book taker economics (1-lot deduped per market_ticker) across ev>0, edge>=5c, edge>=10c
     for 06h, 10h, 06h+10h, L13 (06h+10h), and all + per-city positive count (X/24).
  5. Slippage stress test (+1c, +2c, +3c + exact break-even) on 06h, 10h, 06h+10h (>=5c, >=10c).
  6. L2 book-walk capacity projection joined against data/sim_l2_book_walk.json.

Read-only against src/ and live daemons; writes only:
  - data/train_wn3_d0_00z_preds.parquet
  - data/train_wn3_d0_00z.json
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

THREADS = int(os.environ.get("STEP2B_THREADS", "2"))
os.environ["OMP_NUM_THREADS"] = str(THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS)
os.environ["MKL_NUM_THREADS"] = str(THREADS)

import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import gate2a_dev_ablation as G  # noqa: E402
import step2b_wn3_ablation as S2B  # noqa: E402
import step2b_full_year_econ as E  # noqa: E402

from sports.features.store import FEATURE_SETS  # noqa: E402

KEY = G.KEY
HEADS5 = E.HEADS5
FALL_START = dt.date(2026, 9, 17)
SPRING_END = dt.date(2026, 9, 16)
LATE_START = dt.date(2026, 8, 21)
EVAL_END = dt.date(2026, 12, 18)

WN3_00Z_PATH = REPO / "data" / "wn3_24stn_d0_00z.parquet"
WN3_D1_PATH = REPO / "data" / "wn3_24stn_d1.parquet"
BASE_PREDS_PATH = REPO / "data" / "step2b_full_year_preds.parquet"
FALL_PREDS_PATH = REPO / "data" / "eval_wn3_d0_fall_preds.parquet"
SIM_L2_PATH = REPO / "data" / "sim_l2_book_walk.json"

OUT_PREDS = REPO / "data" / "train_wn3_d0_00z_preds.parquet"
OUT_JSON = REPO / "data" / "train_wn3_d0_00z.json"

log = G.log

REV_EVENT_COLS = ["wn3_rev_mean", "wn3_rev_spread"]
REV_BRACKET_COLS = ["wn3_rev_prob"]


def register_rev_feature_set() -> None:
    base_fs = FEATURE_SETS["step2b_arm2_wn3"]
    FEATURE_SETS["step2b_arm2_wn3_rev"] = {
        "event": list(base_fs["event"]) + REV_EVENT_COLS,
        "bracket": list(base_fs["bracket"]) + REV_BRACKET_COLS,
    }
    log(
        f"Registered step2b_arm2_wn3_rev: event={len(FEATURE_SETS['step2b_arm2_wn3_rev']['event'])}, "
        f"bracket={len(FEATURE_SETS['step2b_arm2_wn3_rev']['bracket'])}"
    )


def gaussian_bracket_prob(
    mu: np.ndarray,
    spread_p90_p10: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    stype: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    sd = np.clip(spread_p90_p10 / 2.563103, 0.75, 15.0)
    mid = np.where(stype == "between", 0.5 * (lo + hi), np.where(stype == "greater", lo + 0.5, hi - 0.5))
    b_rel = (mid - mu) / sd
    p = np.full(len(mu), np.nan, dtype="float64")
    m_bet = stype == "between"
    m_gt = stype == "greater"
    m_lt = stype == "less"
    p[m_bet] = S2B.norm_cdf((hi[m_bet] + 0.5 - mu[m_bet]) / sd[m_bet]) - S2B.norm_cdf(
        (lo[m_bet] - 0.5 - mu[m_bet]) / sd[m_bet]
    )
    p[m_gt] = 1.0 - S2B.norm_cdf((lo[m_gt] + 0.5 - mu[m_gt]) / sd[m_gt])
    p[m_lt] = S2B.norm_cdf((hi[m_lt] - 0.5 - mu[m_lt]) / sd[m_lt])
    return b_rel, np.clip(p, 1e-4, 1.0 - 1e-4)


def load_unified_with_d0_00z_and_rev() -> tuple[pd.DataFrame, dict]:
    """Load unified 24-station dataset with d0 00Z WN3 features + d-1 17Z revision deltas."""
    # Reuse exact unified store loader from S2B, then drop d-1 WN3 cols before merging d0 00Z + d-1 rev
    df_d1 = S2B.load_unified_with_wn3()
    drop_wn3 = [c for c in df_d1.columns if c.startswith("wn3_") or c in ("b_rel_wn3", "b_p_wn3", "b_p_wn3_minus_mkt")]
    df = df_d1.drop(columns=drop_wn3).copy()

    # Filter strictly <= 2026-12-18 (locked holdout guard)
    df = df[df["climate_date"] <= EVAL_END].copy()

    # Merge d0 00Z
    w00 = pd.read_parquet(WN3_00Z_PATH)
    w00["climate_date"] = pd.to_datetime(w00["climate_date"]).dt.date
    w00["wn3_init_time_utc"] = pd.to_datetime(w00["wn3_init_time_utc"], utc=True)
    w00["wn3_available_utc"] = pd.to_datetime(w00["wn3_available_utc"], utc=True)
    df = df.merge(w00, on=["station_id", "climate_date"], how="left")

    matched00 = df["wn3_init_time_utc"].notna()
    lag00_init_h = (df.loc[matched00, "as_of_ts_utc"] - df.loc[matched00, "wn3_init_time_utc"]).dt.total_seconds() / 3600.0
    lag00_avail_h = (df.loc[matched00, "as_of_ts_utc"] - df.loc[matched00, "wn3_available_utc"]).dt.total_seconds() / 3600.0
    min_init_lag = float(lag00_init_h.min())
    min_avail_lag = float(lag00_avail_h.min())
    assert min_init_lag >= 8.5, f"CAUSAL VIOLATION: min(as_of - 00Z init) = {min_init_lag:.3f}h < 8.5h"
    log(
        f"d0 00Z causal check PASSED: matched={int(matched00.sum()):,}/{len(df):,}, "
        f"min_lag_from_init=+{min_init_lag:.2f}h, min_lag_from_avail=+{min_avail_lag:.2f}h"
    )

    # Merge d-1 17Z for revision deltas
    wd1 = pd.read_parquet(WN3_D1_PATH)[
        ["station_id", "climate_date", "wn3_available_utc", "wn3_tmax_mean_f", "wn3_tmax_spread_f"]
    ].rename(
        columns={
            "wn3_available_utc": "wn3_available_utc_d1",
            "wn3_tmax_mean_f": "wn3_tmax_mean_f_d1",
            "wn3_tmax_spread_f": "wn3_tmax_spread_f_d1",
        }
    )
    wd1["climate_date"] = pd.to_datetime(wd1["climate_date"]).dt.date
    wd1["wn3_available_utc_d1"] = pd.to_datetime(wd1["wn3_available_utc_d1"], utc=True)
    df = df.merge(wd1, on=["station_id", "climate_date"], how="left")
    matched_d1 = df["wn3_available_utc_d1"].notna()
    assert (df.loc[matched_d1, "wn3_available_utc_d1"] <= df.loc[matched_d1, "as_of_ts_utc"]).all(), "d-1 causal violation!"

    # Derived d0 00Z event & bracket features (exact step2b_wn3_ablation formulas)
    df["wn3_minus_nbm"] = df["wn3_tmax_mean_f"] - df["nbm_tmax_f"]
    df["wn3_minus_hrrr"] = df["wn3_tmax_mean_f"] - df["hrrr_day_max_f"]
    df["wn3_minus_temp_now"] = df["wn3_tmax_mean_f"] - df["temp_now_f"]
    df["wn3_spread_ratio_nbm"] = df["wn3_tmax_spread_f"] / (2.563103 * df["nbm_sd_f"].clip(lower=0.5))

    lo = df["floor_strike"].to_numpy(dtype="float64")
    hi = df["cap_strike"].to_numpy(dtype="float64")
    stype = df["strike_type"].astype(str).to_numpy()

    b_rel_00, b_p_00 = gaussian_bracket_prob(
        df["wn3_tmax_mean_f"].to_numpy(dtype="float64"),
        df["wn3_tmax_spread_f"].to_numpy(dtype="float64"),
        lo, hi, stype,
    )
    df["b_rel_wn3"] = b_rel_00
    df["b_p_wn3"] = b_p_00
    df["b_p_wn3_minus_mkt"] = df["b_p_wn3"] - df["p_market"]

    # Compact causal revision features (d0 00Z minus d-1 17Z)
    _, b_p_d1 = gaussian_bracket_prob(
        df["wn3_tmax_mean_f_d1"].to_numpy(dtype="float64"),
        df["wn3_tmax_spread_f_d1"].to_numpy(dtype="float64"),
        lo, hi, stype,
    )
    df["wn3_rev_mean"] = df["wn3_tmax_mean_f"] - df["wn3_tmax_mean_f_d1"]
    df["wn3_rev_spread"] = df["wn3_tmax_spread_f"] - df["wn3_tmax_spread_f_d1"]
    df["wn3_rev_prob"] = df["b_p_wn3"] - b_p_d1

    df["group"] = df["station_id"].map(E.group_label)
    df = df.sort_values(
        ["climate_date", "station_id", "event_ticker", "as_of_ts", "snapshot_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    audit = {
        "n_rows": int(len(df)),
        "matched_00z": int(matched00.sum()),
        "matched_d1": int(matched_d1.sum()),
        "min_lag_from_00z_init_h": round(min_init_lag, 3),
        "min_lag_from_00z_avail_h": round(min_avail_lag, 3),
        "min_lag_by_hour_h": {
            int(hr): round(float(lag00_init_h[df.loc[matched00, "local_hour"] == hr].min()), 3)
            for hr in sorted(df["local_hour"].unique())
        },
    }
    return df, audit


def compute_standalone_00z_vs_d1(df: pd.DataFrame) -> dict:
    ev = df.drop_duplicates(subset=["station_id", "climate_date", "local_hour"]).copy()
    ev = ev[ev["wn3_tmax_mean_f"].notna() & ev["wn3_tmax_mean_f_d1"].notna() & ev["label_f"].notna()]

    def stats(sub: pd.DataFrame) -> dict:
        out = {}
        for name, col in [
            ("wn3_d0_00z", "wn3_tmax_mean_f"),
            ("wn3_d1_17z", "wn3_tmax_mean_f_d1"),
            ("nbm", "nbm_tmax_f"),
            ("hrrr", "hrrr_day_max_f"),
        ]:
            ok = sub[col].notna()
            if int(ok.sum()) == 0:
                continue
            err = (sub.loc[ok, col] - sub.loc[ok, "label_f"]).to_numpy(dtype="float64")
            out[name] = {
                "n": int(ok.sum()),
                "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
                "mae": round(float(np.mean(np.abs(err))), 4),
                "bias": round(float(np.mean(err)), 4),
            }
        # Revision correlation with settled error of d-1
        rev = (sub["wn3_tmax_mean_f"] - sub["wn3_tmax_mean_f_d1"]).to_numpy(dtype="float64")
        err_d1 = (sub["label_f"] - sub["wn3_tmax_mean_f_d1"]).to_numpy(dtype="float64")
        if len(sub) >= 30 and np.std(rev) > 1e-9:
            out["rev_corr_with_d1_err"] = round(float(np.corrcoef(rev, err_d1)[0, 1]), 4)
            out["rev_sd_f"] = round(float(np.std(rev)), 4)
        return out

    res = {}
    for wname, d0, d1 in [
        ("full_2026_06h", dt.date(2026, 1, 2), EVAL_END),
        ("spring_summer_06h", G.OOF_START, SPRING_END),
        ("fall_winter_06h", FALL_START, EVAL_END),
        ("late_24stn_06h", LATE_START, EVAL_END),
    ]:
        sub = ev[(ev["climate_date"] >= d0) & (ev["climate_date"] <= d1) & (ev["local_hour"] == 6)]
        res[wname] = {
            "all": stats(sub),
            "L13": stats(sub[sub["station_id"].isin(G.L13_STATIONS)]),
        }
    return res


def score_slices(df: pd.DataFrame, col_a: str, col_b: str) -> dict:
    """Score col_b vs col_a across all, L13, 06h, 10h, 06h+10h, 14h, 17h."""
    slices = {
        "all": df,
        "L13": df[df["group"] == "L13"],
        "06h": df[df["local_hour"] == 6],
        "10h": df[df["local_hour"] == 10],
        "06h_10h": df[df["local_hour"].isin([6, 10])],
        "14h": df[df["local_hour"] == 14],
        "17h": df[df["local_hour"] == 17],
    }
    return {k: E.score_pair(v, col_a, col_b) for k, v in slices.items()}


def summarize_arm_econ(t_raw: pd.DataFrame) -> dict:
    s = E.summarize_book_trades(t_raw, dedupe=True)
    if s.get("n_trades", 0) == 0:
        return s
    t = E.dedupe_first_contract(t_raw)
    by_city = {}
    n_pos = 0
    for stn, g in t.groupby("station_id"):
        pnl_c = float(g["pnl"].mean() * 100.0)
        tot = float(g["pnl"].sum())
        if tot > 0:
            n_pos += 1
        by_city[str(stn)] = {
            "n_trades": int(len(g)),
            "mean_pnl_c": round(pnl_c, 2),
            "total_pnl_usd": round(tot, 2),
        }
    s["n_cities_active"] = int(len(by_city))
    s["n_cities_pos"] = int(n_pos)
    s["by_city"] = by_city
    return s


def eval_4arm_econ(M: pd.DataFrame, arm_cols: dict[str, str]) -> dict:
    """Evaluate real-book taker economics for all 4 arms across windows, slices, and rules."""
    rules = {
        "ev_gt_0": lambda t: t["model_ev"] > 0.0,
        "edge_ge_5c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.05),
        "edge_ge_10c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.10),
    }
    windows = {
        "full_year": M,
        "fall_winter": M[M["climate_date"] >= FALL_START],
    }
    out = {}
    for wname, wdf in windows.items():
        out[wname] = {}
        # Prebuild book trades per arm
        trades_by_arm = {arm: E.build_book_trades(wdf, col) for arm, col in arm_cols.items()}
        slice_fns = {
            "06h": lambda t: t["local_hour"] == 6,
            "10h": lambda t: t["local_hour"] == 10,
            "06h_10h": lambda t: t["local_hour"].isin([6, 10]),
            "L13_06h_10h": lambda t: (t["group"] == "L13") & (t["local_hour"].isin([6, 10])),
            "all": lambda t: np.ones(len(t), dtype=bool),
        }
        for sname, sfn in slice_fns.items():
            out[wname][sname] = {}
            for rname, rfn in rules.items():
                out[wname][sname][rname] = {}
                for arm, t_all in trades_by_arm.items():
                    sub = t_all[sfn(t_all) & rfn(t_all)]
                    out[wname][sname][rname][arm] = summarize_arm_econ(sub)
    return out


def slippage_stress_suite(M: pd.DataFrame, col: str) -> dict:
    """Slippage stress (+0, +1, +2, +3c + exact break-even) on 06h, 10h, 06h+10h (>=5c, >=10c)."""
    out = {}
    for wname, wdf in [("full_year", M), ("fall_winter", M[M["climate_date"] >= FALL_START])]:
        out[wname] = {}
        t_all = E.build_book_trades(wdf, col)
        for sname, sfn in [
            ("06h", lambda t: t["local_hour"] == 6),
            ("10h", lambda t: t["local_hour"] == 10),
            ("06h_10h", lambda t: t["local_hour"].isin([6, 10])),
        ]:
            out[wname][sname] = {}
            for rname, rfn in [
                ("edge_ge_5c", lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.05)),
                ("edge_ge_10c", lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.10)),
            ]:
                t = E.dedupe_first_contract(t_all[sfn(t_all) & rfn(t_all)])
                if t.empty:
                    out[wname][sname][rname] = {"n_trades": 0}
                    continue
                d = t["climate_date"].to_numpy()
                base_pnl = t["pnl"].to_numpy(dtype="float64") * 100.0
                px = t["price"].to_numpy(dtype="float64")
                win = (t["pnl"] + t["price"] + t["fee"]).to_numpy(dtype="float64")
                levels = {}
                for slip_c in (0.0, 1.0, 2.0, 3.0):
                    # Exact: price increases by slip_c/100 (capped at 0.99), fee recomputed at new price
                    new_px = np.minimum(px + slip_c / 100.0, 0.99)
                    new_fee = E.kalshi_taker_fee(new_px)
                    net_c = (win - new_px - new_fee) * 100.0
                    # Also simple linear shift (base_pnl - slip_c) for direct comparison
                    lin_c = base_pnl - slip_c
                    levels[f"+{int(slip_c)}c"] = {
                        "linear_d1": E.boot_mean(lin_c, d, block_len=1),
                        "linear_blk3": E.boot_mean(lin_c, d, block_len=3),
                        "exact_fee_adj_mean_c": round(float(net_c.mean()), 3),
                        "exact_fee_adj_total_usd": round(float(net_c.sum() / 100.0), 2),
                    }
                out[wname][sname][rname] = {
                    "n_trades": int(len(t)),
                    "n_dates": int(t["climate_date"].nunique()),
                    "breakeven_slip_c": round(float(base_pnl.mean()), 3),
                    "levels": levels,
                }
    return out


def l2_capacity_projection(M: pd.DataFrame, col: str, sim_l2: dict) -> dict:
    """Project L2 book-walk capacity using exact city/hour curves from data/sim_l2_book_walk.json."""
    bw = sim_l2["book_walk"]
    KNOTS = np.array([1, 5, 15, 30, 50, 100, 200], dtype="float64")
    GRID = np.arange(1, 201, dtype="float64")
    SHOW = [1, 5, 15, 30, 50, 100, 150, 200]

    def get_curve(stn: str, hr: int, grp: str) -> tuple[np.ndarray, np.ndarray, str]:
        candidates = [
            (f"city_{stn}_{hr:02d}h", "city_hour"),
            (f"city_{stn}", "city"),
            (f"{grp}_{hr:02d}h", "cohort_hour"),
            (f"{hr:02d}h", "hour"),
        ]
        for key, lvl in candidates:
            if key in bw and bw[key].get("n_book_sides", 0) > 0:
                sz = bw[key]["sizes"]
                fill_k = [1.0] + [float(sz[str(int(k))]["mean_fill_frac"]) for k in KNOTS[1:]]
                slip_k = [0.0] + [float(sz[str(int(k))]["slip_c_vwap_weighted_all"]) / 100.0 for k in KNOTS[1:]]
                fill_g = np.interp(GRID, KNOTS, fill_k)
                slip_g = np.interp(GRID, KNOTS, slip_k)
                return fill_g, slip_g, lvl
        raise KeyError(f"No curve for {stn} {hr} {grp}")

    out = {}
    for wname, wdf in [("fall_winter", M[M["climate_date"] >= FALL_START]), ("full_year", M)]:
        nd = int(wdf["climate_date"].nunique())
        t_all = E.build_book_trades(wdf, col)
        for sname, sfn in [
            ("06h", lambda t: t["local_hour"] == 6),
            ("10h", lambda t: t["local_hour"] == 10),
            ("06h_10h", lambda t: t["local_hour"].isin([6, 10])),
        ]:
            for rname, rfn in [
                ("edge_ge_5c", lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.05)),
                ("edge_ge_10c", lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.10)),
            ]:
                t = E.dedupe_first_contract(t_all[sfn(t_all) & rfn(t_all)])
                key = f"{wname}_{sname}_{rname}"
                if t.empty:
                    out[key] = {"n_signals": 0}
                    continue

                prof_g = np.zeros(len(GRID), dtype="float64")
                contr_g = np.zeros(len(GRID), dtype="float64")
                stake_g = np.zeros(len(GRID), dtype="float64")
                slip_num_g = np.zeros(len(GRID), dtype="float64")
                lut_counts: dict[str, int] = {}

                for row in t.itertuples(index=False):
                    fill_g, slip_g, lvl = get_curve(str(row.station_id), int(row.local_hour), str(row.group))
                    lut_counts[lvl] = lut_counts.get(lvl, 0) + 1
                    filled = GRID * fill_g
                    eff_px = np.minimum(float(row.price) + slip_g, 0.99)
                    extra_fee = E.kalshi_taker_fee(eff_px) - float(row.fee)
                    net_per_ct = float(row.pnl) - slip_g - extra_fee
                    prof_g += filled * net_per_ct
                    contr_g += filled
                    stake_g += filled * (eff_px + E.kalshi_taker_fee(eff_px))
                    slip_num_g += filled * slip_g

                prof_day = prof_g / nd
                contr_day = contr_g / nd
                stake_day = stake_g / nd
                avg_slip_c = np.where(contr_g > 0, (slip_num_g / contr_g) * 100.0, 0.0)

                j_opt = int(np.argmax(prof_day))
                out[key] = {
                    "n_signals": int(len(t)),
                    "n_dates": nd,
                    "signals_per_day": round(len(t) / nd, 2),
                    "mean_1lot_pnl_c": round(float(t["pnl"].mean() * 100.0), 2),
                    "lookup_levels": lut_counts,
                    "opt_N_per_signal": int(GRID[j_opt]),
                    "opt_profit_usd_per_day": round(float(prof_day[j_opt]), 2),
                    "opt_annualized_365d_usd": round(float(prof_day[j_opt] * 365.0), 2),
                    "opt_contracts_per_day": round(float(contr_day[j_opt]), 1),
                    "opt_stake_usd_per_day": round(float(stake_day[j_opt]), 2),
                    "opt_avg_walk_slip_c": round(float(avg_slip_c[j_opt]), 2),
                    "curve": {
                        str(N): {
                            "profit_usd_per_day": round(float(prof_day[N - 1]), 2),
                            "annualized_365d_usd": round(float(prof_day[N - 1] * 365.0), 2),
                            "contracts_per_day": round(float(contr_day[N - 1]), 1),
                            "stake_usd_per_day": round(float(stake_day[N - 1]), 2),
                            "avg_walk_slip_c": round(float(avg_slip_c[N - 1]), 2),
                        }
                        for N in SHOW
                    },
                }
    return out


def main() -> None:
    t_start = time.time()
    log(f"Starting Full-Year Native d0 00Z + Revision Training & Ablation (THREADS={THREADS})")
    G.register_feature_sets()
    S2B.register_feature_sets()
    register_rev_feature_set()

    df, audit = load_unified_with_d0_00z_and_rev()
    standalone = compute_standalone_00z_vs_d1(df)
    log("Standalone 00Z vs d-1 17Z accuracy computed")

    pre_blocks = G.make_blocks(G.OOF_START, dt.date(2026, 8, 20), G.BLOCK_DAYS)
    eval_blocks = G.make_blocks(G.EVAL_START, G.EVAL_END, G.BLOCK_DAYS)
    all_blocks = pre_blocks + eval_blocks
    assert len(all_blocks) == 21, f"Expected 21 blocks, got {len(all_blocks)}"

    stage = os.environ.get("TRAIN_STAGE", "all")
    if OUT_PREDS.exists() and stage == "score":
        M = pd.read_parquet(OUT_PREDS)
        M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
        timing = {"reused_preds": True}
    else:
        base_preds = pd.read_parquet(BASE_PREDS_PATH)
        base_preds["climate_date"] = pd.to_datetime(base_preds["climate_date"]).dt.date
        log(f"Loaded Base & d-1 17Z OOF preds: {len(base_preds):,} rows")

        # Arm C: d0_00z_native (fit EMOS+ once to verify parity & reuse for Arm D)
        oof_c, t_c = E.rolling_5heads(df, all_blocks, "step2b_arm2_wn3", "d0_00z_native")
        comb_c = E.build_combinations(oof_c, all_blocks, "d0_00z")

        # Arm D: d0_00z_rev (reuses EMOS+ from Arm C)
        oof_d, t_d = E.rolling_5heads(df, all_blocks, "step2b_arm2_wn3_rev", "d0_00z_rev", reuse_emos=oof_c)
        comb_d = E.build_combinations(oof_d, all_blocks, "d0_rev")

        hc = oof_c[["snapshot_id", "p_emos_plus", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn"]].rename(
            columns={f"p_{h}": f"d0_00z_p_{h}" for h in HEADS5}
        )
        hd = oof_d[["snapshot_id", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn"]].rename(
            columns={f"p_{h}": f"d0_rev_p_{h}" for h in HEADS5 if h != "emos_plus"}
        )

        M = (
            base_preds
            .merge(hc, on="snapshot_id", how="inner")
            .merge(comb_c, on="snapshot_id", how="inner")
            .merge(hd, on="snapshot_id", how="inner")
            .merge(comb_d, on="snapshot_id", how="inner")
        )
        assert len(M) == len(base_preds), f"Row alignment mismatch: {len(M)} vs {len(base_preds)}"
        emos_diff = float(np.max(np.abs(M["d0_00z_p_emos_plus"] - M["base_p_emos_plus"])))
        log(f"Row alignment PASSED ({len(M):,} rows exact), max|EMOS+ diff|={emos_diff:.2e}")
        assert emos_diff < 1e-8, f"EMOS+ mismatch: {emos_diff}"

        M.to_parquet(OUT_PREDS, index=False)
        log(f"Saved {OUT_PREDS} ({len(M):,} rows, {len(M.columns)} cols)")
        timing = {
            "d0_00z_native_wall_s": t_c["wall_s"],
            "d0_00z_rev_wall_s": t_d["wall_s"],
            "threads": THREADS,
            "emos_max_diff": emos_diff,
        }

    # --- Fall/Winter 10h check: 00Z-only native vs 06Z/00Z-mix zero-shot ---
    fall_10h_check = {}
    if FALL_PREDS_PATH.exists():
        fp = pd.read_parquet(FALL_PREDS_PATH)[
            ["snapshot_id", "wn3_chosen_cycle", "d0_h5_stack", "d0_h2_eqlog_mkt"]
        ].rename(columns={"d0_h5_stack": "mix_zs_h5_stack", "d0_h2_eqlog_mkt": "mix_zs_h2_eqlog_mkt"})
        m10 = M[(M["climate_date"] >= FALL_START) & (M["local_hour"] == 10)].merge(fp, on="snapshot_id", how="inner")
        fall_10h_check = {
            "n_rows": int(len(m10)),
            "h5_00z_native_vs_mix_zs": E.score_pair(m10, "mix_zs_h5_stack", "d0_00z_h5_stack"),
            "h5_00z_rev_vs_mix_zs": E.score_pair(m10, "mix_zs_h5_stack", "d0_rev_h5_stack"),
            "h5_00z_native_vs_d1": E.score_pair(m10, "wn3_h5_stack", "d0_00z_h5_stack"),
            "h5_mix_zs_vs_d1": E.score_pair(m10, "wn3_h5_stack", "mix_zs_h5_stack"),
            "econ_h5_ge5c": {
                "mix_zs": summarize_arm_econ(
                    E.build_book_trades(m10, "mix_zs_h5_stack").query("model_ev > 0 and abs_edge >= 0.05")
                ),
                "d0_00z_native": summarize_arm_econ(
                    E.build_book_trades(m10, "d0_00z_h5_stack").query("model_ev > 0 and abs_edge >= 0.05")
                ),
                "d0_00z_rev": summarize_arm_econ(
                    E.build_book_trades(m10, "d0_rev_h5_stack").query("model_ev > 0 and abs_edge >= 0.05")
                ),
            },
        }
        log("Completed Fall/Winter 10h 00Z-only native vs 06Z/00Z-mix zero-shot check")

    # --- Log-loss ablation across all 4 arms (Full Year & Fall/Winter) ---
    ablation = {}
    for mlabel, cols in [
        ("h5_stack", {
            "base": "base_h5_stack",
            "d1_17z": "wn3_h5_stack",
            "d0_00z_native": "d0_00z_h5_stack",
            "d0_00z_rev": "d0_rev_h5_stack",
        }),
        ("h2_eqlog_mkt", {
            "base": "base_h2_eqlog_mkt",
            "d1_17z": "wn3_h2_eqlog_mkt",
            "d0_00z_native": "d0_00z_h2_eqlog_mkt",
            "d0_00z_rev": "d0_rev_h2_eqlog_mkt",
        }),
    ]:
        ablation[mlabel] = {}
        for wname, wdf in [("full_year", M), ("fall_winter", M[M["climate_date"] >= FALL_START])]:
            ablation[mlabel][wname] = {
                "d1_17z_vs_base": score_slices(wdf, cols["base"], cols["d1_17z"]),
                "d0_00z_native_vs_base": score_slices(wdf, cols["base"], cols["d0_00z_native"]),
                "d0_00z_native_vs_d1": score_slices(wdf, cols["d1_17z"], cols["d0_00z_native"]),
                "d0_00z_rev_vs_base": score_slices(wdf, cols["base"], cols["d0_00z_rev"]),
                "d0_00z_rev_vs_d1": score_slices(wdf, cols["d1_17z"], cols["d0_00z_rev"]),
                "d0_00z_rev_vs_native": score_slices(wdf, cols["d0_00z_native"], cols["d0_00z_rev"]),
            }
        log(f"Scored log-loss ablation for {mlabel}")

    # --- 4-arm Real-book taker economics ---
    econ = {
        "h5_stack": eval_4arm_econ(M, {
            "base": "base_h5_stack",
            "d1_17z": "wn3_h5_stack",
            "d0_00z_native": "d0_00z_h5_stack",
            "d0_00z_rev": "d0_rev_h5_stack",
        }),
        "h2_eqlog_mkt": eval_4arm_econ(M, {
            "base": "base_h2_eqlog_mkt",
            "d1_17z": "wn3_h2_eqlog_mkt",
            "d0_00z_native": "d0_00z_h2_eqlog_mkt",
            "d0_00z_rev": "d0_rev_h2_eqlog_mkt",
        }),
    }
    log("Scored 4-arm real-book economics")

    # --- Slippage stress test (both d0_00z_native and d0_00z_rev h5_stack) ---
    slippage_stress = {
        "d0_00z_native_h5": slippage_stress_suite(M, "d0_00z_h5_stack"),
        "d0_00z_rev_h5": slippage_stress_suite(M, "d0_rev_h5_stack"),
        "d1_17z_h5": slippage_stress_suite(M, "wn3_h5_stack"),
    }
    log("Scored slippage stress tests")

    # --- L2 Book-Walk Capacity Projection ---
    sim_l2 = json.loads(SIM_L2_PATH.read_text())
    l2_capacity = {
        "d1_17z_h5_check": l2_capacity_projection(M, "wn3_h5_stack", sim_l2),
        "d0_00z_native_h5": l2_capacity_projection(M, "d0_00z_h5_stack", sim_l2),
        "d0_00z_rev_h5": l2_capacity_projection(M, "d0_rev_h5_stack", sim_l2),
    }
    log("Scored L2 book-walk capacity projections")

    results = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "eval_window": {
            "start": str(M["climate_date"].min()),
            "end": str(M["climate_date"].max()),
            "n_rows": int(len(M)),
            "n_dates": int(M["climate_date"].nunique()),
        },
        "causal_audit": audit,
        "timing": timing,
        "standalone_accuracy": standalone,
        "fall_10h_check": fall_10h_check,
        "ablation": ablation,
        "economics": econ,
        "slippage_stress": slippage_stress,
        "l2_capacity": l2_capacity,
        "total_wall_s": round(time.time() - t_start, 1),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    log(f"DONE in {time.time() - t_start:.1f}s -> saved {OUT_JSON}")


if __name__ == "__main__":
    main()

