#!/usr/bin/env python3
"""Phase 2: Same-Day d0 WeatherNext 3 (00Z + 06Z) Fall/Winter Standalone Skill & Zero-Shot Substitution Test.

Evaluates 2026-09-17..2026-12-18 (93 Fall/Winter dates, all 24 stations):
  1. Strict causal lag audit: per-row selection of freshest eligible cycle (as_of_ts - init_time >= +8.5h).
     - 06Z d0 eligible iff as_of_ts_utc >= D 14:30Z (catches EDT 10:00 AM Eastern = 14:00Z -> falls back to 00Z!).
     - 00Z d0 eligible iff as_of_ts_utc >= D 08:30Z.
     - Fallback: d-1 17Z.
  2. Standalone Fall/Winter forecast accuracy at 06h, 10h, 14h (RMSE, MAE, bias, spread, orthogonal corr, OLS).
  3. Zero-shot fresh-cycle substitution (100% leak-free, ZERO retraining leakage):
     - Exact rolling 5-head models trained ONLY on d-1 17Z (train <= block_start - 3d) for Fall/Winter blocks.
     - Zero-shot inference on d0-substituted WN3 features + causal d-1 ACI tau + causal d-1 HybridStack.
     - Compares Base vs. + d-1 17Z vs. + d0 Fresh Cycle (both raw and 17h-gated) on 20-80c DLL, B1 DLL,
       and real historical bid/ask + conservative 1-lot taker-fee economics.

Writes:
  - data/eval_wn3_d0_fall.json
  - data/eval_wn3_d0_fall_preds.parquet
"""
from __future__ import annotations

import datetime as dt
import json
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
import step2b_full_year_econ as E2B  # noqa: E402

from sports.models.common import event_codes  # noqa: E402
from sports.models.gbm import CatBoostResidual, GbmConfig, LgbmResidual  # noqa: E402
from sports.models.hurdle_bqn import AciConfig, AciTemperature, HurdleBqn, HurdleConfig, temper  # noqa: E402
from sports.models.mlx_net import MlxConfig, MlxDistNet  # noqa: E402
from sports.models.stack import HybridStack, StackConfig  # noqa: E402

FALL_START = dt.date(2026, 9, 17)
EVAL_END = dt.date(2026, 12, 18)
KEY = G.KEY
HEADS5 = E2B.HEADS5
HEADS2 = E2B.HEADS2
LAG_FLOOR_H = 8.5

D0_PARQUET = REPO / "data" / "wn3_24stn_d0_fall.parquet"
PREDS_D1_PARQUET = REPO / "data" / "step2b_full_year_preds.parquet"
OUT_JSON = REPO / "data" / "eval_wn3_d0_fall.json"
OUT_PREDS = REPO / "data" / "eval_wn3_d0_fall_preds.parquet"

log = G.log

RAW_WN3_COLS = [
    "wn3_init_time_utc", "wn3_available_utc", "wn3_grid_dist_km", "wn3_n_hours",
    "wn3_tmax_mean_f", "wn3_tmax_p10_f", "wn3_tmax_p90_f", "wn3_tmax_spread_f",
    "wn3_tmax_upper_skew_f", "wn3_tmax_lower_skew_f", "wn3_t_peak_spread_f",
    "wn3_tmin_mean_f", "wn3_dtr_f", "wn3_peak_hour_lst",
]


def recompute_wn3_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute exact derived WN3 event & bracket features (identical to step2b_wn3_ablation.py)."""
    df["wn3_minus_nbm"] = df["wn3_tmax_mean_f"] - df["nbm_tmax_f"]
    df["wn3_minus_hrrr"] = df["wn3_tmax_mean_f"] - df["hrrr_day_max_f"]
    df["wn3_minus_temp_now"] = df["wn3_tmax_mean_f"] - df["temp_now_f"]
    df["wn3_spread_ratio_nbm"] = df["wn3_tmax_spread_f"] / (2.563103 * df["nbm_sd_f"].clip(lower=0.5))

    sd_wn3 = (df["wn3_tmax_spread_f"] / 2.563103).clip(lower=0.75, upper=15.0).to_numpy(dtype="float64")
    mu_wn3 = df["wn3_tmax_mean_f"].to_numpy(dtype="float64")
    lo = df["floor_strike"].to_numpy(dtype="float64")
    hi = df["cap_strike"].to_numpy(dtype="float64")
    stype = df["strike_type"].astype(str).to_numpy()

    mid = np.where(stype == "between", 0.5 * (lo + hi), np.where(stype == "greater", lo + 0.5, hi - 0.5))
    df["b_rel_wn3"] = (mid - mu_wn3) / sd_wn3

    p_wn3 = np.full(len(df), np.nan, dtype="float64")
    m_bet = stype == "between"
    m_gt = stype == "greater"
    m_lt = stype == "less"
    p_wn3[m_bet] = S2B.norm_cdf((hi[m_bet] + 0.5 - mu_wn3[m_bet]) / sd_wn3[m_bet]) - S2B.norm_cdf((lo[m_bet] - 0.5 - mu_wn3[m_bet]) / sd_wn3[m_bet])
    p_wn3[m_gt] = 1.0 - S2B.norm_cdf((lo[m_gt] + 0.5 - mu_wn3[m_gt]) / sd_wn3[m_gt])
    p_wn3[m_lt] = S2B.norm_cdf((hi[m_lt] - 0.5 - mu_wn3[m_lt]) / sd_wn3[m_lt])
    df["b_p_wn3"] = np.clip(p_wn3, 1e-4, 1.0 - 1e-4)
    df["b_p_wn3_minus_mkt"] = df["b_p_wn3"] - df["p_market"]
    return df


def build_causal_d0_frame(df_fall: pd.DataFrame, d0: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Substitute freshest strictly causal d0 cycle (06Z if avail <= as_of_ts, else 00Z if avail <= as_of_ts, else d-1 17Z)."""
    d00 = d0[d0["wn3_init_hour"] == 0].copy()
    d06 = d0[d0["wn3_init_hour"] == 6].copy()

    ren00 = {c: f"{c}_00z" for c in RAW_WN3_COLS}
    ren06 = {c: f"{c}_06z" for c in RAW_WN3_COLS}

    out = df_fall.copy()
    out = out.merge(d00[["station_id", "climate_date"] + RAW_WN3_COLS].rename(columns=ren00),
                    on=["station_id", "climate_date"], how="left")
    out = out.merge(d06[["station_id", "climate_date"] + RAW_WN3_COLS].rename(columns=ren06),
                    on=["station_id", "climate_date"], how="left")

    as_of = pd.to_datetime(out["as_of_ts"], utc=True)
    av00 = pd.to_datetime(out["wn3_available_utc_00z"], utc=True)
    av06 = pd.to_datetime(out["wn3_available_utc_06z"], utc=True)

    elig06 = av06.notna() & (av06 <= as_of)
    elig00 = (~elig06) & av00.notna() & (av00 <= as_of)

    chosen = np.where(elig06, "d0_06Z", np.where(elig00, "d0_00Z", "d1_17Z"))
    out["wn3_chosen_cycle"] = chosen

    # Substitute raw WN3 columns where eligible
    for c in RAW_WN3_COLS:
        s = out[c].copy()
        s = s.where(~elig00, out[f"{c}_00z"])
        s = s.where(~elig06, out[f"{c}_06z"])
        out[c] = s

    # Strict causal lag verification on 100% of rows
    init_utc = pd.to_datetime(out["wn3_init_time_utc"], utc=True)
    avail_utc = pd.to_datetime(out["wn3_available_utc"], utc=True)
    lag_from_init_h = (as_of - init_utc).dt.total_seconds() / 3600.0
    lag_from_avail_h = (as_of - avail_utc).dt.total_seconds() / 3600.0
    assert (lag_from_avail_h >= -1e-9).all(), f"CAUSAL VIOLATION: min lag_from_avail={lag_from_avail_h.min():.4f}h"
    assert (lag_from_init_h >= LAG_FLOOR_H - 1e-9).all(), f"LAG FLOOR VIOLATION: min lag_from_init={lag_from_init_h.min():.4f}h"

    audit = {
        "n_rows": int(len(out)),
        "min_lag_from_init_h": round(float(lag_from_init_h.min()), 4),
        "min_lag_from_avail_h": round(float(lag_from_avail_h.min()), 4),
        "by_hour": {},
    }
    for h in (6, 10, 14, 17):
        sub = out[out["local_hour"] == h]
        vc = sub["wn3_chosen_cycle"].value_counts().to_dict()
        lag_h = (pd.to_datetime(sub["as_of_ts"], utc=True) - pd.to_datetime(sub["wn3_init_time_utc"], utc=True)).dt.total_seconds() / 3600.0
        audit["by_hour"][f"{h:02d}h"] = {
            "n_rows": int(len(sub)),
            "cycles": {k: int(v) for k, v in vc.items()},
            "min_lag_from_init_h": round(float(lag_h.min()), 3),
            "median_lag_from_init_h": round(float(lag_h.median()), 3),
        }

    # Drop temp _00z / _06z columns and recompute derived WN3 features
    drop_cols = [f"{c}_00z" for c in RAW_WN3_COLS] + [f"{c}_06z" for c in RAW_WN3_COLS]
    out = out.drop(columns=drop_cols)
    out = recompute_wn3_derived(out)
    return out, audit


def compute_standalone_d0(df_fall: pd.DataFrame, d0: pd.DataFrame) -> dict:
    """Standalone Fall/Winter forecast accuracy at 06h, 10h, 14h comparing NBM, HRRR, d-1 17Z, d0 00Z, d0 06Z."""
    ev = df_fall.drop_duplicates(subset=["station_id", "climate_date", "local_hour"]).copy()
    ev = ev[ev["label_f"].notna() & ev["wn3_tmax_mean_f"].notna()]

    d00 = d0[d0["wn3_init_hour"] == 0][
        ["station_id", "climate_date", "wn3_tmax_mean_f", "wn3_tmax_p10_f", "wn3_tmax_p90_f", "wn3_tmax_spread_f", "wn3_available_utc"]
    ].rename(columns={
        "wn3_tmax_mean_f": "d0_00z_mean",
        "wn3_tmax_p10_f": "d0_00z_p10",
        "wn3_tmax_p90_f": "d0_00z_p90",
        "wn3_tmax_spread_f": "d0_00z_spread",
        "wn3_available_utc": "d0_00z_avail",
    })
    d06 = d0[d0["wn3_init_hour"] == 6][
        ["station_id", "climate_date", "wn3_tmax_mean_f", "wn3_tmax_p10_f", "wn3_tmax_p90_f", "wn3_tmax_spread_f", "wn3_available_utc"]
    ].rename(columns={
        "wn3_tmax_mean_f": "d0_06z_mean",
        "wn3_tmax_p10_f": "d0_06z_p10",
        "wn3_tmax_p90_f": "d0_06z_p90",
        "wn3_tmax_spread_f": "d0_06z_spread",
        "wn3_available_utc": "d0_06z_avail",
    })
    ev = ev.merge(d00, on=["station_id", "climate_date"], how="left")
    ev = ev.merge(d06, on=["station_id", "climate_date"], how="left")
    ev["as_of_utc"] = pd.to_datetime(ev["as_of_ts"], utc=True)
    ev["d0_00z_avail"] = pd.to_datetime(ev["d0_00z_avail"], utc=True)
    ev["d0_06z_avail"] = pd.to_datetime(ev["d0_06z_avail"], utc=True)

    def single_stats(y: np.ndarray, v: np.ndarray) -> dict:
        ok = np.isfinite(y) & np.isfinite(v)
        err = v[ok] - y[ok]
        return {
            "n": int(ok.sum()),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "mae": round(float(np.mean(np.abs(err))), 4),
            "bias": round(float(np.mean(err)), 4),
        }

    def ols_fit(sub: pd.DataFrame, cols: list[str]) -> dict:
        ok = sub[cols + ["label_f"]].notna().all(axis=1)
        s = sub[ok]
        X = np.column_stack([np.ones(len(s))] + [s[c].to_numpy(dtype="float64") for c in cols])
        y = s["label_f"].to_numpy(dtype="float64")
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ beta
        return {
            "n": int(len(s)),
            "cols": cols,
            "intercept": round(float(beta[0]), 4),
            "weights": {c: round(float(w), 4) for c, w in zip(cols, beta[1:])},
            "rmse": round(float(np.sqrt(np.mean((pred - y) ** 2))), 4),
        }

    def qcal(y: np.ndarray, p10: np.ndarray, p90: np.ndarray) -> dict:
        ok = np.isfinite(y) & np.isfinite(p10) & np.isfinite(p90)
        return {
            "cov_p10_p90": round(float(np.mean((y[ok] >= p10[ok]) & (y[ok] <= p90[ok]))), 4),
            "mean_spread_f": round(float(np.mean(p90[ok] - p10[ok])), 3),
        }

    out = {}
    for h in (6, 10, 14):
        sub = ev[ev["local_hour"] == h].copy()
        y = sub["label_f"].to_numpy(dtype="float64")
        res: dict = {
            "n_station_days": int(len(sub)),
            "n_06z_causal_eligible": int((sub["d0_06z_avail"] <= sub["as_of_utc"]).sum()),
            "nbm": single_stats(y, sub["nbm_tmax_f"].to_numpy(dtype="float64")),
            "hrrr": single_stats(y, sub["hrrr_day_max_f"].to_numpy(dtype="float64")),
            "d1_17z": single_stats(y, sub["wn3_tmax_mean_f"].to_numpy(dtype="float64")),
            "d0_00z": single_stats(y, sub["d0_00z_mean"].to_numpy(dtype="float64")),
            "qcal_d1_17z": qcal(y, sub["wn3_tmax_p10_f"].to_numpy(), sub["wn3_tmax_p90_f"].to_numpy()),
            "qcal_d0_00z": qcal(y, sub["d0_00z_p10"].to_numpy(), sub["d0_00z_p90"].to_numpy()),
            "ols_noaa": ols_fit(sub, ["nbm_tmax_f", "hrrr_day_max_f"]),
            "ols_d1_17z": ols_fit(sub, ["wn3_tmax_mean_f", "nbm_tmax_f", "hrrr_day_max_f"]),
            "ols_d0_00z": ols_fit(sub, ["d0_00z_mean", "nbm_tmax_f", "hrrr_day_max_f"]),
            "ols_d0_00z_and_d1_17z": ols_fit(sub, ["d0_00z_mean", "wn3_tmax_mean_f", "nbm_tmax_f", "hrrr_day_max_f"]),
        }
        d00_m_d1 = (sub["d0_00z_mean"] - sub["wn3_tmax_mean_f"]).to_numpy()
        y_m_d1 = (sub["label_f"] - sub["wn3_tmax_mean_f"]).to_numpy()
        res["corr_00z_minus_17z_vs_label_minus_17z"] = round(float(np.corrcoef(d00_m_d1, y_m_d1)[0, 1]), 4)
        res["bias_shift_00z_minus_17z_f"] = round(float(np.mean(d00_m_d1)), 4)

        if h >= 10:
            # Evaluate 06Z on both all station-days and strictly causal subset (for 10h EDT distinction)
            res["d0_06z_all"] = single_stats(y, sub["d0_06z_mean"].to_numpy(dtype="float64"))
            res["qcal_d0_06z_all"] = qcal(y, sub["d0_06z_p10"].to_numpy(), sub["d0_06z_p90"].to_numpy())
            res["ols_d0_06z_all"] = ols_fit(sub, ["d0_06z_mean", "nbm_tmax_f", "hrrr_day_max_f"])
            res["ols_d0_06z_00z_17z_all"] = ols_fit(sub, ["d0_06z_mean", "d0_00z_mean", "wn3_tmax_mean_f", "nbm_tmax_f", "hrrr_day_max_f"])
            d06_m_d1 = (sub["d0_06z_mean"] - sub["wn3_tmax_mean_f"]).to_numpy()
            d06_m_d00 = (sub["d0_06z_mean"] - sub["d0_00z_mean"]).to_numpy()
            y_m_d00 = (sub["label_f"] - sub["d0_00z_mean"]).to_numpy()
            res["corr_06z_minus_17z_vs_label_minus_17z"] = round(float(np.corrcoef(d06_m_d1, y_m_d1)[0, 1]), 4)
            res["corr_06z_minus_00z_vs_label_minus_00z"] = round(float(np.corrcoef(d06_m_d00, y_m_d00)[0, 1]), 4)
            res["bias_shift_06z_minus_17z_f"] = round(float(np.mean(d06_m_d1)), 4)

            # Strictly causal fresh-cycle composite (06Z when causal else 00Z)
            elig06 = sub["d0_06z_avail"] <= sub["as_of_utc"]
            sub["d0_causal_mean"] = np.where(elig06, sub["d0_06z_mean"], sub["d0_00z_mean"])
            res["d0_causal_composite"] = single_stats(y, sub["d0_causal_mean"].to_numpy(dtype="float64"))
            res["ols_d0_causal_composite"] = ols_fit(sub, ["d0_causal_mean", "nbm_tmax_f", "hrrr_day_max_f"])
        out[f"{h:02d}h"] = res
    return out


def score_3way(df: pd.DataFrame, col_base: str, col_d1: str, col_d0: str) -> dict:
    """Compare Base vs d-1 17Z vs d0 Fresh Cycle on 20-80c DLL and B1 DLL (d1 + blk3 CIs)."""
    s20 = df[(df["p_market"] >= 0.20) & (df["p_market"] <= 0.80) & df[col_base].notna() & df[col_d1].notna() & df[col_d0].notna()]
    win = df[(df["y"] == 1.0) & df[col_base].notna() & df[col_d1].notna() & df[col_d0].notna()]
    if len(s20) == 0 or len(win) == 0:
        return {"n_20_80": 0, "n_events": 0}

    def ll(p, y):
        pc = np.clip(p, G.SCORE_CLIP, 1.0 - G.SCORE_CLIP)
        return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))

    y20 = s20["y"].to_numpy(dtype="float64")
    d20 = s20["climate_date"].to_numpy()
    ll_ref = ll(s20["p_temp"].to_numpy(dtype="float64"), y20)
    ll_b = ll(s20[col_base].to_numpy(dtype="float64"), y20)
    ll_1 = ll(s20[col_d1].to_numpy(dtype="float64"), y20)
    ll_0 = ll(s20[col_d0].to_numpy(dtype="float64"), y20)

    dw = win["climate_date"].to_numpy()
    b1_ref = -np.log(np.clip(win["p_temp"].to_numpy(dtype="float64"), G.SCORE_CLIP, 1.0))
    b1_b = -np.log(np.clip(win[col_base].to_numpy(dtype="float64"), G.SCORE_CLIP, 1.0))
    b1_1 = -np.log(np.clip(win[col_d1].to_numpy(dtype="float64"), G.SCORE_CLIP, 1.0))
    b1_0 = -np.log(np.clip(win[col_d0].to_numpy(dtype="float64"), G.SCORE_CLIP, 1.0))

    return {
        "n_20_80": int(len(s20)),
        "n_events": int(len(win)),
        "n_dates": int(df["climate_date"].nunique()),
        "dll_20_80": {
            "base_vs_ptemp": G.date_bootstrap_diff(ll_b - ll_ref, None, d20),
            "d1_vs_ptemp": G.date_bootstrap_diff(ll_1 - ll_ref, None, d20),
            "d0_vs_ptemp": G.date_bootstrap_diff(ll_0 - ll_ref, None, d20),
            "d0_minus_base_d1": G.date_bootstrap_diff(ll_0 - ll_b, None, d20),
            "d0_minus_base_blk3": G.date_bootstrap_diff(ll_0 - ll_b, None, d20, block_len=3),
            "d0_minus_d1_d1": G.date_bootstrap_diff(ll_0 - ll_1, None, d20),
            "d0_minus_d1_blk3": G.date_bootstrap_diff(ll_0 - ll_1, None, d20, block_len=3),
        },
        "dll_b1": {
            "base_vs_ptemp": G.date_bootstrap_diff(b1_b - b1_ref, None, dw),
            "d1_vs_ptemp": G.date_bootstrap_diff(b1_1 - b1_ref, None, dw),
            "d0_vs_ptemp": G.date_bootstrap_diff(b1_0 - b1_ref, None, dw),
            "d0_minus_base_d1": G.date_bootstrap_diff(b1_0 - b1_b, None, dw),
            "d0_minus_base_blk3": G.date_bootstrap_diff(b1_0 - b1_b, None, dw, block_len=3),
            "d0_minus_d1_d1": G.date_bootstrap_diff(b1_0 - b1_1, None, dw),
            "d0_minus_d1_blk3": G.date_bootstrap_diff(b1_0 - b1_1, None, dw, block_len=3),
        },
    }


def run_econ_3way(M: pd.DataFrame, col_base: str, col_d1: str, col_d0: str, col_d0_g17: str, col_d1_g17: str) -> dict:
    """Real-book taker economics on Fall/Winter for Base, d-1 17Z, d0 (raw), d0 (gate17), d1 (gate17)."""
    arms = {
        "base": E2B.build_book_trades(M, col_base),
        "d1_17z": E2B.build_book_trades(M, col_d1),
        "d1_gate17": E2B.build_book_trades(M, col_d1_g17),
        "d0_raw": E2B.build_book_trades(M, col_d0),
        "d0_gate17": E2B.build_book_trades(M, col_d0_g17),
    }
    rules = {
        "ev_gt_0": lambda t: t["model_ev"] > 0.0,
        "edge_ge_3c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.03),
        "edge_ge_5c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.05),
        "edge_ge_10c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.10),
    }
    slices = {
        "all": lambda t: np.ones(len(t), dtype=bool),
        "L13": lambda t: t["group"] == "L13",
        "06h": lambda t: t["local_hour"] == 6,
        "10h": lambda t: t["local_hour"] == 10,
        "14h": lambda t: t["local_hour"] == 14,
        "17h": lambda t: t["local_hour"] == 17,
        "06h_10h": lambda t: t["local_hour"].isin([6, 10]),
        "06h_10h_14h": lambda t: t["local_hour"].isin([6, 10, 14]),
    }
    out = {}
    for sname, sfn in slices.items():
        out[sname] = {}
        for rname, rfn in rules.items():
            out[sname][rname] = {}
            for aname, tdf in arms.items():
                sub = tdf[sfn(tdf)]
                out[sname][rname][aname] = E2B.summarize_book_trades(sub[rfn(sub)], dedupe=True)
    return out


def main() -> None:
    t0 = time.time()
    G.register_feature_sets()
    S2B.register_feature_sets()

    log("Loading unified dataset with d-1 17Z WN3 + full-year preds + Fall/Winter d0 parquet...")
    df = S2B.load_unified_with_wn3()
    d0 = pd.read_parquet(D0_PARQUET)
    d0["climate_date"] = pd.to_datetime(d0["climate_date"]).dt.date
    P = pd.read_parquet(PREDS_D1_PARQUET)
    P["climate_date"] = pd.to_datetime(P["climate_date"]).dt.date

    pre_blocks = G.make_blocks(G.OOF_START, dt.date(2026, 8, 20), G.BLOCK_DAYS)
    eval_blocks = G.make_blocks(G.EVAL_START, EVAL_END, G.BLOCK_DAYS)
    all_blocks = pre_blocks + eval_blocks
    assert len(all_blocks) == 21

    # --- STEP 1: Build strictly causal d0 frame for Fall/Winter (2026-09-17..2026-12-18) ---
    df_fall = df[(df["climate_date"] >= FALL_START) & (df["climate_date"] <= EVAL_END)].copy()
    df_fall_d0, causal_audit = build_causal_d0_frame(df_fall, d0)
    log(f"Causal d0 audit PASSED: {json.dumps(causal_audit)}")

    # --- STEP 2: Standalone Fall/Winter forecast accuracy ---
    standalone = compute_standalone_d0(df_fall, d0)
    log("Computed standalone Fall/Winter d0 vs d-1 vs NOAA accuracy")

    # --- STEP 3: Replay causal ACI on d-1 17Z history and run zero-shot d0 inference on Fall/Winter blocks ---
    # Identify all blocks overlapping Fall/Winter (W_end >= FALL_START)
    fall_block_indices = [i for i, (W, W_end) in enumerate(all_blocks, 1) if W_end >= FALL_START]
    log(f"Fall/Winter overlapping blocks: {fall_block_indices} "
        f"({all_blocks[fall_block_indices[0]-1][0]}..{all_blocks[fall_block_indices[-1]-1][1]})")

    # Replay ACI identically on P["wn3_p_hurdle_bqn"] up to each block's cutoff
    aci = AciTemperature(AciConfig())
    done_days: set[dt.date] = set()
    tau_by_block: dict[int, float] = {}
    for idx, (W, W_end) in enumerate(all_blocks, 1):
        cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
        pending = sorted(
            d for d in P.loc[P["wn3_p_hurdle_bqn"].notna(), "climate_date"].unique()
            if d <= cutoff and d not in done_days
        )
        for d in pending:
            day = P[(P["climate_date"] == d) & P["wn3_p_hurdle_bqn"].notna()]
            if not day.empty:
                aci.update_day(str(d), day["wn3_p_hurdle_bqn"].to_numpy(dtype="float64"), event_codes(day), day["y"].to_numpy(dtype="float64"))
            done_days.add(d)
        tau_by_block[idx] = float(aci.tau)

    # Zero-shot training (ONLY on d-1 17Z train <= W - 3d) & inference on d0-substituted Fall/Winter rows
    gbm_cfg = GbmConfig(feature_set="step2b_arm2_wn3", threads=THREADS)
    mlx_cfg = MlxConfig(feature_set="step2b_arm2_wn3")
    hurdle_cfg = HurdleConfig(feature_set="step2b_arm2_wn3")

    emos_map = P.set_index("snapshot_id")["base_p_emos_plus"]
    d1_lgb_map = P.set_index("snapshot_id")["wn3_p_lgbm_residual"]
    d1_cat_map = P.set_index("snapshot_id")["wn3_p_catboost_residual"]
    d1_hurd_map = P.set_index("snapshot_id")["wn3_p_hurdle_bqn"]

    cols5_d1 = ["p_market", "base_p_emos_plus", "wn3_p_lgbm_residual", "wn3_p_catboost_residual", "wn3_p_mlx_dist_net", "wn3_p_hurdle_bqn"]
    cols5_d0 = ["p_market", "p_emos_plus", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn"]
    cols2_d0 = ["p_market", "p_lgbm_residual", "p_catboost_residual"]
    heads2_d0 = ["p_lgbm_residual", "p_catboost_residual"]

    d0_preds_list = []
    repro_diffs = []
    for idx in fall_block_indices:
        tb = time.time()
        W, W_end = all_blocks[idx - 1]
        cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
        tr = df[df["climate_date"] <= cutoff]
        trm = tr[tr["p_market"].notna()]
        assert tr["climate_date"].max() <= cutoff

        # Test rows in this block that fall inside Fall/Winter (>= FALL_START)
        te_d0 = df_fall_d0[(df_fall_d0["climate_date"] >= W) & (df_fall_d0["climate_date"] <= W_end)].copy()
        te_d1 = df_fall[(df_fall["climate_date"] >= W) & (df_fall["climate_date"] <= W_end)].copy()
        assert len(te_d0) == len(te_d1) and (te_d0["snapshot_id"].to_numpy() == te_d1["snapshot_id"].to_numpy()).all()

        out = te_d0[["snapshot_id", "event_ticker", "as_of_ts", "local_hour", "p_market", "wn3_chosen_cycle"]].copy()
        out["p_emos_plus"] = out["snapshot_id"].map(emos_map).to_numpy(dtype="float64")
        tem = te_d0["p_market"].notna().to_numpy()

        for name, cls, kw in (
            ("lgbm_residual", LgbmResidual, gbm_cfg),
            ("catboost_residual", CatBoostResidual, gbm_cfg),
            ("mlx_dist_net", MlxDistNet, mlx_cfg),
            ("hurdle_bqn_raw", HurdleBqn, hurdle_cfg),
        ):
            mdl = cls(kw).fit(trm)
            p_d0 = np.full(len(te_d0), np.nan)
            if tem.any():
                p_d0[tem] = mdl.predict(te_d0[tem])
            out[f"p_{name}"] = p_d0

            # Quick reproduction check on first Fall/Winter block for GBDTs
            if idx == fall_block_indices[0] and name in ("lgbm_residual", "catboost_residual"):
                p_d1_check = mdl.predict(te_d1[tem])
                ref_map = d1_lgb_map if name == "lgbm_residual" else d1_cat_map
                ref_vals = te_d1.loc[tem, "snapshot_id"].map(ref_map).to_numpy(dtype="float64")
                max_diff = float(np.nanmax(np.abs(p_d1_check - ref_vals)))
                repro_diffs.append({"block": idx, "head": name, "max_abs_diff_vs_saved_d1": round(max_diff, 8)})

        # Apply exact causal d-1 ACI tau to hurdle_bqn_raw
        tau = tau_by_block[idx]
        p_h = np.full(len(out), np.nan)
        ok_h = out.groupby(KEY)["p_hurdle_bqn_raw"].transform(lambda s: s.notna().all()).to_numpy(dtype=bool)
        if ok_h.any():
            p_h[ok_h] = temper(out.loc[ok_h, "p_hurdle_bqn_raw"].to_numpy(dtype="float64"), event_codes(out[ok_h]), tau)
        out["p_hurdle_bqn"] = p_h

        # Combinations (2-head log-pool, 5-head log-pool, and causal d-1 HybridStack!)
        out["d0_h2_eqlog_heads"] = E2B.equal_logpool(out, heads2_d0)
        out["d0_h2_eqlog_mkt"] = E2B.equal_logpool(out, cols2_d0)
        out["d0_h2_avg"] = E2B.renorm(out, out[heads2_d0].mean(axis=1).to_numpy())
        out["d0_h5_eqlog_mkt"] = E2B.equal_logpool(out, cols5_d0)

        # Fit HybridStack ONLY on d-1 17Z OOF <= cutoff, predict on d0 head columns!
        tr_s = P[P["climate_date"] <= cutoff].copy()
        tr_s = tr_s.rename(columns={
            "base_p_emos_plus": "p_emos_plus",
            "wn3_p_lgbm_residual": "p_lgbm_residual",
            "wn3_p_catboost_residual": "p_catboost_residual",
            "wn3_p_mlx_dist_net": "p_mlx_dist_net",
            "wn3_p_hurdle_bqn": "p_hurdle_bqn",
        })
        st5 = HybridStack(cols5_d0, StackConfig()).fit(tr_s)
        out["d0_h5_stack"] = st5.predict(out)

        keep = [
            "snapshot_id", "wn3_chosen_cycle",
            "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn",
            "d0_h2_eqlog_heads", "d0_h2_eqlog_mkt", "d0_h2_avg", "d0_h5_eqlog_mkt", "d0_h5_stack",
        ]
        out = out[keep].rename(columns={
            "p_lgbm_residual": "d0_p_lgbm_residual",
            "p_catboost_residual": "d0_p_catboost_residual",
            "p_mlx_dist_net": "d0_p_mlx_dist_net",
            "p_hurdle_bqn": "d0_p_hurdle_bqn",
        })
        d0_preds_list.append(out)
        log(f"[zero-shot d0] block {idx:2d}/21 {W}..{W_end} (tau={tau:.4f}) done in {time.time()-tb:.1f}s")

    D0P = pd.concat(d0_preds_list, ignore_index=True)
    M = P[P["climate_date"] >= FALL_START].merge(D0P, on="snapshot_id", how="inner").reset_index(drop=True)
    assert len(M) == len(P[P["climate_date"] >= FALL_START]), "Row count mismatch on Fall/Winter merge!"

    # Add 17h-gated variants (use base at 17h, WN3 at 06h/10h/14h)
    is17 = M["local_hour"] == 17
    for mlabel, bcol, d1col, d0col in [
        ("h5_stack", "base_h5_stack", "wn3_h5_stack", "d0_h5_stack"),
        ("h2_eqlog_mkt", "base_h2_eqlog_mkt", "wn3_h2_eqlog_mkt", "d0_h2_eqlog_mkt"),
    ]:
        M[f"d1_{mlabel}_gate17"] = np.where(is17, M[bcol], M[d1col])
        M[f"d0_{mlabel}_gate17"] = np.where(is17, M[bcol], M[d0col])

    M.to_parquet(OUT_PREDS, index=False)
    log(f"Saved Fall/Winter d0 predictions to {OUT_PREDS} ({len(M):,} rows)")

    # --- STEP 4: Score 20-80c DLL, B1 DLL, and Real-Book Economics ---
    ablation = {}
    for mlabel, bcol, d1col, d0col in [
        ("h5_stack", "base_h5_stack", "wn3_h5_stack", "d0_h5_stack"),
        ("h2_eqlog_mkt", "base_h2_eqlog_mkt", "wn3_h2_eqlog_mkt", "d0_h2_eqlog_mkt"),
        ("h5_eqlog_mkt", "base_h5_eqlog_mkt", "wn3_h5_eqlog_mkt", "d0_h5_eqlog_mkt"),
    ]:
        grid = {
            "all": score_3way(M, bcol, d1col, d0col),
            "L13": score_3way(M[M["group"] == "L13"], bcol, d1col, d0col),
            "06h_10h_14h": score_3way(M[M["local_hour"].isin([6, 10, 14])], bcol, d1col, d0col),
            "by_hour": {},
        }
        for h in (6, 10, 14, 17):
            grid["by_hour"][f"{h:02d}h"] = score_3way(M[M["local_hour"] == h], bcol, d1col, d0col)
        if mlabel in ("h5_stack", "h2_eqlog_mkt"):
            grid["all_gate17"] = score_3way(M, bcol, f"d1_{mlabel}_gate17", f"d0_{mlabel}_gate17")
            grid["L13_gate17"] = score_3way(M[M["group"] == "L13"], bcol, f"d1_{mlabel}_gate17", f"d0_{mlabel}_gate17")
        ablation[mlabel] = grid
        log(f"Scored 3-way DLL ablation for {mlabel}")

    econ = {
        "h5_stack": run_econ_3way(M, "base_h5_stack", "wn3_h5_stack", "d0_h5_stack", "d0_h5_stack_gate17", "d1_h5_stack_gate17"),
        "h2_eqlog_mkt": run_econ_3way(M, "base_h2_eqlog_mkt", "wn3_h2_eqlog_mkt", "d0_h2_eqlog_mkt", "d0_h2_eqlog_mkt_gate17", "d1_h2_eqlog_mkt_gate17"),
    }
    log("Scored 3-way real-book taker economics")

    results = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "eval_window": {
            "start": FALL_START.isoformat(),
            "end": EVAL_END.isoformat(),
            "n_rows": int(len(M)),
            "n_dates": int(M["climate_date"].nunique()),
        },
        "elapsed_s": round(time.time() - t0, 1),
        "repro_check_block15": repro_diffs,
        "causal_audit": causal_audit,
        "standalone_accuracy": standalone,
        "ablation": ablation,
        "economics": econ,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    log(f"SAVED {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

