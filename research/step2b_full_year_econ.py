#!/usr/bin/env python3
"""Full-Year (21-block, 2026-03-06..2026-12-18) Step 2B WN3 Ablation + Real Historical Bid/Ask Economics.

Compares Arm 2 Base vs. Arm 2 + WN3 (d-1 17Z) across:
  - 2-head equal-weight log-pool (LGBM + CatBoost, with and without p_market) & 2-head avg
  - Full 5-head reference stack (EMOS+, LGBM, CatBoost, MLX, Hurdle-BQN)
  - Seasonal split: Spring/Summer (2026-03-06..2026-09-16) vs. Fall/Winter (2026-09-17..2026-12-18)
  - Late 24-station window (2026-08-21..2026-12-18)
  - Cohorts (all, L13, dev5, new6) and anchor hours (06h, 10h, 14h, 17h)
  - Real historical bid/ask + Kalshi taker-fee economics (deduped to 1 contract per market_ticker
    at first qualifying signal) overall, by threshold, by anchor hour, by season, and per city.

Hard rules:
  - Strict causal purge: train <= block_start - 3d on every base head, p_temp, ACI, and stack fit.
  - Zero city dummies, zero physiography, zero AFD/QMD.
  - Read-only against src/ and live daemons; writes only data/step2b_full_year_preds.parquet
    and data/step2b_full_year_econ.json.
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

from sports.models.common import P_FLOOR, event_codes  # noqa: E402
from sports.models.emos_plus import EmosPlusConfig, fit_emos_plus, predict_markets  # noqa: E402
from sports.models.gbm import CatBoostResidual, GbmConfig, LgbmResidual  # noqa: E402
from sports.models.hurdle_bqn import AciConfig, AciTemperature, HurdleBqn, HurdleConfig, temper  # noqa: E402
from sports.models.mlx_net import MlxConfig, MlxDistNet  # noqa: E402
from sports.models.stack import HybridStack, StackConfig  # noqa: E402

KEY = G.KEY
HEADS5 = ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn")
HEADS2 = ("lgbm_residual", "catboost_residual")
SPRING_END = dt.date(2026, 9, 16)
FALL_START = dt.date(2026, 9, 17)
LATE_START = dt.date(2026, 8, 21)
EVAL_END = dt.date(2026, 12, 18)

OUT_PREDS = REPO / "data" / "step2b_full_year_preds.parquet"
OUT_JSON = REPO / "data" / "step2b_full_year_econ.json"
REF_ABL_JSON = REPO / "data" / "ablation_2head_and_econ.json"

log = G.log


def group_label(stn: str) -> str:
    if stn in G.L13_STATIONS:
        return "L13"
    if stn in G.DEV5_STATIONS:
        return "dev5"
    return "new6"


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


def kalshi_taker_fee(price: np.ndarray) -> np.ndarray:
    """Per-contract taker fee in dollars: ceil to cent of 0.07*P*(1-P) (1-lot order, conservative)."""
    raw = 0.07 * price * (1.0 - price)
    return np.ceil(np.round(raw * 100.0, 9)) / 100.0


def boot_mean(vals: np.ndarray, dates: np.ndarray, block_len: int = 1, n_boot: int = G.N_BOOT, seed: int = G.BOOT_SEED) -> dict:
    vals = np.asarray(vals, dtype="float64")
    if len(vals) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0, "n_dates": 0}
    r = G.date_bootstrap_diff(vals, None, np.asarray(dates), n_boot=n_boot, block_len=block_len, seed=seed)
    return {"mean": r["mean"], "ci95": r["ci95"], "n": int(len(vals)), "n_dates": r["n_dates"]}


def rolling_5heads(
    df: pd.DataFrame,
    all_blocks: list[tuple[dt.date, dt.date]],
    feature_set: str,
    tag: str,
    reuse_emos: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Fit all 5 base heads rolling across all 21 blocks with strict t-3 purge."""
    t_arm = time.time()
    emos_cfg = EmosPlusConfig(city_intercepts=False)
    gbm_cfg = GbmConfig(feature_set=feature_set, threads=THREADS)
    mlx_cfg = MlxConfig(feature_set=feature_set)
    hurdle_cfg = HurdleConfig(feature_set=feature_set)

    emos_map = None
    if reuse_emos is not None:
        emos_map = reuse_emos.set_index("snapshot_id")["p_emos_plus"]

    preds, diags = [], []
    for idx, (W, W_end) in enumerate(all_blocks, 1):
        t0 = time.time()
        cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
        tr = df[df["climate_date"] <= cutoff]
        te = df[(df["climate_date"] >= W) & (df["climate_date"] <= W_end)]
        assert tr["climate_date"].max() <= cutoff and te["climate_date"].min() >= W
        out = te[["snapshot_id"]].copy()
        diag = {
            "block": idx,
            "block_start": W.isoformat(),
            "block_end": W_end.isoformat(),
            "train_max_date": tr["climate_date"].max().isoformat(),
            "train_rows": int(len(tr)),
            "test_rows": int(len(te)),
        }
        if emos_map is not None:
            out["p_emos_plus"] = out["snapshot_id"].map(emos_map).to_numpy(dtype="float64")
            diag["emos_s"] = 0.0
        else:
            t = time.time()
            ev_tr = tr.drop_duplicates(KEY)
            em = fit_emos_plus(ev_tr, ev_tr["label_f"].to_numpy(dtype="float64"), emos_cfg)
            out["p_emos_plus"] = predict_markets(em, te.drop_duplicates(KEY), te).to_numpy()
            diag["emos_s"] = round(time.time() - t, 2)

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
        preds.append(out)
        diags.append(diag)
        log(f"[{tag}] block {idx:2d}/{len(all_blocks)} {W}..{W_end} {diag['total_s']:.1f}s (elapsed {time.time()-t_arm:.0f}s)")

    base = pd.concat(preds, ignore_index=True)
    meta = ["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour", "p_market", "y"]
    oof = df[meta].merge(base, on="snapshot_id", how="inner").reset_index(drop=True)

    # Causal ACI temperature calibration for hurdle_bqn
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

    timing = {"tag": tag, "feature_set": feature_set, "threads": THREADS, "wall_s": round(time.time() - t_arm, 1), "blocks": diags}
    return oof, timing


def build_combinations(oof: pd.DataFrame, all_blocks: list[tuple[dt.date, dt.date]], prefix: str) -> pd.DataFrame:
    """Compute equal-weight log-pools, averages, and rolling HybridStack across all 21 blocks."""
    cols5 = ["p_market"] + [f"p_{h}" for h in HEADS5]
    cols2 = ["p_market"] + [f"p_{h}" for h in HEADS2]
    heads2_cols = [f"p_{h}" for h in HEADS2]

    outs = []
    for idx, (W, W_end) in enumerate(all_blocks, 1):
        cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
        tr_s = oof[oof["climate_date"] <= cutoff]
        te_s = oof[(oof["climate_date"] >= W) & (oof["climate_date"] <= W_end)].copy()
        if not tr_s.empty:
            assert tr_s["climate_date"].max() <= cutoff

        te_s[f"{prefix}_h2_eqlog_heads"] = equal_logpool(te_s, heads2_cols)
        te_s[f"{prefix}_h2_eqlog_mkt"] = equal_logpool(te_s, cols2)
        te_s[f"{prefix}_h2_avg"] = renorm(te_s, te_s[heads2_cols].mean(axis=1).to_numpy())
        te_s[f"{prefix}_h5_eqlog_mkt"] = equal_logpool(te_s, cols5)

        if len(tr_s) > 0 and tr_s[KEY].drop_duplicates().shape[0] >= 100:
            st5 = HybridStack(cols5, StackConfig()).fit(tr_s)
            te_s[f"{prefix}_h5_stack"] = st5.predict(te_s)
            st2 = HybridStack(cols2, StackConfig()).fit(tr_s)
            te_s[f"{prefix}_h2_stack"] = st2.predict(te_s)
        else:
            te_s[f"{prefix}_h5_stack"] = np.nan
            te_s[f"{prefix}_h2_stack"] = np.nan

        keep = [
            "snapshot_id",
            f"{prefix}_h2_eqlog_heads",
            f"{prefix}_h2_eqlog_mkt",
            f"{prefix}_h2_avg",
            f"{prefix}_h5_eqlog_mkt",
            f"{prefix}_h5_stack",
            f"{prefix}_h2_stack",
        ]
        outs.append(te_s[keep])
    return pd.concat(outs, ignore_index=True)


def score_pair(df: pd.DataFrame, col_base: str, col_wn3: str) -> dict:
    """Compute 20-80c unweighted dLL & full-distribution B1 dLL (vs p_temp and pairwise WN3-Base)."""
    sub = df[df[col_base].notna() & df[col_wn3].notna() & df["p_temp"].notna()]
    if sub.empty:
        return {"n_rows": 0}
    m20 = (sub["p_market"] >= 0.20) & (sub["p_market"] <= 0.80)
    s20 = sub[m20]
    y20 = s20["y"].to_numpy(dtype="float64")
    d20 = s20["climate_date"].to_numpy()
    ll_ref = G.binary_ll(s20["p_temp"].to_numpy(dtype="float64"), y20)
    ll_b = G.binary_ll(s20[col_base].to_numpy(dtype="float64"), y20)
    ll_w = G.binary_ll(s20[col_wn3].to_numpy(dtype="float64"), y20)

    win = sub[sub["y"] == 1.0]
    dw = win["climate_date"].to_numpy()
    b1_ref = -np.log(np.clip(win["p_temp"].to_numpy(dtype="float64"), 1e-4, 1.0))
    b1_b = -np.log(np.clip(win[col_base].to_numpy(dtype="float64"), 1e-4, 1.0))
    b1_w = -np.log(np.clip(win[col_wn3].to_numpy(dtype="float64"), 1e-4, 1.0))

    return {
        "n_20_80": int(len(s20)),
        "n_events": int(len(win)),
        "n_dates": int(sub["climate_date"].nunique()),
        "dll_20_80": {
            "base_vs_ptemp": G.date_bootstrap_diff(ll_b - ll_ref, None, d20),
            "wn3_vs_ptemp": G.date_bootstrap_diff(ll_w - ll_ref, None, d20),
            "wn3_minus_base_d1": G.date_bootstrap_diff(ll_w - ll_b, None, d20),
            "wn3_minus_base_blk3": G.date_bootstrap_diff(ll_w - ll_b, None, d20, block_len=3),
        },
        "dll_b1": {
            "base_vs_ptemp": G.date_bootstrap_diff(b1_b - b1_ref, None, dw),
            "wn3_vs_ptemp": G.date_bootstrap_diff(b1_w - b1_ref, None, dw),
            "wn3_minus_base_d1": G.date_bootstrap_diff(b1_w - b1_b, None, dw),
            "wn3_minus_base_blk3": G.date_bootstrap_diff(b1_w - b1_b, None, dw, block_len=3),
        },
    }


def score_window_grid(df: pd.DataFrame, col_base: str, col_wn3: str) -> dict:
    out = {
        "all": score_pair(df, col_base, col_wn3),
        "L13": score_pair(df[df["group"] == "L13"], col_base, col_wn3),
        "dev5": score_pair(df[df["group"] == "dev5"], col_base, col_wn3),
        "new6": score_pair(df[df["group"] == "new6"], col_base, col_wn3),
        "by_hour": {},
    }
    for h in (6, 10, 14, 17):
        out["by_hour"][f"{h:02d}h"] = score_pair(df[df["local_hour"] == h], col_base, col_wn3)
    return out


def build_book_trades(df: pd.DataFrame, pcol: str) -> pd.DataFrame:
    """Build real-historical-bid/ask candidate taker trades on 20-80c two-sided valid quotes."""
    s = df[(df["p_market"] >= 0.20) & (df["p_market"] <= 0.80) & df[pcol].notna()].copy()
    q = s["p_market"].to_numpy(dtype="float64")
    p = s[pcol].to_numpy(dtype="float64")
    y = s["y"].to_numpy(dtype="float64")
    yes_bid = s["yes_bid"].to_numpy(dtype="float64")
    yes_ask = s["yes_ask"].to_numpy(dtype="float64")
    ask_yes = yes_ask
    ask_no = 1.0 - yes_bid
    valid = (
        s["two_sided"].fillna(False).astype(bool).to_numpy()
        & np.isfinite(yes_bid) & np.isfinite(yes_ask)
        & (ask_yes > 0.0) & (ask_yes < 1.0)
        & (ask_no > 0.0) & (ask_no < 1.0)
        & (yes_ask > yes_bid)
    )
    fee_yes = kalshi_taker_fee(ask_yes)
    fee_no = kalshi_taker_fee(ask_no)
    ev_yes = p - ask_yes - fee_yes
    ev_no = (1.0 - p) - ask_no - fee_no
    buy_yes = ev_yes >= ev_no
    ev = np.where(buy_yes, ev_yes, ev_no)
    price = np.where(buy_yes, ask_yes, ask_no)
    fee = np.where(buy_yes, fee_yes, fee_no)
    win = np.where(buy_yes, y, 1.0 - y)
    pnl = win - price - fee
    gross_mid = np.where(buy_yes, y - q, q - y)
    spread = yes_ask - yes_bid
    t = pd.DataFrame({
        "snapshot_id": s["snapshot_id"].to_numpy(),
        "market_ticker": s["market_ticker"].to_numpy(),
        "climate_date": s["climate_date"].to_numpy(),
        "station_id": s["station_id"].to_numpy(),
        "group": s["group"].to_numpy(),
        "event_ticker": s["event_ticker"].to_numpy(),
        "as_of_ts": s["as_of_ts"].to_numpy(),
        "local_hour": s["local_hour"].to_numpy(),
        "q": q,
        "p": p,
        "abs_edge": np.abs(p - q),
        "buy_yes": buy_yes,
        "price": price,
        "fee": fee,
        "spread": spread,
        "half_spread_paid": np.where(buy_yes, ask_yes - q, q - yes_bid),
        "model_ev": ev,
        "pnl": pnl,
        "gross_mid": gross_mid,
        "valid": valid,
    })
    return t[t["valid"]].reset_index(drop=True)


def dedupe_first_contract(t: pd.DataFrame) -> pd.DataFrame:
    """1 contract per market_ticker at its first qualifying signal."""
    if t.empty:
        return t
    return (
        t.sort_values(["climate_date", "as_of_ts", "market_ticker"], kind="mergesort")
        .drop_duplicates(subset=["market_ticker"], keep="first")
        .reset_index(drop=True)
    )


def summarize_book_trades(t_raw: pd.DataFrame, dedupe: bool = True) -> dict:
    t = dedupe_first_contract(t_raw) if dedupe else t_raw
    if t.empty:
        return {"n_trades": 0}
    d = t["climate_date"].to_numpy()
    pnl_c = t["pnl"].to_numpy(dtype="float64") * 100.0
    cost = (t["price"] + t["fee"]).to_numpy(dtype="float64")
    daily_pnl = t.groupby("climate_date")["pnl"].sum()
    daily_sd = float(daily_pnl.std(ddof=1)) if len(daily_pnl) > 1 else 0.0
    daily_sharpe = float(daily_pnl.mean() / daily_sd) if daily_sd > 1e-12 else None
    ann_sharpe = float(daily_sharpe * math.sqrt(365.0)) if daily_sharpe is not None else None
    return {
        "n_trades": int(len(t)),
        "n_dates": int(t["climate_date"].nunique()),
        "n_events": int(t["event_ticker"].nunique()),
        "median_spread_c": round(float(t["spread"].median() * 100.0), 2),
        "mean_half_spread_c": round(float(t["half_spread_paid"].mean() * 100.0), 2),
        "mean_fee_c": round(float(t["fee"].mean() * 100.0), 2),
        "mean_model_ev_c": round(float(t["model_ev"].mean() * 100.0), 2),
        "mean_gross_mid_c": round(float(t["gross_mid"].mean() * 100.0), 2),
        "pnl_c_d1": boot_mean(pnl_c, d, block_len=1),
        "pnl_c_blk3": boot_mean(pnl_c, d, block_len=3),
        "total_staked_usd": round(float(cost.sum()), 2),
        "total_pnl_usd": round(float(t["pnl"].sum()), 2),
        "roi_pct": round(float(100.0 * t["pnl"].sum() / cost.sum()), 3),
        "win_rate": round(float(np.mean(t["pnl"] > 0)), 4),
        "daily_sharpe": round(daily_sharpe, 3) if daily_sharpe is not None else None,
        "ann_sharpe": round(ann_sharpe, 2) if ann_sharpe is not None else None,
    }


def run_econ_suite(M: pd.DataFrame, base_col: str, wn3_col: str) -> dict:
    """Full real-book economics comparison for Base vs. +WN3 (1-lot deduped per market_ticker)."""
    tb_all = build_book_trades(M, base_col)
    tw_all = build_book_trades(M, wn3_col)

    rules = {
        "ev_gt_0": lambda t: t["model_ev"] > 0.0,
        "edge_ge_3c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.03),
        "edge_ge_5c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.05),
        "edge_ge_8c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.08),
        "edge_ge_10c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.10),
        "edge_5c_10c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.05) & (t["abs_edge"] < 0.10),
        "ev_ge_2c": lambda t: t["model_ev"] >= 0.02,
        "ev_ge_3c": lambda t: t["model_ev"] >= 0.03,
        "ev_ge_5c": lambda t: t["model_ev"] >= 0.05,
    }

    def eval_slice(tb: pd.DataFrame, tw: pd.DataFrame) -> dict:
        res = {}
        for rname, fn in rules.items():
            res[rname] = {
                "base": summarize_book_trades(tb[fn(tb)], dedupe=True),
                "wn3": summarize_book_trades(tw[fn(tw)], dedupe=True),
            }
        return res

    out = {
        "full_year": {
            "all": eval_slice(tb_all, tw_all),
            "L13": eval_slice(tb_all[tb_all["group"] == "L13"], tw_all[tw_all["group"] == "L13"]),
            "dev5": eval_slice(tb_all[tb_all["group"] == "dev5"], tw_all[tw_all["group"] == "dev5"]),
            "new6": eval_slice(tb_all[tb_all["group"] == "new6"], tw_all[tw_all["group"] == "new6"]),
        },
        "by_season": {
            "spring_summer_all": eval_slice(
                tb_all[tb_all["climate_date"] <= SPRING_END],
                tw_all[tw_all["climate_date"] <= SPRING_END],
            ),
            "fall_winter_all": eval_slice(
                tb_all[tb_all["climate_date"] >= FALL_START],
                tw_all[tw_all["climate_date"] >= FALL_START],
            ),
            "spring_summer_L13": eval_slice(
                tb_all[(tb_all["climate_date"] <= SPRING_END) & (tb_all["group"] == "L13")],
                tw_all[(tw_all["climate_date"] <= SPRING_END) & (tw_all["group"] == "L13")],
            ),
            "fall_winter_L13": eval_slice(
                tb_all[(tb_all["climate_date"] >= FALL_START) & (tb_all["group"] == "L13")],
                tw_all[(tw_all["climate_date"] >= FALL_START) & (tw_all["group"] == "L13")],
            ),
            "late_24stn_all": eval_slice(
                tb_all[tb_all["climate_date"] >= LATE_START],
                tw_all[tw_all["climate_date"] >= LATE_START],
            ),
            "late_24stn_L13": eval_slice(
                tb_all[(tb_all["climate_date"] >= LATE_START) & (tb_all["group"] == "L13")],
                tw_all[(tw_all["climate_date"] >= LATE_START) & (tw_all["group"] == "L13")],
            ),
        },
        "by_hour_full_year": {},
        "by_hour_fall_winter": {},
        "by_city_ev_gt_0": {},
        "by_city_edge_ge_5c": {},
    }

    for h in (6, 10, 14, 17):
        out["by_hour_full_year"][f"{h:02d}h"] = eval_slice(
            tb_all[tb_all["local_hour"] == h],
            tw_all[tw_all["local_hour"] == h],
        )
        out["by_hour_fall_winter"][f"{h:02d}h"] = eval_slice(
            tb_all[(tb_all["local_hour"] == h) & (tb_all["climate_date"] >= FALL_START)],
            tw_all[(tw_all["local_hour"] == h) & (tw_all["climate_date"] >= FALL_START)],
        )

    for stn in sorted(M["station_id"].unique()):
        sb = tb_all[tb_all["station_id"] == stn]
        sw = tw_all[tw_all["station_id"] == stn]
        out["by_city_ev_gt_0"][stn] = {
            "group": group_label(stn),
            "median_book_spread_c": round(float(sb["spread"].median() * 100.0), 2) if len(sb) else None,
            "base": summarize_book_trades(sb[sb["model_ev"] > 0.0], dedupe=True),
            "wn3": summarize_book_trades(sw[sw["model_ev"] > 0.0], dedupe=True),
        }
        out["by_city_edge_ge_5c"][stn] = {
            "group": group_label(stn),
            "median_book_spread_c": round(float(sb["spread"].median() * 100.0), 2) if len(sb) else None,
            "base": summarize_book_trades(sb[(sb["model_ev"] > 0.0) & (sb["abs_edge"] >= 0.05)], dedupe=True),
            "wn3": summarize_book_trades(sw[(sw["model_ev"] > 0.0) & (sw["abs_edge"] >= 0.05)], dedupe=True),
        }

    return out


def compute_full_standalone(df: pd.DataFrame) -> dict:
    """Standalone WN3 accuracy for full year, spring/summer, fall/winter, late_24stn."""
    ev = df.drop_duplicates(subset=["station_id", "climate_date", "local_hour"]).copy()
    ev = ev[ev["wn3_tmax_mean_f"].notna() & ev["label_f"].notna()]

    def stats(sub: pd.DataFrame) -> dict:
        y = sub["label_f"].to_numpy(dtype="float64")
        res = {"n_station_days": int(len(sub))}
        for name, col in [("wn3_d1", "wn3_tmax_mean_f"), ("nbm", "nbm_tmax_f"), ("hrrr", "hrrr_day_max_f")]:
            v = sub[col].to_numpy(dtype="float64")
            ok = np.isfinite(v) & np.isfinite(y)
            if ok.sum() >= 10:
                err = v[ok] - y[ok]
                res[name] = {
                    "n": int(ok.sum()),
                    "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
                    "mae": round(float(np.mean(np.abs(err))), 4),
                    "bias": round(float(np.mean(err)), 4),
                }
        ok3 = sub[["wn3_tmax_mean_f", "nbm_tmax_f", "hrrr_day_max_f", "label_f"]].notna().all(axis=1)
        s3 = sub[ok3]
        if len(s3) >= 30:
            d_wn3 = (s3["wn3_tmax_mean_f"] - s3["nbm_tmax_f"]).to_numpy()
            d_y = (s3["label_f"] - s3["nbm_tmax_f"]).to_numpy()
            corr = float(np.corrcoef(d_wn3, d_y)[0, 1]) if np.std(d_wn3) > 1e-9 else 0.0
            X = np.column_stack([np.ones(len(s3)), s3["wn3_tmax_mean_f"], s3["nbm_tmax_f"], s3["hrrr_day_max_f"]])
            yy = s3["label_f"].to_numpy()
            beta, _, _, _ = np.linalg.lstsq(X, yy, rcond=None)
            X2 = np.column_stack([np.ones(len(s3)), s3["nbm_tmax_f"], s3["hrrr_day_max_f"]])
            b2, _, _, _ = np.linalg.lstsq(X2, yy, rcond=None)
            res["orthogonal"] = {
                "n": int(len(s3)),
                "corr_wn3_minus_nbm": round(corr, 4),
                "ols_w_wn3_nbm_hrrr": [round(float(x), 4) for x in beta[1:]],
                "rmse_noaa_ols": round(float(np.sqrt(np.mean((X2 @ b2 - yy) ** 2))), 4),
                "rmse_wn3_ols": round(float(np.sqrt(np.mean((X @ beta - yy) ** 2))), 4),
            }
        return res

    out = {}
    for wname, d0, d1 in [
        ("full_2026_06h", dt.date(2026, 1, 2), EVAL_END),
        ("spring_summer_06h", G.OOF_START, SPRING_END),
        ("fall_winter_06h", FALL_START, EVAL_END),
        ("late_24stn_06h", LATE_START, EVAL_END),
    ]:
        sub = ev[(ev["climate_date"] >= d0) & (ev["climate_date"] <= d1) & (ev["local_hour"] == 6)]
        out[wname] = {
            "all": stats(sub),
            "L13": stats(sub[sub["station_id"].isin(G.L13_STATIONS)]),
            "dev5": stats(sub[sub["station_id"].isin(G.DEV5_STATIONS)]),
            "new6": stats(sub[sub["station_id"].isin(G.NEW6_STATIONS)]),
        }
    return out


def main() -> None:
    t_start = time.time()
    log(f"Starting Step 2B Full-Year Ablation + Real-Book Economics (THREADS={THREADS})")
    G.register_feature_sets()
    S2B.register_feature_sets()

    df = S2B.load_unified_with_wn3()
    df["group"] = df["station_id"].map(group_label)

    pre_blocks = G.make_blocks(G.OOF_START, dt.date(2026, 8, 20), G.BLOCK_DAYS)
    eval_blocks = G.make_blocks(G.EVAL_START, G.EVAL_END, G.BLOCK_DAYS)
    all_blocks = pre_blocks + eval_blocks
    assert len(all_blocks) == 21, f"Expected 21 blocks, got {len(all_blocks)}"
    log(f"Blocks: {len(all_blocks)} ({all_blocks[0][0]}..{all_blocks[-1][1]})")

    standalone = compute_full_standalone(df)
    log("Standalone accuracy computed")

    stage = os.environ.get("STEP2B_STAGE", "all")
    if OUT_PREDS.exists() and stage == "score":
        M = pd.read_parquet(OUT_PREDS)
        M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
        timing = {"reused_preds": True}
    else:
        arm0_df, tau_log = G.fit_predict_arm0_null(df, all_blocks)
        log(f"Arm 0 p_temp done ({len(arm0_df):,} rows)")

        oof_base, t_base = rolling_5heads(df, all_blocks, "step2b_arm2", "base_5h")
        comb_base = build_combinations(oof_base, all_blocks, "base")

        oof_wn3, t_wn3 = rolling_5heads(df, all_blocks, "step2b_arm2_wn3", "wn3_5h", reuse_emos=oof_base)
        comb_wn3 = build_combinations(oof_wn3, all_blocks, "wn3")

        meta_cols = [
            "snapshot_id", "climate_date", "station_id", "group", "event_ticker", "market_ticker",
            "as_of_ts", "local_hour", "p_market", "y",
            "yes_bid", "yes_ask", "spread", "two_sided", "raw_mid", "quote_age_min", "volume",
        ]
        ev = df[(df["climate_date"] >= G.OOF_START) & (df["climate_date"] <= EVAL_END)][meta_cols].copy()
        hb = oof_base[["snapshot_id", "p_lgbm_residual", "p_catboost_residual", "p_emos_plus", "p_mlx_dist_net", "p_hurdle_bqn"]].rename(
            columns={f"p_{h}": f"base_p_{h}" for h in HEADS5}
        )
        hw = oof_wn3[["snapshot_id", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn"]].rename(
            columns={f"p_{h}": f"wn3_p_{h}" for h in HEADS5 if h != "emos_plus"}
        )

        M = (
            ev.merge(arm0_df, on="snapshot_id", how="inner")
            .merge(hb, on="snapshot_id", how="inner")
            .merge(comb_base, on="snapshot_id", how="inner")
            .merge(hw, on="snapshot_id", how="inner")
            .merge(comb_wn3, on="snapshot_id", how="inner")
        )
        req = ["p_market", "p_temp", "base_h2_eqlog_mkt", "wn3_h2_eqlog_mkt", "y"]
        M = M[M[req].notna().all(axis=1)].copy()
        M = M[M.groupby(KEY)["y"].transform("sum") == 1.0].reset_index(drop=True)
        M.to_parquet(OUT_PREDS, index=False)
        log(f"Saved {OUT_PREDS}: {len(M):,} rows ({M['climate_date'].min()}..{M['climate_date'].max()})")
        timing = {"base_5h_wall_s": t_base["wall_s"], "wn3_5h_wall_s": t_wn3["wall_s"], "threads": THREADS}

    repro = {}
    if REF_ABL_JSON.exists():
        ref = json.loads(REF_ABL_JSON.read_text())
        late = M[M["climate_date"] >= LATE_START]
        for label, col_ours, col_ref in [
            ("h5_stack", "base_h5_stack", "h5_stack"),
            ("h2_eqlog_mkt", "base_h2_eqlog_mkt", "h2_eqlog_mkt_heads"),
        ]:
            sc_ours = score_pair(late, col_ours, col_ours)["dll_20_80"]["base_vs_ptemp"]["mean"]
            sc_ref = ref["slices"]["all24"]["models"][col_ref]["dll_20_80_unw_vs_ptemp"]["mean"]
            repro[label] = {"ours": sc_ours, "ref_spl44": sc_ref, "diff": round(sc_ours - sc_ref, 6)}
        log(f"Repro check vs SPL-44: {repro}")

    windows = {
        "full_year": M,
        "spring_summer": M[M["climate_date"] <= SPRING_END],
        "fall_winter": M[M["climate_date"] >= FALL_START],
        "late_24stn": M[M["climate_date"] >= LATE_START],
    }

    ablation = {}
    for mlabel, bcol, wcol in [
        ("h2_eqlog_mkt", "base_h2_eqlog_mkt", "wn3_h2_eqlog_mkt"),
        ("h2_eqlog_heads", "base_h2_eqlog_heads", "wn3_h2_eqlog_heads"),
        ("h2_avg", "base_h2_avg", "wn3_h2_avg"),
        ("h5_stack", "base_h5_stack", "wn3_h5_stack"),
        ("h5_eqlog_mkt", "base_h5_eqlog_mkt", "wn3_h5_eqlog_mkt"),
    ]:
        ablation[mlabel] = {}
        for wname, wdf in windows.items():
            ablation[mlabel][wname] = score_window_grid(wdf, bcol, wcol)
        log(f"Scored log-loss ablation for {mlabel}")

    econ = {
        "h2_eqlog_mkt": run_econ_suite(M, "base_h2_eqlog_mkt", "wn3_h2_eqlog_mkt"),
        "h5_stack": run_econ_suite(M, "base_h5_stack", "wn3_h5_stack"),
    }
    log("Scored real-book economics suite")

    results = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "eval_window": {"start": str(M["climate_date"].min()), "end": str(M["climate_date"].max()),
                        "n_rows": int(len(M)), "n_dates": int(M["climate_date"].nunique())},
        "timing": timing,
        "reproducibility_vs_spl44": repro,
        "standalone_accuracy": standalone,
        "ablation": ablation,
        "economics": econ,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    log(f"SAVED {OUT_JSON} in {time.time() - t_start:.1f}s")

    print("\n=== REPRO CHECK (late_24stn vs SPL-44) ===")
    print(json.dumps(repro, indent=2))
    print("\n=== SEASONAL SPLIT (20-80c dLL vs p_temp & pairwise WN3-Base) ===")
    for mlabel in ("h2_eqlog_mkt", "h5_stack"):
        print(f"\n--- {mlabel} ---")
        for wname in ("full_year", "spring_summer", "fall_winter", "late_24stn"):
            s = ablation[mlabel][wname]["all"]
            u = s["dll_20_80"]
            b = s["dll_b1"]
            print(
                f"  {wname:14s} (n20={s['n_20_80']:5d}): 20-80 base={u['base_vs_ptemp']['mean']:+.5f} "
                f"wn3={u['wn3_vs_ptemp']['mean']:+.5f} diff={u['wn3_minus_base_d1']['mean']:+.5f} "
                f"CI={u['wn3_minus_base_d1']['ci95']} | B1 diff={b['wn3_minus_base_d1']['mean']:+.5f} CI={b['wn3_minus_base_d1']['ci95']}"
            )
    print("\n=== REAL-BOOK ECONOMICS SUMMARY (1-lot deduped per market_ticker) ===")
    for mlabel in ("h2_eqlog_mkt", "h5_stack"):
        print(f"\n--- {mlabel} ---")
        for rname in ("ev_gt_0", "edge_ge_5c", "edge_5c_10c", "edge_ge_10c"):
            eb = econ[mlabel]["full_year"]["all"][rname]["base"]
            ew = econ[mlabel]["full_year"]["all"][rname]["wn3"]
            print(
                f"  FULL ALL  {rname:11s}: Base n={eb['n_trades']:4d} {eb['pnl_c_d1']['mean']:+.2f}c {eb['pnl_c_d1']['ci95']} (USD {eb['total_pnl_usd']:+.1f}/{eb['total_staked_usd']:.0f}, {eb['roi_pct']:+.1f}%) | "
                f"WN3 n={ew['n_trades']:4d} {ew['pnl_c_d1']['mean']:+.2f}c {ew['pnl_c_d1']['ci95']} (USD {ew['total_pnl_usd']:+.1f}/{ew['total_staked_usd']:.0f}, {ew['roi_pct']:+.1f}%)"
            )
        for rname in ("ev_gt_0", "edge_ge_5c"):
            eb = econ[mlabel]["by_hour_full_year"]["06h"][rname]["base"]
            ew = econ[mlabel]["by_hour_full_year"]["06h"][rname]["wn3"]
            print(
                f"  FULL 06h  {rname:11s}: Base n={eb['n_trades']:4d} {eb['pnl_c_d1']['mean']:+.2f}c {eb['pnl_c_d1']['ci95']} | "
                f"WN3 n={ew['n_trades']:4d} {ew['pnl_c_d1']['mean']:+.2f}c {ew['pnl_c_d1']['ci95']}"
            )


if __name__ == "__main__":
    main()

