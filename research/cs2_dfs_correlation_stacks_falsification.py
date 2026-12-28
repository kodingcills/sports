#!/usr/bin/env python3
"""
Multi-year causal OOS falsification of CS:GO (MR15) and CS2 (MR12) MAPS 1-2 Kills
DFS pick'em correlation stacks.

Part 1: Multi-year HLTV CS:GO MR15 BO3 causal OOS backtest (2015-2017 IS, 2018-2020 OOS).
Part 2: Direct CS2 MR12 real pre-match prop-line validation (Dec 2026, kills_maps_1_2 & headshots_maps_1_2).
Part 3: Empirical CS2 MR12 (2025 & Dec 2026) vs CS:GO MR15 (2015-2020) round-count variance comparison.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/Users/tofuinparis/Projects/sports")
DATA_DIR = ROOT / "data" / "spl155"
REPORT_PATH = ROOT / "research" / "CS2_DFS_CORRELATION_STACKS_FALSIFICATION.md"
SUMMARY_JSON = DATA_DIR / "results_summary.json"

N_BOOT = 2000
SEED = 15501

PAYOUT_PP_6FLEX = {6: 25.0, 5: 2.0, 4: 0.4}
PAYOUT_PP_5FLEX = {5: 10.0, 4: 2.0, 3: 0.4}
PAYOUT_UD_5INS = {5: 10.0, 4: 2.5}


def eval_slip_payouts(hits: np.ndarray, pay_map: dict, top_haircut: float = 1.0, all_scale: float = 1.0) -> np.ndarray:
    top_k = max(pay_map.keys())
    out = np.zeros(len(hits), dtype=np.float64)
    for k, mult in pay_map.items():
        eff = mult * all_scale * (top_haircut if k == top_k else 1.0)
        out[hits == k] = eff
    return out - 1.0


def solve_breakevens(hits: np.ndarray, pay_map: dict) -> Tuple[float, float]:
    top_k = max(pay_map.keys())
    p_top = float(np.mean(hits == top_k))
    non_top_ev = sum(float(np.mean(hits == k)) * mult for k, mult in pay_map.items() if k != top_k)
    be_top = (1.0 - non_top_ev) / max(p_top, 1e-12)
    base_ev = non_top_ev + p_top * pay_map[top_k]
    be_scale = 1.0 / max(base_ev, 1e-12)
    return be_top, be_scale


def date_cluster_boot(rois: np.ndarray, dates: np.ndarray, rng: np.random.Generator) -> Tuple[float, float]:
    uniq, inv = np.unique(dates, return_inverse=True)
    n_d = len(uniq)
    if n_d < 2:
        m = float(np.mean(rois))
        return m, m
    sums = np.bincount(inv, weights=rois, minlength=n_d)
    cnts = np.bincount(inv, minlength=n_d)
    idx = rng.integers(0, n_d, size=(N_BOOT, n_d))
    bmeans = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1)
    return float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))


def date_cluster_diff_boot(
    rois_a: np.ndarray, dates_a: np.ndarray, rois_b: np.ndarray, dates_b: np.ndarray, rng: np.random.Generator
) -> Tuple[float, float, float]:
    all_dates = np.union1d(dates_a, dates_b)
    n_d = len(all_dates)
    if n_d < 2:
        d = float(np.mean(rois_a) - np.mean(rois_b))
        return d, d, d
    idx_a = np.searchsorted(all_dates, dates_a)
    idx_b = np.searchsorted(all_dates, dates_b)
    sa = np.bincount(idx_a, weights=rois_a, minlength=n_d)
    ca = np.bincount(idx_a, minlength=n_d)
    sb = np.bincount(idx_b, weights=rois_b, minlength=n_d)
    cb = np.bincount(idx_b, minlength=n_d)
    draw = rng.integers(0, n_d, size=(N_BOOT, n_d))
    ma = sa[draw].sum(axis=1) / np.maximum(ca[draw].sum(axis=1), 1)
    mb = sb[draw].sum(axis=1) / np.maximum(cb[draw].sum(axis=1), 1)
    diff = ma - mb
    return float(np.mean(rois_a) - np.mean(rois_b)), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def phi_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def calibrate_leg(
    is_act: np.ndarray, is_pred: np.ndarray, oos_act: np.ndarray, oos_pred: np.ndarray, regime: str, side: str
) -> np.ndarray:
    is_res = is_act - is_pred
    oos_res = oos_act - oos_pred
    if regime in ("oos_exact_50", "oos_exact_485", "oos_exact_470"):
        target = {"oos_exact_50": 0.50, "oos_exact_485": 0.485, "oos_exact_470": 0.470}[regime]
        if side == "O":
            thr = float(np.quantile(oos_res, 1.0 - target))
            return oos_res > thr
        else:
            thr = float(np.quantile(oos_res, target))
            return oos_res < thr
    elif regime == "cal_disc_50":
        is_med = float(np.median(is_res))
        line = np.floor(oos_pred + is_med) + 0.5
        return (oos_act > line) if side == "O" else (oos_act < line)
    else:
        raise ValueError(f"Unknown regime: {regime}")


def summarize_slip(
    name: str,
    hits: np.ndarray,
    dates: np.ndarray,
    pay_map: dict,
    leg_hrs: List[float],
    rng: np.random.Generator,
    ctrl_hits=None,
    ctrl_dates=None,
) -> dict:
    top_k = max(pay_map.keys())
    rois = eval_slip_payouts(hits, pay_map, 1.0, 1.0)
    ci_lo, ci_hi = date_cluster_boot(rois, dates, rng)
    be_top, be_scale = solve_breakevens(hits, pay_map)
    p_top = float(np.mean(hits == top_k))
    indep_p_top = float(np.prod(leg_hrs))
    lift = p_top / max(indep_p_top, 1e-12)

    haircuts_top = {}
    haircuts_prop = {}
    for hc in (0.85, 0.75, 0.65, 0.55):
        haircuts_top[f"{hc:.2f}"] = float(np.mean(eval_slip_payouts(hits, pay_map, top_haircut=hc, all_scale=1.0)))
        haircuts_prop[f"{hc:.2f}"] = float(np.mean(eval_slip_payouts(hits, pay_map, top_haircut=1.0, all_scale=hc)))

    diff_ctrl = None
    if ctrl_hits is not None and ctrl_dates is not None and len(ctrl_hits) > 0:
        ctrl_rois = eval_slip_payouts(ctrl_hits, pay_map, 1.0, 1.0)
        dm, dlo, dhi = date_cluster_diff_boot(rois, dates, ctrl_rois, ctrl_dates, rng)
        diff_ctrl = {"diff": dm, "ci_lo": dlo, "ci_hi": dhi}

    return {
        "name": name,
        "n_slips": int(len(hits)),
        "n_dates": int(len(np.unique(dates))),
        "mean_leg_hr": float(np.mean(leg_hrs)),
        "roi": float(np.mean(rois)),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_top": p_top,
        "lift": lift,
        "be_top": be_top,
        "be_scale": be_scale,
        "haircuts_top": haircuts_top,
        "haircuts_prop": haircuts_prop,
        "diff_vs_ctrl": diff_ctrl,
    }


def build_two_game_pairs(df: pd.DataFrame, date_col: str, rng: np.random.Generator) -> List[Tuple[int, int, str]]:
    pairs = []
    for dt, grp in df.groupby(date_col, sort=True):
        idxs = grp.index.to_numpy().copy()
        if len(idxs) < 2:
            continue
        rng.shuffle(idxs)
        for i in range(0, len(idxs) - 1, 2):
            pairs.append((int(idxs[i]), int(idxs[i + 1]), str(dt)))
    return pairs


def build_cross_game_ctrl(
    leg_arrays: List[np.ndarray], dates: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    k = len(leg_arrays)
    hits_list = []
    dates_list = []
    for dt in np.unique(dates):
        mask = np.where(dates == dt)[0]
        m = len(mask)
        if m < k:
            continue
        perm = rng.permutation(mask)
        sub_hits = np.zeros(m, dtype=np.int32)
        for j in range(k):
            shifted = np.roll(perm, -j)
            sub_hits += leg_arrays[j][shifted].astype(np.int32)
        hits_list.append(sub_hits)
        dates_list.append(np.full(m, dt))
    if not hits_list:
        return np.array([], dtype=np.int32), np.array([], dtype=str)
    return np.concatenate(hits_list), np.concatenate(dates_list)


def build_causal_csgo_panel(min_prior: int = 3, window: int = 10) -> Tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(DATA_DIR / "csgo_bo3_m12_2015_2020.parquet")
    rmap = pd.read_parquet(DATA_DIR / "csgo_bo3_map_rounds.parquet").rename(columns={"_map": "map_name"})
    rmap_lookup = {(int(r.match_id), str(r.map_name)): int(r.total_rounds) for r in rmap.itertuples(index=False)}

    df = df.sort_values(["date", "match_id", "team", "player_id"]).reset_index(drop=True)
    by_date = defaultdict(list)
    for (dt, mid), grp in df.groupby(["date", "match_id"], sort=True):
        teams = sorted(grp["team"].unique().tolist())
        if len(teams) != 2:
            continue
        ta, tb = teams[0], teams[1]
        ga = grp[grp["team"] == ta]
        gb = grp[grp["team"] == tb]
        if len(ga) != 5 or len(gb) != 5:
            continue
        by_date[str(dt)].append((int(mid), ta, tb, ga, gb))

    p_hist: Dict[int, deque] = defaultdict(lambda: deque(maxlen=window))
    t_for: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
    t_agn: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
    m_hist: Dict[str, deque] = defaultdict(lambda: deque(maxlen=400))
    g_hist: deque = deque(maxlen=2000)

    rows = []
    diag = {
        "total_clean_bo3": 0,
        "eligible_3v3": 0,
        "eligible_5v5": 0,
        "unique_players_raw": int(df["player_id"].nunique()),
        "unique_teams_raw": int(df["team"].nunique()),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
    }

    for dt in sorted(by_date.keys()):
        day_matches = by_date[dt]
        lg_avg = (sum(g_hist) / len(g_hist)) if len(g_hist) >= 20 else 35.0
        team_lg_avg = lg_avg * 5.0

        for mid, ta, tb, ga, gb in day_matches:
            diag["total_clean_bo3"] += 1
            map1 = str(ga["map_1"].iloc[0])
            map2 = str(ga["map_2"].iloc[0])
            m1_avg = (sum(m_hist[map1]) / len(m_hist[map1])) if len(m_hist[map1]) >= 20 else (lg_avg / 2.0)
            m2_avg = (sum(m_hist[map2]) / len(m_hist[map2])) if len(m_hist[map2]) >= 20 else (lg_avg / 2.0)

            af = (sum(t_for[ta]) / len(t_for[ta])) if len(t_for[ta]) >= 3 else team_lg_avg
            bf = (sum(t_for[tb]) / len(t_for[tb])) if len(t_for[tb]) >= 3 else team_lg_avg
            aa = (sum(t_agn[ta]) / len(t_agn[ta])) if len(t_agn[ta]) >= 3 else team_lg_avg
            ba = (sum(t_agn[tb]) / len(t_agn[tb])) if len(t_agn[tb]) >= 3 else team_lg_avg

            def rank_players(gdf: pd.DataFrame):
                cands = []
                for r in gdf.itertuples(index=False):
                    dq = p_hist.get(int(r.player_id))
                    if dq and len(dq) >= min_prior:
                        cands.append((sum(dq) / len(dq), len(dq), int(r.player_id), float(r.m12_kills)))
                cands.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
                return cands

            ca = rank_players(ga)
            cb = rank_players(gb)
            if len(ca) >= 3 and len(cb) >= 3:
                diag["eligible_3v3"] += 1
                is_full5 = (len(ca) == 5 and len(cb) == 5)
                if is_full5:
                    diag["eligible_5v5"] += 1
                r1 = rmap_lookup.get((mid, map1), np.nan)
                r2 = rmap_lookup.get((mid, map2), np.nan)
                m12_r = (r1 + r2) if (not np.isnan(r1) and not np.isnan(r2)) else np.nan
                rec = {
                    "date_str": dt,
                    "year": int(dt[:4]),
                    "match_id": mid,
                    "team_a": ta,
                    "team_b": tb,
                    "map_1": map1,
                    "map_2": map2,
                    "a_for": af,
                    "b_for": bf,
                    "a_agn": aa,
                    "b_agn": ba,
                    "map1_avg": m1_avg,
                    "map2_avg": m2_avg,
                    "lg_avg": lg_avg,
                    "m12_rounds": m12_r,
                    "full_5v5": int(is_full5),
                }
                for k in range(5):
                    rec[f"A_p{k+1}_mean"] = ca[k][0] if k < len(ca) else np.nan
                    rec[f"A_p{k+1}_act"] = ca[k][3] if k < len(ca) else np.nan
                    rec[f"B_p{k+1}_mean"] = cb[k][0] if k < len(cb) else np.nan
                    rec[f"B_p{k+1}_act"] = cb[k][3] if k < len(cb) else np.nan
                rows.append(rec)

        for mid, ta, tb, ga, gb in day_matches:
            sa = float(ga["m12_kills"].sum())
            sb = float(gb["m12_kills"].sum())
            t_for[ta].append(sa)
            t_agn[ta].append(sb)
            t_for[tb].append(sb)
            t_agn[tb].append(sa)
            map1 = str(ga["map_1"].iloc[0])
            map2 = str(ga["map_2"].iloc[0])
            m_hist[map1].append(float(ga["m1_kills"].mean() + gb["m1_kills"].mean()) / 2.0)
            m_hist[map2].append(float(ga["m2_kills"].mean() + gb["m2_kills"].mean()) / 2.0)
            for gdf in (ga, gb):
                for r in gdf.itertuples(index=False):
                    k12 = float(r.m12_kills)
                    p_hist[int(r.player_id)].append(k12)
                    g_hist.append(k12)

    return pd.DataFrame(rows), diag


def run_part1_csgo_backtest() -> dict:
    print("=== PART 1: Multi-Year HLTV CS:GO (MR15) Causal OOS Backtest ===", flush=True)
    rng = np.random.default_rng(SEED)
    mdf, diag = build_causal_csgo_panel(min_prior=3, window=10)
    print(
        f"  Clean BO3={diag['total_clean_bo3']}, causal>=3v3={diag['eligible_3v3']}, causal5v5={diag['eligible_5v5']}",
        flush=True,
    )

    is_df = mdf[mdf["year"].isin([2015, 2016, 2017])].reset_index(drop=True)
    oos_df = mdf[mdf["year"].isin([2018, 2019, 2020])].reset_index(drop=True)
    print(f"  Split: IS (2015-17)={len(is_df)} | OOS (2018-20)={len(oos_df)}", flush=True)
    print("  OOS by year:", oos_df["year"].value_counts().sort_index().to_dict(), flush=True)
    print(
        f"  Symmetry check OOS: mean(A_p1)={oos_df['A_p1_act'].mean():.3f} vs mean(B_p1)={oos_df['B_p1_act'].mean():.3f}",
        flush=True,
    )

    feats = ["a_for", "b_for", "a_agn", "b_agn", "map1_avg", "map2_avg", "lg_avg"]
    r2_diag = {}
    for side in ("A", "B"):
        for k in range(1, 6):
            col = f"{side}_p{k}"
            is_sub = is_df if k <= 3 else is_df[is_df["full_5v5"] == 1]
            X_is = np.column_stack(
                [np.ones(len(is_sub)), is_sub[f"{col}_mean"].to_numpy()] + [is_sub[f].to_numpy() for f in feats]
            )
            beta, *_ = np.linalg.lstsq(X_is, is_sub[f"{col}_act"].to_numpy(), rcond=None)
            X_is_all = np.column_stack(
                [np.ones(len(is_df)), is_df[f"{col}_mean"].to_numpy()] + [is_df[f].to_numpy() for f in feats]
            )
            X_oos_all = np.column_stack(
                [np.ones(len(oos_df)), oos_df[f"{col}_mean"].to_numpy()] + [oos_df[f].to_numpy() for f in feats]
            )
            is_df[f"{col}_pred"] = X_is_all @ beta
            oos_df[f"{col}_pred"] = X_oos_all @ beta
            is_df[f"{col}_resid"] = is_df[f"{col}_act"] - is_df[f"{col}_pred"]
            oos_df[f"{col}_resid"] = oos_df[f"{col}_act"] - oos_df[f"{col}_pred"]

            valid_oos = oos_df[oos_df[f"{col}_act"].notna()]
            r2_naive = float(
                1.0 - np.var(valid_oos[f"{col}_act"] - valid_oos[f"{col}_mean"]) / np.var(valid_oos[f"{col}_act"])
            )
            r2_ols = float(1.0 - np.var(valid_oos[f"{col}_resid"]) / np.var(valid_oos[f"{col}_act"]))
            r2_diag[col] = {"r2_naive": round(r2_naive, 4), "r2_ols": round(r2_ols, 4)}

    print("  Matchup+Map OLS OOS R2 (A_p1..A_p5):", {k: r2_diag[k] for k in ("A_p1", "A_p2", "A_p3", "A_p4", "A_p5")}, flush=True)

    is5 = is_df[is_df["full_5v5"] == 1].reset_index(drop=True)
    oos5 = oos_df[oos_df["full_5v5"] == 1].reset_index(drop=True)
    slots = [f"A_p{k}" for k in range(1, 6)] + [f"B_p{k}" for k in range(1, 6)]
    bin5 = {
        s: calibrate_leg(
            is5[f"{s}_act"].to_numpy(),
            is5[f"{s}_pred"].to_numpy(),
            oos5[f"{s}_act"].to_numpy(),
            oos5[f"{s}_pred"].to_numpy(),
            "oos_exact_50",
            "O",
        )
        for s in slots
    }
    phi_mat = {}
    rho_mat = {}
    for s1 in slots:
        phi_mat[s1] = {}
        rho_mat[s1] = {}
        for s2 in slots:
            phi_mat[s1][s2] = round(phi_corr(bin5[s1], bin5[s2]), 4)
            rho_mat[s1][s2] = round(spearman_corr(oos5[f"{s1}_resid"].to_numpy(), oos5[f"{s2}_resid"].to_numpy()), 4)

    same_top3_phi = float(np.mean([phi_mat["A_p1"]["A_p2"], phi_mat["A_p1"]["A_p3"], phi_mat["A_p2"]["A_p3"],
                                   phi_mat["B_p1"]["B_p2"], phi_mat["B_p1"]["B_p3"], phi_mat["B_p2"]["B_p3"]]))
    same_top3_rho = float(np.mean([rho_mat["A_p1"]["A_p2"], rho_mat["A_p1"]["A_p3"], rho_mat["A_p2"]["A_p3"],
                                   rho_mat["B_p1"]["B_p2"], rho_mat["B_p1"]["B_p3"], rho_mat["B_p2"]["B_p3"]]))
    same_bot3_phi = float(np.mean([phi_mat["A_p3"]["A_p4"], phi_mat["A_p3"]["A_p5"], phi_mat["A_p4"]["A_p5"],
                                   phi_mat["B_p3"]["B_p4"], phi_mat["B_p3"]["B_p5"], phi_mat["B_p4"]["B_p5"]]))
    same_bot3_rho = float(np.mean([rho_mat["A_p3"]["A_p4"], rho_mat["A_p3"]["A_p5"], rho_mat["A_p4"]["A_p5"],
                                   rho_mat["B_p3"]["B_p4"], rho_mat["B_p3"]["B_p5"], rho_mat["B_p4"]["B_p5"]]))
    opp_top3_phi = float(np.mean([phi_mat[f"A_p{i}"][f"B_p{j}"] for i in (1, 2, 3) for j in (1, 2, 3)]))
    opp_top3_rho = float(np.mean([rho_mat[f"A_p{i}"][f"B_p{j}"] for i in (1, 2, 3) for j in (1, 2, 3)]))
    opp_bot3_phi = float(np.mean([phi_mat[f"A_p{i}"][f"B_p{j}"] for i in (3, 4, 5) for j in (3, 4, 5)]))
    opp_bot3_rho = float(np.mean([rho_mat[f"A_p{i}"][f"B_p{j}"] for i in (3, 4, 5) for j in (3, 4, 5)]))

    r_valid = oos5[oos5["m12_rounds"].notna()]
    corr_with_rounds = {
        s: round(spearman_corr(r_valid[f"{s}_resid"].to_numpy(), r_valid["m12_rounds"].to_numpy()), 4)
        for s in ("A_p1", "A_p2", "A_p3", "A_p4", "A_p5")
    }

    corr_summary = {
        "n_full5v5_oos": int(len(oos5)),
        "same_top3_phi": round(same_top3_phi, 4),
        "same_top3_rho": round(same_top3_rho, 4),
        "same_bot3_phi": round(same_bot3_phi, 4),
        "same_bot3_rho": round(same_bot3_rho, 4),
        "opp_top3_phi": round(opp_top3_phi, 4),
        "opp_top3_rho": round(opp_top3_rho, 4),
        "opp_bot3_phi": round(opp_bot3_phi, 4),
        "opp_bot3_rho": round(opp_bot3_rho, 4),
        "A1_A2_phi": phi_mat["A_p1"]["A_p2"],
        "A1_A2_rho": rho_mat["A_p1"]["A_p2"],
        "A1_B1_phi": phi_mat["A_p1"]["B_p1"],
        "A1_B1_rho": rho_mat["A_p1"]["B_p1"],
        "A4_A5_phi": phi_mat["A_p4"]["A_p5"],
        "A4_B4_phi": phi_mat["A_p4"]["B_p4"],
        "corr_resid_with_m12_rounds": corr_with_rounds,
        "n_with_m12_rounds": int(len(r_valid)),
    }
    print("  Correlations summary:", corr_summary, flush=True)

    pairs_2g = build_two_game_pairs(oos_df, "date_str", rng)
    i1 = np.array([p[0] for p in pairs_2g], dtype=np.int32)
    i2 = np.array([p[1] for p in pairs_2g], dtype=np.int32)
    d_2g = np.array([p[2] for p in pairs_2g])
    d_1g = oos_df["date_str"].to_numpy()

    regimes = ["oos_exact_50", "oos_exact_485", "oos_exact_470", "cal_disc_50"]
    results: Dict[str, dict] = {}
    yearly_485 = {}

    for reg in regimes:
        legs_O = {}
        legs_U = {}
        for col in ("A_p1", "A_p2", "A_p3", "B_p1", "B_p2", "B_p3"):
            legs_O[col] = calibrate_leg(
                is_df[f"{col}_act"].to_numpy(),
                is_df[f"{col}_pred"].to_numpy(),
                oos_df[f"{col}_act"].to_numpy(),
                oos_df[f"{col}_pred"].to_numpy(),
                reg,
                "O",
            )
            legs_U[col] = calibrate_leg(
                is_df[f"{col}_act"].to_numpy(),
                is_df[f"{col}_pred"].to_numpy(),
                oos_df[f"{col}_act"].to_numpy(),
                oos_df[f"{col}_pred"].to_numpy(),
                reg,
                "U",
            )

        A1O, A2O, A3O = legs_O["A_p1"], legs_O["A_p2"], legs_O["A_p3"]
        B1O, B2O, B3O = legs_O["B_p1"], legs_O["B_p2"], legs_O["B_p3"]
        A1U, A2U, A3U = legs_U["A_p1"], legs_U["A_p2"], legs_U["A_p3"]
        B1U, B2U, B3U = legs_U["B_p1"], legs_U["B_p2"], legs_U["B_p3"]

        ctrl6_O_hits, ctrl6_O_dates = build_cross_game_ctrl([A1O, A2O, A3O, B1O, B2O, B3O], d_1g, rng)
        ctrl6_U_hits, ctrl6_U_dates = build_cross_game_ctrl([A1U, A2U, A3U, B1U, B2U, B3U], d_1g, rng)
        ctrl5_O_hits, ctrl5_O_dates = build_cross_game_ctrl([A1O, A2O, A3O, B1O, B2O], d_1g, rng)
        ctrl5_U_hits, ctrl5_U_dates = build_cross_game_ctrl([A1U, A2U, A3U, B1U, B2U], d_1g, rng)

        hrs6_O = [float(x.mean()) for x in (A1O, A2O, A3O, B1O, B2O, B3O)]
        hrs6_U = [float(x.mean()) for x in (A1U, A2U, A3U, B1U, B2U, B3U)]
        hrs6_D = [float(x.mean()) for x in (A1O, A2O, A3O, B1U, B2U, B3U)]
        hrs5_O = [float(x.mean()) for x in (A1O, A2O, A3O, B1O, B2O)]
        hrs5_U = [float(x.mean()) for x in (A1U, A2U, A3U, B1U, B2U)]

        h_round_o = (A1O.astype(int) + A2O.astype(int) + A3O.astype(int) + B1O.astype(int) + B2O.astype(int) + B3O.astype(int))
        h_round_u = (A1U.astype(int) + A2U.astype(int) + A3U.astype(int) + B1U.astype(int) + B2U.astype(int) + B3U.astype(int))
        h_dom_1 = (A1O.astype(int) + A2O.astype(int) + A3O.astype(int) + B1U.astype(int) + B2U.astype(int) + B3U.astype(int))
        h_dom_1b = (A1U.astype(int) + A2U.astype(int) + A3U.astype(int) + B1O.astype(int) + B2O.astype(int) + B3O.astype(int))
        h_5p_o = (A1O.astype(int) + A2O.astype(int) + A3O.astype(int) + B1O.astype(int) + B2O.astype(int))
        h_5p_u = (A1U.astype(int) + A2U.astype(int) + A3U.astype(int) + B1U.astype(int) + B2U.astype(int))
        h_2g_o = (A1O[i1].astype(int) + A2O[i1].astype(int) + A3O[i1].astype(int) + A1O[i2].astype(int) + A2O[i2].astype(int) + A3O[i2].astype(int))
        h_2g_u = (A1U[i1].astype(int) + A2U[i1].astype(int) + A3U[i1].astype(int) + A1U[i2].astype(int) + A2U[i2].astype(int) + A3U[i2].astype(int))

        results[reg] = {
            "CS-ROUND-O": summarize_slip("CS-ROUND-O (1g 3A_O + 3B_O, PP 6Flex)", h_round_o, d_1g, PAYOUT_PP_6FLEX, hrs6_O, rng, ctrl6_O_hits, ctrl6_O_dates),
            "CS-ROUND-U": summarize_slip("CS-ROUND-U (1g 3A_U + 3B_U, PP 6Flex)", h_round_u, d_1g, PAYOUT_PP_6FLEX, hrs6_U, rng, ctrl6_U_hits, ctrl6_U_dates),
            "CS-DOM-1": summarize_slip("CS-DOM-1 (1g 3A_O + 3B_U, PP 6Flex)", h_dom_1, d_1g, PAYOUT_PP_6FLEX, hrs6_D, rng, ctrl6_O_hits, ctrl6_O_dates),
            "CS-DOM-1B": summarize_slip("CS-DOM-1B (1g 3A_U + 3B_O, PP 6Flex)", h_dom_1b, d_1g, PAYOUT_PP_6FLEX, hrs6_D, rng, ctrl6_O_hits, ctrl6_O_dates),
            "CS-5P-O_PP": summarize_slip("CS-5P-O (1g 3A_O + 2B_O, PP 5Flex)", h_5p_o, d_1g, PAYOUT_PP_5FLEX, hrs5_O, rng, ctrl5_O_hits, ctrl5_O_dates),
            "CS-5P-O_UD": summarize_slip("CS-5P-O (1g 3A_O + 2B_O, UD 5Ins)", h_5p_o, d_1g, PAYOUT_UD_5INS, hrs5_O, rng, ctrl5_O_hits, ctrl5_O_dates),
            "CS-5P-U_PP": summarize_slip("CS-5P-U (1g 3A_U + 2B_U, PP 5Flex)", h_5p_u, d_1g, PAYOUT_PP_5FLEX, hrs5_U, rng, ctrl5_U_hits, ctrl5_U_dates),
            "CS-5P-U_UD": summarize_slip("CS-5P-U (1g 3A_U + 2B_U, UD 5Ins)", h_5p_u, d_1g, PAYOUT_UD_5INS, hrs5_U, rng, ctrl5_U_hits, ctrl5_U_dates),
            "CS-2G-O": summarize_slip("CS-2G-O (2g 3A_O + 3A_O, PP 6Flex)", h_2g_o, d_2g, PAYOUT_PP_6FLEX, hrs6_O, rng, ctrl6_O_hits, ctrl6_O_dates),
            "CS-2G-U": summarize_slip("CS-2G-U (2g 3A_U + 3A_U, PP 6Flex)", h_2g_u, d_2g, PAYOUT_PP_6FLEX, hrs6_U, rng, ctrl6_U_hits, ctrl6_U_dates),
            "CTRL-6-O": summarize_slip("CTRL-6-O (Cross-game 6Flex)", ctrl6_O_hits, ctrl6_O_dates, PAYOUT_PP_6FLEX, hrs6_O, rng),
            "CTRL-5-O_PP": summarize_slip("CTRL-5-O (Cross-game PP 5Flex)", ctrl5_O_hits, ctrl5_O_dates, PAYOUT_PP_5FLEX, hrs5_O, rng),
        }

        if reg == "oos_exact_485":
            for yr in sorted(oos_df["year"].unique()):
                m = (oos_df["year"].to_numpy() == yr)
                yearly_485[str(yr)] = {
                    "n": int(m.sum()),
                    "CS-ROUND-O": round(float(np.mean(eval_slip_payouts(h_round_o[m], PAYOUT_PP_6FLEX))), 4),
                    "CS-ROUND-U": round(float(np.mean(eval_slip_payouts(h_round_u[m], PAYOUT_PP_6FLEX))), 4),
                    "CS-DOM-1": round(float(np.mean(eval_slip_payouts(h_dom_1[m], PAYOUT_PP_6FLEX))), 4),
                    "CS-5P-O_PP": round(float(np.mean(eval_slip_payouts(h_5p_o[m], PAYOUT_PP_5FLEX))), 4),
                    "CS-5P-U_PP": round(float(np.mean(eval_slip_payouts(h_5p_u[m], PAYOUT_PP_5FLEX))), 4),
                }

    role_compare = {}
    d5 = oos5["date_str"].to_numpy()
    for label, idxs in (("TOP3_p123", (1, 2, 3)), ("BOT3_p345", (3, 4, 5))):
        AO = [calibrate_leg(is5[f"A_p{k}_act"].to_numpy(), is5[f"A_p{k}_pred"].to_numpy(), oos5[f"A_p{k}_act"].to_numpy(), oos5[f"A_p{k}_pred"].to_numpy(), "oos_exact_485", "O") for k in idxs]
        BO = [calibrate_leg(is5[f"B_p{k}_act"].to_numpy(), is5[f"B_p{k}_pred"].to_numpy(), oos5[f"B_p{k}_act"].to_numpy(), oos5[f"B_p{k}_pred"].to_numpy(), "oos_exact_485", "O") for k in idxs]
        AU = [calibrate_leg(is5[f"A_p{k}_act"].to_numpy(), is5[f"A_p{k}_pred"].to_numpy(), oos5[f"A_p{k}_act"].to_numpy(), oos5[f"A_p{k}_pred"].to_numpy(), "oos_exact_485", "U") for k in idxs]
        BU = [calibrate_leg(is5[f"B_p{k}_act"].to_numpy(), is5[f"B_p{k}_pred"].to_numpy(), oos5[f"B_p{k}_act"].to_numpy(), oos5[f"B_p{k}_pred"].to_numpy(), "oos_exact_485", "U") for k in idxs]
        hO = sum(x.astype(int) for x in AO + BO)
        hU = sum(x.astype(int) for x in AU + BU)
        hD = sum(x.astype(int) for x in AO + BU)
        role_compare[label] = {
            "CS-ROUND-O": summarize_slip(f"{label}_ROUND_O", hO, d5, PAYOUT_PP_6FLEX, [float(x.mean()) for x in AO + BO], rng),
            "CS-ROUND-U": summarize_slip(f"{label}_ROUND_U", hU, d5, PAYOUT_PP_6FLEX, [float(x.mean()) for x in AU + BU], rng),
            "CS-DOM-1": summarize_slip(f"{label}_DOM_1", hD, d5, PAYOUT_PP_6FLEX, [float(x.mean()) for x in AO + BU], rng),
        }

    print("  --- PART 1 HEADLINE (oos_exact_485) ---", flush=True)
    for k in ("CS-ROUND-O", "CS-ROUND-U", "CS-DOM-1", "CS-5P-O_PP", "CS-5P-O_UD", "CS-5P-U_PP", "CS-5P-U_UD", "CS-2G-O", "CS-2G-U", "CTRL-6-O"):
        r = results["oos_exact_485"][k]
        print(
            f"  {k:12s} | n={r['n_slips']:4d} | HR={r['mean_leg_hr']*100:4.1f}% | ROI={r['roi']*100:+7.2f}% [{r['ci_lo']*100:+6.2f}%, {r['ci_hi']*100:+6.2f}%] | lift={r['lift']:4.2f}x | beTop={r['be_top']:5.2f}x | beScale={r['be_scale']:.3f}x",
            flush=True,
        )

    return {
        "diag": diag,
        "split": {
            "is_years": [2015, 2016, 2017],
            "oos_years": [2018, 2019, 2020],
            "n_is": int(len(is_df)),
            "n_oos": int(len(oos_df)),
            "oos_by_year": {str(k): int(v) for k, v in oos_df["year"].value_counts().sort_index().items()},
        },
        "r2_diag": r2_diag,
        "correlations": corr_summary,
        "phi_matrix": phi_mat,
        "rho_matrix": rho_mat,
        "regimes": results,
        "yearly_485": yearly_485,
        "role_compare_485": role_compare,
    }


def eval_real_cs2_props_subset(sub_df: pd.DataFrame, label: str, rng: np.random.Generator) -> dict:
    order = {"standard": 0, "normal": 1, "balanced": 2}
    d = sub_df.copy()
    d["prio"] = d["line_type"].map(order).fillna(9)
    d = d.sort_values("prio").drop_duplicates(["match_id", "player_id"]).copy()
    d["date_str"] = d["starts_at_utc"].astype(str).str[:10]

    rows = []
    for mid, grp in d.groupby("match_id", sort=True):
        teams = sorted(grp["team_name"].unique().tolist())
        if len(teams) != 2:
            continue
        ta, tb = teams[0], teams[1]
        ga = grp[grp["team_name"] == ta].sort_values(["line_value", "player_name"], ascending=[False, True])
        gb = grp[grp["team_name"] == tb].sort_values(["line_value", "player_name"], ascending=[False, True])
        if len(ga) < 3 or len(gb) < 3:
            continue
        rec = {"match_id": mid, "date_str": str(grp["date_str"].iloc[0]), "team_a": ta, "team_b": tb}
        for side, gdf in (("A", ga), ("B", gb)):
            for k in range(3):
                r = gdf.iloc[k]
                rec[f"{side}_p{k+1}_over"] = int(r["prop_result"] == "over")
                rec[f"{side}_p{k+1}_under"] = int(r["prop_result"] == "under")
                rec[f"{side}_p{k+1}_push"] = int(r["prop_result"] == "push")
                rec[f"{side}_p{k+1}_edge"] = float(r["edge_vs_line"])
        rows.append(rec)

    mdf = pd.DataFrame(rows)
    if len(mdf) == 0:
        return {"label": label, "n_matches": 0}

    dates = mdf["date_str"].to_numpy()
    A1O, A2O, A3O = mdf["A_p1_over"].to_numpy(), mdf["A_p2_over"].to_numpy(), mdf["A_p3_over"].to_numpy()
    B1O, B2O, B3O = mdf["B_p1_over"].to_numpy(), mdf["B_p2_over"].to_numpy(), mdf["B_p3_over"].to_numpy()
    A1U, A2U, A3U = mdf["A_p1_under"].to_numpy(), mdf["A_p2_under"].to_numpy(), mdf["A_p3_under"].to_numpy()
    B1U, B2U, B3U = mdf["B_p1_under"].to_numpy(), mdf["B_p2_under"].to_numpy(), mdf["B_p3_under"].to_numpy()

    same_phi = float(np.mean([phi_corr(A1O, A2O), phi_corr(A1O, A3O), phi_corr(A2O, A3O),
                              phi_corr(B1O, B2O), phi_corr(B1O, B3O), phi_corr(B2O, B3O)]))
    same_rho = float(np.mean([
        spearman_corr(mdf["A_p1_edge"].to_numpy(), mdf["A_p2_edge"].to_numpy()),
        spearman_corr(mdf["A_p1_edge"].to_numpy(), mdf["A_p3_edge"].to_numpy()),
        spearman_corr(mdf["A_p2_edge"].to_numpy(), mdf["A_p3_edge"].to_numpy()),
        spearman_corr(mdf["B_p1_edge"].to_numpy(), mdf["B_p2_edge"].to_numpy()),
        spearman_corr(mdf["B_p1_edge"].to_numpy(), mdf["B_p3_edge"].to_numpy()),
        spearman_corr(mdf["B_p2_edge"].to_numpy(), mdf["B_p3_edge"].to_numpy()),
    ]))
    opp_phi = float(np.mean([phi_corr(mdf[f"A_p{i}_over"].to_numpy(), mdf[f"B_p{j}_over"].to_numpy()) for i in (1, 2, 3) for j in (1, 2, 3)]))
    opp_rho = float(np.mean([spearman_corr(mdf[f"A_p{i}_edge"].to_numpy(), mdf[f"B_p{j}_edge"].to_numpy()) for i in (1, 2, 3) for j in (1, 2, 3)]))

    hrs6_O = [float(x.mean()) for x in (A1O, A2O, A3O, B1O, B2O, B3O)]
    hrs6_U = [float(x.mean()) for x in (A1U, A2U, A3U, B1U, B2U, B3U)]
    hrs6_D = [float(x.mean()) for x in (A1O, A2O, A3O, B1U, B2U, B3U)]
    hrs5_O = [float(x.mean()) for x in (A1O, A2O, A3O, B1O, B2O)]
    hrs5_U = [float(x.mean()) for x in (A1U, A2U, A3U, B1U, B2U)]

    pairs = build_two_game_pairs(mdf, "date_str", rng)
    i1 = np.array([p[0] for p in pairs], dtype=np.int32)
    i2 = np.array([p[1] for p in pairs], dtype=np.int32)
    d2 = np.array([p[2] for p in pairs])

    topologies = {
        "CS-ROUND-O": summarize_slip("CS-ROUND-O", A1O + A2O + A3O + B1O + B2O + B3O, dates, PAYOUT_PP_6FLEX, hrs6_O, rng),
        "CS-ROUND-U": summarize_slip("CS-ROUND-U", A1U + A2U + A3U + B1U + B2U + B3U, dates, PAYOUT_PP_6FLEX, hrs6_U, rng),
        "CS-DOM-1": summarize_slip("CS-DOM-1", A1O + A2O + A3O + B1U + B2U + B3U, dates, PAYOUT_PP_6FLEX, hrs6_D, rng),
        "CS-5P-O_PP": summarize_slip("CS-5P-O_PP", A1O + A2O + A3O + B1O + B2O, dates, PAYOUT_PP_5FLEX, hrs5_O, rng),
        "CS-5P-U_PP": summarize_slip("CS-5P-U_PP", A1U + A2U + A3U + B1U + B2U, dates, PAYOUT_PP_5FLEX, hrs5_U, rng),
        "CS-5P-O_UD": summarize_slip("CS-5P-O_UD", A1O + A2O + A3O + B1O + B2O, dates, PAYOUT_UD_5INS, hrs5_O, rng),
        "CS-5P-U_UD": summarize_slip("CS-5P-U_UD", A1U + A2U + A3U + B1U + B2U, dates, PAYOUT_UD_5INS, hrs5_U, rng),
    }
    if len(pairs) > 0:
        topologies["CS-2G-O"] = summarize_slip("CS-2G-O", A1O[i1] + A2O[i1] + A3O[i1] + A1O[i2] + A2O[i2] + A3O[i2], d2, PAYOUT_PP_6FLEX, hrs6_O, rng)
        topologies["CS-2G-U"] = summarize_slip("CS-2G-U", A1U[i1] + A2U[i1] + A3U[i1] + A1U[i2] + A2U[i2] + A3U[i2], d2, PAYOUT_PP_6FLEX, hrs6_U, rng)

    push_rate = float(np.mean([mdf[f"{s}_p{k}_push"].mean() for s in ("A", "B") for k in (1, 2, 3)]))
    return {
        "label": label,
        "n_matches": int(len(mdf)),
        "n_dates": int(len(np.unique(dates))),
        "date_min": str(mdf["date_str"].min()),
        "date_max": str(mdf["date_str"].max()),
        "mean_over_hr": round(float(np.mean(hrs6_O)), 4),
        "mean_under_hr": round(float(np.mean(hrs6_U)), 4),
        "push_rate": round(push_rate, 4),
        "same_team_phi": round(same_phi, 4),
        "same_team_rho": round(same_rho, 4),
        "opp_team_phi": round(opp_phi, 4),
        "opp_team_rho": round(opp_rho, 4),
        "topologies": topologies,
    }


def run_part2_cs2_real_lines() -> dict:
    print("\n=== PART 2: Direct CS2 (MR12) Real Pre-Match Prop-Line Validation (Dec 2026) ===", flush=True)
    rng = np.random.default_rng(SEED + 200)
    pp = pd.read_parquet(DATA_DIR / "cs2_player_props_30d.parquet")

    kills_all = pp[(pp["market"] == "kills_maps_1_2") & (pp["line_type"] != "demon")]
    kills_std = pp[(pp["market"] == "kills_maps_1_2") & (pp["line_type"] == "standard")]
    hs_all = pp[(pp["market"] == "headshots_maps_1_2") & (pp["line_type"] != "demon")]

    res_all = eval_real_cs2_props_subset(kills_all, "CS2_MR12_Kills_AllNonDemon", rng)
    res_std = eval_real_cs2_props_subset(kills_std, "CS2_MR12_Kills_StandardOnly", rng)
    res_hs = eval_real_cs2_props_subset(hs_all, "CS2_MR12_Headshots_AllNonDemon", rng)

    for res in (res_all, res_std, res_hs):
        print(
            f"  [{res['label']}] n={res['n_matches']} matches ({res['n_dates']} dates) | O_HR={res['mean_over_hr']*100:.1f}% U_HR={res['mean_under_hr']*100:.1f}% push={res['push_rate']*100:.1f}% | same_phi={res['same_team_phi']:+.3f} (rho={res['same_team_rho']:+.3f}) | opp_phi={res['opp_team_phi']:+.3f} (rho={res['opp_team_rho']:+.3f})",
            flush=True,
        )
        for k in ("CS-ROUND-O", "CS-ROUND-U", "CS-DOM-1", "CS-5P-O_PP", "CS-5P-U_PP", "CS-2G-O"):
            if k in res["topologies"]:
                r = res["topologies"][k]
                print(
                    f"    {k:12s} | ROI={r['roi']*100:+7.2f}% [{r['ci_lo']*100:+6.2f}%, {r['ci_hi']*100:+6.2f}%] | lift={r['lift']:4.2f}x | beTop={r['be_top']:5.2f}x",
                    flush=True,
                )

    return {"kills_all_nondemon": res_all, "kills_standard_only": res_std, "headshots_all_nondemon": res_hs}


def run_part3_round_variance() -> dict:
    print("\n=== PART 3: Empirical CS2 (MR12) vs CS:GO (MR15) Round-Count Variance ===", flush=True)
    csgo_r = pd.read_parquet(DATA_DIR / "csgo_bo3_map_rounds.parquet").rename(columns={"_map": "map_name"})
    csgo_p = pd.read_parquet(DATA_DIR / "csgo_bo3_m12_2015_2020.parquet")
    cs2_25 = pd.read_parquet(DATA_DIR / "cs2_2025_maps.parquet")
    cs2_26 = pd.read_parquet(DATA_DIR / "cs2_maps_30d.parquet")

    def stats_1m(arr: np.ndarray, reg_max: int, blowout_thr: int):
        arr = arr[~np.isnan(arr)]
        return {
            "n_maps": int(len(arr)),
            "mean": round(float(np.mean(arr)), 3),
            "std": round(float(np.std(arr)), 3),
            "cv": round(float(np.std(arr) / np.mean(arr)), 4),
            "p10": round(float(np.percentile(arr, 10)), 1),
            "p50": round(float(np.percentile(arr, 50)), 1),
            "p90": round(float(np.percentile(arr, 90)), 1),
            "ot_rate": round(float(np.mean(arr > reg_max)), 4),
            "blowout_rate": round(float(np.mean(arr <= blowout_thr)), 4),
        }

    s_csgo_1m = stats_1m(csgo_r["total_rounds"].to_numpy(dtype=float), reg_max=30, blowout_thr=22)
    rmap_lookup = {(int(r.match_id), str(r.map_name)): int(r.total_rounds) for r in csgo_r.itertuples(index=False)}
    m_uniq = csgo_p.drop_duplicates("match_id")[["match_id", "map_1", "map_2"]]
    csgo_2m = []
    for r in m_uniq.itertuples(index=False):
        r1 = rmap_lookup.get((int(r.match_id), str(r.map_1)))
        r2 = rmap_lookup.get((int(r.match_id), str(r.map_2)))
        if r1 is not None and r2 is not None:
            csgo_2m.append(r1 + r2)
    csgo_2m = np.array(csgo_2m, dtype=float)
    s_csgo_2m = stats_1m(csgo_2m, reg_max=60, blowout_thr=44)

    r25 = (pd.to_numeric(cs2_25["Score1"], errors="coerce") + pd.to_numeric(cs2_25["Score2"], errors="coerce")).dropna()
    r25 = r25[(r25 >= 13) & (r25 <= 60)].to_numpy(dtype=float)
    s_cs2_25_1m = stats_1m(r25, reg_max=24, blowout_thr=18)

    c26 = cs2_26[cs2_26["duration_rounds"].notna() & (cs2_26["duration_rounds"] >= 13)].copy()
    s_cs2_26_1m = stats_1m(c26["duration_rounds"].to_numpy(dtype=float), reg_max=24, blowout_thr=18)
    m12 = c26[c26["map_number"].isin([1, 2])].groupby("match_id")["duration_rounds"].agg(["count", "sum"])
    cs2_2m = m12[m12["count"] == 2]["sum"].to_numpy(dtype=float)
    s_cs2_26_2m = stats_1m(cs2_2m, reg_max=48, blowout_thr=36)

    out = {
        "csgo_mr15_1m": s_csgo_1m,
        "csgo_mr15_2m": s_csgo_2m,
        "cs2_2025_mr12_1m": s_cs2_25_1m,
        "cs2_2026_mr12_1m": s_cs2_26_1m,
        "cs2_2026_mr12_2m": s_cs2_26_2m,
    }
    for k, v in out.items():
        print(f"  {k:20s}: {v}", flush=True)
    return out


def main():
    p1 = run_part1_csgo_backtest()
    p2 = run_part2_cs2_real_lines()
    p3 = run_part3_round_variance()

    summary = {"part1_csgo_mr15": p1, "part2_cs2_mr12_real_lines": p2, "part3_round_variance": p3}
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    main()
