#!/usr/bin/env python3
"""
Multi-year causal OOS falsification of pro Valorant (VCT / Challengers)
MAPS 1-2 Kills DFS pick'em correlation stacks (2021-2026, genuine MR12).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/Users/tofuinparis/Projects/sports")
DATA_DIR = ROOT / "data" / "spl162"
REPORT_PATH = ROOT / "research" / "VALORANT_DFS_CORRELATION_STACKS_FALSIFICATION.md"
SUMMARY_JSON = DATA_DIR / "results_summary.json"
SPL155_JSON = ROOT / "data" / "spl155" / "results_summary.json"

N_BOOT = 2000
SEED = 16201

PAYOUT_PP_6FLEX = {6: 25.0, 5: 2.0, 4: 0.4}
PAYOUT_PP_5FLEX = {5: 10.0, 4: 2.0, 3: 0.4}
PAYOUT_UD_5INS = {5: 10.0, 4: 2.5}

AGENT_ROLES = {
    "jett": "Duelist", "raze": "Duelist", "reyna": "Duelist", "phoenix": "Duelist",
    "yoru": "Duelist", "neon": "Duelist", "iso": "Duelist", "waylay": "Duelist",
    "sova": "Initiator", "breach": "Initiator", "skye": "Initiator", "kayo": "Initiator",
    "kay/o": "Initiator", "fade": "Initiator", "gekko": "Initiator", "tejo": "Initiator",
    "omen": "Controller", "brimstone": "Controller", "viper": "Controller",
    "astra": "Controller", "harbor": "Controller", "clove": "Controller",
    "killjoy": "Sentinel", "cypher": "Sentinel", "sage": "Sentinel",
    "chamber": "Sentinel", "deadlock": "Sentinel", "vyse": "Sentinel", "veto": "Sentinel",
}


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
    tot_ev = non_top_ev + p_top * pay_map[top_k]
    be_top = (1.0 - non_top_ev) / max(p_top, 1e-12) if p_top > 0 else float("inf")
    be_scale = 1.0 / max(tot_ev, 1e-12) if tot_ev > 0 else float("inf")
    return float(be_top), float(be_scale)


def cluster_boot_ci(values: np.ndarray, clusters: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> Tuple[float, float]:
    if len(values) == 0:
        return (float("nan"), float("nan"))
    uniq_c, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq_c)
    if n_c < 2:
        m = float(np.mean(values))
        return (m, m)
    sums = np.bincount(inv, weights=values, minlength=n_c)
    cnts = np.bincount(inv, minlength=n_c).astype(np.float64)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_means = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    return (float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975)))


def cluster_diff_boot(v1: np.ndarray, c1: np.ndarray, v2: np.ndarray, c2: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> Tuple[float, float, float]:
    uniq = np.unique(np.concatenate([c1, c2]))
    n_c = len(uniq)
    if n_c < 2:
        d = float(np.mean(v1) - np.mean(v2))
        return (d, d, d)
    c_map = {c: i for i, c in enumerate(uniq)}
    i1 = np.array([c_map[c] for c in c1], dtype=np.int32)
    i2 = np.array([c_map[c] for c in c2], dtype=np.int32)
    s1 = np.bincount(i1, weights=v1, minlength=n_c)
    n1 = np.bincount(i1, minlength=n_c).astype(np.float64)
    s2 = np.bincount(i2, weights=v2, minlength=n_c)
    n2 = np.bincount(i2, minlength=n_c).astype(np.float64)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    m1 = s1[idx].sum(axis=1) / np.maximum(n1[idx].sum(axis=1), 1.0)
    m2 = s2[idx].sum(axis=1) / np.maximum(n2[idx].sum(axis=1), 1.0)
    diffs = m1 - m2
    return (float(np.mean(v1) - np.mean(v2)), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)))


def summarize_topology(name: str, hits: np.ndarray, clusters: np.ndarray, pay_map: dict, leg_hrs: List[float], rng: np.random.Generator, ctrl_hits=None, ctrl_clusters=None) -> dict:
    top_k = max(pay_map.keys())
    rois = eval_slip_payouts(hits, pay_map, 1.0, 1.0)
    ci_lo, ci_hi = cluster_boot_ci(rois, clusters, rng)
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
    if ctrl_hits is not None and ctrl_clusters is not None and len(ctrl_hits) > 0:
        ctrl_rois = eval_slip_payouts(ctrl_hits, pay_map, 1.0, 1.0)
        dm, dlo, dhi = cluster_diff_boot(rois, clusters, ctrl_rois, ctrl_clusters, rng)
        diff_ctrl = {"diff": dm, "ci_lo": dlo, "ci_hi": dhi}
    return {
        "name": name, "n_slips": int(len(hits)), "n_clusters": int(len(np.unique(clusters))),
        "mean_leg_hr": float(np.mean(leg_hrs)), "roi": float(np.mean(rois)),
        "ci_lo": ci_lo, "ci_hi": ci_hi, "p_top": p_top, "lift": lift,
        "be_top": be_top, "be_scale": be_scale,
        "haircuts_top": haircuts_top, "haircuts_prop": haircuts_prop, "diff_vs_ctrl": diff_ctrl,
    }


def build_two_game_pairs(df: pd.DataFrame, cluster_col: str, rng: np.random.Generator) -> List[Tuple[int, int, str]]:
    pairs = []
    slate_key = df["year"].astype(str) + "|" + df["tournament"].astype(str) + "|" + df["stage"].astype(str)
    for sk, grp in df.groupby(slate_key, sort=True):
        idxs = grp.index.to_numpy().copy()
        if len(idxs) < 2:
            continue
        rng.shuffle(idxs)
        for i in range(0, len(idxs) - 1, 2):
            pairs.append((int(idxs[i]), int(idxs[i + 1]), str(df.loc[idxs[i], cluster_col])))
    return pairs


def build_cross_game_ctrl(leg_arrays: List[np.ndarray], clusters: np.ndarray, slate_keys: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    k = len(leg_arrays)
    hits_list, clust_list = [], []
    for sk in np.unique(slate_keys):
        mask = np.where(slate_keys == sk)[0]
        m = len(mask)
        if m < k:
            continue
        perm = rng.permutation(mask)
        sub_hits = np.zeros(m, dtype=np.int32)
        for j in range(k):
            shifted = np.roll(perm, -j)
            sub_hits += leg_arrays[j][shifted].astype(np.int32)
        hits_list.append(sub_hits)
        clust_list.append(clusters[perm])
    if not hits_list:
        return np.array([], dtype=np.int32), np.array([], dtype=str)
    return np.concatenate(hits_list), np.concatenate(clust_list)


def build_causal_valorant_panel(min_prior: int = 3, window: int = 10) -> Tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(DATA_DIR / "valorant_bo3_m12_2021_2026.parquet")
    df["cluster_id"] = (
        df["year"].astype(str) + "|" + df["tournament"].astype(str) + "|"
        + df["stage"].astype(str) + "|" + df["match_type"].astype(str)
    )
    batch_min_mid = df.groupby("cluster_id")["match_id"].min().sort_values()
    ordered_batches = batch_min_mid.index.tolist()
    by_batch = defaultdict(list)
    for (cid, mid), grp in df.groupby(["cluster_id", "match_id"], sort=False):
        ga = grp[grp["side"] == "A"]
        gb = grp[grp["side"] == "B"]
        if len(ga) != 5 or len(gb) != 5:
            continue
        by_batch[cid].append((int(mid), ga, gb))
    p_hist: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
    t_for: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
    t_agn: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
    m_hist: Dict[str, deque] = defaultdict(lambda: deque(maxlen=400))
    g_hist: deque = deque(maxlen=2000)
    rows = []
    diag = {
        "total_clean_bo3": 0, "eligible_3v3": 0, "eligible_5v5": 0,
        "unique_players_raw": int(df["player"].nunique()),
        "unique_teams_raw": int(df["team"].nunique()),
        "years": sorted(int(y) for y in df["year"].unique()),
    }
    for cid in ordered_batches:
        batch_matches = sorted(by_batch[cid], key=lambda x: x[0])
        lg_avg = (sum(g_hist) / len(g_hist)) if len(g_hist) >= 20 else 30.0
        team_lg_avg = lg_avg * 5.0
        for mid, ga, gb in batch_matches:
            diag["total_clean_bo3"] += 1
            ta, tb = str(ga["team"].iloc[0]), str(gb["team"].iloc[0])
            y, tier = int(ga["year"].iloc[0]), str(ga["tier"].iloc[0])
            tourn, stage = str(ga["tournament"].iloc[0]), str(ga["stage"].iloc[0])
            m1_map, m2_map = str(ga["m1_map"].iloc[0]), str(ga["m2_map"].iloc[0])
            m1_rounds, m2_rounds = int(ga["m1_rounds"].iloc[0]), int(ga["m2_rounds"].iloc[0])
            m12_rounds = int(ga["m12_rounds"].iloc[0])
            m1_ot, m2_ot = int(ga["m1_ot"].iloc[0]), int(ga["m2_ot"].iloc[0])
            m1_avg = (sum(m_hist[m1_map]) / len(m_hist[m1_map])) if len(m_hist[m1_map]) >= 20 else (lg_avg / 2.0)
            m2_avg = (sum(m_hist[m2_map]) / len(m_hist[m2_map])) if len(m_hist[m2_map]) >= 20 else (lg_avg / 2.0)
            af = (sum(t_for[ta]) / len(t_for[ta])) if len(t_for[ta]) >= 3 else team_lg_avg
            bf = (sum(t_for[tb]) / len(t_for[tb])) if len(t_for[tb]) >= 3 else team_lg_avg
            aa = (sum(t_agn[ta]) / len(t_agn[ta])) if len(t_agn[ta]) >= 3 else team_lg_avg
            ba = (sum(t_agn[tb]) / len(t_agn[tb])) if len(t_agn[tb]) >= 3 else team_lg_avg
            def rank_players(gdf: pd.DataFrame):
                cands = []
                for r in gdf.itertuples(index=False):
                    pl = str(r.player)
                    dq = p_hist.get(pl)
                    if dq and len(dq) >= min_prior:
                        cands.append((sum(dq) / len(dq), len(dq), pl, float(r.m12_kills), float(r.m12_assists), float(r.m12_deaths), str(r.m1_agent), str(r.m2_agent)))
                cands.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
                return cands
            ca, cb = rank_players(ga), rank_players(gb)
            if len(ca) >= 3 and len(cb) >= 3:
                diag["eligible_3v3"] += 1
                has_5v5 = int(len(ca) == 5 and len(cb) == 5)
                if has_5v5:
                    diag["eligible_5v5"] += 1
                rec = {
                    "match_id": mid, "year": y, "tier": tier, "tournament": tourn, "stage": stage,
                    "cluster_id": cid, "team_a": ta, "team_b": tb, "m1_map": m1_map, "m2_map": m2_map,
                    "m1_rounds": m1_rounds, "m2_rounds": m2_rounds, "m12_rounds": m12_rounds,
                    "m1_ot": m1_ot, "m2_ot": m2_ot, "has_5v5": has_5v5,
                    "a_for": af / 5.0, "a_agn": aa / 5.0, "b_for": bf / 5.0, "b_agn": ba / 5.0,
                    "map_exp": m1_avg + m2_avg,
                }
                for side_lbl, cands in [("A", ca), ("B", cb)]:
                    for idx in range(5):
                        slot = f"{side_lbl}_p{idx + 1}"
                        if idx < len(cands):
                            rec[f"{slot}_roll"] = cands[idx][0]
                            rec[f"{slot}_n"] = cands[idx][1]
                            rec[f"{slot}_k"] = cands[idx][3]
                            rec[f"{slot}_ast"] = cands[idx][4]
                            rec[f"{slot}_dth"] = cands[idx][5]
                            rec[f"{slot}_ag1"] = cands[idx][6]
                            rec[f"{slot}_ag2"] = cands[idx][7]
                        else:
                            rec[f"{slot}_roll"] = np.nan
                            rec[f"{slot}_n"] = 0
                            rec[f"{slot}_k"] = np.nan
                            rec[f"{slot}_ast"] = np.nan
                            rec[f"{slot}_dth"] = np.nan
                            rec[f"{slot}_ag1"] = ""
                            rec[f"{slot}_ag2"] = ""
                rows.append(rec)
        for mid, ga, gb in batch_matches:
            ta, tb = str(ga["team"].iloc[0]), str(gb["team"].iloc[0])
            m1_map, m2_map = str(ga["m1_map"].iloc[0]), str(ga["m2_map"].iloc[0])
            ka_tot, kb_tot = float(ga["m12_kills"].sum()), float(gb["m12_kills"].sum())
            t_for[ta].append(ka_tot); t_agn[ta].append(kb_tot)
            t_for[tb].append(kb_tot); t_agn[tb].append(ka_tot)
            m_hist[m1_map].append(float(ga["m1_kills"].sum() + gb["m1_kills"].sum()) / 10.0)
            m_hist[m2_map].append(float(ga["m2_kills"].sum() + gb["m2_kills"].sum()) / 10.0)
            for gdf in (ga, gb):
                for r in gdf.itertuples(index=False):
                    kv = float(r.m12_kills)
                    p_hist[str(r.player)].append(kv)
                    g_hist.append(kv)
    panel = pd.DataFrame(rows).sort_values("match_id").reset_index(drop=True)
    return panel, diag


def fit_is_ols_and_predict(panel: pd.DataFrame, is_mask: np.ndarray) -> Tuple[pd.DataFrame, dict]:
    X_is_list, y_is_list = [], []
    slots_all = [f"{s}_p{i}" for s in ("A", "B") for i in range(1, 6)]
    def make_X(df_sub: pd.DataFrame, side: str, slot: str) -> np.ndarray:
        tf = df_sub["a_for"].to_numpy() if side == "A" else df_sub["b_for"].to_numpy()
        ta = df_sub["a_agn"].to_numpy() if side == "A" else df_sub["b_agn"].to_numpy()
        of = df_sub["b_for"].to_numpy() if side == "A" else df_sub["a_for"].to_numpy()
        oa = df_sub["b_agn"].to_numpy() if side == "A" else df_sub["a_agn"].to_numpy()
        return np.column_stack([np.ones(len(df_sub)), df_sub[f"{slot}_roll"].to_numpy(), tf, oa, of, ta, df_sub["map_exp"].to_numpy()])
    df_is = panel.loc[is_mask]
    for slot in slots_all:
        side = slot[0]
        valid = df_is[f"{slot}_roll"].notna() & df_is[f"{slot}_k"].notna()
        sub = df_is.loc[valid]
        if len(sub) == 0:
            continue
        X_is_list.append(make_X(sub, side, slot))
        y_is_list.append(sub[f"{slot}_k"].to_numpy())
    X_is, y_is = np.vstack(X_is_list), np.concatenate(y_is_list)
    beta, _, _, _ = np.linalg.lstsq(X_is, y_is, rcond=None)
    pred_is = X_is @ beta
    r2_is = 1.0 - float(np.sum((y_is - pred_is) ** 2) / np.sum((y_is - y_is.mean()) ** 2))
    mae_is = float(np.mean(np.abs(y_is - pred_is)))
    out = panel.copy()
    is_shifts = {}
    y_oos_all, p_oos_all = [], []
    for slot in slots_all:
        side = slot[0]
        valid = out[f"{slot}_roll"].notna() & out[f"{slot}_k"].notna()
        preds = np.full(len(out), np.nan, dtype=np.float64)
        preds[valid] = make_X(out.loc[valid], side, slot) @ beta
        out[f"{slot}_pred"] = preds
        out[f"{slot}_resid"] = out[f"{slot}_k"] - out[f"{slot}_pred"]
        is_v = valid.to_numpy() & is_mask
        k_is = out.loc[is_v, f"{slot}_k"].to_numpy()
        pr_is = out.loc[is_v, f"{slot}_pred"].to_numpy()
        best_delta, best_err = 0.0, 999.0
        for delta in np.linspace(-3.0, 3.0, 121):
            hr = float(np.mean(k_is > (np.floor(pr_is + delta) + 0.5)))
            if abs(hr - 0.50) < best_err:
                best_err = abs(hr - 0.50)
                best_delta = float(delta)
        is_shifts[slot] = best_delta
        out[f"{slot}_line_disc"] = np.floor(out[f"{slot}_pred"] + best_delta) + 0.5
        oos_v = valid.to_numpy() & (~is_mask)
        if oos_v.any():
            y_oos_all.append(out.loc[oos_v, f"{slot}_k"].to_numpy())
            p_oos_all.append(out.loc[oos_v, f"{slot}_pred"].to_numpy())
    y_oos_c, p_oos_c = np.concatenate(y_oos_all), np.concatenate(p_oos_all)
    r2_oos = 1.0 - float(np.sum((y_oos_c - p_oos_c) ** 2) / np.sum((y_oos_c - y_oos_c.mean()) ** 2))
    mae_oos = float(np.mean(np.abs(y_oos_c - p_oos_c)))
    return out, {
        "n_is_player_rows": int(len(y_is)), "n_oos_player_rows": int(len(y_oos_c)),
        "beta": [float(b) for b in beta], "r2_is": r2_is, "mae_is": mae_is,
        "r2_oos": r2_oos, "mae_oos": mae_oos, "is_disc_shifts": is_shifts,
    }


def make_leg_booleans(df: pd.DataFrame, slots: List[str], regime: str, rng: np.random.Generator):
    legs_O, legs_U = {}, {}
    n = len(df)
    for slot in slots:
        if regime == "cal_disc_50":
            k = df[f"{slot}_k"].to_numpy()
            line = df[f"{slot}_line_disc"].to_numpy()
            legs_O[slot] = k > line
            legs_U[slot] = k < line
        else:
            q_target = {"oos_exact_50": 0.50, "oos_exact_485": 0.485, "oos_exact_470": 0.47}[regime]
            resid = df[f"{slot}_resid"].to_numpy() + rng.normal(0.0, 1e-6, size=n)
            legs_O[slot] = resid > float(np.quantile(resid, 1.0 - q_target))
            legs_U[slot] = resid < float(np.quantile(resid, q_target))
    return legs_O, legs_U


def evaluate_suite(df_sub: pd.DataFrame, slots_a: List[str], slots_b: List[str], regime: str, rng: np.random.Generator) -> dict:
    df_sub = df_sub.reset_index(drop=True)
    slots = slots_a + slots_b
    legs_O, legs_U = make_leg_booleans(df_sub, slots, regime, rng)
    clusters = df_sub["cluster_id"].to_numpy()
    slate_keys = (df_sub["year"].astype(str) + "|" + df_sub["tournament"].astype(str) + "|" + df_sub["stage"].astype(str)).to_numpy()
    A1O, A2O, A3O = legs_O[slots_a[0]], legs_O[slots_a[1]], legs_O[slots_a[2]]
    B1O, B2O, B3O = legs_O[slots_b[0]], legs_O[slots_b[1]], legs_O[slots_b[2]]
    A1U, A2U, A3U = legs_U[slots_a[0]], legs_U[slots_a[1]], legs_U[slots_a[2]]
    B1U, B2U, B3U = legs_U[slots_b[0]], legs_U[slots_b[1]], legs_U[slots_b[2]]
    ctrl6_O_h, ctrl6_O_c = build_cross_game_ctrl([A1O, A2O, A3O, B1O, B2O, B3O], clusters, slate_keys, rng)
    ctrl6_U_h, ctrl6_U_c = build_cross_game_ctrl([A1U, A2U, A3U, B1U, B2U, B3U], clusters, slate_keys, rng)
    ctrl5_O_h, ctrl5_O_c = build_cross_game_ctrl([A1O, A2O, A3O, B1O, B2O], clusters, slate_keys, rng)
    ctrl5_U_h, ctrl5_U_c = build_cross_game_ctrl([A1U, A2U, A3U, B1U, B2U], clusters, slate_keys, rng)
    hrs6_O = [float(x.mean()) for x in (A1O, A2O, A3O, B1O, B2O, B3O)]
    hrs6_U = [float(x.mean()) for x in (A1U, A2U, A3U, B1U, B2U, B3U)]
    hrs6_D = [float(x.mean()) for x in (A1O, A2O, A3O, B1U, B2U, B3U)]
    hrs6_DB = [float(x.mean()) for x in (A1U, A2U, A3U, B1O, B2O, B3O)]
    hrs5_O = [float(x.mean()) for x in (A1O, A2O, A3O, B1O, B2O)]
    hrs5_U = [float(x.mean()) for x in (A1U, A2U, A3U, B1U, B2U)]
    h_round_o = A1O.astype(int) + A2O.astype(int) + A3O.astype(int) + B1O.astype(int) + B2O.astype(int) + B3O.astype(int)
    h_round_u = A1U.astype(int) + A2U.astype(int) + A3U.astype(int) + B1U.astype(int) + B2U.astype(int) + B3U.astype(int)
    h_dom_1 = A1O.astype(int) + A2O.astype(int) + A3O.astype(int) + B1U.astype(int) + B2U.astype(int) + B3U.astype(int)
    h_dom_1b = A1U.astype(int) + A2U.astype(int) + A3U.astype(int) + B1O.astype(int) + B2O.astype(int) + B3O.astype(int)
    h_5p_o = A1O.astype(int) + A2O.astype(int) + A3O.astype(int) + B1O.astype(int) + B2O.astype(int)
    h_5p_u = A1U.astype(int) + A2U.astype(int) + A3U.astype(int) + B1U.astype(int) + B2U.astype(int)
    pairs = build_two_game_pairs(df_sub, "cluster_id", rng)
    res = {
        "VAL-ROUND-O": summarize_topology("VAL-ROUND-O", h_round_o, clusters, PAYOUT_PP_6FLEX, hrs6_O, rng, ctrl6_O_h, ctrl6_O_c),
        "VAL-ROUND-U": summarize_topology("VAL-ROUND-U", h_round_u, clusters, PAYOUT_PP_6FLEX, hrs6_U, rng, ctrl6_U_h, ctrl6_U_c),
        "VAL-DOM-1": summarize_topology("VAL-DOM-1", h_dom_1, clusters, PAYOUT_PP_6FLEX, hrs6_D, rng, ctrl6_O_h, ctrl6_O_c),
        "VAL-DOM-1B": summarize_topology("VAL-DOM-1B", h_dom_1b, clusters, PAYOUT_PP_6FLEX, hrs6_DB, rng, ctrl6_U_h, ctrl6_U_c),
        "VAL-5P-O-PP": summarize_topology("VAL-5P-O-PP", h_5p_o, clusters, PAYOUT_PP_5FLEX, hrs5_O, rng, ctrl5_O_h, ctrl5_O_c),
        "VAL-5P-O-UD": summarize_topology("VAL-5P-O-UD", h_5p_o, clusters, PAYOUT_UD_5INS, hrs5_O, rng, ctrl5_O_h, ctrl5_O_c),
        "VAL-5P-U-PP": summarize_topology("VAL-5P-U-PP", h_5p_u, clusters, PAYOUT_PP_5FLEX, hrs5_U, rng, ctrl5_U_h, ctrl5_U_c),
        "VAL-5P-U-UD": summarize_topology("VAL-5P-U-UD", h_5p_u, clusters, PAYOUT_UD_5INS, hrs5_U, rng, ctrl5_U_h, ctrl5_U_c),
        "CTRL-6P-O": summarize_topology("CTRL-6P-O", ctrl6_O_h, ctrl6_O_c, PAYOUT_PP_6FLEX, hrs6_O, rng),
    }
    if len(pairs) >= 10:
        i1 = np.array([p[0] for p in pairs], dtype=np.int32)
        i2 = np.array([p[1] for p in pairs], dtype=np.int32)
        c2g = np.array([p[2] for p in pairs])
        h_2g_o = A1O[i1].astype(int) + A2O[i1].astype(int) + A3O[i1].astype(int) + A1O[i2].astype(int) + A2O[i2].astype(int) + A3O[i2].astype(int)
        hrs_2g_o = [float(A1O[i1].mean()), float(A2O[i1].mean()), float(A3O[i1].mean()), float(A1O[i2].mean()), float(A2O[i2].mean()), float(A3O[i2].mean())]
        h_2g_42_o = A1O[i1].astype(int) + A2O[i1].astype(int) + B1O[i1].astype(int) + B2O[i1].astype(int) + A1O[i2].astype(int) + B1O[i2].astype(int)
        hrs_2g_42_o = [float(A1O[i1].mean()), float(A2O[i1].mean()), float(B1O[i1].mean()), float(B2O[i1].mean()), float(A1O[i2].mean()), float(B1O[i2].mean())]
        res["VAL-2G-O"] = summarize_topology("VAL-2G-O", h_2g_o, c2g, PAYOUT_PP_6FLEX, hrs_2g_o, rng, ctrl6_O_h, ctrl6_O_c)
        res["VAL-2G-42-O"] = summarize_topology("VAL-2G-42-O", h_2g_42_o, c2g, PAYOUT_PP_6FLEX, hrs_2g_42_o, rng, ctrl6_O_h, ctrl6_O_c)
    return res


def compute_corr_matrix(df_sub: pd.DataFrame, slots_a: List[str], slots_b: List[str], rng: np.random.Generator) -> dict:
    slots = slots_a + slots_b
    legs_O, _ = make_leg_booleans(df_sub, slots, "oos_exact_50", rng)
    mat_b = np.column_stack([legs_O[s].astype(np.float64) for s in slots])
    mat_r = np.column_stack([df_sub[f"{s}_resid"].to_numpy(dtype=np.float64) for s in slots])
    rounds = df_sub["m12_rounds"].to_numpy(dtype=np.float64)
    phi_mat = np.corrcoef(mat_b, rowvar=False)
    ranks = np.apply_along_axis(lambda x: pd.Series(x).rank().to_numpy(), 0, mat_r)
    rho_mat = np.corrcoef(ranks, rowvar=False)
    rnd_rank = pd.Series(rounds).rank().to_numpy()
    rnd_corrs = [float(np.corrcoef(ranks[:, j], rnd_rank)[0, 1]) for j in range(len(slots))]
    rnd_pearsons = [float(np.corrcoef(mat_r[:, j], rounds)[0, 1]) for j in range(len(slots))]
    same_phis, opp_phis, same_rhos, opp_rhos = [], [], [], []
    for i in range(6):
        for j in range(i + 1, 6):
            same_team = (i < 3 and j < 3) or (i >= 3 and j >= 3)
            if same_team:
                same_phis.append(float(phi_mat[i, j])); same_rhos.append(float(rho_mat[i, j]))
            else:
                opp_phis.append(float(phi_mat[i, j])); opp_rhos.append(float(rho_mat[i, j]))
    return {
        "slots": slots,
        "same_phi_mean": float(np.mean(same_phis)), "opp_phi_mean": float(np.mean(opp_phis)),
        "same_rho_mean": float(np.mean(same_rhos)), "opp_rho_mean": float(np.mean(opp_rhos)),
        "resid_vs_rounds_spearman_mean": float(np.mean(rnd_corrs)),
        "resid_vs_rounds_pearson_mean": float(np.mean(rnd_pearsons)),
        "phi_matrix": [[round(float(phi_mat[i, j]), 4) for j in range(6)] for i in range(6)],
        "rho_matrix": [[round(float(rho_mat[i, j]), 4) for j in range(6)] for i in range(6)],
    }


def summarize_rounds(arr: np.ndarray, ot_arr: np.ndarray, blowout_thr: int) -> dict:
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    return {
        "n": int(len(arr)), "mean": round(mean, 3), "std": round(std, 3), "cv": round(std / mean, 4),
        "p10": float(np.quantile(arr, 0.10)), "p50": float(np.quantile(arr, 0.50)), "p90": float(np.quantile(arr, 0.90)),
        "ot_rate": round(float(np.mean(ot_arr > 0)), 4),
        "blowout_rate": round(float(np.mean(arr <= blowout_thr)), 4),
    }


def role_breakdown(df_sub: pd.DataFrame, slots: List[str]) -> dict:
    cnt = Counter()
    tot = 0
    for s in slots:
        for col in (f"{s}_ag1", f"{s}_ag2"):
            for ag in df_sub[col]:
                if ag:
                    cnt[AGENT_ROLES.get(str(ag).lower(), "Other")] += 1
                    tot += 1
    return {k: round(v / max(tot, 1), 4) for k, v in sorted(cnt.items())}


def fmt_pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def main() -> None:
    rng = np.random.default_rng(SEED)
    panel, diag = build_causal_valorant_panel(min_prior=3, window=10)
    n_tot = len(panel)
    split_idx = int(round(n_tot * 0.40))
    split_mid = int(panel.loc[split_idx, "match_id"])
    is_mask = (panel["match_id"] < split_mid).to_numpy()
    oos_mask = ~is_mask
    panel, ols_info = fit_is_ols_and_predict(panel, is_mask)
    df_is = panel.loc[is_mask].reset_index(drop=True)
    df_oos = panel.loc[oos_mask].reset_index(drop=True)
    df_oos_t1_all = df_oos[df_oos["tier"] == "VCT_T1"].reset_index(drop=True)
    df_oos_t1_23_26 = df_oos[(df_oos["tier"] == "VCT_T1") & (df_oos["year"] >= 2023)].reset_index(drop=True)
    df_oos_chal = df_oos[df_oos["tier"] == "CHALLENGERS"].reset_index(drop=True)
    df_oos_5v5 = df_oos[df_oos["has_5v5"] == 1].reset_index(drop=True)
    df_oos_5v5_t1 = df_oos_t1_23_26[df_oos_t1_23_26["has_5v5"] == 1].reset_index(drop=True)
    print(f"Panel: {n_tot} eligible 3v3 ({diag['eligible_5v5']} 5v5) / {diag['total_clean_bo3']} clean BO3/BO5")
    print(f"Split match_id={split_mid}: IS={len(df_is)} ({df_is['year'].value_counts().sort_index().to_dict()}), OOS={len(df_oos)} ({df_oos['year'].value_counts().sort_index().to_dict()})")
    print(f"OOS T1_all={len(df_oos_t1_all)}, T1_23_26={len(df_oos_t1_23_26)}, 5v5={len(df_oos_5v5)}, 5v5_T1_23_26={len(df_oos_5v5_t1)}")
    print(f"OLS R2 IS={ols_info['r2_is']:.4f} (MAE={ols_info['mae_is']:.2f}), OOS={ols_info['r2_oos']:.4f} (MAE={ols_info['mae_oos']:.2f})")
    top3_a, top3_b = ["A_p1", "A_p2", "A_p3"], ["B_p1", "B_p2", "B_p3"]
    bot3_a, bot3_b = ["A_p3", "A_p4", "A_p5"], ["B_p3", "B_p4", "B_p5"]
    oos_regimes = {reg: evaluate_suite(df_oos, top3_a, top3_b, reg, rng) for reg in ("oos_exact_50", "oos_exact_485", "oos_exact_470", "cal_disc_50")}
    t1_23_26_485 = evaluate_suite(df_oos_t1_23_26, top3_a, top3_b, "oos_exact_485", rng)
    t1_23_26_50 = evaluate_suite(df_oos_t1_23_26, top3_a, top3_b, "oos_exact_50", rng)
    t1_23_26_disc = evaluate_suite(df_oos_t1_23_26, top3_a, top3_b, "cal_disc_50", rng)
    t1_all_485 = evaluate_suite(df_oos_t1_all, top3_a, top3_b, "oos_exact_485", rng)
    chal_485 = evaluate_suite(df_oos_chal, top3_a, top3_b, "oos_exact_485", rng)
    by_year_485 = {}
    for y in sorted(df_oos["year"].unique()):
        sub = df_oos[df_oos["year"] == y].reset_index(drop=True)
        if len(sub) >= 30:
            by_year_485[str(int(y))] = evaluate_suite(sub, top3_a, top3_b, "oos_exact_485", rng)["VAL-ROUND-O"]
    role_top3_485 = evaluate_suite(df_oos_5v5, top3_a, top3_b, "oos_exact_485", rng)
    role_bot3_485 = evaluate_suite(df_oos_5v5, bot3_a, bot3_b, "oos_exact_485", rng)
    role_top3_t1 = evaluate_suite(df_oos_5v5_t1, top3_a, top3_b, "oos_exact_485", rng)
    role_bot3_t1 = evaluate_suite(df_oos_5v5_t1, bot3_a, bot3_b, "oos_exact_485", rng)
    roles_comp_top3 = role_breakdown(df_oos_5v5, top3_a + top3_b)
    roles_comp_bot3 = role_breakdown(df_oos_5v5, bot3_a + bot3_b)
    corr_oos = compute_corr_matrix(df_oos, top3_a, top3_b, rng)
    corr_t1 = compute_corr_matrix(df_oos_t1_23_26, top3_a, top3_b, rng)
    corr_bot3 = compute_corr_matrix(df_oos_5v5, bot3_a, bot3_b, rng)
    df_maps = pd.read_parquet(DATA_DIR / "valorant_map_rounds_2021_2026.parquet")
    df_series_raw = pd.read_parquet(DATA_DIR / "valorant_bo3_m12_2021_2026.parquet").drop_duplicates("match_id")
    df_maps_t1 = df_maps[(df_maps["tier"] == "VCT_T1") & (df_maps["year"] >= 2023)]
    df_series_t1 = df_series_raw[(df_series_raw["tier"] == "VCT_T1") & (df_series_raw["year"] >= 2023)]
    val_rounds = {
        "val_all_mr12_1m": summarize_rounds(df_maps["total_rounds"].to_numpy(), df_maps["is_ot"].to_numpy(), 17),
        "val_t1_23_26_mr12_1m": summarize_rounds(df_maps_t1["total_rounds"].to_numpy(), df_maps_t1["is_ot"].to_numpy(), 17),
        "val_all_mr12_2m": summarize_rounds(df_series_raw["m12_rounds"].to_numpy(), (df_series_raw["m1_ot"] + df_series_raw["m2_ot"]).to_numpy(), 35),
        "val_t1_23_26_mr12_2m": summarize_rounds(df_series_t1["m12_rounds"].to_numpy(), (df_series_t1["m1_ot"] + df_series_t1["m2_ot"]).to_numpy(), 35),
    }
    cs_bench = json.loads(SPL155_JSON.read_text()).get("part3_round_variance", {}) if SPL155_JSON.exists() else {}
    summary = {
        "diagnostics": {
            **diag, "split_match_id": split_mid, "n_is": int(len(df_is)), "n_oos": int(len(df_oos)),
            "n_oos_clusters": int(df_oos["cluster_id"].nunique()),
            "n_oos_t1_all": int(len(df_oos_t1_all)), "n_oos_t1_23_26": int(len(df_oos_t1_23_26)),
            "n_oos_chal": int(len(df_oos_chal)), "n_oos_5v5": int(len(df_oos_5v5)),
            "n_oos_5v5_t1_23_26": int(len(df_oos_5v5_t1)),
            "is_by_year": {str(int(k)): int(v) for k, v in df_is["year"].value_counts().sort_index().items()},
            "oos_by_year": {str(int(k)): int(v) for k, v in df_oos["year"].value_counts().sort_index().items()},
        },
        "ols": ols_info, "oos_regimes": oos_regimes,
        "t1_23_26_485": t1_23_26_485, "t1_23_26_50": t1_23_26_50, "t1_23_26_disc": t1_23_26_disc,
        "t1_all_485": t1_all_485, "chal_485": chal_485, "by_year_485": by_year_485,
        "role_sensitivity": {
            "all_oos_5v5_top3_485": role_top3_485["VAL-ROUND-O"],
            "all_oos_5v5_bot3_485": role_bot3_485["VAL-ROUND-O"],
            "t1_23_26_5v5_top3_485": role_top3_t1["VAL-ROUND-O"],
            "t1_23_26_5v5_bot3_485": role_bot3_t1["VAL-ROUND-O"],
            "agent_class_top3": roles_comp_top3, "agent_class_bot3": roles_comp_bot3,
        },
        "correlations": {"oos_all_top3": corr_oos, "oos_t1_23_26_top3": corr_t1, "oos_5v5_bot3": corr_bot3},
        "round_variance": {**val_rounds, "cs_benchmarks": cs_bench},
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print("\n=== ALL OOS (48.5% VIGGED) ===")
    for k in ("VAL-ROUND-O", "VAL-ROUND-U", "VAL-DOM-1", "VAL-DOM-1B", "VAL-5P-O-PP", "VAL-5P-O-UD", "VAL-5P-U-PP", "VAL-2G-O", "VAL-2G-42-O", "CTRL-6P-O"):
        if k in oos_regimes["oos_exact_485"]:
            r = oos_regimes["oos_exact_485"][k]
            print(f"  {k:12s}: ROI={fmt_pct(r['roi'])} [{fmt_pct(r['ci_lo'])}, {fmt_pct(r['ci_hi'])}] | lift={r['lift']:.2f}x | beTop={r['be_top']:.2f}x | beScale={r['be_scale']:.3f}x | n={r['n_slips']}")
    print("\n=== REGIMES (VAL-ROUND-O, ALL OOS) ===")
    for reg in ("oos_exact_50", "cal_disc_50", "oos_exact_485", "oos_exact_470"):
        r = oos_regimes[reg]["VAL-ROUND-O"]
        print(f"  {reg:14s}: hr={r['mean_leg_hr']*100:.2f}% | ROI={fmt_pct(r['roi'])} [{fmt_pct(r['ci_lo'])}, {fmt_pct(r['ci_hi'])}] | beTop={r['be_top']:.2f}x | beScale={r['be_scale']:.3f}x")
    print("\n=== VCT TIER-1 (2023-2026) AT 48.5% ===")
    for k in ("VAL-ROUND-O", "VAL-ROUND-U", "VAL-DOM-1", "VAL-5P-O-PP", "VAL-5P-O-UD", "VAL-2G-O", "VAL-2G-42-O"):
        if k in t1_23_26_485:
            r = t1_23_26_485[k]
            print(f"  {k:12s}: ROI={fmt_pct(r['roi'])} [{fmt_pct(r['ci_lo'])}, {fmt_pct(r['ci_hi'])}] | lift={r['lift']:.2f}x | beTop={r['be_top']:.2f}x | beScale={r['be_scale']:.3f}x | n={r['n_slips']}")
    print("\n=== BY YEAR OOS (VAL-ROUND-O, 48.5%) ===")
    for yr, r in sorted(by_year_485.items()):
        print(f"  {yr}: n={r['n_slips']} | ROI={fmt_pct(r['roi'])} [{fmt_pct(r['ci_lo'])}, {fmt_pct(r['ci_hi'])}] | beScale={r['be_scale']:.3f}x")
    print("\n=== ROLE SENSITIVITY (5v5 OOS, 48.5%) ===")
    print("  All 5v5 Top3:", fmt_pct(role_top3_485["VAL-ROUND-O"]["roi"]), f"[{fmt_pct(role_top3_485['VAL-ROUND-O']['ci_lo'])}, {fmt_pct(role_top3_485['VAL-ROUND-O']['ci_hi'])}]", "beScale=", round(role_top3_485["VAL-ROUND-O"]["be_scale"], 3), roles_comp_top3)
    print("  All 5v5 Bot3:", fmt_pct(role_bot3_485["VAL-ROUND-O"]["roi"]), f"[{fmt_pct(role_bot3_485['VAL-ROUND-O']['ci_lo'])}, {fmt_pct(role_bot3_485['VAL-ROUND-O']['ci_hi'])}]", "beScale=", round(role_bot3_485["VAL-ROUND-O"]["be_scale"], 3), roles_comp_bot3)
    print("  T1  5v5 Top3:", fmt_pct(role_top3_t1["VAL-ROUND-O"]["roi"]), "beScale=", round(role_top3_t1["VAL-ROUND-O"]["be_scale"], 3))
    print("  T1  5v5 Bot3:", fmt_pct(role_bot3_t1["VAL-ROUND-O"]["roi"]), "beScale=", round(role_bot3_t1["VAL-ROUND-O"]["be_scale"], 3))
    print("\n=== CORRELATIONS ===")
    print("  All OOS Top3:", {k: round(v, 4) for k, v in corr_oos.items() if isinstance(v, float)})
    print("  T1 23-26 Top3:", {k: round(v, 4) for k, v in corr_t1.items() if isinstance(v, float)})
    print("\n=== ROUND VARIANCE ===")
    for k, v in val_rounds.items():
        print(f"  {k:22s}: n={v['n']} mean={v['mean']} std={v['std']} cv={v['cv']} ot={v['ot_rate']:.4f} blowout={v['blowout_rate']:.4f}")
    write_report(summary)
    print(f"\nWrote report to {REPORT_PATH}")


def write_report(s: dict) -> None:
    d, ols = s["diagnostics"], s["ols"]
    o485, o50 = s["oos_regimes"]["oos_exact_485"], s["oos_regimes"]["oos_exact_50"]
    o470, odisc = s["oos_regimes"]["oos_exact_470"], s["oos_regimes"]["cal_disc_50"]
    t1, rs = s["t1_23_26_485"], s["role_sensitivity"]
    co, ct1 = s["correlations"]["oos_all_top3"], s["correlations"]["oos_t1_23_26_top3"]
    rv = s["round_variance"]
    csb = rv.get("cs_benchmarks", {})
    v_ro, t1_ro = o485["VAL-ROUND-O"], t1["VAL-ROUND-O"]
    verdict = "CONDITIONAL PASS" if (v_ro["ci_lo"] > 0 and v_ro["be_scale"] < 0.70) else "NO-GO / WEAK"
    bt = chr(96)
    lines = [
        f"# Valorant ({bt}VCT / Challengers{bt}) MAPS 1-2 Kills DFS Correlation Stacks — Causal OOS Falsification",
        "",
        f"**Verdict:** **{verdict}** ({bt}VAL-ROUND-O{bt} 6-pick Flex at vigged {bt}48.5%{bt} legs: **{fmt_pct(v_ro['roi'])} [{fmt_pct(v_ro['ci_lo'])}, {fmt_pct(v_ro['ci_hi'])}]** all OOS, {bt}beTop = {v_ro['be_top']:.2f}x{bt}, {bt}beScale = {v_ro['be_scale']:.3f}x{bt}; Franchised VCT Tier-1 {bt}2023-2026{bt}: **{fmt_pct(t1_ro['roi'])} [{fmt_pct(t1_ro['ci_lo'])}, {fmt_pct(t1_ro['ci_hi'])}]** {bt}beTop = {t1_ro['be_top']:.2f}x{bt}, {bt}beScale = {t1_ro['be_scale']:.3f}x{bt}).",
        "", "---", "",
        "## 1. Dataset Coverage & Causal Split", "",
        f"- **Source:** Public Kaggle {bt}ryanluong1/valorant-champion-tour-2021-2023-data{bt} (VCT 2021-2026 Data, updated Dec 6, 2026; VLR.gg pro scoreboards).",
        f"- **Raw clean 5v5 BO3/BO5 M1+M2 panel:** {bt}{d['total_clean_bo3']:,}{bt} series ({bt}{d['unique_players_raw']:,}{bt} unique players, {bt}{d['unique_teams_raw']:,}{bt} unique teams, {bt}2021-2026{bt}, exact 10 starters playing both completed Map 1 and Map 2, {bt}Side == 'both'{bt}).",
        f"- **Causal rolling eligibility ({bt}>= 3{bt} prior series per player, tournament-round batched):** {bt}{d['eligible_3v3']:,}{bt} series ({bt}3v3+{bt}), {bt}{d['eligible_5v5']:,}{bt} full {bt}5v5{bt} series.",
        f"- **Chronological split (40% IS / 60% OOS by monotonic VLR {bt}match_id{bt}, cutoff {bt}{d['split_match_id']}{bt}):**",
        f"  - **IS:** {bt}{d['n_is']:,}{bt} series ({d['is_by_year']})",
        f"  - **OOS:** {bt}{d['n_oos']:,}{bt} series across {bt}{d['n_oos_clusters']:,}{bt} {bt}(year, tournament, stage, match_type){bt} clusters ({d['oos_by_year']})",
        f"  - **OOS Franchised VCT Tier-1 ({bt}2023-2026{bt}):** {bt}{d['n_oos_t1_23_26']:,}{bt} series ({bt}{d['n_oos_5v5_t1_23_26']:,}{bt} full {bt}5v5{bt})",
        f"  - **OOS All VCT Tier-1 ({bt}2021-2026{bt}):** {bt}{d['n_oos_t1_all']:,}{bt} series; **OOS Challengers:** {bt}{d['n_oos_chal']:,}{bt} series",
        f"- **Strictly IS-fitted OLS expected {bt}m12_kills{bt} model:** {bt}IS R2 = {ols['r2_is']:.4f}{bt} ({bt}MAE = {ols['mae_is']:.2f}{bt}), {bt}OOS R2 = {ols['r2_oos']:.4f}{bt} ({bt}MAE = {ols['mae_oos']:.2f}{bt}).",
        "", "---", "",
        f"## 2. Primary OOS Topology Results (All OOS, Vigged {bt}48.5%{bt} Legs)", "",
        f"| Topology | Payout | n Slips | Mean Leg HR | OOS ROI | 95% Cluster CI | Lift | {bt}beTop{bt} | {bt}beScale{bt} | ROI @ 0.75x Scale | Diff vs Cross-Game Ctrl |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for key, pay_lbl in [("VAL-ROUND-O","PP 6-Flex"),("VAL-ROUND-U","PP 6-Flex"),("VAL-DOM-1","PP 6-Flex"),("VAL-DOM-1B","PP 6-Flex"),("VAL-5P-O-PP","PP 5-Flex"),("VAL-5P-O-UD","UD 5-Ins"),("VAL-5P-U-PP","PP 5-Flex"),("VAL-5P-U-UD","UD 5-Ins"),("VAL-2G-O","PP 6-Flex"),("VAL-2G-42-O","PP 6-Flex"),("CTRL-6P-O","PP 6-Flex")]:
        if key not in o485: continue
        r = o485[key]
        dc = r["diff_vs_ctrl"]
        dc_str = f"{fmt_pct(dc['diff'])} [{fmt_pct(dc['ci_lo'])}, {fmt_pct(dc['ci_hi'])}]" if dc else "—"
        lines.append(f"| {bt}{key}{bt} | {pay_lbl} | {r['n_slips']:,} | {r['mean_leg_hr']*100:.2f}% | **{fmt_pct(r['roi'])}** | [{fmt_pct(r['ci_lo'])}, {fmt_pct(r['ci_hi'])}] | {r['lift']:.2f}x | {r['be_top']:.2f}x | {r['be_scale']:.3f}x | {fmt_pct(r['haircuts_prop']['0.75'])} | {dc_str} |")
    lines += ["", f"### Calibration & Vig Sensitivity ({bt}VAL-ROUND-O{bt}, All OOS)", "", f"| Regime | Mean Leg HR | OOS ROI | 95% Cluster CI | Lift | {bt}beTop{bt} | {bt}beScale{bt} |", "|---|---:|---:|---|---:|---:|---:|"]
    for reg_lbl, reg_d in [(f"{bt}oos_exact_50{bt} (50.0% legs)", o50["VAL-ROUND-O"]),(f"{bt}cal_disc_50{bt} (IS-calibrated .5 lines)", odisc["VAL-ROUND-O"]),(f"{bt}oos_exact_485{bt} (48.5% vigged, primary)", o485["VAL-ROUND-O"]),(f"{bt}oos_exact_470{bt} (47.0% heavy vig)", o470["VAL-ROUND-O"])]:
        lines.append(f"| {reg_lbl} | {reg_d['mean_leg_hr']*100:.2f}% | **{fmt_pct(reg_d['roi'])}** | [{fmt_pct(reg_d['ci_lo'])}, {fmt_pct(reg_d['ci_hi'])}] | {reg_d['lift']:.2f}x | {reg_d['be_top']:.2f}x | {reg_d['be_scale']:.3f}x |")
    lines += ["", "---", "", f"## 3. Tier-1 Franchised VCT ({bt}2023-2026{bt}) & Year-by-Year OOS Stability ({bt}48.5%{bt} Legs)", "", f"| Slice | n Slips | {bt}VAL-ROUND-O{bt} ROI | 95% Cluster CI | Lift | {bt}beTop{bt} | {bt}beScale{bt} |", "|---|---:|---:|---|---:|---:|---:|"]
    for lbl, r in [(f"**VCT Tier-1 Franchised ({bt}2023-2026{bt})**", t1_ro),(f"All VCT Tier-1 OOS ({bt}2021-2026{bt})", s["t1_all_485"]["VAL-ROUND-O"]),(f"Challengers OOS ({bt}2021-2022{bt})", s["chal_485"]["VAL-ROUND-O"])]:
        lines.append(f"| {lbl} | {r['n_slips']:,} | **{fmt_pct(r['roi'])}** | [{fmt_pct(r['ci_lo'])}, {fmt_pct(r['ci_hi'])}] | {r['lift']:.2f}x | {r['be_top']:.2f}x | {r['be_scale']:.3f}x |")
    for yr, r in sorted(s["by_year_485"].items()):
        lines.append(f"| Year {bt}{yr}{bt} OOS | {r['n_slips']:,} | {fmt_pct(r['roi'])} | [{fmt_pct(r['ci_lo'])}, {fmt_pct(r['ci_hi'])}] | {r['lift']:.2f}x | {r['be_top']:.2f}x | {r['be_scale']:.3f}x |")
    lines += ["", "---", "", f"## 4. Role Sensitivity (Top-3 vs Bottom-3 Fraggers, Full {bt}5v5{bt} OOS at {bt}48.5%{bt})", "", f"| Subset & Slot Group | n Slips | {bt}VAL-ROUND-O{bt} ROI | 95% Cluster CI | {bt}beTop{bt} | {bt}beScale{bt} | Empirical Agent Roles |", "|---|---:|---:|---|---:|---:|---|"]
    lines.append(f"| All OOS 5v5 — Top-3 (p1-p3) | {rs['all_oos_5v5_top3_485']['n_slips']:,} | **{fmt_pct(rs['all_oos_5v5_top3_485']['roi'])}** | [{fmt_pct(rs['all_oos_5v5_top3_485']['ci_lo'])}, {fmt_pct(rs['all_oos_5v5_top3_485']['ci_hi'])}] | {rs['all_oos_5v5_top3_485']['be_top']:.2f}x | {rs['all_oos_5v5_top3_485']['be_scale']:.3f}x | {rs['agent_class_top3']} |")
    lines.append(f"| All OOS 5v5 — Bottom-3 (p3-p5) | {rs['all_oos_5v5_bot3_485']['n_slips']:,} | **{fmt_pct(rs['all_oos_5v5_bot3_485']['roi'])}** | [{fmt_pct(rs['all_oos_5v5_bot3_485']['ci_lo'])}, {fmt_pct(rs['all_oos_5v5_bot3_485']['ci_hi'])}] | {rs['all_oos_5v5_bot3_485']['be_top']:.2f}x | {rs['all_oos_5v5_bot3_485']['be_scale']:.3f}x | {rs['agent_class_bot3']} |")
    lines.append(f"| VCT T1 2023-2026 5v5 — Top-3 (p1-p3) | {rs['t1_23_26_5v5_top3_485']['n_slips']:,} | **{fmt_pct(rs['t1_23_26_5v5_top3_485']['roi'])}** | [{fmt_pct(rs['t1_23_26_5v5_top3_485']['ci_lo'])}, {fmt_pct(rs['t1_23_26_5v5_top3_485']['ci_hi'])}] | {rs['t1_23_26_5v5_top3_485']['be_top']:.2f}x | {rs['t1_23_26_5v5_top3_485']['be_scale']:.3f}x | — |")
    lines.append(f"| VCT T1 2023-2026 5v5 — Bottom-3 (p3-p5) | {rs['t1_23_26_5v5_bot3_485']['n_slips']:,} | **{fmt_pct(rs['t1_23_26_5v5_bot3_485']['roi'])}** | [{fmt_pct(rs['t1_23_26_5v5_bot3_485']['ci_lo'])}, {fmt_pct(rs['t1_23_26_5v5_bot3_485']['ci_hi'])}] | {rs['t1_23_26_5v5_bot3_485']['be_top']:.2f}x | {rs['t1_23_26_5v5_bot3_485']['be_scale']:.3f}x | — |")
    lines += ["", "---", "", "## 5. Pairwise Residual Correlations & MR12 Round-Variance Benchmark", "",
        f"- **All OOS Top-3:** {bt}same_phi = {co['same_phi_mean']:+.4f}{bt}, {bt}opp_phi = {co['opp_phi_mean']:+.4f}{bt}, {bt}same_rho = {co['same_rho_mean']:+.4f}{bt}, {bt}opp_rho = {co['opp_rho_mean']:+.4f}{bt}, {bt}Spearman(resid, m12_rounds) = {co['resid_vs_rounds_spearman_mean']:+.4f}{bt} ({bt}Pearson = {co['resid_vs_rounds_pearson_mean']:+.4f}{bt}).",
        f"- **VCT Tier-1 2023-2026 Top-3:** {bt}same_phi = {ct1['same_phi_mean']:+.4f}{bt}, {bt}opp_phi = {ct1['opp_phi_mean']:+.4f}{bt}, {bt}same_rho = {ct1['same_rho_mean']:+.4f}{bt}, {bt}opp_rho = {ct1['opp_rho_mean']:+.4f}{bt}, {bt}Spearman(resid, m12_rounds) = {ct1['resid_vs_rounds_spearman_mean']:+.4f}{bt}.",
        "", "### Empirical Round-Count Variance: Valorant MR12 (2-Round OT) vs CS2 MR12 (6-Round OT) vs CS:GO MR15", "",
        "| Format & Sample | n | Mean Rounds | Std | CV | p10 / p50 / p90 | OT Rate | Blowout Rate |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for lbl, rdict in [("Valorant All MR12 (2021-2026, 1-Map)", rv["val_all_mr12_1m"]),("Valorant VCT T1 MR12 (2023-2026, 1-Map)", rv["val_t1_23_26_mr12_1m"]),("CS2 2025 MR12 (6-rd OT, 1-Map)", csb.get("cs2_2025_mr12_1m")),("CS2 Dec 2026 MR12 (6-rd OT, 1-Map)", csb.get("cs2_2026_mr12_1m")),("CS:GO MR15 (2015-2020, 1-Map)", csb.get("csgo_mr15_1m")),("Valorant All MR12 (2021-2026, 2-Map M1+M2)", rv["val_all_mr12_2m"]),("Valorant VCT T1 MR12 (2023-2026, 2-Map M1+M2)", rv["val_t1_23_26_mr12_2m"]),("CS2 Dec 2026 MR12 (6-rd OT, 2-Map M1+M2)", csb.get("cs2_2026_mr12_2m")),("CS:GO MR15 (2015-2020, 2-Map M1+M2)", csb.get("csgo_mr15_2m"))]:
        if not rdict: continue
        n_val = rdict.get("n", rdict.get("n_maps", 0))
        lines.append(f"| {lbl} | {n_val:,} | {rdict['mean']:.3f} | {rdict['std']:.3f} | **{rdict['cv']:.4f}** | {rdict['p10']:.0f} / {rdict['p50']:.0f} / {rdict['p90']:.0f} | {rdict['ot_rate']*100:.2f}% | {rdict['blowout_rate']*100:.2f}% |")
    lines += ["", "---", "", "## 6. Key Limitations & Next Gate", "",
        "1. **Live correlation-adjusted slip multiplier (hard gate):** Must verify live signed-in PrizePicks and Underdog correlated payouts on `VAL-ROUND-O` when VCT 2027 restarts in January, alongside CS2 `CS-ROUND-O`, Soccer `SOC-PASS-1`, and CFB `T4`/`T2`.",
        "2. **Synthetic IS-fitted lines vs real sportsbook lines:** Multi-year historical pro Valorant prop lines are not publicly archived; symmetric `48.5%` / `47.0%` vig stress and IS-calibrated `.5` lines mirror `e91c264`.",
        "3. **2-round OT vs 6-round OT:** Valorant's 2-round OT blocks (`14-12`, `15-13`) produce a tighter upper tail than CS2's 6-round OT blocks (`16-14`, `19-17`), directly quantifying the MR12 structural difference.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
