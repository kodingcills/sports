#!/usr/bin/env python3
"""
Multi-year causal OOS falsification of pro Dota 2 DFS pick'em correlation stacks:
Kills, Last Hits (CS equivalent) and Assists, on BOTH the BO3/BO5 MAPS 1-2 series panel
and the single-map panel (PrizePicks posted standard MAP 4 Kills on 2026-12-28).

Data: OpenDota public SQL Explorer (matches x player_matches x leagues), league matches
2023-01-01 .. 2026-12-28. Panels: data/spl159/dota_m12_series_panel.parquet and
data/spl159/dota_single_map_panel.parquet (built by the panel builder in this file's header notes:
BO3/BO5, Game 1 + Game 2 completed, identical 5 account_ids per team in both games).

Team A = radiant team in Game 1 (series) or radiant (single map); Team B = the other team.

Dota has no role labels in this pull, so trios are chosen causally per team:
- CORE3_LH   : top 3 of 5 by causal rolling last_hits mean (proxy for pos 1/2/3 cores)
- TOP3_KILLS : top 3 of 5 by causal rolling kills mean
- BOT3_LH    : bottom 3 of 5 by causal rolling last_hits mean (support-inclusive)
- ALL5       : all 5 players (correlation matrices / same-direction diagnostics only)

Line construction (zero leakage), mirroring the LoL study (574bc8d):
- day-batched causal rolling player mean (last 10 events, >= 3 prior events for all 10 players),
  causal rolling team stat for & against, causal league mean;
- matchup OLS per side x causal rank slot, fitted on IS only (2023-2024), applied to OOS (2025-2026);
- legs: oos_exact_50, oos_exact_485 (primary, vig on both sides), oos_exact_470,
  cal_disc_50 (IS-median residual, discrete .5 line).
"""
from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/tofuinparis/Projects/sports")
DATA_DIR = ROOT / "data" / "spl159"
SERIES_PANEL = DATA_DIR / "dota_m12_series_panel.parquet"
MAP_PANEL = DATA_DIR / "dota_single_map_panel.parquet"
SUMMARY_JSON = DATA_DIR / "results_summary.json"

N_BOOT = 2000
SEED = 15901
IS_YEARS = [2023, 2024]
OOS_YEARS = [2025, 2026]

PAYOUT_PP_6FLEX = {6: 25.0, 5: 2.0, 4: 0.4}
PAYOUT_PP_5FLEX = {5: 10.0, 4: 2.0, 3: 0.4}
PAYOUT_UD_5INS = {5: 10.0, 4: 2.5}

STATS = ["kills", "last_hits", "assists"]
REGIMES = ["oos_exact_50", "oos_exact_485", "oos_exact_470", "cal_disc_50"]
TRIOS = ["CORE3_LH", "TOP3_KILLS", "BOT3_LH"]


# ---------------------------------------------------------------- payout helpers (as in 574bc8d)
def eval_slip_payouts(hits, pay_map, top_haircut=1.0, all_scale=1.0):
    top_k = max(pay_map.keys())
    out = np.zeros(len(hits), dtype=np.float64)
    for k, mult in pay_map.items():
        eff = mult * all_scale * (top_haircut if k == top_k else 1.0)
        out[hits == k] = eff
    return out - 1.0


def solve_breakevens(hits, pay_map):
    top_k = max(pay_map.keys())
    p_top = float(np.mean(hits == top_k))
    non_top_ev = sum(float(np.mean(hits == k)) * mult for k, mult in pay_map.items() if k != top_k)
    be_top = (1.0 - non_top_ev) / max(p_top, 1e-12)
    base_ev = non_top_ev + p_top * pay_map[top_k]
    be_scale = 1.0 / max(base_ev, 1e-12)
    return be_top, be_scale


def date_cluster_boot(rois, dates, rng):
    uniq, inv = np.unique(dates, return_inverse=True)
    n_d = len(uniq)
    if n_d < 2:
        mm = float(np.mean(rois))
        return mm, mm
    sums = np.bincount(inv, weights=rois, minlength=n_d)
    cnts = np.bincount(inv, minlength=n_d)
    idx = rng.integers(0, n_d, size=(N_BOOT, n_d))
    bmeans = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1)
    return float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))


def date_cluster_diff_boot(rois_a, dates_a, rois_b, dates_b, rng):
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


def phi_corr(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman_corr(a, b):
    ra = pd.Series(np.asarray(a)).rank().to_numpy()
    rb = pd.Series(np.asarray(b)).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def calibrate_leg(is_act, is_pred, oos_act, oos_pred, regime, side):
    is_res = is_act - is_pred
    oos_res = oos_act - oos_pred
    if regime in ("oos_exact_50", "oos_exact_485", "oos_exact_470"):
        target = {"oos_exact_50": 0.50, "oos_exact_485": 0.485, "oos_exact_470": 0.470}[regime]
        if side == "O":
            thr = float(np.quantile(oos_res, 1.0 - target))
            return (oos_res > thr).astype(np.int32)
        thr = float(np.quantile(oos_res, target))
        return (oos_res < thr).astype(np.int32)
    if regime == "cal_disc_50":
        is_med = float(np.median(is_res))
        line = np.floor(oos_pred + is_med) + 0.5
        return ((oos_act > line) if side == "O" else (oos_act < line)).astype(np.int32)
    raise ValueError(regime)


def summarize_slip(name, hits, dates, pay_map, leg_hrs, rng, ctrl=None):
    hits = np.asarray(hits)
    top_k = max(pay_map.keys())
    rois = eval_slip_payouts(hits, pay_map)
    ci_lo, ci_hi = date_cluster_boot(rois, dates, rng)
    be_top, be_scale = solve_breakevens(hits, pay_map)
    p_top = float(np.mean(hits == top_k))
    indep = float(np.prod(leg_hrs))
    out = {
        "name": name,
        "n_slips": int(len(hits)),
        "n_dates": int(len(np.unique(dates))),
        "mean_leg_hr": float(np.mean(leg_hrs)),
        "roi": float(np.mean(rois)),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_top": p_top,
        "p_top_indep": indep,
        "lift": p_top / max(indep, 1e-12),
        "hit_dist": {str(k): float(np.mean(hits == k)) for k in range(top_k + 1)},
        "be_top": be_top,
        "be_scale": be_scale,
        "roi_all_scale": {f"{hc:.2f}": float(np.mean(eval_slip_payouts(hits, pay_map, all_scale=hc))) for hc in (0.75, 0.55, 0.40, 0.25)},
    }
    if ctrl is not None and len(ctrl[0]) > 0:
        c_rois = eval_slip_payouts(ctrl[0], pay_map)
        dm, dlo, dhi = date_cluster_diff_boot(rois, dates, c_rois, ctrl[1], rng)
        out["ctrl_roi"] = float(np.mean(c_rois))
        out["diff_vs_ctrl"] = {"diff": dm, "ci_lo": dlo, "ci_hi": dhi}
    return out


def build_two_game_pairs(df, rng):
    pairs = []
    for dt, grp in df.groupby("date_str", sort=True):
        idxs = grp.index.to_numpy().copy()
        if len(idxs) < 2:
            continue
        rng.shuffle(idxs)
        for i in range(0, len(idxs) - 1, 2):
            pairs.append((int(idxs[i]), int(idxs[i + 1]), str(dt)))
    return pairs


def build_cross_game_ctrl(leg_arrays, dates, rng):
    k = len(leg_arrays)
    hits_list, dates_list = [], []
    for dt in np.unique(dates):
        mask = np.where(dates == dt)[0]
        mm = len(mask)
        if mm < k:
            continue
        perm = rng.permutation(mask)
        sub = np.zeros(mm, dtype=np.int32)
        for j in range(k):
            sub += leg_arrays[j][np.roll(perm, -j)].astype(np.int32)
        hits_list.append(sub)
        dates_list.append(np.full(mm, dt))
    if not hits_list:
        return np.array([], dtype=np.int32), np.array([], dtype=str)
    return np.concatenate(hits_list), np.concatenate(dates_list)


# ---------------------------------------------------------------- causal features + causal trio selection
def build_causal(panel: pd.DataFrame, stat: str, window=10, min_prior=3) -> pd.DataFrame:
    """Adds causal rolling means for every stored player (p0..p4 per side), team features,
    and causal rank order of each side's players by rolling last_hits and rolling kills."""
    p_hist = defaultdict(lambda: deque(maxlen=window))
    p_lh = defaultdict(lambda: deque(maxlen=window))
    p_k = defaultdict(lambda: deque(maxlen=window))
    t_for = defaultdict(lambda: deque(maxlen=window))
    t_agn = defaultdict(lambda: deque(maxlen=window))
    t_win = defaultdict(lambda: deque(maxlen=20))
    lg = defaultdict(lambda: deque(maxlen=4000))
    rows = []
    diag = defaultdict(int)
    P = [f"p{i}" for i in range(5)]
    for dt, day in panel.groupby("date_str", sort=True):
        for s in day.itertuples(index=False):
            diag["events"] += 1
            rec = {"row_key": s.row_key}
            ok = True
            lgm = (sum(lg[s.leagueid]) / len(lg[s.leagueid])) if len(lg[s.leagueid]) >= 30 else (
                (sum(lg[-1]) / len(lg[-1])) if len(lg[-1]) >= 30 else np.nan)
            for side, tm in (("A", s.team_a), ("B", s.team_b)):
                for p in P:
                    pl = getattr(s, f"{side}_{p}_player")
                    h = p_hist[pl]
                    if len(h) < min_prior:
                        ok = False
                    rec[f"{side}_{p}_mean"] = float(np.mean(h)) if len(h) else np.nan
                    rec[f"{side}_{p}_rlh"] = float(np.mean(p_lh[pl])) if len(p_lh[pl]) else np.nan
                    rec[f"{side}_{p}_rk"] = float(np.mean(p_k[pl])) if len(p_k[pl]) else np.nan
                rec[f"{side}_for"] = float(np.mean(t_for[tm])) if len(t_for[tm]) >= 3 else np.nan
                rec[f"{side}_agn"] = float(np.mean(t_agn[tm])) if len(t_agn[tm]) >= 3 else np.nan
                rec[f"{side}_wr"] = float(np.mean(t_win[tm])) if len(t_win[tm]) >= 3 else np.nan
            if not ok:
                diag["insufficient_player_history"] += 1
            else:
                rec["lg_avg"] = lgm
                rows.append(rec)
        for s in day.itertuples(index=False):
            for side, tm, oside in (("A", s.team_a, "B"), ("B", s.team_b, "A")):
                tot = 0.0
                for p in P:
                    pl = getattr(s, f"{side}_{p}_player")
                    v = float(getattr(s, f"{side}_{p}_{stat}"))
                    p_hist[pl].append(v)
                    p_lh[pl].append(float(getattr(s, f"{side}_{p}_last_hits")))
                    p_k[pl].append(float(getattr(s, f"{side}_{p}_kills")))
                    lg[s.leagueid].append(v)
                    lg[-1].append(v)
                    tot += v
                otot = sum(float(getattr(s, f"{oside}_{p}_{stat}")) for p in P)
                t_for[tm].append(tot)
                t_agn[tm].append(otot)
            aw, bw = s.a_game_wins, s.b_game_wins
            if aw != bw:
                t_win[s.team_a].append(1.0 if aw > bw else 0.0)
                t_win[s.team_b].append(1.0 if bw > aw else 0.0)
    feat = pd.DataFrame(rows)
    out = panel.merge(feat, on="row_key", how="inner")
    for c in ["A_for", "A_agn", "B_for", "B_agn"]:
        out[c] = out[c].fillna(out["lg_avg"] * 5.0)
    out["lg_avg"] = out["lg_avg"].fillna(out["lg_avg"].median())
    for side in ("A", "B"):
        for p in P:
            out[f"{side}_{p}_mean"] = out[f"{side}_{p}_mean"].fillna(out["lg_avg"])
    out.attrs["diag"] = dict(diag)
    return out


def assign_slots(df: pd.DataFrame, stat: str, trio: str) -> pd.DataFrame:
    """Create slot columns {side}_r{j}_{act,mean} for j in the selected trio, ordered by the
    causal ranking key (descending)."""
    d = df.copy()
    P = [f"p{i}" for i in range(5)]
    for side in ("A", "B"):
        key = "rk" if trio == "TOP3_KILLS" else "rlh"
        keys = np.column_stack([d[f"{side}_{p}_{key}"].to_numpy(float) for p in P])
        # deterministic tie-break by stored index
        order = np.argsort(-keys + np.arange(5)[None, :] * 1e-9, axis=1, kind="stable")
        if trio == "CORE3_LH" or trio == "TOP3_KILLS":
            sel = order[:, :3]
        elif trio == "BOT3_LH":
            sel = order[:, 2:]
        elif trio == "ALL5":
            sel = order
        else:
            raise ValueError(trio)
        act = np.column_stack([d[f"{side}_{p}_{stat}"].to_numpy(float) for p in P])
        mean = np.column_stack([d[f"{side}_{p}_mean"].to_numpy(float) for p in P])
        for j in range(sel.shape[1]):
            idx = sel[:, j]
            d[f"{side}_r{j}_act0"] = act[np.arange(len(d)), idx]
            d[f"{side}_r{j}_mean"] = mean[np.arange(len(d)), idx]
    return d


def fit_predict(df: pd.DataFrame, nslots: int):
    is_df = df[df.year.isin(IS_YEARS)].reset_index(drop=True)
    oos_df = df[df.year.isin(OOS_YEARS)].reset_index(drop=True)
    r2 = {}
    for side, opp in (("A", "B"), ("B", "A")):
        feats = [f"{side}_for", f"{opp}_for", f"{side}_agn", f"{opp}_agn", "lg_avg"]
        for j in range(nslots):
            col = f"{side}_r{j}"

            def X(dd):
                return np.column_stack([np.ones(len(dd)), dd[f"{col}_mean"].to_numpy(float)] + [dd[f].to_numpy(float) for f in feats])
            beta, *_ = np.linalg.lstsq(X(is_df), is_df[f"{col}_act0"].to_numpy(float), rcond=None)
            for dd in (is_df, oos_df):
                dd[f"{col}_act"] = dd[f"{col}_act0"].to_numpy(float)
                dd[f"{col}_pred"] = X(dd) @ beta
                dd[f"{col}_resid"] = dd[f"{col}_act"] - dd[f"{col}_pred"]
            v = np.var(oos_df[f"{col}_act"])
            r2[col] = round(float(1.0 - np.var(oos_df[f"{col}_resid"]) / v), 4) if v > 0 else 0.0
    return is_df, oos_df, r2


def legs(is_df, oos_df, regime, nslots):
    L = {}
    for side in ("A", "B"):
        for j in range(nslots):
            for dd in ("O", "U"):
                L[f"{side}_{j}_{dd}"] = calibrate_leg(
                    is_df[f"{side}_r{j}_act"].to_numpy(float), is_df[f"{side}_r{j}_pred"].to_numpy(float),
                    oos_df[f"{side}_r{j}_act"].to_numpy(float), oos_df[f"{side}_r{j}_pred"].to_numpy(float), regime, dd)
    return L


def fav_flags(oos_df):
    aw = oos_df["A_wr"].fillna(0.5).to_numpy()
    bw = oos_df["B_wr"].fillna(0.5).to_numpy()
    af = oos_df["A_for"].to_numpy(float)
    bf = oos_df["B_for"].to_numpy(float)
    return np.where(aw != bw, aw > bw, af >= bf)


def evaluate_block(is_df, oos_df, nslots, rng, prefix, do_pairs=True):
    res = {}
    dates = oos_df["date_str"].to_numpy()
    fav_a = fav_flags(oos_df)
    pairs = build_two_game_pairs(oos_df, np.random.default_rng(SEED + 7))
    i1 = np.array([p[0] for p in pairs], dtype=np.int64)
    i2 = np.array([p[1] for p in pairs], dtype=np.int64)
    d2 = np.array([p[2] for p in pairs])
    trio = list(range(min(3, nslots)))

    for reg in REGIMES:
        L = legs(is_df, oos_df, reg, nslots)
        R = {}
        AO = [L[f"A_{j}_O"] for j in trio]
        BO = [L[f"B_{j}_O"] for j in trio]
        AU = [L[f"A_{j}_U"] for j in trio]
        BU = [L[f"B_{j}_U"] for j in trio]

        def pick(x_legs, y_legs):
            return [np.where(fav_a, x, y) for x, y in zip(x_legs, y_legs)]
        FO = pick(AO, BO)
        DO = pick(BO, AO)
        FU = pick(AU, BU)
        DU = pick(BU, AU)

        ctrl6_O = build_cross_game_ctrl(AO + BO, dates, rng)
        ctrl6_U = build_cross_game_ctrl(AU + BU, dates, rng)
        ctrl6_S = build_cross_game_ctrl(AO + BU, dates, rng)
        ctrl5_O = build_cross_game_ctrl(AO + BO[:2], dates, rng)
        ctrl5_S = build_cross_game_ctrl(AO + BU[:2], dates, rng)
        hr = lambda arrs: [float(np.mean(x)) for x in arrs]
        S = lambda arrs: sum(arrs)

        R[f"{prefix}-LEN-O"] = summarize_slip("1g 3A MORE + 3B MORE", S(AO + BO), dates, PAYOUT_PP_6FLEX, hr(AO + BO), rng, ctrl6_O)
        R[f"{prefix}-LEN-U"] = summarize_slip("1g 3A LESS + 3B LESS", S(AU + BU), dates, PAYOUT_PP_6FLEX, hr(AU + BU), rng, ctrl6_U)
        R[f"{prefix}-SNOW-1"] = summarize_slip("1g 3A MORE + 3B LESS (A = radiant G1)", S(AO + BU), dates, PAYOUT_PP_6FLEX, hr(AO + BU), rng, ctrl6_S)
        R[f"{prefix}-SNOW-B"] = summarize_slip("1g 3B MORE + 3A LESS (B = dire G1)", S(BO + AU), dates, PAYOUT_PP_6FLEX, hr(BO + AU), rng, ctrl6_S)
        R[f"{prefix}-SNOW-FAV"] = summarize_slip("1g 3 FAV MORE + 3 DOG LESS (causal fav)", S(FO + DU), dates, PAYOUT_PP_6FLEX, hr(FO + DU), rng, ctrl6_S)
        R[f"{prefix}-SNOW-DOG"] = summarize_slip("1g 3 DOG MORE + 3 FAV LESS", S(DO + FU), dates, PAYOUT_PP_6FLEX, hr(DO + FU), rng, ctrl6_S)
        R["CTRL-6-OO"] = summarize_slip("cross-game shuffled 6 MORE", ctrl6_O[0], ctrl6_O[1], PAYOUT_PP_6FLEX, hr(AO + BO), rng)
        R["CTRL-6-UU"] = summarize_slip("cross-game shuffled 6 LESS", ctrl6_U[0], ctrl6_U[1], PAYOUT_PP_6FLEX, hr(AU + BU), rng)
        R["CTRL-6-OU"] = summarize_slip("cross-game shuffled 3 MORE + 3 LESS", ctrl6_S[0], ctrl6_S[1], PAYOUT_PP_6FLEX, hr(AO + BU), rng)

        h5s = S(FO + DU[:2])
        h5s_b = S(AO + BU[:2])
        h5f = S(AO + BO[:2])
        h5fu = S(AU + BU[:2])
        R[f"{prefix}-5P-SNOW-FAV_PP"] = summarize_slip("5p 3 FAV MORE + 2 DOG LESS PP5Flex", h5s, dates, PAYOUT_PP_5FLEX, hr(FO + DU[:2]), rng, ctrl5_S)
        R[f"{prefix}-5P-SNOW-FAV_UD"] = summarize_slip("5p 3 FAV MORE + 2 DOG LESS UD5Ins", h5s, dates, PAYOUT_UD_5INS, hr(FO + DU[:2]), rng, ctrl5_S)
        R[f"{prefix}-5P-SNOW-A_PP"] = summarize_slip("5p 3A MORE + 2B LESS PP5Flex", h5s_b, dates, PAYOUT_PP_5FLEX, hr(AO + BU[:2]), rng, ctrl5_S)
        R[f"{prefix}-5P-LEN-O_PP"] = summarize_slip("5p 3A MORE + 2B MORE PP5Flex", h5f, dates, PAYOUT_PP_5FLEX, hr(AO + BO[:2]), rng, ctrl5_O)
        R[f"{prefix}-5P-LEN-O_UD"] = summarize_slip("5p 3A MORE + 2B MORE UD5Ins", h5f, dates, PAYOUT_UD_5INS, hr(AO + BO[:2]), rng, ctrl5_O)
        R[f"{prefix}-5P-LEN-U_PP"] = summarize_slip("5p 3A LESS + 2B LESS PP5Flex", h5fu, dates, PAYOUT_PP_5FLEX, hr(AU + BU[:2]), rng)
        R[f"{prefix}-5P-LEN-U_UD"] = summarize_slip("5p 3A LESS + 2B LESS UD5Ins", h5fu, dates, PAYOUT_UD_5INS, hr(AU + BU[:2]), rng)

        if do_pairs and len(i1):
            h2g_a = S([x[i1] for x in AO]) + S([x[i2] for x in AO])
            h2g_f = S([x[i1] for x in FO]) + S([x[i2] for x in FO])
            h2g_u = S([x[i1] for x in AU]) + S([x[i2] for x in AU])
            R[f"{prefix}-2G-33-TEAMO"] = summarize_slip("2g 3A MORE (e1) + 3A MORE (e2)", h2g_a, d2, PAYOUT_PP_6FLEX, hr(AO + AO), rng, ctrl6_O)
            R[f"{prefix}-2G-33-FAVO"] = summarize_slip("2g 3 FAV MORE (e1) + 3 FAV MORE (e2)", h2g_f, d2, PAYOUT_PP_6FLEX, hr(FO + FO), rng, ctrl6_O)
            R[f"{prefix}-2G-33-TEAMU"] = summarize_slip("2g 3A LESS (e1) + 3A LESS (e2)", h2g_u, d2, PAYOUT_PP_6FLEX, hr(AU + AU), rng, ctrl6_U)
            hyb_snow = AO[0][i1] + AO[1][i1] + BU[0][i1] + BU[1][i1] + AO[0][i2] + BU[0][i2]
            hyb_snow_f = FO[0][i1] + FO[1][i1] + DU[0][i1] + DU[1][i1] + FO[0][i2] + DU[0][i2]
            hyb_len = AO[0][i1] + AO[1][i1] + BO[0][i1] + BO[1][i1] + AO[0][i2] + BO[0][i2]
            hyb_len_u = AU[0][i1] + AU[1][i1] + BU[0][i1] + BU[1][i1] + AU[0][i2] + BU[0][i2]
            R[f"{prefix}-2G-42-HYB-SNOW"] = summarize_slip("2g 2A MORE + 2B LESS (e1) + 1A MORE + 1B LESS (e2)", hyb_snow, d2, PAYOUT_PP_6FLEX, hr(AO[:2] + BU[:2] + [AO[0], BU[0]]), rng, ctrl6_S)
            R[f"{prefix}-2G-42-HYB-SNOW-FAV"] = summarize_slip("2g 2FAV MORE + 2DOG LESS (e1) + 1FAV MORE + 1DOG LESS (e2)", hyb_snow_f, d2, PAYOUT_PP_6FLEX, hr(FO[:2] + DU[:2] + [FO[0], DU[0]]), rng, ctrl6_S)
            R[f"{prefix}-2G-42-HYB-LEN-O"] = summarize_slip("2g 2A MORE + 2B MORE (e1) + 1A MORE + 1B MORE (e2)", hyb_len, d2, PAYOUT_PP_6FLEX, hr(AO[:2] + BO[:2] + [AO[0], BO[0]]), rng, ctrl6_O)
            R[f"{prefix}-2G-42-HYB-LEN-U"] = summarize_slip("2g 2A LESS + 2B LESS (e1) + 1A LESS + 1B LESS (e2)", hyb_len_u, d2, PAYOUT_PP_6FLEX, hr(AU[:2] + BU[:2] + [AU[0], BU[0]]), rng, ctrl6_U)
        res[reg] = R

        if reg in ("oos_exact_485", "cal_disc_50"):
            yr = {}
            for y in sorted(oos_df.year.unique()):
                msk = oos_df.year.to_numpy() == y
                yr[str(y)] = {"n": int(msk.sum())}
                yr[str(y)]["leg_over_hr"] = round(float(np.mean([np.mean(x[msk]) for x in AO + BO])), 4)
                for k, arrs in (("LEN-O", AO + BO), ("LEN-U", AU + BU), ("SNOW-1", AO + BU), ("SNOW-FAV", FO + DU)):
                    yr[str(y)][k] = round(float(np.mean(eval_slip_payouts(S(arrs)[msk], PAYOUT_PP_6FLEX))), 4)
            res[f"yearly_{reg}"] = yr
            res[f"leg_hr_{reg}"] = {"over": round(float(np.mean([np.mean(x) for x in AO + BO])), 4),
                                    "under": round(float(np.mean([np.mean(x) for x in AU + BU])), 4)}
    return res


def correlations(oos_df, nslots, dur_col):
    cols = [f"{s}_r{j}" for s in ("A", "B") for j in range(nslots)]
    res = pd.DataFrame({c: oos_df[f"{c}_resid"].to_numpy(float) for c in cols})
    phi = res.corr().round(4)
    rho = res.corr(method="spearman").round(4)
    out = {"phi_matrix": phi.to_dict(), "rho_matrix": rho.to_dict()}
    k3 = min(3, nslots)
    same = [(f"{s}_r{a}", f"{s}_r{b}") for s in ("A", "B") for a in range(k3) for b in range(a + 1, k3)]
    opp = [(f"A_r{a}", f"B_r{b}") for a in range(k3) for b in range(k3)]
    out["same_team_trio_phi"] = round(float(np.mean([phi.loc[a, b] for a, b in same])), 4)
    out["same_team_trio_rho"] = round(float(np.mean([rho.loc[a, b] for a, b in same])), 4)
    out["opp_team_trio_phi"] = round(float(np.mean([phi.loc[a, b] for a, b in opp])), 4)
    out["opp_team_trio_rho"] = round(float(np.mean([rho.loc[a, b] for a, b in opp])), 4)
    if nslots == 5:
        sup = [(f"{s}_r{a}", f"{s}_r{b}") for s in ("A", "B") for a in (3, 4) for b in range(5) if b != a and not (a == 4 and b == 3)]
        out["same_team_support_pairs_phi"] = round(float(np.mean([phi.loc[a, b] for a, b in sup])), 4)
    ta = sum(res[f"A_r{j}"] for j in range(nslots))
    tb = sum(res[f"B_r{j}"] for j in range(nslots))
    out["teamtotal_resid_A_vs_B"] = {"phi": round(phi_corr(ta, tb), 4), "rho": round(spearman_corr(ta, tb), 4)}
    gl = oos_df[dur_col].to_numpy(float)
    ok = ~np.isnan(gl)
    out["teamtotal_resid_A_vs_duration_rho"] = round(spearman_corr(ta.to_numpy()[ok], gl[ok]), 4)
    out["resid_vs_duration_spearman"] = {c: round(spearman_corr(res[c].to_numpy()[ok], gl[ok]), 4) for c in cols}
    mg = (oos_df["a_game_wins"] - oos_df["b_game_wins"]).to_numpy(float)
    out["resid_vs_win_margin_spearman"] = {c: round(spearman_corr(res[c].to_numpy(), mg), 4) for c in cols}
    out["duration_stats"] = {"mean": round(float(np.nanmean(gl)), 2), "sd": round(float(np.nanstd(gl)), 2),
                             "cv": round(float(np.nanstd(gl) / np.nanmean(gl)), 4)}
    return out


def run_panel(panel, panel_name, dur_col, prefix, rng):
    out = {"panel_rows": int(len(panel)), "stats": {}}
    for stat in STATS:
        df = build_causal(panel, stat)
        s_out = {"causal_diag": df.attrs.get("diag", {}), "n_causal_eligible": int(len(df)), "universes": {}}
        prem = df.tier.isin(["premium", "professional"])
        for uni, sub in (("ALL", df), ("PREM_PRO", df[prem])):
            sub = sub.reset_index(drop=True)
            u = {"trios": {}}
            for trio in TRIOS + ["ALL5"]:
                sd = assign_slots(sub, stat, trio)
                nslots = 5 if trio == "ALL5" else 3
                is_df, oos_df, r2 = fit_predict(sd, nslots)
                t = {"n_is": int(len(is_df)), "n_oos": int(len(oos_df)),
                     "oos_by_year": {str(k): int(v) for k, v in oos_df.year.value_counts().sort_index().items()},
                     "r2_oos": r2, "correlations": correlations(oos_df, nslots, dur_col)}
                if trio != "ALL5":
                    t["results"] = evaluate_block(is_df, oos_df, nslots, rng, prefix)
                else:
                    # all-5 same-direction diagnostic: 5A + 5B = 10 legs (not a DFS product); report joint rates only
                    L = legs(is_df, oos_df, "oos_exact_485", 5)
                    ao = sum(L[f"A_{j}_O"] for j in range(5)) + sum(L[f"B_{j}_O"] for j in range(5))
                    au = sum(L[f"A_{j}_U"] for j in range(5)) + sum(L[f"B_{j}_U"] for j in range(5))
                    t["all5_joint_485"] = {"p_all10_over": float(np.mean(ao == 10)), "p_all10_under": float(np.mean(au == 10)),
                                           "indep_10": 0.485 ** 10}
                u["trios"][trio] = t
                if trio != "ALL5":
                    rr = t["results"]["oos_exact_485"]
                    print(f"[{panel_name}|{stat}|{uni}|{trio}] IS={t['n_is']} OOS={t['n_oos']}", flush=True)
                    for k, v in rr.items():
                        if isinstance(v, dict) and "roi" in v:
                            print(f"   {k:30s} ROI={v['roi']*100:+7.2f}% [{v['ci_lo']*100:+7.2f},{v['ci_hi']*100:+7.2f}] "
                                  f"lift={v['lift']:.2f} beTop={v['be_top']:.2f} beScale={v['be_scale']:.3f} n={v['n_slips']}", flush=True)
            s_out["universes"][uni] = u
        out["stats"][stat] = s_out
    return out


def main():
    rng = np.random.default_rng(SEED)
    series = pd.read_parquet(SERIES_PANEL)
    maps = pd.read_parquet(MAP_PANEL)
    for p in (series, maps):
        p["row_key"] = np.arange(len(p))
        p["leagueid"] = p["leagueid"].astype(int)
    maps["a_game_wins"] = maps["a_won"].astype(int)
    maps["b_game_wins"] = 1 - maps["a_game_wins"]
    summary = {
        "series_rows": int(len(series)),
        "series_by_year": {str(k): int(v) for k, v in series.year.value_counts().sort_index().items()},
        "series_by_tier": {str(k): int(v) for k, v in series.tier.value_counts().items()},
        "map_rows": int(len(maps)),
        "map_by_year": {str(k): int(v) for k, v in maps.year.value_counts().sort_index().items()},
        "map_by_tier": {str(k): int(v) for k, v in maps.tier.value_counts().items()},
    }
    a20 = (series.a_won_g1 + series.a_won_g2) == 2
    b20 = (series.a_won_g1 + series.a_won_g2) == 0
    ka = sum(series[f"A_p{i}_kills"] for i in range(5))
    kb = sum(series[f"B_p{i}_kills"] for i in range(5))
    summary["descriptive_series"] = {
        "share_A_won_both_m12": float(a20.mean()),
        "share_split_m12": float(((series.a_won_g1 + series.a_won_g2) == 1).mean()),
        "mean_m12_team_kills": float(((ka + kb) / 2).mean()),
        "mean_m12_kills_team_that_won_both": float(pd.concat([ka[a20], kb[b20]]).mean()),
        "mean_m12_kills_team_that_lost_both": float(pd.concat([kb[a20], ka[b20]]).mean()),
        "mean_m12_duration_min": float(series.duration_m12_min.mean()),
    }
    summary["descriptive_maps"] = {"mean_duration_min": float(maps.duration_min.mean()),
                                   "mean_team_kills": float((sum(maps[f"A_p{i}_kills"] for i in range(5))).mean())}
    summary["M12"] = run_panel(series, "M12", "duration_m12_min", "DOTA", rng)
    summary["MAP"] = run_panel(maps, "MAP", "duration_min", "DOTA-1M", rng)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=1, default=float))
    print("saved", SUMMARY_JSON)


if __name__ == "__main__":
    main()

