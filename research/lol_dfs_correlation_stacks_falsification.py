#!/usr/bin/env python3
"""
Multi-year causal OOS falsification of pro League of Legends MAPS 1-2 Kills
(plus MAPS 1-2 Creep Score and Assists) DFS pick'em correlation stacks.

Data: Leaguepedia (lol.fandom.com) Cargo tables ScoreboardPlayers / ScoreboardGames /
MatchSchedule, 2021-01 .. 2026-12, league/tier labels from the GPTilt Leaguepedia-derived
tournaments table. Compact panel: data/spl158/lol_m12_series_panel.parquet.

Team A = blue side in Game 1, Team B = red side in Game 1.
Series eligibility: BO3/BO5, Game 1 and Game 2 completed, identical 5 starters per team
(same player in the same role) in Game 1 and Game 2.
Stat: m12 = Game 1 + Game 2 per player (PrizePicks "MAPS 1-2" scoring).

Line construction (zero leakage):
- day-batched causal rolling player m12 mean (last 10 series, >= 3 prior series),
  causal rolling team kills/cs/assists for & against, causal league mean;
- matchup OLS per side x role, fitted on IS only (2024), applied to OOS (2025-09-15 .. 2026-12-27);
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
DATA_DIR = ROOT / "data" / "spl158"
PANEL = DATA_DIR / "lol_m12_series_panel.parquet"
SUMMARY_JSON = DATA_DIR / "results_summary.json"

N_BOOT = 2000
SEED = 15801
IS_YEARS = [2024]
OOS_YEARS = [2025, 2026, 2027]

PAYOUT_PP_6FLEX = {6: 25.0, 5: 2.0, 4: 0.4}
PAYOUT_PP_5FLEX = {5: 10.0, 4: 2.0, 3: 0.4}
PAYOUT_UD_5INS = {5: 10.0, 4: 2.5}

ROLES = ["top", "jng", "mid", "bot", "sup"]
ROLESETS = {
    "CARRY_jng_mid_bot": ["jng", "mid", "bot"],
    "TJM_top_jng_mid": ["top", "jng", "mid"],
    "SUPINC_mid_bot_sup": ["mid", "bot", "sup"],
}
STATS = ["kills", "cs", "assists"]
REGIMES = ["oos_exact_50", "oos_exact_485", "oos_exact_470", "cal_disc_50"]


# ---------------------------------------------------------------- payout helpers (as in e91c264)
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
        m = float(np.mean(rois))
        return m, m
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
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman_corr(a, b):
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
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
        "roi_top_haircut": {f"{hc:.2f}": float(np.mean(eval_slip_payouts(hits, pay_map, top_haircut=hc))) for hc in (0.85, 0.75, 0.65, 0.55)},
        "roi_all_scale": {f"{hc:.2f}": float(np.mean(eval_slip_payouts(hits, pay_map, all_scale=hc))) for hc in (0.85, 0.75, 0.65, 0.55)},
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
        m = len(mask)
        if m < k:
            continue
        perm = rng.permutation(mask)
        sub = np.zeros(m, dtype=np.int32)
        for j in range(k):
            sub += leg_arrays[j][np.roll(perm, -j)].astype(np.int32)
        hits_list.append(sub)
        dates_list.append(np.full(m, dt))
    if not hits_list:
        return np.array([], dtype=np.int32), np.array([], dtype=str)
    return np.concatenate(hits_list), np.concatenate(dates_list)


# ---------------------------------------------------------------- causal features
def build_causal_features(panel: pd.DataFrame, stat: str, window=10, min_prior=3) -> pd.DataFrame:
    p_hist = defaultdict(lambda: deque(maxlen=window))
    t_for = defaultdict(lambda: deque(maxlen=window))
    t_agn = defaultdict(lambda: deque(maxlen=window))
    t_win = defaultdict(lambda: deque(maxlen=20))
    lg = defaultdict(lambda: deque(maxlen=2000))
    rows = []
    diag = defaultdict(int)
    for dt, day in panel.groupby("date_str", sort=True):
        for s in day.itertuples(index=False):
            diag["series"] += 1
            rec = {"match_id": s.match_id}
            ok = True
            lgm = (sum(lg[s.league]) / len(lg[s.league])) if len(lg[s.league]) >= 30 else (
                (sum(lg["_all"]) / len(lg["_all"])) if len(lg["_all"]) >= 30 else np.nan)
            for side, tm, opp in (("A", s.team_a, s.team_b), ("B", s.team_b, s.team_a)):
                for r in ROLES:
                    pl = getattr(s, f"{side}_{r}_player")
                    h = p_hist[pl]
                    if len(h) < min_prior:
                        ok = False
                    rec[f"{side}_{r}_mean"] = float(np.mean(h)) if len(h) else np.nan
                rec[f"{side}_for"] = float(np.mean(t_for[tm])) if len(t_for[tm]) >= 3 else np.nan
                rec[f"{side}_agn"] = float(np.mean(t_agn[tm])) if len(t_agn[tm]) >= 3 else np.nan
                rec[f"{side}_wr"] = float(np.mean(t_win[tm])) if len(t_win[tm]) >= 3 else np.nan
            if not ok:
                diag["insufficient_player_history"] += 1
            else:
                rec["lg_avg"] = lgm
                rows.append(rec)
        # update after the whole day (day-batched: no same-day leakage)
        for s in day.itertuples(index=False):
            for side, tm, oside in (("A", s.team_a, "B"), ("B", s.team_b, "A")):
                tot = 0.0
                for r in ROLES:
                    v = float(getattr(s, f"{side}_{r}_{stat}"))
                    p_hist[getattr(s, f"{side}_{r}_player")] .append(v)
                    lg[s.league].append(v)
                    lg["_all"].append(v)
                    tot += v
                otot = sum(float(getattr(s, f"{oside}_{r}_{stat}")) for r in ROLES)
                t_for[tm].append(tot)
                t_agn[tm].append(otot)
            a_won = (s.a_game_wins > s.b_game_wins)
            b_won = (s.b_game_wins > s.a_game_wins)
            if a_won or b_won:
                t_win[s.team_a].append(1.0 if a_won else 0.0)
                t_win[s.team_b].append(1.0 if b_won else 0.0)
    feat = pd.DataFrame(rows)
    out = panel.merge(feat, on="match_id", how="inner")
    # fill missing team features with league avg x 5 (causal)
    for c in ["A_for", "A_agn", "B_for", "B_agn"]:
        out[c] = out[c].fillna(out["lg_avg"] * 5.0)
    out["lg_avg"] = out["lg_avg"].fillna(out["lg_avg"].median())
    for side in ("A", "B"):
        for r in ROLES:
            out[f"{side}_{r}_mean"] = out[f"{side}_{r}_mean"].fillna(out["lg_avg"])
    out.attrs["diag"] = dict(diag)
    return out


def fit_predict(df: pd.DataFrame, stat: str):
    is_df = df[df.year.isin(IS_YEARS)].reset_index(drop=True)
    oos_df = df[df.year.isin(OOS_YEARS)].reset_index(drop=True)
    r2 = {}
    for side, opp in (("A", "B"), ("B", "A")):
        feats = [f"{side}_for", f"{opp}_for", f"{side}_agn", f"{opp}_agn", "lg_avg"]
        for r in ROLES:
            col = f"{side}_{r}"
            def X(d):
                return np.column_stack([np.ones(len(d)), d[f"{col}_mean"].to_numpy(float)] + [d[f].to_numpy(float) for f in feats])
            beta, *_ = np.linalg.lstsq(X(is_df), is_df[f"{col}_{stat}"].to_numpy(float), rcond=None)
            for d in (is_df, oos_df):
                d[f"{col}_act"] = d[f"{col}_{stat}"].to_numpy(float)
                d[f"{col}_pred"] = X(d) @ beta
                d[f"{col}_resid"] = d[f"{col}_act"] - d[f"{col}_pred"]
            r2[col] = round(float(1.0 - np.var(oos_df[f"{col}_resid"]) / np.var(oos_df[f"{col}_act"])), 4)
    return is_df, oos_df, r2


def legs(is_df, oos_df, regime, roles):
    L = {}
    for side in ("A", "B"):
        for r in roles:
            for d in ("O", "U"):
                L[f"{side}_{r}_{d}"] = calibrate_leg(
                    is_df[f"{side}_{r}_act"].to_numpy(float), is_df[f"{side}_{r}_pred"].to_numpy(float),
                    oos_df[f"{side}_{r}_act"].to_numpy(float), oos_df[f"{side}_{r}_pred"].to_numpy(float), regime, d)
    return L


def fav_flags(is_df, oos_df):
    """Causal favourite: higher causal rolling series win rate; ties -> higher causal team kills-for (kills model)."""
    def f(d):
        aw, bw = d["A_wr"].fillna(0.5).to_numpy(), d["B_wr"].fillna(0.5).to_numpy()
        af, bf = d["A_for"].to_numpy(float), d["B_for"].to_numpy(float)
        fav_a = np.where(aw != bw, aw > bw, af >= bf)
        return fav_a
    return f(oos_df)


def orient(L, roles, fav_a, mode):
    """Return (F, D): F = list of leg arrays for the 'MORE side' team, D = for the other team, per orientation."""
    pass


def evaluate_block(is_df, oos_df, stat, roleset_name, roles, rng, do_pairs=True):
    res = {}
    dates = oos_df["date_str"].to_numpy()
    fav_a = fav_flags(is_df, oos_df)
    pairs = build_two_game_pairs(oos_df, np.random.default_rng(SEED + 7))
    i1 = np.array([p[0] for p in pairs], dtype=np.int64)
    i2 = np.array([p[1] for p in pairs], dtype=np.int64)
    d2 = np.array([p[2] for p in pairs])

    for reg in REGIMES:
        L = legs(is_df, oos_df, reg, roles)
        R = {}
        AO = [L[f"A_{r}_O"] for r in roles]
        BO = [L[f"B_{r}_O"] for r in roles]
        AU = [L[f"A_{r}_U"] for r in roles]
        BU = [L[f"B_{r}_U"] for r in roles]
        # favourite orientation
        def pick(fav_side_legs, dog_side_legs, i=None):
            fa = fav_a if i is None else fav_a[i]
            return [np.where(fa, x, y) for x, y in zip(fav_side_legs, dog_side_legs)]
        FO = pick(AO, BO)          # favourite MORE
        DO = pick(BO, AO)          # underdog MORE
        FU = pick(AU, BU)          # favourite LESS
        DU = pick(BU, AU)          # underdog LESS

        ctrl6_O = build_cross_game_ctrl(AO + BO, dates, rng)
        ctrl6_U = build_cross_game_ctrl(AU + BU, dates, rng)
        ctrl6_S = build_cross_game_ctrl(AO + BU, dates, rng)
        ctrl5_O = build_cross_game_ctrl(AO + BO[:2], dates, rng)
        ctrl5_S = build_cross_game_ctrl(AO + BU[:2], dates, rng)

        hr = lambda arrs: [float(np.mean(x)) for x in arrs]
        S = lambda arrs: sum(arrs)

        R["LOL-SNOW-1"] = summarize_slip("1g 3A MORE + 3B LESS (A=blue G1)", S(AO + BU), dates, PAYOUT_PP_6FLEX, hr(AO + BU), rng, ctrl6_S)
        R["LOL-SNOW-AwayO"] = summarize_slip("1g 3B MORE + 3A LESS (B=red G1)", S(BO + AU), dates, PAYOUT_PP_6FLEX, hr(BO + AU), rng, ctrl6_S)
        R["LOL-SNOW-FAV"] = summarize_slip("1g 3 FAV MORE + 3 DOG LESS (causal fav)", S(FO + DU), dates, PAYOUT_PP_6FLEX, hr(FO + DU), rng, ctrl6_S)
        R["LOL-SNOW-DOG"] = summarize_slip("1g 3 DOG MORE + 3 FAV LESS", S(DO + FU), dates, PAYOUT_PP_6FLEX, hr(DO + FU), rng, ctrl6_S)
        R["LOL-FIESTA-O"] = summarize_slip("1g 3A MORE + 3B MORE", S(AO + BO), dates, PAYOUT_PP_6FLEX, hr(AO + BO), rng, ctrl6_O)
        R["LOL-FIESTA-U"] = summarize_slip("1g 3A LESS + 3B LESS", S(AU + BU), dates, PAYOUT_PP_6FLEX, hr(AU + BU), rng, ctrl6_U)
        R["CTRL-6-OO"] = summarize_slip("cross-game shuffled 6 MORE", ctrl6_O[0], ctrl6_O[1], PAYOUT_PP_6FLEX, hr(AO + BO), rng)
        R["CTRL-6-UU"] = summarize_slip("cross-game shuffled 6 LESS", ctrl6_U[0], ctrl6_U[1], PAYOUT_PP_6FLEX, hr(AU + BU), rng)
        R["CTRL-6-OU"] = summarize_slip("cross-game shuffled 3 MORE + 3 LESS", ctrl6_S[0], ctrl6_S[1], PAYOUT_PP_6FLEX, hr(AO + BU), rng)

        # 5-pick
        h5s = S(FO + DU[:2])
        h5s_b = S(AO + BU[:2])
        h5f = S(AO + BO[:2])
        h5fu = S(AU + BU[:2])
        R["LOL-5P-SNOW-FAV_PP"] = summarize_slip("5p 3 FAV MORE + 2 DOG LESS PP5Flex", h5s, dates, PAYOUT_PP_5FLEX, hr(FO + DU[:2]), rng, ctrl5_S)
        R["LOL-5P-SNOW-FAV_UD"] = summarize_slip("5p 3 FAV MORE + 2 DOG LESS UD5Ins", h5s, dates, PAYOUT_UD_5INS, hr(FO + DU[:2]), rng, ctrl5_S)
        R["LOL-5P-SNOW-BLUE_PP"] = summarize_slip("5p 3A MORE + 2B LESS PP5Flex", h5s_b, dates, PAYOUT_PP_5FLEX, hr(AO + BU[:2]), rng, ctrl5_S)
        R["LOL-5P-SNOW-BLUE_UD"] = summarize_slip("5p 3A MORE + 2B LESS UD5Ins", h5s_b, dates, PAYOUT_UD_5INS, hr(AO + BU[:2]), rng, ctrl5_S)
        R["LOL-5P-FIESTA-O_PP"] = summarize_slip("5p 3A MORE + 2B MORE PP5Flex", h5f, dates, PAYOUT_PP_5FLEX, hr(AO + BO[:2]), rng, ctrl5_O)
        R["LOL-5P-FIESTA-O_UD"] = summarize_slip("5p 3A MORE + 2B MORE UD5Ins", h5f, dates, PAYOUT_UD_5INS, hr(AO + BO[:2]), rng, ctrl5_O)
        R["LOL-5P-FIESTA-U_PP"] = summarize_slip("5p 3A LESS + 2B LESS PP5Flex", h5fu, dates, PAYOUT_PP_5FLEX, hr(AU + BU[:2]), rng)
        R["LOL-5P-FIESTA-U_UD"] = summarize_slip("5p 3A LESS + 2B LESS UD5Ins", h5fu, dates, PAYOUT_UD_5INS, hr(AU + BU[:2]), rng)

        if do_pairs and len(i1):
            # same-team 3 MORE + 3 MORE across two series (team A in both; also favourite in both)
            h2g_a = S([x[i1] for x in AO]) + S([x[i2] for x in AO])
            FO1 = [x[i1] for x in FO]
            FO2 = [x[i2] for x in FO]
            h2g_f = S(FO1) + S(FO2)
            R["LOL-2G-33-TEAMO"] = summarize_slip("2g 3A MORE (s1) + 3A MORE (s2)", h2g_a, d2, PAYOUT_PP_6FLEX, hr(AO + AO), rng, ctrl6_O)
            R["LOL-2G-33-FAVO"] = summarize_slip("2g 3 FAV MORE (s1) + 3 FAV MORE (s2)", h2g_f, d2, PAYOUT_PP_6FLEX, hr(FO + FO), rng, ctrl6_O)
            h2g_u = S([x[i1] for x in AU]) + S([x[i2] for x in AU])
            R["LOL-2G-33-TEAMU"] = summarize_slip("2g 3A LESS (s1) + 3A LESS (s2)", h2g_u, d2, PAYOUT_PP_6FLEX, hr(AU + AU), rng, ctrl6_U)
            # 2g 4+2 hybrids
            hyb_snow = AO[0][i1] + AO[1][i1] + BU[0][i1] + BU[1][i1] + AO[0][i2] + BU[0][i2]
            hyb_snow_f = FO[0][i1] + FO[1][i1] + DU[0][i1] + DU[1][i1] + FO[0][i2] + DU[0][i2]
            hyb_snow_31 = AO[0][i1] + AO[1][i1] + AO[2][i1] + BU[0][i1] + AO[0][i2] + BU[0][i2]
            hyb_fiesta = AO[0][i1] + AO[1][i1] + BO[0][i1] + BO[1][i1] + AO[0][i2] + BO[0][i2]
            hyb_fiesta_u = AU[0][i1] + AU[1][i1] + BU[0][i1] + BU[1][i1] + AU[0][i2] + BU[0][i2]
            R["LOL-2G-42-HYB-SNOW"] = summarize_slip("2g 2A MORE + 2B LESS (s1) + 1A MORE + 1B LESS (s2)", hyb_snow, d2, PAYOUT_PP_6FLEX, hr(AO[:2] + BU[:2] + [AO[0], BU[0]]), rng, ctrl6_S)
            R["LOL-2G-42-HYB-SNOW-FAV"] = summarize_slip("2g 2FAV MORE + 2DOG LESS (s1) + 1FAV MORE + 1DOG LESS (s2)", hyb_snow_f, d2, PAYOUT_PP_6FLEX, hr(FO[:2] + DU[:2] + [FO[0], DU[0]]), rng, ctrl6_S)
            R["LOL-2G-42-HYB-SNOW-31"] = summarize_slip("2g 3A MORE + 1B LESS (s1) + 1A MORE + 1B LESS (s2)", hyb_snow_31, d2, PAYOUT_PP_6FLEX, hr(AO + [BU[0], AO[0], BU[0]]), rng, ctrl6_S)
            R["LOL-2G-42-HYB-FIESTA-O"] = summarize_slip("2g 2A MORE + 2B MORE (s1) + 1A MORE + 1B MORE (s2)", hyb_fiesta, d2, PAYOUT_PP_6FLEX, hr(AO[:2] + BO[:2] + [AO[0], BO[0]]), rng, ctrl6_O)
            R["LOL-2G-42-HYB-FIESTA-U"] = summarize_slip("2g 2A LESS + 2B LESS (s1) + 1A LESS + 1B LESS (s2)", hyb_fiesta_u, d2, PAYOUT_PP_6FLEX, hr(AU[:2] + BU[:2] + [AU[0], BU[0]]), rng, ctrl6_U)
        res[reg] = R

        if reg == "oos_exact_485":
            yr = {}
            for y in sorted(oos_df.year.unique()):
                m = oos_df.year.to_numpy() == y
                yr[str(y)] = {"n": int(m.sum())}
                for k in ("LOL-SNOW-1", "LOL-SNOW-FAV", "LOL-FIESTA-O", "LOL-FIESTA-U"):
                    pass
                yr[str(y)]["LOL-SNOW-1"] = round(float(np.mean(eval_slip_payouts(S(AO + BU)[m], PAYOUT_PP_6FLEX))), 4)
                yr[str(y)]["LOL-SNOW-FAV"] = round(float(np.mean(eval_slip_payouts(S(FO + DU)[m], PAYOUT_PP_6FLEX))), 4)
                yr[str(y)]["LOL-FIESTA-O"] = round(float(np.mean(eval_slip_payouts(S(AO + BO)[m], PAYOUT_PP_6FLEX))), 4)
                yr[str(y)]["LOL-FIESTA-U"] = round(float(np.mean(eval_slip_payouts(S(AU + BU)[m], PAYOUT_PP_6FLEX))), 4)
            res["yearly_485"] = yr
    return res


def correlations(oos_df, stat):
    cols = [f"{s}_{r}" for s in ("A", "B") for r in ROLES]
    res = pd.DataFrame({c: oos_df[f"{c}_resid"].to_numpy(float) for c in cols})
    phi = res.corr().round(4)
    rho = res.corr(method="spearman").round(4)
    def avg(pairs):
        return round(float(np.mean([phi.loc[a, b] for a, b in pairs])), 4), round(float(np.mean([rho.loc[a, b] for a, b in pairs])), 4)
    carry = ["jng", "mid", "bot"]
    same_carry = [(f"{s}_{a}", f"{s}_{b}") for s in ("A", "B") for i, a in enumerate(carry) for b in carry[i + 1:]]
    opp_carry = [(f"A_{a}", f"B_{b}") for a in carry for b in carry]
    opp_mirror = [(f"A_{a}", f"B_{a}") for a in ROLES]
    same_all = [(f"{s}_{a}", f"{s}_{b}") for s in ("A", "B") for i, a in enumerate(ROLES) for b in ROLES[i + 1:]]
    sup_carry = [(f"{s}_sup", f"{s}_{b}") for s in ("A", "B") for b in carry]
    out = {}
    for name, prs in (("same_team_carry", same_carry), ("opp_team_carry", opp_carry), ("opp_team_same_role", opp_mirror),
                      ("same_team_all5", same_all), ("same_team_sup_carry", sup_carry)):
        p, r = avg(prs)
        out[name] = {"phi": p, "rho": r}
    gl = oos_df["m12_gamelength_min"].to_numpy(float)
    mg = oos_df["series_win_margin"].to_numpy(float)
    a_m12 = (oos_df["a_won_g1"] + oos_df["a_won_g2"]).to_numpy(float) - ((1 - oos_df["a_won_g1"]) + (1 - oos_df["a_won_g2"])).to_numpy(float)
    ok = ~np.isnan(gl)
    out["resid_vs_m12_gamelength_spearman"] = {c: round(spearman_corr(res[c].to_numpy()[ok], gl[ok]), 4) for c in cols}
    out["resid_vs_series_win_margin_spearman"] = {c: round(spearman_corr(res[c].to_numpy(), mg), 4) for c in cols}
    out["resid_vs_m12_game_margin_spearman"] = {c: round(spearman_corr(res[c].to_numpy(), a_m12), 4) for c in cols}
    # team total residual correlations
    ta = sum(res[f"A_{r}"] for r in ROLES)
    tb = sum(res[f"B_{r}"] for r in ROLES)
    out["teamtotal_resid_A_vs_B"] = {"phi": round(phi_corr(ta, tb), 4), "rho": round(spearman_corr(ta, tb), 4)}
    out["teamtotal_resid_A_vs_gamelength_rho"] = round(spearman_corr(ta.to_numpy()[ok], gl[ok]), 4)
    out["gamelength_stats"] = {"mean": round(float(np.nanmean(gl)), 2), "sd": round(float(np.nanstd(gl)), 2),
                               "cv": round(float(np.nanstd(gl) / np.nanmean(gl)), 4)}
    # raw (non-residual) player stat vs game length
    out["raw_player_stat_vs_gamelength_rho"] = {
        c: round(spearman_corr(oos_df[f"{c}_{stat}"].to_numpy(float)[ok], gl[ok]), 4) for c in cols}
    return out, {"phi": phi.to_dict(), "rho": rho.to_dict()}


def run_stat(panel, stat, rng):
    df = build_causal_features(panel, stat)
    diag = df.attrs.get("diag", {})
    out = {"causal_diag": diag, "n_causal_eligible": int(len(df)), "universes": {}}
    for uni, sub in (("ALL", df), ("TIER1", df[df.tier1 == 1])):
        sub = sub.reset_index(drop=True)
        is_df, oos_df, r2 = fit_predict(sub, stat)
        u = {"n_is": int(len(is_df)), "n_oos": int(len(oos_df)),
             "oos_by_year": {str(k): int(v) for k, v in oos_df.year.value_counts().sort_index().items()},
             "r2_oos": r2, "rolesets": {}}
        corr, mats = correlations(oos_df, stat)
        u["correlations"] = corr
        u["matrices"] = mats
        rsets = ROLESETS if stat == "kills" else {"CARRY_jng_mid_bot": ROLES_CARRY}
        for rname, roles in rsets.items():
            u["rolesets"][rname] = evaluate_block(is_df, oos_df, stat, rname, roles, rng)
        out["universes"][uni] = u
        print(f"[{stat}] {uni}: IS={len(is_df)} OOS={len(oos_df)}", flush=True)
        for rname, rr in u["rolesets"].items():
            for k, v in rr["oos_exact_485"].items():
                print(f"   {rname:20s} {k:26s} ROI={v['roi']*100:+7.2f}% [{v['ci_lo']*100:+7.2f},{v['ci_hi']*100:+7.2f}] "
                      f"lift={v['lift']:.2f} beTop={v['be_top']:.2f} beScale={v['be_scale']:.3f} n={v['n_slips']}", flush=True)
    return out


ROLES_CARRY = ["jng", "mid", "bot"]


def main():
    rng = np.random.default_rng(SEED)
    panel = pd.read_parquet(PANEL)
    panel["dt"] = pd.to_datetime(panel["dt"])
    panel = panel.sort_values(["dt", "match_id"]).reset_index(drop=True)
    # player ids as strings
    summary = {"panel_rows": int(len(panel)), "by_year": {str(k): int(v) for k, v in panel.year.value_counts().sort_index().items()},
               "tier1_by_year": {str(k): int(v) for k, v in panel[panel.tier1 == 1].year.value_counts().sort_index().items()},
               "stats": {}}
    # descriptive: kills of winner vs loser in maps 1-2
    a20 = (panel.a_won_g1 + panel.a_won_g2) == 2
    b20 = (panel.a_won_g1 + panel.a_won_g2) == 0
    summary["descriptive"] = {
        "share_A_won_both_m12": float(a20.mean()),
        "share_split_m12": float(((panel.a_won_g1 + panel.a_won_g2) == 1).mean()),
        "mean_m12_team_kills": float(((panel.m12_kills_a + panel.m12_kills_b) / 2).mean()),
        "mean_m12_kills_team_that_won_both": float(pd.concat([panel.m12_kills_a[a20], panel.m12_kills_b[b20]]).mean()),
        "mean_m12_kills_team_that_lost_both": float(pd.concat([panel.m12_kills_b[a20], panel.m12_kills_a[b20]]).mean()),
        "mean_m12_gamelength_min": float(panel.m12_gamelength_min.mean()),
    }
    for stat in STATS:
        summary["stats"][stat] = run_stat(panel, stat, rng)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=1, default=float))
    print("saved", SUMMARY_JSON)


if __name__ == "__main__":
    main()
