#!/usr/bin/env python3
"""
Multi-season offline falsification of NBA and NHL same-game DFS pick'em
correlation stacks (PrizePicks & Underdog Flex/Power payout tables).

$0 live capital, $0 paid APIs, $0 BigQuery. Reads compact box-score parquets
in data/spl149/ (NHL 2022-23..2026-27 YTD; NBA 2022-23..2026-27 YTD) and
writes JSON summary to data/spl149/results.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path("data/spl149")
REF_NHL_GAMES = Path("data/spl109/nhl_games.parquet")
SEED = 20261228
N_BOOT = 2000

# Payout tables: {k_hits: multiplier}
PAYOUTS = {
    "PP_6_Flex": {6: 25.0, 5: 2.0, 4: 0.4},
    "PP_5_Flex": {5: 10.0, 4: 2.0, 3: 0.4},
    "UD_5_Ins":  {5: 10.0, 4: 2.5},
    "PP_4_Pow":  {4: 10.0},
    "PP_4_Flex": {4: 6.0, 3: 1.5},
    "PP_3_Pow":  {3: 6.0},
    "PP_3_Flex": {3: 3.0, 2: 1.0},
}


def eval_payout(hits: np.ndarray, table: Dict[int, float]) -> np.ndarray:
    out = np.zeros(len(hits), dtype=np.float64)
    for k, mult in table.items():
        out[hits == k] = mult
    return out


def eval_payout_top_haircut(hits: np.ndarray, table: Dict[int, float], top_mult_factor: float) -> np.ndarray:
    top_k = max(table.keys())
    adj = {k: (v * top_mult_factor if k == top_k else v) for k, v in table.items()}
    return eval_payout(hits, adj)


def indep_roi(p: float, n_legs: int, table: Dict[int, float]) -> float:
    ev = 0.0
    for k, mult in table.items():
        pk = math.comb(n_legs, k) * (p ** k) * ((1.0 - p) ** (n_legs - k))
        ev += pk * mult
    return ev - 1.0


def breakeven_metrics(hits: np.ndarray, table: Dict[int, float]) -> Tuple[float, float]:
    """Return (breakeven_top_rung, breakeven_all_rung_scale)."""
    top_k = max(table.keys())
    p_top = float(np.mean(hits == top_k))
    lower_ev = sum(float(np.mean(hits == k)) * v for k, v in table.items() if k != top_k)
    full_ev = float(np.mean(eval_payout(hits, table)))
    be_top = (1.0 - lower_ev) / p_top if p_top > 0 else float("inf")
    be_scale = (1.0 / full_ev) if full_ev > 0 else float("inf")
    return be_top, be_scale


def date_cluster_boot_ci(
    dates: np.ndarray, vals: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT
) -> Tuple[float, float, float]:
    """Mean and 95% CI clustered by game date."""
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    uniq, inv = np.unique(dates, return_inverse=True)
    n_cl = len(uniq)
    sums = np.bincount(inv, weights=vals, minlength=n_cl)
    cnts = np.bincount(inv, minlength=n_cl).astype(np.float64)
    mean = float(sums.sum() / cnts.sum())
    if n_cl < 2:
        return mean, float("nan"), float("nan")
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boot_means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def date_cluster_diff_ci(
    dates_a: np.ndarray, vals_a: np.ndarray,
    dates_b: np.ndarray, vals_b: np.ndarray,
    rng: np.random.Generator, n_boot: int = N_BOOT
) -> Tuple[float, float, float]:
    """Date-clustered bootstrap 95% CI for mean(A) - mean(B) aligned by date."""
    all_dates = np.union1d(dates_a, dates_b)
    n_cl = len(all_dates)
    if n_cl < 2:
        return float("nan"), float("nan"), float("nan")
    idx_a = np.searchsorted(all_dates, dates_a)
    idx_b = np.searchsorted(all_dates, dates_b)
    sum_a = np.bincount(idx_a, weights=vals_a, minlength=n_cl)
    cnt_a = np.bincount(idx_a, minlength=n_cl).astype(np.float64)
    sum_b = np.bincount(idx_b, weights=vals_b, minlength=n_cl)
    cnt_b = np.bincount(idx_b, minlength=n_cl).astype(np.float64)
    diff_pt = float(sum_a.sum() / cnt_a.sum() - sum_b.sum() / cnt_b.sum())
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    ma = sum_a[idx].sum(axis=1) / np.maximum(cnt_a[idx].sum(axis=1), 1.0)
    mb = sum_b[idx].sum(axis=1) / np.maximum(cnt_b[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(ma - mb, [2.5, 97.5])
    return diff_pt, float(lo), float(hi)


# ---------------------------------------------------------------------------
# Causal rolling stats & calibration helpers
# ---------------------------------------------------------------------------
def add_causal_rolling(df: pd.DataFrame, pid_col: str, date_col: str, gid_col: str, stat_cols: List[str], window: int = 15, min_prior: int = 5) -> pd.DataFrame:
    df = df.sort_values([pid_col, date_col, gid_col]).reset_index(drop=True)
    g = df.groupby(pid_col, sort=False)
    df["prior_n"] = g.cumcount()
    for c in stat_cols:
        s = g[c].shift(1)
        df[f"{c}_rmean"] = s.groupby(df[pid_col], sort=False).rolling(window, min_periods=min_prior).mean().reset_index(level=0, drop=True)
        df[f"{c}_rmed"] = s.groupby(df[pid_col], sort=False).rolling(window, min_periods=min_prior).median().reset_index(level=0, drop=True)
    return df


def calibrate_leg_regimes(
    df: pd.DataFrame,
    is_mask: np.ndarray,
    actual_col: str,
    rmean_col: str,
    rmed_col: str,
    direction: str,
    is_low_count: bool,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """
    Build 4 strictly causal hit-indicator arrays (0/1, NaN where invalid):
      - raw_causal: realistic .5 line from prior-15 median (or 0.5/1.5 for low-count NHL pts/ast)
      - cal_disc_50: IS-calibrated discrete .5 line with IS hit rate <= 50.0%
      - exact_50: IS-calibrated exact 50.0% marginal quantile + boundary tie-breaker on residual
      - exact_485: IS-calibrated exact 48.5% marginal quantile + boundary tie-breaker on residual
    """
    act = df[actual_col].to_numpy(dtype=np.float64)
    rm = df[rmean_col].to_numpy(dtype=np.float64)
    rmed = df[rmed_col].to_numpy(dtype=np.float64)
    valid = np.isfinite(act) & np.isfinite(rm) & np.isfinite(rmed)

    # 1. Raw causal .5 line
    if is_low_count:
        raw_line = np.where(rm < 1.0, 0.5, 1.5)
    else:
        raw_line = np.floor(rmed) + 0.5
    if direction == "O":
        hit_raw = np.where(valid, (act > raw_line).astype(np.float64), np.nan)
    else:
        hit_raw = np.where(valid, (act < raw_line).astype(np.float64), np.nan)

    # 2. IS-calibrated discrete .5 line (delta chosen on IS only so IS hit rate <= 0.50)
    is_v = is_mask & valid
    best_delta = 0.0
    best_hr = -1.0
    for delta in np.linspace(-2.5, 2.5, 201):
        line_cand = np.floor(rm + delta) + 0.5
        line_cand = np.maximum(line_cand, 0.5)
        h_is = (act[is_v] > line_cand[is_v]) if direction == "O" else (act[is_v] < line_cand[is_v])
        hr = float(np.mean(h_is))
        if hr <= 0.5005 and hr > best_hr:
            best_hr = hr
            best_delta = float(delta)
    if best_hr < 0:
        # fallback: pick delta minimizing |hr - 0.50| among those <= 0.50 or lowest hr
        hrs = []
        for delta in np.linspace(-3.0, 3.0, 241):
            lc = np.maximum(np.floor(rm + delta) + 0.5, 0.5)
            h_is = (act[is_v] > lc[is_v]) if direction == "O" else (act[is_v] < lc[is_v])
            hrs.append((float(np.mean(h_is)), float(delta)))
        best_delta = min(hrs, key=lambda x: x[0])[1]
    cal_line = np.maximum(np.floor(rm + best_delta) + 0.5, 0.5)
    hit_disc = np.where(valid, ((act > cal_line) if direction == "O" else (act < cal_line)).astype(np.float64), np.nan)

    # 3 & 4. Exact-marginal 50.0% and 48.5% via IS residual quantile + boundary tie-breaker
    resid = (act - rm) if direction == "O" else (rm - act)
    resid_is = resid[is_v]
    u_tie = rng.random(len(df))

    def exact_target(target_p: float) -> np.ndarray:
        q = float(np.quantile(resid_is, 1.0 - target_p))
        gt_is = float(np.mean(resid_is > q))
        eq_is = float(np.mean(resid_is == q))
        p_tie = (target_p - gt_is) / eq_is if eq_is > 1e-12 else 0.0
        p_tie = float(np.clip(p_tie, 0.0, 1.0))
        h = (resid > q) | ((resid == q) & (u_tie < p_tie))
        return np.where(valid, h.astype(np.float64), np.nan)

    return {
        "raw_causal": hit_raw,
        "cal_disc_50": hit_disc,
        "exact_50": exact_target(0.500),
        "exact_485": exact_target(0.485),
    }


# ---------------------------------------------------------------------------
# Build NHL team-game panel
# ---------------------------------------------------------------------------
def build_nhl_panel() -> pd.DataFrame:
    sk = pd.read_parquet(DATA_DIR / "nhl_skaters.parquet")
    gl = pd.read_parquet(DATA_DIR / "nhl_goalies.parquet")
    ref = pd.read_parquet(REF_NHL_GAMES)
    ref = ref[ref["season"].isin([2022, 2023, 2024, 2025, 2026])][
        ["gid", "h_starter_sv", "h_starter_sa", "a_starter_sv", "a_starter_sa"]
    ].copy()

    # Reconcile official starting goalie (100% match to official NHL starter, zero pull-survivorship bias)
    gl = gl.merge(ref, on="gid", how="left")
    gl["ref_sv"] = np.where(gl["is_home"] == 1, gl["h_starter_sv"], gl["a_starter_sv"])
    gl["ref_sa"] = np.where(gl["is_home"] == 1, gl["h_starter_sa"], gl["a_starter_sa"])
    gl["match_ref"] = ((gl["saves"] == gl["ref_sv"]) & (gl["shots_against"] == gl["ref_sa"])).astype(int)
    # Sort so official starter match comes first, then ESPN starter flag, then pid
    gl = gl.sort_values(["gid", "team", "match_ref", "starter"], ascending=[True, True, False, False])
    starters = gl.drop_duplicates(["gid", "team"], keep="first").copy()
    # Use official ref_sv where available so there's zero ESPN discrepancy
    starters["saves"] = np.where(starters["ref_sv"].notna(), starters["ref_sv"], starters["saves"]).astype("float64")

    starters = add_causal_rolling(starters, "pid", "gd", "gid", ["saves"], window=15, min_prior=5)
    sk = add_causal_rolling(sk, "pid", "gd", "gid", ["sog", "points", "assists"], window=15, min_prior=5)

    # Assign causal skater roles per (gid, team)
    sk_valid = sk[sk["prior_n"] >= 5].copy()
    # Pre-sort for fast top-k selection
    sog_sorted = sk_valid.sort_values(["gid", "team", "sog_rmean", "toi_sec"], ascending=[True, True, False, False])
    sog_sorted["sog_rank"] = sog_sorted.groupby(["gid", "team"], sort=False).cumcount() + 1

    rows_by_gt: Dict[Tuple[int, str], dict] = {}
    for _, r in starters[["gid", "season", "gd", "team", "opp", "is_home", "pid", "saves", "saves_rmean", "saves_rmed", "prior_n"]].iterrows():
        key = (int(r["gid"]), str(r["team"]))
        rows_by_gt[key] = {
            "gid": int(r["gid"]),
            "season": int(r["season"]),
            "gd": str(r["gd"]),
            "team": str(r["team"]),
            "opp": str(r["opp"]),
            "is_home": int(r["is_home"]),
            "G_pid": int(r["pid"]),
            "G_saves": float(r["saves"]) if r["prior_n"] >= 5 else np.nan,
            "G_saves_rmean": float(r["saves_rmean"]) if r["prior_n"] >= 5 else np.nan,
            "G_saves_rmed": float(r["saves_rmed"]) if r["prior_n"] >= 5 else np.nan,
        }

    # Top 3 SOG skaters
    for rank in (1, 2, 3):
        sub = sog_sorted[sog_sorted["sog_rank"] == rank]
        for _, r in sub[["gid", "team", "pid", "sog", "sog_rmean", "sog_rmed"]].iterrows():
            key = (int(r["gid"]), str(r["team"]))
            if key in rows_by_gt:
                d = rows_by_gt[key]
                d[f"SOG{rank}_pid"] = int(r["pid"])
                d[f"SOG{rank}_sog"] = float(r["sog"])
                d[f"SOG{rank}_sog_rmean"] = float(r["sog_rmean"])
                d[f"SOG{rank}_sog_rmed"] = float(r["sog_rmed"])

    # Top C1 (points), W1 (points, pos in LW/RW), D1 (points & assists, pos == D)
    for role, pos_set, stat_rank in [
        ("C1", {"C"}, "points_rmean"),
        ("W1", {"LW", "RW"}, "points_rmean"),
        ("D1", {"D"}, "points_rmean"),
    ]:
        sub = sk_valid[sk_valid["pos"].isin(pos_set)].sort_values(
            ["gid", "team", stat_rank, "sog_rmean"], ascending=[True, True, False, False]
        ).drop_duplicates(["gid", "team"], keep="first")
        for _, r in sub[["gid", "team", "pid", "points", "points_rmean", "points_rmed", "assists", "assists_rmean", "assists_rmed", "sog", "sog_rmean", "sog_rmed"]].iterrows():
            key = (int(r["gid"]), str(r["team"]))
            if key in rows_by_gt:
                d = rows_by_gt[key]
                d[f"{role}_pid"] = int(r["pid"])
                d[f"{role}_pts"] = float(r["points"])
                d[f"{role}_pts_rmean"] = float(r["points_rmean"])
                d[f"{role}_pts_rmed"] = float(r["points_rmed"])
                d[f"{role}_ast"] = float(r["assists"])
                d[f"{role}_ast_rmean"] = float(r["assists_rmean"])
                d[f"{role}_ast_rmed"] = float(r["assists_rmed"])
                d[f"{role}_sog"] = float(r["sog"])
                d[f"{role}_sog_rmean"] = float(r["sog_rmean"])
                d[f"{role}_sog_rmed"] = float(r["sog_rmed"])

    tg = pd.DataFrame(list(rows_by_gt.values()))
    # Merge opponent columns (prefix 'o')
    opp_cols = [c for c in tg.columns if c not in ("gid", "season", "gd", "team", "opp", "is_home")]
    opp_df = tg[["gid", "team"] + opp_cols].rename(
        columns={"team": "opp", **{c: f"o{c}" for c in opp_cols}}
    )
    tg = tg.merge(opp_df, on=["gid", "opp"], how="inner")
    tg = tg.sort_values(["gd", "gid", "is_home"]).reset_index(drop=True)
    return tg


# ---------------------------------------------------------------------------
# Build NBA team-game panel
# ---------------------------------------------------------------------------
def build_nba_panel() -> pd.DataFrame:
    nba = pd.read_parquet(DATA_DIR / "nba_box.parquet")
    nba["gd"] = nba["game_date"].astype(str).str.slice(0, 10)
    nba = add_causal_rolling(nba, "athlete_id", "gd", "game_id", ["points", "assists", "rebounds"], window=15, min_prior=5)
    valid = nba[nba["prior_n"] >= 5].copy()

    rows_by_gt: Dict[Tuple[int, str], dict] = {}
    for (gid, team), g in valid.groupby(["game_id", "team_abbreviation"], sort=False):
        if len(g) < 3:
            continue
        r0 = g.iloc[0]
        # Primary Playmaker (PG): highest prior-15 assists mean
        g_ast = g.sort_values(["assists_rmean", "points_rmean"], ascending=[False, False])
        pg = g_ast.iloc[0]
        # Top 2 Scorers EXCLUDING PG so all legs are distinct players (PrizePicks/Underdog legal)
        g_pts = g[g["athlete_id"] != pg["athlete_id"]].sort_values(["points_rmean", "assists_rmean"], ascending=[False, False])
        if len(g_pts) < 2:
            continue
        sc1 = g_pts.iloc[0]
        sc2 = g_pts.iloc[1]
        rows_by_gt[(int(gid), str(team))] = {
            "gid": int(gid),
            "season": int(r0["season"]),
            "gd": str(r0["gd"]),
            "team": str(team),
            "opp": str(r0["opponent_team_abbreviation"]),
            "is_home": 1 if str(r0["home_away"]).lower() == "home" else 0,
            "PG_pid": int(pg["athlete_id"]),
            "PG_ast": float(pg["assists"]),
            "PG_ast_rmean": float(pg["assists_rmean"]),
            "PG_ast_rmed": float(pg["assists_rmed"]),
            "PG_pts": float(pg["points"]),
            "PG_pts_rmean": float(pg["points_rmean"]),
            "PG_pts_rmed": float(pg["points_rmed"]),
            "SC1_pid": int(sc1["athlete_id"]),
            "SC1_pts": float(sc1["points"]),
            "SC1_pts_rmean": float(sc1["points_rmean"]),
            "SC1_pts_rmed": float(sc1["points_rmed"]),
            "SC1_reb": float(sc1["rebounds"]),
            "SC1_reb_rmean": float(sc1["rebounds_rmean"]),
            "SC1_reb_rmed": float(sc1["rebounds_rmed"]),
            "SC2_pid": int(sc2["athlete_id"]),
            "SC2_pts": float(sc2["points"]),
            "SC2_pts_rmean": float(sc2["points_rmean"]),
            "SC2_pts_rmed": float(sc2["points_rmed"]),
        }

    tg = pd.DataFrame(list(rows_by_gt.values()))
    opp_cols = [c for c in tg.columns if c not in ("gid", "season", "gd", "team", "opp", "is_home")]
    opp_df = tg[["gid", "team"] + opp_cols].rename(
        columns={"team": "opp", **{c: f"o{c}" for c in opp_cols}}
    )
    tg = tg.merge(opp_df, on=["gid", "opp"], how="inner")
    tg = tg.sort_values(["gd", "gid", "is_home"]).reset_index(drop=True)
    return tg


# ---------------------------------------------------------------------------
# Pairwise correlation & slip evaluation
# ---------------------------------------------------------------------------
def compute_pair_stats(
    df: pd.DataFrame,
    pairs: List[Tuple[str, str, str, str, str]],
    regime: str,
    rng: np.random.Generator,
) -> List[dict]:
    """
    pairs: list of (label, leg_a, leg_b, resid_a_col, resid_b_col)
    """
    out = []
    for label, la, lb, ra_col, rb_col in pairs:
        a = df[f"{la}__{regime}"].to_numpy(dtype=np.float64)
        b = df[f"{lb}__{regime}"].to_numpy(dtype=np.float64)
        ra = df[ra_col].to_numpy(dtype=np.float64)
        rb = df[rb_col].to_numpy(dtype=np.float64)
        m = np.isfinite(a) & np.isfinite(b) & np.isfinite(ra) & np.isfinite(rb)
        a, b, ra, rb = a[m], b[m], ra[m], rb[m]
        dates = df.loc[m, "gd"].to_numpy()
        n = int(len(a))
        phi = float(np.corrcoef(a, b)[0, 1]) if n > 10 else float("nan")
        rho, _ = stats.spearmanr(ra, rb) if n > 10 else (float("nan"), float("nan"))
        p_ab = float(np.mean((a == 1) & (b == 1)))
        p_a = float(np.mean(a == 1))
        p_b = float(np.mean(b == 1))
        lift = p_ab / (p_a * p_b) if (p_a * p_b) > 0 else float("nan")

        # Date-clustered bootstrap CI for phi
        uniq, inv = np.unique(dates, return_inverse=True)
        n_cl = len(uniq)
        sa = np.bincount(inv, weights=a, minlength=n_cl)
        sb = np.bincount(inv, weights=b, minlength=n_cl)
        sab = np.bincount(inv, weights=a * b, minlength=n_cl)
        cnt = np.bincount(inv, minlength=n_cl).astype(np.float64)
        idx = rng.integers(0, n_cl, size=(N_BOOT, n_cl))
        N_b = cnt[idx].sum(axis=1)
        pa_b = sa[idx].sum(axis=1) / N_b
        pb_b = sb[idx].sum(axis=1) / N_b
        pab_b = sab[idx].sum(axis=1) / N_b
        denom = np.sqrt(np.maximum(pa_b * (1 - pa_b) * pb_b * (1 - pb_b), 1e-12))
        phi_b = (pab_b - pa_b * pb_b) / denom
        lo, hi = np.percentile(phi_b, [2.5, 97.5])

        out.append({
            "pair": label,
            "n": n,
            "phi": round(phi, 4),
            "phi_ci": [round(float(lo), 4), round(float(hi), 4)],
            "spearman_resid": round(float(rho), 4),
            "p_joint": round(p_ab, 4),
            "p_indep": round(p_a * p_b, 4),
            "lift": round(lift, 4),
        })
    return out


def build_same_game_slips(
    df: pd.DataFrame, legs: List[str], regime: str, one_per_game: bool = False
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Return (dates, hits, avg_leg_hit, all_hit_lift)."""
    sub = df[df["is_home"] == 1] if one_per_game else df
    cols = [f"{lg}__{regime}" for lg in legs]
    mat = sub[cols].to_numpy(dtype=np.float64)
    valid = np.all(np.isfinite(mat), axis=1)
    mat = mat[valid]
    dates = sub.loc[valid, "gd"].to_numpy()
    hits = mat.sum(axis=1).astype(np.int16)
    avg_p = float(mat.mean())
    p_all = float(np.mean(hits == len(legs)))
    p_prod = float(np.prod(mat.mean(axis=0)))
    lift = p_all / p_prod if p_prod > 0 else float("nan")
    return dates, hits, avg_p, lift


def build_two_game_slips(
    df: pd.DataFrame, legs_g1: List[str], legs_g2: List[str], regime: str
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Pair distinct games on the same date (home+away balanced) into 2-game slips."""
    cols1 = [f"{lg}__{regime}" for lg in legs_g1]
    cols2 = [f"{lg}__{regime}" for lg in legs_g2]
    all_dates, all_mats = [], []
    for gd, grp in df.groupby("gd", sort=True):
        g_h = grp[grp["is_home"] == 1].sort_values("gid")
        g_a = grp[grp["is_home"] == 0].sort_values("gid")
        # Align by gid so each game has both home & away rows
        common = np.intersect1d(g_h["gid"].to_numpy(), g_a["gid"].to_numpy())
        if len(common) < 2:
            continue
        g_h = g_h[g_h["gid"].isin(common)].sort_values("gid")
        g_a = g_a[g_a["gid"].isin(common)].sort_values("gid")
        h1 = g_h[cols1].to_numpy(dtype=np.float64)
        h2 = g_h[cols2].to_numpy(dtype=np.float64)
        a1 = g_a[cols1].to_numpy(dtype=np.float64)
        a2 = g_a[cols2].to_numpy(dtype=np.float64)
        v = np.all(np.isfinite(h1), axis=1) & np.all(np.isfinite(h2), axis=1) & np.all(np.isfinite(a1), axis=1) & np.all(np.isfinite(a2), axis=1)
        h1, h2, a1, a2 = h1[v], h2[v], a1[v], a2[v]
        k = len(h1)
        if k < 2:
            continue
        # Pair Home(game i) + Away(game (i+1)%k) and Away(game i) + Home(game (i+1)%k) for exact home/away balance
        for i in range(k):
            j = (i + 1) % k
            all_mats.append(np.concatenate([h1[i], a2[j]]))
            all_dates.append(gd)
            all_mats.append(np.concatenate([a1[i], h2[j]]))
            all_dates.append(gd)
    mat = np.array(all_mats, dtype=np.float64)
    dates = np.array(all_dates)
    hits = mat.sum(axis=1).astype(np.int16)
    avg_p = float(mat.mean())
    p_all = float(np.mean(hits == mat.shape[1]))
    p_prod = float(np.prod(mat.mean(axis=0)))
    lift = p_all / p_prod if p_prod > 0 else float("nan")
    return dates, hits, avg_p, lift


def build_cross_game_control(
    df: pd.DataFrame, legs: List[str], regime: str, one_per_game: bool = False
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Exact same leg roles as a same-game template, but leg m is taken from
    game (i + m) % G on the same date (requires >= len(legs) games on that date).
    Guarantees 100% distinct games across all legs -> pure uncorrelated control!
    """
    sub = df[df["is_home"] == 1] if one_per_game else df
    cols = [f"{lg}__{regime}" for lg in legs]
    n_legs = len(legs)
    all_dates, all_mats = [], []
    for gd, grp in sub.groupby("gd", sort=True):
        # Deduplicate by gid so legs come from genuinely distinct games
        g_uniq = grp.drop_duplicates("gid") if not one_per_game else grp
        mat = g_uniq[cols].to_numpy(dtype=np.float64)
        v = np.all(np.isfinite(mat), axis=1)
        mat = mat[v]
        G = len(mat)
        if G < n_legs:
            continue
        for i in range(G):
            row = np.array([mat[(i + m) % G, m] for m in range(n_legs)], dtype=np.float64)
            all_mats.append(row)
            all_dates.append(gd)
    mat = np.array(all_mats, dtype=np.float64)
    dates = np.array(all_dates)
    hits = mat.sum(axis=1).astype(np.int16)
    avg_p = float(mat.mean())
    p_all = float(np.mean(hits == n_legs))
    p_prod = float(np.prod(mat.mean(axis=0)))
    lift = p_all / p_prod if p_prod > 0 else float("nan")
    return dates, hits, avg_p, lift


def evaluate_template(
    name: str,
    dates: np.ndarray,
    hits: np.ndarray,
    n_legs: int,
    avg_p: float,
    lift: float,
    payout_key: str,
    rng: np.random.Generator,
    ctrl_dates: np.ndarray | None = None,
    ctrl_hits: np.ndarray | None = None,
) -> dict:
    table = PAYOUTS[payout_key]
    ret = eval_payout(hits, table) - 1.0
    roi, lo, hi = date_cluster_boot_ci(dates, ret, rng)
    ind = indep_roi(avg_p, n_legs, table)
    be_top, be_scale = breakeven_metrics(hits, table)
    haircuts = {}
    for f in (0.85, 0.75, 0.65, 0.55):
        hr = float(np.mean(eval_payout_top_haircut(hits, table, f) - 1.0))
        haircuts[f"top_{int(f*100)}pct"] = round(hr, 4)

    res = {
        "template": name,
        "payout": payout_key,
        "n_slips": int(len(hits)),
        "n_dates": int(len(np.unique(dates))),
        "avg_leg_hit": round(avg_p, 4),
        "p_all_hit": round(float(np.mean(hits == n_legs)), 5),
        "all_hit_lift": round(lift, 3),
        "roi": round(roi, 4),
        "roi_ci": [round(lo, 4), round(hi, 4)],
        "indep_roi": round(ind, 4),
        "be_top_rung": round(be_top, 2),
        "be_all_scale": round(be_scale, 3),
        "haircuts": haircuts,
    }
    if ctrl_dates is not None and ctrl_hits is not None:
        ctrl_ret = eval_payout(ctrl_hits, table) - 1.0
        c_roi, c_lo, c_hi = date_cluster_boot_ci(ctrl_dates, ctrl_ret, rng)
        d_pt, d_lo, d_hi = date_cluster_diff_ci(dates, ret, ctrl_dates, ctrl_ret, rng)
        res["ctrl_roi"] = round(c_roi, 4)
        res["ctrl_ci"] = [round(c_lo, 4), round(c_hi, 4)]
        res["diff_vs_ctrl"] = round(d_pt, 4)
        res["diff_ci"] = [round(d_lo, 4), round(d_hi, 4)]
    return res


def main() -> None:
    rng = np.random.default_rng(SEED)
    print("Building NHL panel...", flush=True)
    nhl = build_nhl_panel()
    nhl_is = nhl["season"].isin([2022, 2023]).to_numpy()
    nhl_oos = nhl["season"].isin([2024, 2025, 2026]).to_numpy()
    print(f"NHL team-games: total={len(nhl)} (IS={nhl_is.sum()}, OOS={nhl_oos.sum()}), games={nhl['gid'].nunique()}", flush=True)

    # Calibrate NHL legs (fit on IS only)
    nhl_leg_specs = [
        ("G_saves_O",  "G_saves",    "G_saves_rmean",    "G_saves_rmed",    "O", False),
        ("G_saves_U",  "G_saves",    "G_saves_rmean",    "G_saves_rmed",    "U", False),
        ("oG_saves_O", "oG_saves",   "oG_saves_rmean",   "oG_saves_rmed",   "O", False),
        ("oG_saves_U", "oG_saves",   "oG_saves_rmean",   "oG_saves_rmed",   "U", False),
        ("SOG1_O",     "SOG1_sog",   "SOG1_sog_rmean",   "SOG1_sog_rmed",   "O", False),
        ("SOG2_O",     "SOG2_sog",   "SOG2_sog_rmean",   "SOG2_sog_rmed",   "O", False),
        ("SOG3_O",     "SOG3_sog",   "SOG3_sog_rmean",   "SOG3_sog_rmed",   "O", False),
        ("oSOG1_O",    "oSOG1_sog",  "oSOG1_sog_rmean",  "oSOG1_sog_rmed",  "O", False),
        ("oSOG2_O",    "oSOG2_sog",  "oSOG2_sog_rmean",  "oSOG2_sog_rmed",  "O", False),
        ("oSOG3_O",    "oSOG3_sog",  "oSOG3_sog_rmean",  "oSOG3_sog_rmed",  "O", False),
        ("C1_pts_O",   "C1_pts",     "C1_pts_rmean",     "C1_pts_rmed",     "O", True),
        ("W1_pts_O",   "W1_pts",     "W1_pts_rmean",     "W1_pts_rmed",     "O", True),
        ("D1_pts_O",   "D1_pts",     "D1_pts_rmean",     "D1_pts_rmed",     "O", True),
        ("D1_ast_O",   "D1_ast",     "D1_ast_rmean",     "D1_ast_rmed",     "O", True),
        ("oC1_pts_O",  "oC1_pts",    "oC1_pts_rmean",    "oC1_pts_rmed",    "O", True),
        ("oW1_pts_O",  "oW1_pts",    "oW1_pts_rmean",    "oW1_pts_rmed",    "O", True),
        ("oD1_pts_O",  "oD1_pts",    "oD1_pts_rmean",    "oD1_pts_rmed",    "O", True),
        ("oD1_ast_O",  "oD1_ast",    "oD1_ast_rmean",    "oD1_ast_rmed",    "O", True),
    ]
    for lname, act, rm, rmed, d, lowc in nhl_leg_specs:
        nhl[f"{lname}_resid"] = (nhl[act] - nhl[rm]) if d == "O" else (nhl[rm] - nhl[act])
        regs = calibrate_leg_regimes(nhl, nhl_is, act, rm, rmed, d, lowc, rng)
        for rk, arr in regs.items():
            nhl[f"{lname}__{rk}"] = arr

    print("Building NBA panel...", flush=True)
    nba = build_nba_panel()
    nba_is = nba["season"].isin([2023, 2024]).to_numpy()
    nba_oos = nba["season"].isin([2025, 2026, 2027]).to_numpy()
    print(f"NBA team-games: total={len(nba)} (IS={nba_is.sum()}, OOS={nba_oos.sum()}), games={nba['gid'].nunique()}", flush=True)

    nba_leg_specs = [
        ("PG_ast_O",   "PG_ast",   "PG_ast_rmean",   "PG_ast_rmed",   "O", False),
        ("PG_pts_O",   "PG_pts",   "PG_pts_rmean",   "PG_pts_rmed",   "O", False),
        ("SC1_pts_O",  "SC1_pts",  "SC1_pts_rmean",  "SC1_pts_rmed",  "O", False),
        ("SC2_pts_O",  "SC2_pts",  "SC2_pts_rmean",  "SC2_pts_rmed",  "O", False),
        ("oPG_ast_O",  "oPG_ast",  "oPG_ast_rmean",  "oPG_ast_rmed",  "O", False),
        ("oSC1_pts_O", "oSC1_pts", "oSC1_pts_rmean", "oSC1_pts_rmed", "O", False),
        ("oSC2_pts_O", "oSC2_pts", "oSC2_pts_rmean", "oSC2_pts_rmed", "O", False),
    ]
    for lname, act, rm, rmed, d, lowc in nba_leg_specs:
        nba[f"{lname}_resid"] = (nba[act] - nba[rm]) if d == "O" else (nba[rm] - nba[act])
        regs = calibrate_leg_regimes(nba, nba_is, act, rm, rmed, d, lowc, rng)
        for rk, arr in regs.items():
            nba[f"{lname}__{rk}"] = arr

    # Pairwise correlation matrices (exact_50 regime)
    nhl_pairs = [
        ("NHL G saves O + opp SOG1 O", "G_saves_O", "oSOG1_O", "G_saves_O_resid", "oSOG1_O_resid"),
        ("NHL G saves O + opp SOG2 O", "G_saves_O", "oSOG2_O", "G_saves_O_resid", "oSOG2_O_resid"),
        ("NHL G saves O + opp SOG3 O", "G_saves_O", "oSOG3_O", "G_saves_O_resid", "oSOG3_O_resid"),
        ("NHL G saves U + opp SOG1 O (anti)", "G_saves_U", "oSOG1_O", "G_saves_U_resid", "oSOG1_O_resid"),
        ("NHL G saves O + opp G saves O", "G_saves_O", "oG_saves_O", "G_saves_O_resid", "oG_saves_O_resid"),
        ("NHL opp SOG1 O + opp SOG2 O", "oSOG1_O", "oSOG2_O", "oSOG1_O_resid", "oSOG2_O_resid"),
        ("NHL C1 pts O + W1 pts O (same team)", "C1_pts_O", "W1_pts_O", "C1_pts_O_resid", "W1_pts_O_resid"),
        ("NHL C1 pts O + D1 ast O (same team)", "C1_pts_O", "D1_ast_O", "C1_pts_O_resid", "D1_ast_O_resid"),
        ("NHL C1 pts O + D1 pts O (same team)", "C1_pts_O", "D1_pts_O", "C1_pts_O_resid", "D1_pts_O_resid"),
        ("NHL W1 pts O + D1 ast O (same team)", "W1_pts_O", "D1_ast_O", "W1_pts_O_resid", "D1_ast_O_resid"),
        ("NHL C1 pts O + opp C1 pts O (cross)", "C1_pts_O", "oC1_pts_O", "C1_pts_O_resid", "oC1_pts_O_resid"),
    ]
    nba_pairs = [
        ("NBA PG ast O + SC1 pts O (same team)", "PG_ast_O", "SC1_pts_O", "PG_ast_O_resid", "SC1_pts_O_resid"),
        ("NBA PG ast O + SC2 pts O (same team)", "PG_ast_O", "SC2_pts_O", "PG_ast_O_resid", "SC2_pts_O_resid"),
        ("NBA SC1 pts O + SC2 pts O (same team)", "SC1_pts_O", "SC2_pts_O", "SC1_pts_O_resid", "SC2_pts_O_resid"),
        ("NBA SC1 pts O + opp SC1 pts O (cross)", "SC1_pts_O", "oSC1_pts_O", "SC1_pts_O_resid", "oSC1_pts_O_resid"),
        ("NBA PG ast O + opp PG ast O (cross)", "PG_ast_O", "oPG_ast_O", "PG_ast_O_resid", "oPG_ast_O_resid"),
        ("NBA PG ast O + opp SC1 pts O (cross)", "PG_ast_O", "oSC1_pts_O", "PG_ast_O_resid", "oSC1_pts_O_resid"),
    ]

    nhl_df_is, nhl_df_oos = nhl[nhl_is].copy(), nhl[nhl_oos].copy()
    nba_df_is, nba_df_oos = nba[nba_is].copy(), nba[nba_oos].copy()

    results = {
        "meta": {
            "nhl_games_total": int(nhl["gid"].nunique()),
            "nhl_games_is": int(nhl_df_is["gid"].nunique()),
            "nhl_games_oos": int(nhl_df_oos["gid"].nunique()),
            "nhl_dates_is": [str(nhl_df_is["gd"].min()), str(nhl_df_is["gd"].max())],
            "nhl_dates_oos": [str(nhl_df_oos["gd"].min()), str(nhl_df_oos["gd"].max())],
            "nba_games_total": int(nba["gid"].nunique()),
            "nba_games_is": int(nba_df_is["gid"].nunique()),
            "nba_games_oos": int(nba_df_oos["gid"].nunique()),
            "nba_dates_is": [str(nba_df_is["gd"].min()), str(nba_df_is["gd"].max())],
            "nba_dates_oos": [str(nba_df_oos["gd"].min()), str(nba_df_oos["gd"].max())],
        },
        "nhl_pairs_is": compute_pair_stats(nhl_df_is, nhl_pairs, "exact_50", rng),
        "nhl_pairs_oos": compute_pair_stats(nhl_df_oos, nhl_pairs, "exact_50", rng),
        "nba_pairs_is": compute_pair_stats(nba_df_is, nba_pairs, "exact_50", rng),
        "nba_pairs_oos": compute_pair_stats(nba_df_oos, nba_pairs, "exact_50", rng),
        "oos_slips": {},
    }

    # Pre-registered OOS templates across all 4 calibration regimes
    regimes = ["exact_50", "exact_485", "cal_disc_50", "raw_causal"]
    for reg in regimes:
        slips_out = []

        # --- NHL Family A: Goalie Saves + Opposing Shooters ---
        nhl_a_specs = [
            ("NHL-A1 5p: G+3oSOG+oG",      ["G_saves_O", "oSOG1_O", "oSOG2_O", "oSOG3_O", "oG_saves_O"], ["PP_5_Flex", "UD_5_Ins"], False, True),
            ("NHL-A2 6p: G+3oSOG+oG+SOG1", ["G_saves_O", "oSOG1_O", "oSOG2_O", "oSOG3_O", "oG_saves_O", "SOG1_O"], ["PP_6_Flex"], False, True),
            ("NHL-A3 6p: G+2oSOG+oG+2SOG", ["G_saves_O", "oSOG1_O", "oSOG2_O", "oG_saves_O", "SOG1_O", "SOG2_O"], ["PP_6_Flex"], True, True),
            ("NHL-A4 4p: G+3oSOG",         ["G_saves_O", "oSOG1_O", "oSOG2_O", "oSOG3_O"], ["PP_4_Pow", "PP_4_Flex"], False, True),
            ("NHL-A5 3p: G+2oSOG",         ["G_saves_O", "oSOG1_O", "oSOG2_O"], ["PP_3_Pow", "PP_3_Flex"], False, True),
            ("NHL-A_ANTI 5p: G_U+3oSOG+oG_U", ["G_saves_U", "oSOG1_O", "oSOG2_O", "oSOG3_O", "oG_saves_U"], ["PP_5_Flex"], False, False),
        ]
        for name, legs, pkeys, opg, with_ctrl in nhl_a_specs:
            d, h, ap, lf = build_same_game_slips(nhl_df_oos, legs, reg, one_per_game=opg)
            cd, ch = (None, None)
            if with_ctrl:
                cd, ch, _, _ = build_cross_game_control(nhl_df_oos, legs, reg, one_per_game=opg)
            for pk in pkeys:
                slips_out.append(evaluate_template(name, d, h, len(legs), ap, lf, pk, rng, cd, ch))

        # 2-game 3+3 pure Goalie+2oSOG stack
        d, h, ap, lf = build_two_game_slips(nhl_df_oos, ["G_saves_O", "oSOG1_O", "oSOG2_O"], ["G_saves_O", "oSOG1_O", "oSOG2_O"], reg)
        cd, ch, _, _ = build_cross_game_control(nhl_df_oos, ["G_saves_O", "oSOG1_O", "oSOG2_O", "G_saves_O", "oSOG1_O", "oSOG2_O"], reg, one_per_game=False)
        slips_out.append(evaluate_template("NHL-A6 6p (2-game 3+3): 2x(G+2oSOG)", d, h, 6, ap, lf, "PP_6_Flex", rng, cd, ch))

        # --- NHL Family B: Same-Team Top-Line / PP1 Scoring Stack ---
        nhl_b_specs = [
            ("NHL-B1 5p: C1+W1+D1ast+oC1+oW1",      ["C1_pts_O", "W1_pts_O", "D1_ast_O", "oC1_pts_O", "oW1_pts_O"], ["PP_5_Flex", "UD_5_Ins"], False, True),
            ("NHL-B2 6p: C1+W1+D1ast+oC1+oW1+oD1ast", ["C1_pts_O", "W1_pts_O", "D1_ast_O", "oC1_pts_O", "oW1_pts_O", "oD1_ast_O"], ["PP_6_Flex"], True, True),
            ("NHL-B2b 6p: C1+W1+D1pts+oC1+oW1+oD1pts", ["C1_pts_O", "W1_pts_O", "D1_pts_O", "oC1_pts_O", "oW1_pts_O", "oD1_pts_O"], ["PP_6_Flex"], True, True),
            ("NHL-B5 4p: C1+W1+D1pts+oC1",          ["C1_pts_O", "W1_pts_O", "D1_pts_O", "oC1_pts_O"], ["PP_4_Pow", "PP_4_Flex"], False, True),
            ("NHL-B6 3p (diag): C1+W1+D1pts",       ["C1_pts_O", "W1_pts_O", "D1_pts_O"], ["PP_3_Pow", "PP_3_Flex"], False, True),
        ]
        for name, legs, pkeys, opg, with_ctrl in nhl_b_specs:
            d, h, ap, lf = build_same_game_slips(nhl_df_oos, legs, reg, one_per_game=opg)
            cd, ch = (None, None)
            if with_ctrl:
                cd, ch, _, _ = build_cross_game_control(nhl_df_oos, legs, reg, one_per_game=opg)
            for pk in pkeys:
                slips_out.append(evaluate_template(name, d, h, len(legs), ap, lf, pk, rng, cd, ch))

        # 2-game 3+3 and 3+2 NHL Top-Line stacks
        d, h, ap, lf = build_two_game_slips(nhl_df_oos, ["C1_pts_O", "W1_pts_O", "D1_pts_O"], ["C1_pts_O", "W1_pts_O", "D1_pts_O"], reg)
        cd, ch, _, _ = build_cross_game_control(nhl_df_oos, ["C1_pts_O", "W1_pts_O", "D1_pts_O", "C1_pts_O", "W1_pts_O", "D1_pts_O"], reg, one_per_game=False)
        slips_out.append(evaluate_template("NHL-B3 6p (2-game 3+3): 2x(C1+W1+D1pts)", d, h, 6, ap, lf, "PP_6_Flex", rng, cd, ch))

        d, h, ap, lf = build_two_game_slips(nhl_df_oos, ["C1_pts_O", "W1_pts_O", "D1_pts_O"], ["C1_pts_O", "W1_pts_O"], reg)
        cd, ch, _, _ = build_cross_game_control(nhl_df_oos, ["C1_pts_O", "W1_pts_O", "D1_pts_O", "C1_pts_O", "W1_pts_O"], reg, one_per_game=False)
        for pk in ("PP_5_Flex", "UD_5_Ins"):
            slips_out.append(evaluate_template("NHL-B4 5p (2-game 3+2): (C1+W1+D1)+(C1+W1)", d, h, 5, ap, lf, pk, rng, cd, ch))

        # --- NBA Family C: PG Assists + Teammate Scorers + Opp Shootout ---
        nba_c_specs = [
            ("NBA-C1 5p: PGast+SC1+SC2+oSC1+oPGast",     ["PG_ast_O", "SC1_pts_O", "SC2_pts_O", "oSC1_pts_O", "oPG_ast_O"], ["PP_5_Flex", "UD_5_Ins"], False, True),
            ("NBA-C2 6p: PGast+SC1+SC2+oPGast+oSC1+oSC2", ["PG_ast_O", "SC1_pts_O", "SC2_pts_O", "oPG_ast_O", "oSC1_pts_O", "oSC2_pts_O"], ["PP_6_Flex"], True, True),
            ("NBA-C4 4p: PGast+SC1+SC2+oSC1",            ["PG_ast_O", "SC1_pts_O", "SC2_pts_O", "oSC1_pts_O"], ["PP_4_Pow", "PP_4_Flex"], False, True),
            ("NBA-C5 3p: PGast+SC1+oSC1",                ["PG_ast_O", "SC1_pts_O", "oSC1_pts_O"], ["PP_3_Pow", "PP_3_Flex"], False, True),
        ]
        for name, legs, pkeys, opg, with_ctrl in nba_c_specs:
            d, h, ap, lf = build_same_game_slips(nba_df_oos, legs, reg, one_per_game=opg)
            cd, ch = (None, None)
            if with_ctrl:
                cd, ch, _, _ = build_cross_game_control(nba_df_oos, legs, reg, one_per_game=opg)
            for pk in pkeys:
                slips_out.append(evaluate_template(name, d, h, len(legs), ap, lf, pk, rng, cd, ch))

        d, h, ap, lf = build_two_game_slips(nba_df_oos, ["PG_ast_O", "SC1_pts_O", "SC2_pts_O"], ["PG_ast_O", "SC1_pts_O", "SC2_pts_O"], reg)
        cd, ch, _, _ = build_cross_game_control(nba_df_oos, ["PG_ast_O", "SC1_pts_O", "SC2_pts_O", "PG_ast_O", "SC1_pts_O", "SC2_pts_O"], reg, one_per_game=False)
        slips_out.append(evaluate_template("NBA-C3 6p (2-game 3+3): 2x(PGast+SC1+SC2)", d, h, 6, ap, lf, "PP_6_Flex", rng, cd, ch))

        results["oos_slips"][reg] = slips_out

    with open(DATA_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Compact stdout summary
    print("\n=== PAIRWISE CORRELATIONS (OOS, exact_50) ===")
    for grp in ("nhl_pairs_oos", "nba_pairs_oos"):
        print(f"-- {grp} --")
        for p in results[grp]:
            print(f"  {p['pair']:42s} n={p['n']:5d} phi={p['phi']:+.3f} {p['phi_ci']} rho={p['spearman_resid']:+.3f} lift={p['lift']:.3f}")

    for reg in ("exact_50", "exact_485", "cal_disc_50", "raw_causal"):
        print(f"\n=== OOS SLIPS ({reg}) ===")
        for s in results["oos_slips"][reg]:
            diff_str = f" diff={s['diff_vs_ctrl']:+.1%} [{s['diff_ci'][0]:+.1%},{s['diff_ci'][1]:+.1%}]" if "diff_vs_ctrl" in s else ""
            print(
                f"  {s['template']:42s} {s['payout']:9s} n={s['n_slips']:4d} "
                f"p={s['avg_leg_hit']:.3f} lift={s['all_hit_lift']:.2f}x "
                f"ROI={s['roi']:+.1%} [{s['roi_ci'][0]:+.1%},{s['roi_ci'][1]:+.1%}] "
                f"beTop={s['be_top_rung']:.2f}x beSc={s['be_all_scale']:.3f}{diff_str}"
            )


if __name__ == "__main__":
    main()
