#!/usr/bin/env python
"""Fixed-payout DFS pick'em breakeven math and intra-game correlation falsification.

$0 offline. Reads cached nflverse weekly player stats (2021-2026), ESPN NBA 2026-27 logs,
and cached Kalshi settled prop panels. Scratch output only under data/spl95/ (gitignored).
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
from math import comb
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "spl95"
PP = ROOT / "data" / "player_props"
S89 = ROOT / "data" / "spl89"
S90 = ROOT / "data" / "spl90"
OUT_JSON = D / "results.json"
NBOOT = 2000
SEED = 95

# ---------------------------------------------------------------- payout structures
# payout dict: {number of correct legs: multiple of entry}; missing counts pay 0.
STRUCTURES = {
    # PrizePicks base rates, help-center "Payouts" page, last updated Dec 10, 2026
    "PP 2-pick Power 3x": {2: 3.0},
    "PP 3-pick Power 6x": {3: 6.0},
    "PP 4-pick Power 10x": {4: 10.0},
    "PP 5-pick Power 20x": {5: 20.0},
    "PP 6-pick Power 37.5x": {6: 37.5},
    "PP 3-pick Flex 3/1": {3: 3.0, 2: 1.0},
    "PP 4-pick Flex 6/1.5": {4: 6.0, 3: 1.5},
    "PP 5-pick Flex 10/2/0.4": {5: 10.0, 4: 2.0, 3: 0.4},
    "PP 6-pick Flex 25/2/0.4": {6: 25.0, 5: 2.0, 4: 0.4},
    # Legacy PrizePicks 3-pick Power (5x)
    "Legacy 3-pick Power 5x": {3: 5.0},
    # Underdog standard/flex, third-party chart as of Nov 25, 2026 (oddsightseer.com)
    "UD 2-pick Standard 3.5x": {2: 3.5},
    "UD 3-pick Standard 6.5x": {3: 6.5},
    "UD 4-pick Standard 12x": {4: 12.0},
    "UD 5-pick Standard 20x": {5: 20.0},
    "UD 6-pick Standard 35x": {6: 35.0},
    "UD 4-pick Flex 6/1.4": {4: 6.0, 3: 1.4},
    "UD 5-pick Flex 10/2.5": {5: 10.0, 4: 2.5},
    "UD 6-pick Flex 25/2.6/0.25": {6: 25.0, 5: 2.6, 4: 0.25},
}
FLEX5 = STRUCTURES["PP 5-pick Flex 10/2/0.4"]
FLEX6 = STRUCTURES["PP 6-pick Flex 25/2/0.4"]


def n_legs(pay):
    return max(pay)


def ev_indep(pay, p):
    n = n_legs(pay)
    return sum(m * comb(n, k) * p ** k * (1 - p) ** (n - k) for k, m in pay.items()) - 1.0


def breakeven_p(pay):
    return brentq(lambda p: ev_indep(pay, p), 0.01, 0.999)


def american(p):
    return -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p


def breakeven_table():
    rows = []
    for name, pay in STRUCTURES.items():
        ps = breakeven_p(pay)
        rows.append({
            "structure": name,
            "legs": n_legs(pay),
            "payouts": {str(k): v for k, v in sorted(pay.items(), reverse=True)},
            "breakeven_leg_p": ps,
            "breakeven_american": american(ps),
            "ev_at_50": ev_indep(pay, 0.5),
            "ev_by_leg_p": {f"{p:.4f}": ev_indep(pay, p) for p in (0.52, 0.53, 0.54, 0.5425, 0.55, 0.56, 0.58)},
        })
    return rows


# ---------------------------------------------------------------- causal lines
def choose_half_line(vals):
    """Half-point line whose over-rate on the player's prior games is closest to 50%."""
    vals = np.asarray(vals, float)
    cands = np.arange(np.floor(vals.min()) - 0.5, np.floor(vals.max()) + 1.5, 1.0)
    rates = np.array([(vals > L).mean() for L in cands])
    dist = np.abs(rates - 0.5)
    best = np.flatnonzero(dist <= dist.min() + 1e-12)
    # tie-break: prefer the candidate whose prior over-rate is >= 50% (avoid leaning under)
    ge = [i for i in best if rates[i] >= 0.5]
    i = ge[0] if ge else best[0]
    return float(cands[i])


def trailing_lines(df, pid, order_cols, stat, min_prior, max_hist=40):
    df = df.sort_values([pid] + order_cols).reset_index(drop=True)
    lines = np.full(len(df), np.nan)
    for _, idx in df.groupby(pid, sort=False).indices.items():
        vals = df.loc[idx, stat].values.astype(float)
        for j in range(len(idx)):
            prior = vals[max(0, j - max_hist):j]
            prior = prior[np.isfinite(prior)]
            if len(prior) >= min_prior:
                lines[idx[j]] = choose_half_line(prior)
    df[f"line_{stat}"] = lines
    return df


def trailing_role(df, pid, order_cols, stat, window=8):
    df = df.sort_values([pid] + order_cols).reset_index(drop=True)
    out = np.full(len(df), np.nan)
    for _, idx in df.groupby(pid, sort=False).indices.items():
        vals = df.loc[idx, stat].values.astype(float)
        for j in range(len(idx)):
            prior = vals[max(0, j - window):j]
            prior = prior[np.isfinite(prior)]
            if len(prior) >= 1:
                out[idx[j]] = prior.mean()
    return out


# ---------------------------------------------------------------- NFL
NFL_STATS = ["passing_yards", "passing_tds", "receiving_yards", "receptions", "rushing_yards",
             "targets", "attempts", "carries"]


def load_nfl():
    frames = []
    for y in range(2021, 2027):
        f = D / f"stats_player_week_{y}.parquet"
        if not f.exists():
            f = PP / f"stats_player_week_{y}.parquet"
        frames.append(pd.read_parquet(f))
    d = pd.concat(frames, ignore_index=True)
    d = d[d.season_type == "REG"].copy()
    for c in NFL_STATS:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
    d["ord"] = d.season * 100 + d.week
    keep = ["player_id", "player_display_name", "position", "season", "week", "ord", "game_id", "team",
            "opponent_team"] + NFL_STATS
    return d[keep].reset_index(drop=True)


def nfl_roles_and_lines():
    d = load_nfl()
    d["tr_att"] = trailing_role(d, "player_id", ["ord"], "attempts")
    d["tr_tgt"] = trailing_role(d, "player_id", ["ord"], "targets")
    d["tr_car"] = trailing_role(d, "player_id", ["ord"], "carries")
    for st in ["passing_yards", "passing_tds", "receiving_yards", "receptions", "rushing_yards"]:
        d = trailing_lines(d, "player_id", ["ord"], st, 4)
    rows = []
    for (gid, team), g in d.groupby(["game_id", "team"]):
        rec = {"game_id": gid, "team": team, "season": int(g.season.iloc[0]), "week": int(g.week.iloc[0]),
               "opp": g.opponent_team.iloc[0]}
        qb = g[(g.position == "QB") & g.tr_att.notna()].sort_values("tr_att", ascending=False)
        if len(qb) == 0:
            qb = g[g.attempts >= 10].sort_values("attempts", ascending=False)
        if len(qb):
            q = qb.iloc[0]
            rec["qb_id"] = q.player_id
            rec["qb_pass_yds"] = q.passing_yards
            rec["qb_pass_yds_line"] = q.line_passing_yards
            rec["qb_pass_tds"] = q.passing_tds
            rec["qb_pass_tds_line"] = q.line_passing_tds
        wr = g[g.position.isin(["WR", "TE"]) & g.tr_tgt.notna()].sort_values("tr_tgt", ascending=False)
        for i in range(2):
            if len(wr) > i:
                w = wr.iloc[i]
                k = f"wr{i + 1}"
                rec[f"{k}_id"] = w.player_id
                rec[f"{k}_rec_yds"] = w.receiving_yards
                rec[f"{k}_rec_yds_line"] = w.line_receiving_yards
                rec[f"{k}_rec"] = w.receptions
                rec[f"{k}_rec_line"] = w.line_receptions
        rb = g[g.position.isin(["RB", "FB"]) & g.tr_car.notna()].sort_values("tr_car", ascending=False)
        if len(rb):
            r = rb.iloc[0]
            rec["rb1_id"] = r.player_id
            rec["rb1_rush_yds"] = r.rushing_yards
            rec["rb1_rush_yds_line"] = r.line_rushing_yards
        rows.append(rec)
    tg = pd.DataFrame(rows)
    tg["cluster"] = tg.season.astype(str) + "_" + tg.week.astype(str).str.zfill(2)
    return tg


# ---------------------------------------------------------------- NBA
def nba_roles_and_lines():
    l = pd.read_parquet(S90 / "espn_player_logs.parquet")
    l = l[(~l.dnp.astype(bool)) & l["min"].notna() & (l["min"] > 0)].copy()
    l["date"] = l.game_date_et.astype(int)
    for c in ["pts", "reb", "ast", "min"]:
        l[c] = pd.to_numeric(l[c], errors="coerce")
    l = l.sort_values(["athlete_id", "date", "espn_event_id"]).reset_index(drop=True)
    l["tr_min"] = trailing_role(l, "athlete_id", ["date"], "min")
    l["tr_pts"] = trailing_role(l, "athlete_id", ["date"], "pts")
    l["tr_ast"] = trailing_role(l, "athlete_id", ["date"], "ast")
    for st in ["pts", "reb", "ast"]:
        l = trailing_lines(l, "athlete_id", ["date"], st, 5)
    rows = []
    for (gid, team), g in l.groupby(["espn_event_id", "team_abbr"]):
        g = g[g.tr_min.notna() & (g.tr_min >= 15)]
        if len(g) < 3:
            continue
        rec = {"game_id": gid, "team": team, "date": int(g.date.iloc[0]), "opp": g.opp_abbr.iloc[0]}
        pg = g.sort_values(["tr_ast", "tr_min"], ascending=False).iloc[0]
        rec["pg_id"] = pg.athlete_id
        for st in ["pts", "reb", "ast"]:
            rec[f"pg_{st}"] = pg[st]
            rec[f"pg_{st}_line"] = pg[f"line_{st}"]
        scorers = [r for r in g.sort_values(["tr_pts", "tr_min"], ascending=False).itertuples()
                   if r.athlete_id != pg.athlete_id]
        for i, s in enumerate(scorers[:2]):
            k = f"sc{i + 1}"
            rec[f"{k}_id"] = s.athlete_id
            for st in ["pts", "reb", "ast"]:
                rec[f"{k}_{st}"] = getattr(s, st)
                rec[f"{k}_{st}_line"] = getattr(s, f"line_{st}")
        rows.append(rec)
    tg = pd.DataFrame(rows)
    tg["cluster"] = tg.date.astype(str)
    return tg




# ---------------------------------------------------------------- leg construction
def attach_opp(tg, cols):
    o = tg[["game_id", "team"] + cols].copy()
    o = o.rename(columns={c: f"o_{c}" for c in cols})
    o = o.rename(columns={"team": "opp"})
    return tg.merge(o, on=["game_id", "opp"], how="left")


def margin(df, val, line, side):
    v = pd.to_numeric(df[val], errors="coerce").astype(float)
    L = pd.to_numeric(df[line], errors="coerce").astype(float)
    m = (v - L) if side > 0 else (L - v)
    return np.where(v.notna() & L.notna(), m, np.nan)


def build_nfl_legs():
    tg = nfl_roles_and_lines()
    cols = [c for c in tg.columns if c.startswith(("qb_", "wr1_", "wr2_", "rb1_"))]
    tg = attach_opp(tg, cols)
    legs = {
        # name: (value col, line col, side)
        "QB_PYD_O": ("qb_pass_yds", "qb_pass_yds_line", 1),
        "QB_PTD_O": ("qb_pass_tds", "qb_pass_tds_line", 1),
        "WR1_RYD_O": ("wr1_rec_yds", "wr1_rec_yds_line", 1),
        "WR1_REC_O": ("wr1_rec", "wr1_rec_line", 1),
        "WR2_RYD_O": ("wr2_rec_yds", "wr2_rec_yds_line", 1),
        "WR2_REC_O": ("wr2_rec", "wr2_rec_line", 1),
        "RB1_RUYD_O": ("rb1_rush_yds", "rb1_rush_yds_line", 1),
        "RB1_RUYD_U": ("rb1_rush_yds", "rb1_rush_yds_line", -1),
        "oQB_PYD_O": ("o_qb_pass_yds", "o_qb_pass_yds_line", 1),
        "oWR1_RYD_O": ("o_wr1_rec_yds", "o_wr1_rec_yds_line", 1),
        "oWR2_RYD_O": ("o_wr2_rec_yds", "o_wr2_rec_yds_line", 1),
    }
    for k, (v, l, s) in legs.items():
        tg[f"m_{k}"] = margin(tg, v, l, s)
    return tg


def build_nba_legs():
    tg = nba_roles_and_lines()
    cols = [c for c in tg.columns if c.startswith(("pg_", "sc1_", "sc2_"))]
    tg = attach_opp(tg, cols)
    legs = {}
    for role in ["pg", "sc1", "sc2"]:
        for st in ["pts", "reb", "ast"]:
            legs[f"{role}_{st}_O"] = (f"{role}_{st}", f"{role}_{st}_line", 1)
            legs[f"o{role}_{st}_O"] = (f"o_{role}_{st}", f"o_{role}_{st}_line", 1)
    for k, (v, l, s) in legs.items():
        tg[f"m_{k}"] = margin(tg, v, l, s)
    return tg


NFL_PAIRS = [
    ("QB pass yds O + WR1 rec yds O (same team)", "QB_PYD_O", "WR1_RYD_O", "same_team"),
    ("QB pass yds O + WR2 rec yds O (same team)", "QB_PYD_O", "WR2_RYD_O", "same_team"),
    ("QB pass TDs O + WR1 rec yds O (same team)", "QB_PTD_O", "WR1_RYD_O", "same_team"),
    ("WR1 rec yds O + WR1 receptions O (same player)", "WR1_RYD_O", "WR1_REC_O", "same_player"),
    ("WR1 rec yds O + WR2 rec yds O (same team)", "WR1_RYD_O", "WR2_RYD_O", "same_team"),
    ("QB1 pass yds O + opp QB pass yds O (shootout)", "QB_PYD_O", "oQB_PYD_O", "cross_team"),
    ("WR1 rec yds O + opp WR1 rec yds O (shootout)", "WR1_RYD_O", "oWR1_RYD_O", "cross_team"),
    ("RB1 rush yds O + QB pass yds O (game script)", "RB1_RUYD_O", "QB_PYD_O", "same_team"),
    ("RB1 rush yds U + QB pass yds O (game script, aligned)", "RB1_RUYD_U", "QB_PYD_O", "same_team"),
    ("RB1 rush yds O + opp QB pass yds O (trailing -> run less)", "RB1_RUYD_O", "oQB_PYD_O", "cross_team"),
]

NBA_PAIRS = [
    ("PG ast O + teammate SC1 pts O", "pg_ast_O", "sc1_pts_O", "same_team"),
    ("PG ast O + teammate SC2 pts O", "pg_ast_O", "sc2_pts_O", "same_team"),
    ("PG ast O + PG pts O (same player)", "pg_ast_O", "pg_pts_O", "same_player"),
    ("SC1 pts O + SC1 reb O (same player)", "sc1_pts_O", "sc1_reb_O", "same_player"),
    ("SC1 pts O + SC1 ast O (same player)", "sc1_pts_O", "sc1_ast_O", "same_player"),
    ("SC1 pts O + teammate SC2 pts O", "sc1_pts_O", "sc2_pts_O", "same_team"),
    ("SC1 reb O + teammate SC2 reb O", "sc1_reb_O", "sc2_reb_O", "same_team"),
    ("SC1 pts O + opp SC1 pts O (pace/OT)", "sc1_pts_O", "osc1_pts_O", "cross_team"),
    ("PG pts O + opp PG pts O (pace/OT)", "pg_pts_O", "opg_pts_O", "cross_team"),
    ("PG ast O + opp SC1 pts O (cross-team)", "pg_ast_O", "osc1_pts_O", "cross_team"),
]


def pair_stats(df, a, b, rng, nboot=NBOOT):
    m1 = df[f"m_{a}"].values.astype(float)
    m2 = df[f"m_{b}"].values.astype(float)
    ok = np.isfinite(m1) & np.isfinite(m2)
    h1 = (m1[ok] > 0).astype(float)
    h2 = (m2[ok] > 0).astype(float)
    cl = df["cluster"].values[ok]
    n = len(h1)
    if n < 10:
        return {"n": int(n)}
    p1, p2 = h1.mean(), h2.mean()
    joint = float(np.mean(h1 * h2))
    phi = float(np.corrcoef(h1, h2)[0, 1])
    # cluster bootstrap CI for phi and joint lift
    clusters = np.unique(cl)
    idx_by = {c: np.flatnonzero(cl == c) for c in clusters}
    phis, lifts = [], []
    for _ in range(nboot):
        samp = rng.choice(clusters, size=len(clusters), replace=True)
        ii = np.concatenate([idx_by[c] for c in samp])
        a1, a2 = h1[ii], h2[ii]
        if a1.std() == 0 or a2.std() == 0:
            continue
        phis.append(np.corrcoef(a1, a2)[0, 1])
        lifts.append(np.mean(a1 * a2) - a1.mean() * a2.mean())
    both_miss = float(np.mean((1 - h1) * (1 - h2)))
    return {
        "n": int(n),
        "p_leg1": float(p1), "p_leg2": float(p2),
        "joint_both_hit": joint,
        "joint_if_independent": float(p1 * p2),
        "joint_lift": joint - float(p1 * p2),
        "both_miss": both_miss,
        "split": float(1 - joint - both_miss),
        "p_leg2_given_leg1_hit": float(h2[h1 == 1].mean()),
        "p_leg2_given_leg1_miss": float(h2[h1 == 0].mean()),
        "phi": phi,
        "phi_ci95": [float(np.percentile(phis, 2.5)), float(np.percentile(phis, 97.5))],
        "joint_lift_ci95": [float(np.percentile(lifts, 2.5)), float(np.percentile(lifts, 97.5))],
    }



# ---------------------------------------------------------------- slip templates
# Each template: list of legs. Legs are evaluated on the chosen side (margin > tau).
NFL_TEMPLATES = {
    "NFL 5 same-team stack": ["QB_PYD_O", "WR1_RYD_O", "WR1_REC_O", "WR2_RYD_O", "WR2_REC_O"],
    "NFL 5 same-team stack (no same-player pair)": ["QB_PYD_O", "QB_PTD_O", "WR1_RYD_O", "WR2_RYD_O", "RB1_RUYD_U"],
    "NFL 5 cross-team shootout": ["QB_PYD_O", "WR1_RYD_O", "oQB_PYD_O", "oWR1_RYD_O", "WR2_RYD_O"],
    "NFL 6 same-team stack": ["QB_PYD_O", "QB_PTD_O", "WR1_RYD_O", "WR1_REC_O", "WR2_RYD_O", "WR2_REC_O"],
    "NFL 6 cross-team shootout": ["QB_PYD_O", "WR1_RYD_O", "WR2_RYD_O", "oQB_PYD_O", "oWR1_RYD_O", "oWR2_RYD_O"],
    # PrizePicks requires picks from at least two teams, so add one opposing-team leg
    "NFL 5 same-team stack + opp QB (two-team legal)": ["QB_PYD_O", "WR1_RYD_O", "WR1_REC_O", "WR2_RYD_O", "oQB_PYD_O"],
    "NFL 6 same-team stack + opp QB (two-team legal)": ["QB_PYD_O", "QB_PTD_O", "WR1_RYD_O", "WR1_REC_O", "WR2_RYD_O", "oQB_PYD_O"],
    "NFL 6 same-team stack no same-player + opp WR1": ["QB_PYD_O", "QB_PTD_O", "WR1_RYD_O", "WR2_RYD_O", "RB1_RUYD_U", "oWR1_RYD_O"],
}
NBA_TEMPLATES = {
    "NBA 5 teammate stack": ["pg_ast_O", "sc1_pts_O", "sc2_pts_O", "pg_pts_O", "sc1_ast_O"],
    "NBA 5 cross-team pace": ["pg_pts_O", "sc1_pts_O", "opg_pts_O", "osc1_pts_O", "sc2_pts_O"],
    "NBA 6 teammate stack": ["pg_ast_O", "sc1_pts_O", "sc2_pts_O", "pg_pts_O", "sc1_ast_O", "sc1_reb_O"],
    "NBA 6 cross-team pace": ["pg_pts_O", "sc1_pts_O", "sc2_pts_O", "opg_pts_O", "osc1_pts_O", "osc2_pts_O"],
    "NBA 5 teammate stack + opp SC1 pts (two-team legal)": ["pg_ast_O", "sc1_pts_O", "sc2_pts_O", "pg_pts_O", "osc1_pts_O"],
    "NBA 6 teammate stack + opp SC1 pts (two-team legal)": ["pg_ast_O", "sc1_pts_O", "sc2_pts_O", "pg_pts_O", "sc1_ast_O", "osc1_pts_O"],
}
# Cross-game templates: list of (leg pairs) drawn from distinct games in the same cluster.
NFL_XG = {
    "NFL 6 cross-game 3x(QB+WR1) stacks": [["QB_PYD_O", "WR1_RYD_O"]] * 3,
    "NFL 6 cross-game 3x(WR1 yds+rec) same-player": [["WR1_RYD_O", "WR1_REC_O"]] * 3,
    "NFL 5 cross-game 2x(QB+WR1) + 1 QB": [["QB_PYD_O", "WR1_RYD_O"], ["QB_PYD_O", "WR1_RYD_O"], ["QB_PYD_O"]],
    "NFL 6 independent (6 games, WR1 yds)": [["WR1_RYD_O"]] * 6,
    "NFL 5 independent (5 games, WR1 yds)": [["WR1_RYD_O"]] * 5,
}
NBA_XG = {
    "NBA 6 cross-game 3x(PG ast+SC1 pts)": [["pg_ast_O", "sc1_pts_O"]] * 3,
    "NBA 6 cross-game 3x(SC1 pts+ast) same-player": [["sc1_pts_O", "sc1_ast_O"]] * 3,
    "NBA 5 cross-game 2x(PG ast+SC1 pts) + 1 SC1 pts": [["pg_ast_O", "sc1_pts_O"], ["pg_ast_O", "sc1_pts_O"], ["sc1_pts_O"]],
    "NBA 6 independent (6 games, SC1 pts)": [["sc1_pts_O"]] * 6,
    "NBA 5 independent (5 games, SC1 pts)": [["sc1_pts_O"]] * 5,
}

SCENARIOS = [0.50, 0.52, 0.53, 0.54, 0.55]


def leg_type(leg):
    return leg[1:] if leg.startswith("o") and leg[1:2].isupper() or leg.startswith("o") and leg[1:3] in ("QB", "WR", "pg", "sc") else leg


def fit_taus(train, legs, scenario, mode):
    """Threshold per leg type. mode='line': tau=0 (raw causal line).
    mode='balanced': tau so train hit-rate is closest to `scenario` (0.50 = rebalanced fair line)."""
    taus = {}
    for leg in legs:
        lt = leg_type(leg)
        if lt in taus:
            continue
        m = train[f"m_{leg}"].values.astype(float)
        m = m[np.isfinite(m)]
        if mode == "line":
            taus[lt] = 0.0
        else:
            taus[lt] = tau_for_rate(m, scenario)
    return taus


def tau_for_rate(margins, p):
    m = np.asarray(margins, float)
    m = m[np.isfinite(m)]
    u = np.unique(m)
    cands = np.concatenate([[u[0] - 1.0], (u[:-1] + u[1:]) / 2.0, [u[-1] + 1.0]])
    rates = np.array([(m > t).mean() for t in cands])
    return float(cands[np.argmin(np.abs(rates - p))])


def leg_hits(df, leg, taus):
    m = df[f"m_{leg}"].values.astype(float)
    t = taus[leg_type(leg)]
    return np.where(np.isfinite(m), (m > t).astype(float), np.nan)


def payout_vec(k, pay):
    out = np.zeros(len(k))
    for kk, mult in pay.items():
        out[k == kk] = mult
    return out


def same_game_slips(df, legs, taus):
    H = np.column_stack([leg_hits(df, l, taus) for l in legs])
    ok = np.all(np.isfinite(H), axis=1)
    return H[ok], df["cluster"].values[ok], df["game_id"].values[ok]


def cross_game_slips(df, groups, taus, rng, draws_per_cluster=40):
    """Build slips from distinct games within a cluster. Each group is drawn from one team-game row
    (a game contributes at most one group, using one team side chosen at random)."""
    all_legs = sorted({l for g in groups for l in g})
    hits = {l: leg_hits(df, l, taus) for l in all_legs}
    slips, clusters = [], []
    for cl, idx in df.groupby("cluster").indices.items():
        idx = np.asarray(idx)
        games = df["game_id"].values[idx]
        for _ in range(draws_per_cluster):
            ug = np.unique(games)
            if len(ug) < len(groups):
                break
            pick = rng.choice(ug, size=len(groups), replace=False)
            rowsel = []
            good = True
            vals = []
            for g, grp in zip(pick, groups):
                cand = idx[games == g]
                r = rng.choice(cand)
                for l in grp:
                    h = hits[l][r]
                    if not np.isfinite(h):
                        good = False
                    vals.append(h)
            if good:
                slips.append(vals)
                clusters.append(cl)
    if not slips:
        return np.zeros((0, sum(len(g) for g in groups))), np.array([])
    return np.array(slips), np.array(clusters)


def cluster_boot_mean(x, cl, rng, nboot=NBOOT):
    x = np.asarray(x, float)
    clusters = np.unique(cl)
    sums = np.array([x[cl == c].sum() for c in clusters])
    cnts = np.array([(cl == c).sum() for c in clusters])
    out = np.empty(nboot)
    for b in range(nboot):
        s = rng.integers(0, len(clusters), len(clusters))
        out[b] = sums[s].sum() / cnts[s].sum()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), out


def summarize_slips(H, cl, pay, rng):
    if len(H) == 0:
        return {"n_slips": 0}
    n = H.shape[1]
    k = H.sum(axis=1).astype(int)
    payo = payout_vec(k, pay)
    roi = float(payo.mean() - 1)
    lo, hi, bs = cluster_boot_mean(payo - 1, cl, rng)
    dist = {str(j): float(np.mean(k == j)) for j in range(n + 1)}
    marg = H.mean(axis=0)
    # independent-leg benchmark at the realized average marginal hit rate
    pbar = float(marg.mean())
    # Kelly on the empirical payout distribution
    return {
        "n_slips": int(len(H)),
        "n_clusters": int(len(np.unique(cl))),
        "mean_leg_hit": pbar,
        "leg_hit_rates": [float(x) for x in marg],
        "k_dist": dist,
        "mean_payout": float(payo.mean()),
        "roi": roi,
        "roi_ci95": [lo, hi],
        "indep_roi_at_mean_leg_hit": ev_indep(pay, pbar),
        "payouts": payo,
        "clusters": cl,
    }


def kelly_fraction(payo):
    """Full-Kelly fraction maximizing mean log wealth for the empirical payout distribution."""
    payo = np.asarray(payo, float)
    if payo.mean() <= 1.0:
        return 0.0
    def g(f):
        return -np.mean(np.log(np.maximum(1 + f * (payo - 1), 1e-12)))
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(g, bounds=(0.0, 0.999), method="bounded")
    return float(res.x)


# ---------------------------------------------------------------- correlation-discount stress
DISCOUNT_GRIDS = {
    5: [10.0, 9.0, 8.0, 7.5, 7.0, 6.0, 5.0],
    6: [25.0, 22.0, 20.0, 18.0, 15.0, 12.0, 10.0],
}


def scaled_pay(pay, s):
    return {k: v * s for k, v in pay.items()}


def top_nerfed(pay, top):
    q = dict(pay)
    q[max(q)] = top
    return q


def discount_stress(payo, k, pay, rng, cl):
    n = n_legs(pay)
    mean_pay = float(np.mean(payo))
    # proportional shift: all payout rungs multiplied by s (Underdog-style shifted payout)
    s_star = 1.0 / mean_pay if mean_pay > 0 else np.inf
    # top-rung only nerf: solve top multiplier x such that EV = 0
    top_k = n
    p_top = float(np.mean(k == top_k))
    lower = float(np.mean(np.where(k == top_k, 0.0, payo)))
    x_star = (1.0 - lower) / p_top if p_top > 0 else np.nan
    grid = {}
    for t in DISCOUNT_GRIDS[n]:
        q = top_nerfed(pay, t)
        pp = payout_vec(k, q)
        lo, hi, _ = cluster_boot_mean(pp - 1, cl, rng, 500)
        grid[f"top_{t:g}x"] = {"roi": float(pp.mean() - 1), "roi_ci95": [lo, hi]}
    for s in [1.0, 0.9, 0.8, 0.75, 0.7, 0.6]:
        pp = payo * s
        grid[f"all_rungs_x{s:g}"] = {"roi": float(pp.mean() - 1)}
    return {
        "breakeven_proportional_scale": s_star,
        "breakeven_proportional_top_equiv": s_star * pay[top_k],
        "breakeven_top_rung_multiplier": x_star,
        "grid": grid,
    }


def run_sport(df, templates, xg, train_mask, test_mask, label, rng):
    res = {"label": label, "templates": {}}
    train, test = df[train_mask].copy(), df[test_mask].copy()
    res["n_train_rows"], res["n_test_rows"] = int(len(train)), int(len(test))
    all_t = dict(templates)
    for tname, legs in all_t.items():
        n = len(legs)
        pay = FLEX5 if n == 5 else FLEX6
        out = {}
        scen_list = [("line", None)] + [("balanced", p) for p in SCENARIOS]
        for mode, p in scen_list:
            key = "raw_causal_line" if mode == "line" else f"balanced_{p:.2f}"
            if mode == "line":
                taus = fit_taus(train, legs, 0.5, mode)
            else:
                # scenario lines: shift each leg-type threshold so the evaluation-sample over-rate
                # equals the scenario p (defines "each leg hits p" while keeping joint dependence)
                taus = fit_taus(test, legs, p, mode)
            H, cl, gid = same_game_slips(test, legs, taus)
            s = summarize_slips(H, cl, pay, rng)
            if s["n_slips"]:
                k = H.sum(axis=1).astype(int)
                s["discount"] = discount_stress(s["payouts"], k, pay, rng, cl)
                s["kelly_full"] = kelly_fraction(s["payouts"])
                s["taus"] = taus
            s.pop("payouts", None)
            s.pop("clusters", None)
            out[key] = s
        res["templates"][tname] = out
    for tname, groups in xg.items():
        legs = sorted({l for g in groups for l in g})
        n = sum(len(g) for g in groups)
        pay = FLEX5 if n == 5 else FLEX6
        out = {}
        scen_list = [("line", None)] + [("balanced", p) for p in SCENARIOS]
        for mode, p in scen_list:
            key = "raw_causal_line" if mode == "line" else f"balanced_{p:.2f}"
            if mode == "line":
                taus = fit_taus(train, legs, 0.5, mode)
            else:
                taus = fit_taus(test, legs, p, mode)
            H, cl = cross_game_slips(test, groups, taus, np.random.default_rng(SEED + 1))
            s = summarize_slips(H, cl, pay, rng)
            if s["n_slips"]:
                k = H.sum(axis=1).astype(int)
                s["discount"] = discount_stress(s["payouts"], k, pay, rng, cl)
                s["kelly_full"] = kelly_fraction(s["payouts"])
                s["taus"] = taus
            s.pop("payouts", None)
            s.pop("clusters", None)
            out[key] = s
        res["templates"][tname] = out
    return res



# ---------------------------------------------------------------- Kalshi sharp-line hurdle
MON = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10,
       "NOV": 11, "DEC": 12}
TEAM_MAP = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}


def _fval(d, k):
    if not isinstance(d, dict):
        return np.nan
    v = d.get(k)
    return float(v) if v is not None else np.nan


def nfl_kalshi_panel():
    g = pd.read_csv(PP / "games.csv")
    g = g[g.season == 2026].copy()
    tz = ZoneInfo("America/New_York")
    g["kick_ts"] = [int(dt.datetime.fromisoformat(f"{r.gameday} {r.gametime}").replace(tzinfo=tz).timestamp())
                   for r in g.itertuples()]
    candles = json.loads(gzip.decompress((S89 / "candles_panel.json.gz").read_bytes()))
    rows = []
    for s in ["KXNFLRECYDS", "KXNFLREC", "KXNFLRSHYDS"]:
        live = json.loads(gzip.decompress((S89 / f"settled_live_{s}.json.gz").read_bytes()))["markets"]
        for m in live:
            if m["ticker"] not in candles or m.get("result") not in ("yes", "no"):
                continue
            e = m["event_ticker"].split("-")[1]
            ed = dt.date(2000 + int(e[:2]), MON[e[2:5]], int(e[5:7]))
            t = e[7:]
            game = None
            for i in range(2, len(t) - 1):
                x, y = TEAM_MAP.get(t[:i], t[:i]), TEAM_MAP.get(t[i:], t[i:])
                for dd in (ed, ed - dt.timedelta(days=1)):
                    mm = g[(g.gameday == str(dd)) & (((g.away_team == x) & (g.home_team == y))
                                                     | ((g.away_team == y) & (g.home_team == x)))]
                    if len(mm) == 1:
                        game = mm.iloc[0]
                        break
                if game is not None:
                    break
            if game is None:
                continue
            kick = int(game.kick_ts)
            cs = sorted(candles[m["ticker"]], key=lambda c: c["end_period_ts"])
            row = {"series": s, "ticker": m["ticker"], "player_key": m["ticker"].split("-")[2],
                   "event": m["event_ticker"], "game_id": game.game_id, "week": int(game.week),
                   "strike": pd.to_numeric(m["ticker"].rsplit("-", 1)[-1], errors="coerce"),
                   "y": 1.0 if m["result"] == "yes" else 0.0,
                   "volume": float(m.get("volume_fp") or 0)}
            for h, lab in [(2.0, "2h"), (0.5, "30m")]:
                best = None
                for c in cs:
                    if c["end_period_ts"] <= kick - int(h * 3600):
                        best = c
                if best is None:
                    row[f"mid_{lab}"] = np.nan
                    continue
                b = _fval(best.get("yes_bid"), "close_dollars")
                a = _fval(best.get("yes_ask"), "close_dollars")
                age = (kick - int(h * 3600) - best["end_period_ts"]) / 3600
                ok = np.isfinite(a) and np.isfinite(b) and b > 0 and a < 1 and a >= b and age <= 12
                row[f"mid_{lab}"] = (a + b) / 2 if ok else np.nan
                row[f"spread_{lab}"] = a - b if ok else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def nba_kalshi_panel():
    p = pd.read_parquet(S90 / "eval_panel.parquet")
    p = p[p.result.isin(["yes", "no"])].copy()
    out = pd.DataFrame({
        "series": p.series, "ticker": p.ticker, "player_key": p.athlete_id.astype(str),
        "event": p.event_ticker, "game_id": p.espn_event_id.astype(str), "week": p.game_date_et.astype(str),
        "strike": p.floor_strike, "y": (p.result == "yes").astype(float), "volume": p.volume_fp,
    })
    for lab in ("2h", "30m"):
        ok = p[f"bid_{lab}"].notna() & p[f"ask_{lab}"].notna() & (p[f"bid_{lab}"] > 0) & (p[f"ask_{lab}"] < 1) \
            & (p[f"spread_{lab}"] <= 0.10)
        out[f"mid_{lab}"] = np.where(ok, p[f"mid_{lab}"], np.nan)
        out[f"spread_{lab}"] = np.where(ok, p[f"spread_{lab}"], np.nan)
    return out


def main_line_hurdle(panel, lab, hurdle):
    """Per player-game-series, the strike whose mid is closest to 50c is the 'main line'.
    Report how far the main line's favoured side is from 50%, and how often it clears `hurdle`."""
    v = panel[panel[f"mid_{lab}"].notna()].copy()
    v["dist"] = (v[f"mid_{lab}"] - 0.5).abs()
    idx = v.groupby(["series", "game_id", "player_key"])["dist"].idxmin()
    ml = v.loc[idx].copy()
    ml["fav_p"] = np.maximum(ml[f"mid_{lab}"], 1 - ml[f"mid_{lab}"])
    ml["fav_win"] = np.where(ml[f"mid_{lab}"] >= 0.5, ml.y, 1 - ml.y)
    res = {"horizon": lab, "n_player_stat_games": int(len(ml)), "n_strike_markets": int(len(v))}
    res["median_abs_mid_minus_50_c"] = float(100 * ml.dist.median())
    res["mean_fav_p"] = float(ml.fav_p.mean())
    res["share_main_line_within_2c_of_50"] = float((ml.dist <= 0.02).mean())
    res["share_main_line_within_4c_of_50"] = float((ml.dist <= 0.04).mean())
    for h in sorted({0.5425, round(hurdle, 4), 0.55, 0.5774}):
        res[f"share_fav_p_ge_{h:.4f}"] = float((ml.fav_p >= h - 1e-9).mean())
    # calibration of the favoured side on main lines
    res["fav_side_realized_hit"] = float(ml.fav_win.mean())
    # ladder interpolation: does any strike straddle 50c (one >= 50, next <= 50)? then a half-point
    # DFS line between strikes would be near 50 even if no single strike is.
    strad = 0
    grp = 0
    for _, gg in v.groupby(["series", "game_id", "player_key"]):
        grp += 1
        mids = gg.sort_values("strike")[f"mid_{lab}"].values
        if len(mids) >= 2 and np.any((mids[:-1] - 0.5) * (mids[1:] - 0.5) <= 0):
            strad += 1
    res["share_ladders_straddling_50"] = strad / grp if grp else np.nan
    by_series = {}
    for s, gg in ml.groupby("series"):
        by_series[s] = {"n": int(len(gg)), "median_abs_mid_minus_50_c": float(100 * gg.dist.median()),
                        "share_fav_p_ge_0.5425": float((gg.fav_p >= 0.5425 - 1e-9).mean()),
                        "fav_side_realized_hit": float(gg.fav_win.mean()),
                        "mean_fav_p": float(gg.fav_p.mean())}
    res["by_series"] = by_series
    return res, ml


def ladder_pair_correlation(panel, lab):
    """Empirical correlation of Kalshi-settled outcomes for same-game legs at main-line strikes:
    used to check whether real market lines show the same co-movement as causal-median lines."""
    return None



def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def pair_table(df, pairs, rng):
    out = []
    for name, a, b, kind in pairs:
        r = pair_stats(df, a, b, rng, NBOOT)
        r.update({"pair": name, "kind": kind})
        out.append(r)
    return out


def main():
    rng = np.random.default_rng(SEED)
    results = {"breakeven": breakeven_table()}
    nfl = build_nfl_legs()
    nba = build_nba_legs()
    results["data"] = {
        "nfl_team_games": int(len(nfl)), "nfl_games": int(nfl.game_id.nunique()),
        "nfl_seasons": sorted(int(x) for x in nfl.season.unique()),
        "nba_team_games": int(len(nba)), "nba_games": int(nba.game_id.nunique()),
        "nba_dates": [int(nba.date.min()), int(nba.date.max())],
    }
    results["nfl_pairs_all"] = pair_table(nfl, NFL_PAIRS, rng)
    results["nba_pairs_all"] = pair_table(nba, NBA_PAIRS, rng)
    nfl_test = nfl[nfl.season >= 2024]
    dates = np.sort(nba.date.unique())
    cut = dates[len(dates) // 2]
    nba_test = nba[nba.date >= cut]
    results["nfl_pairs_test"] = pair_table(nfl_test, NFL_PAIRS, rng)
    results["nba_pairs_test"] = pair_table(nba_test, NBA_PAIRS, rng)
    results["nfl_slips"] = run_sport(nfl, NFL_TEMPLATES, NFL_XG, nfl.season <= 2023, nfl.season >= 2024, "NFL", rng)
    results["nba_slips"] = run_sport(nba, NBA_TEMPLATES, NBA_XG, nba.date < cut, nba.date >= cut, "NBA", rng)
    results["nba_slips"]["cut_date"] = int(cut)
    nk, bk = nfl_kalshi_panel(), nba_kalshi_panel()
    kh = {}
    for pan, nm in [(nk, "NFL"), (bk, "NBA")]:
        for lab in ("2h", "30m"):
            rr, _ = main_line_hurdle(pan, lab, 0.5425)
            kh[f"{nm}_{lab}"] = rr
    results["kalshi_hurdle"] = kh
    OUT_JSON.write_text(json.dumps(clean(results), indent=1))
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
