#!/usr/bin/env python3
"""
Multi-season causal OOS falsification of NFL passing-volume (Pass Attempts,
Pass Completions, Receptions, Rush Attempts) DFS pick'em correlation stacks,
2019-2026 nflverse player-week stats, with an apples-to-apples yardage benchmark.

Player selection (starting QB, top pass catchers, lead RB) is strictly causal:
ranked by prior-game rolling usage only, never by realized game stats.
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/tofuinparis/Projects/sports")
DATA = ROOT / "data" / "spl163"
PANEL = DATA / "nfl_team_game_volume_panel_2019_2026.parquet"
SUMMARY = DATA / "results_summary.json"
REPORT = ROOT / "research" / "NFL_PASSING_VOLUME_DFS_FALSIFICATION.md"
LIVE = DATA / "live_mnf_board.json.gz"

N_BOOT = 2000
SEED = 16301
WINDOW = 8
MIN_PRIOR = 3
IS_SEASONS = (2019, 2020, 2021)

PAY_PP6 = {6: 25.0, 5: 2.0, 4: 0.4}
PAY_PP5 = {5: 10.0, 4: 2.0, 3: 0.4}
PAY_UD5 = {5: 10.0, 4: 2.5}
REGIMES = ("oos_exact_50", "oos_exact_485", "oos_exact_470", "cal_disc_50")

STATS = ["attempts", "completions", "passing_yards", "receptions", "targets", "receiving_yards", "carries", "rushing_yards"]
KEEP = ["player_id", "position", "season", "week", "season_type", "game_id", "team", "opponent_team"] + STATS


def payout(hits, pm, top_hc=1.0, scale=1.0):
    top = max(pm)
    out = np.zeros(len(hits))
    for k, m in pm.items():
        out[hits == k] = m * scale * (top_hc if k == top else 1.0)
    return out - 1.0


def breakevens(hits, pm):
    top = max(pm)
    p_top = float(np.mean(hits == top))
    non_top = sum(float(np.mean(hits == k)) * m for k, m in pm.items() if k != top)
    tot = non_top + p_top * pm[top]
    be_top = (1.0 - non_top) / p_top if p_top > 0 else float("inf")
    be_scale = 1.0 / tot if tot > 0 else float("inf")
    return be_top, be_scale


def boot_ci(v, c, rng):
    if len(v) == 0:
        return float("nan"), float("nan")
    u, inv = np.unique(c, return_inverse=True)
    n = len(u)
    s = np.bincount(inv, weights=v, minlength=n)
    k = np.bincount(inv, minlength=n).astype(float)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    bm = s[idx].sum(1) / np.maximum(k[idx].sum(1), 1)
    return float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


# ---------------------------------------------------------------- panel build
def source_files():
    files = []
    for y in range(2019, 2027):
        cands = [DATA / f"stats_player_week_{y}.parquet",
                 ROOT / "data" / "spl95" / f"stats_player_week_{y}.parquet",
                 ROOT / "data" / "player_props" / f"stats_player_week_{y}.parquet"]
        f = next((c for c in cands if c.exists()), None)
        if f is None:
            raise FileNotFoundError(y)
        files.append((y, f))
    return files


def build_panel():
    compact_players = DATA / "nfl_player_game_offense_2019_2026.parquet"
    if compact_players.exists():
        s = pd.read_parquet(compact_players)
        for c in ["position", "season_type", "game_id", "team", "opponent_team"]:
            s[c] = s[c].astype(str)
    else:
        frames = []
        for y, f in source_files():
            d = pd.read_parquet(f, columns=KEEP)
            frames.append(d)
        s = pd.concat(frames, ignore_index=True)
    for c in STATS:
        s[c] = s[c].fillna(0).astype(float)
    g = pd.read_csv(ROOT / "data" / "player_props" / "games.csv")
    g = g[g.season.between(2019, 2026) & g.home_score.notna()].copy()
    g["gameday"] = pd.to_datetime(g["gameday"])
    g = g.sort_values(["gameday", "gametime", "game_id"]).reset_index(drop=True)
    order = {gid: i for i, gid in enumerate(g.game_id)}
    s = s[s.game_id.isin(order)].copy()
    s["gord"] = s.game_id.map(order)

    # per (game, team) player rows
    by_gt = defaultdict(list)
    for r in s.itertuples(index=False):
        by_gt[(r.game_id, r.team)].append(r)

    # weekly rosters: candidate pool = players listed ACT on the team that week (roster +
    # inactives are public before kickoff/DFS lock). Never uses game stats.
    ros = pd.read_parquet(DATA / "rosters_skill_act_ina_2019_2026.parquet")
    for c in ["team", "position", "status", "gsis_id"]:
        ros[c] = ros[c].astype(str)
    ros = ros[ros.status.isin(["ACT"])]
    roster_pool = defaultdict(list)
    for rr in ros.itertuples(index=False):
        roster_pool[(int(rr.season), int(rr.week), rr.team)].append((rr.gsis_id, rr.position, rr.status))
    diag_roster_rows = len(ros)

    phist = defaultdict(lambda: deque(maxlen=WINDOW))
    ppos = {}
    plast = {}
    roster_pos = {}
    team_hist = defaultdict(lambda: deque(maxlen=WINDOW))
    team_def = defaultdict(lambda: deque(maxlen=WINDOW))
    rows = []
    diag = defaultdict(int)
    for gi, gm in g.iterrows():
        gid = gm.game_id
        for team, opp, is_home in ((gm.home_team, gm.away_team, 1), (gm.away_team, gm.home_team, 0)):
            cur = {r.player_id: r for r in by_gt.get((gid, team), [])}
            # causal candidate pool from that week's roster (ACT/INA), positions from roster
            rp = roster_pool.get((int(gm.season), int(gm.week), team), [])
            pool = {pid for pid, pos, st in rp}
            for pid, pos, st in rp:
                roster_pos[pid] = pos
            def roll(pid, stat):
                h = phist[pid]
                return float(np.mean([x[stat] for x in h])) if len(h) else np.nan
            qbs = [p for p in pool if roster_pos.get(p) == "QB" and len(phist[p]) >= 1]
            qbs = [p for p in qbs if roll(p, "attempts") > 0]
            qbs.sort(key=lambda p: (roll(p, "attempts"), len(phist[p])), reverse=True)
            cats = [p for p in pool if roster_pos.get(p) in ("WR", "TE", "RB", "FB") and len(phist[p]) >= MIN_PRIOR]
            cats = [p for p in cats if roll(p, "targets") > 0]
            cats.sort(key=lambda p: (roll(p, "targets"), roll(p, "receptions")), reverse=True)
            rbs = [p for p in pool if roster_pos.get(p) in ("RB", "FB") and len(phist[p]) >= MIN_PRIOR]
            rbs = [p for p in rbs if roll(p, "carries") > 0]
            rbs.sort(key=lambda p: roll(p, "carries"), reverse=True)

            diag["team_games"] += 1
            rec = None
            if qbs and len(cats) >= 3 and rbs:
                qb = qbs[0]
                if len(phist[qb]) >= MIN_PRIOR:
                    spread = gm.spread_line  # >0 => home favored
                    if pd.isna(spread):
                        tf = 0.0
                    else:
                        tf = float(spread) if is_home else -float(spread)
                    tot = float(gm.total_line) if not pd.isna(gm.total_line) else 44.0
                    th = team_hist[team]
                    oh = team_hist[opp]
                    td = team_def[opp]
                    rec = {
                        "game_id": gid, "season": int(gm.season), "week": int(gm.week), "game_type": gm.game_type,
                        "gameday": gm.gameday.strftime("%Y-%m-%d"), "team": team, "opp": opp, "is_home": is_home,
                        "team_fav_spread": tf, "total_line": tot,
                        "team_roll_att": float(np.mean([x["att"] for x in th])) if th else np.nan,
                        "opp_roll_att": float(np.mean([x["att"] for x in oh])) if oh else np.nan,
                        "opp_roll_att_allowed": float(np.mean(list(td))) if td else np.nan,
                        "team_roll_rush": float(np.mean([x["rush"] for x in th])) if th else np.nan,
                    }
                    def put(slot, pid, stats):
                        r = cur.get(pid)
                        rec[f"{slot}_id"] = pid
                        rec[f"{slot}_pos"] = roster_pos.get(pid)
                        rec[f"{slot}_played"] = int(r is not None)
                        for st in stats:
                            rec[f"{slot}_roll_{st}"] = roll(pid, st)
                            rec[f"{slot}_{st}"] = float(getattr(r, st)) if r is not None else 0.0
                    put("qb", qb, ["attempts", "completions", "passing_yards", "carries"])
                    for j in range(3):
                        put(f"c{j+1}", cats[j], ["receptions", "targets", "receiving_yards"])
                    put("c4", cats[3] if len(cats) >= 4 else None, ["receptions", "targets", "receiving_yards"]) if len(cats) >= 4 else None
                    put("rb", rbs[0], ["carries", "rushing_yards", "receptions"])
                    # realized primary passer (diagnostic only, never used for selection)
                    passers = sorted(cur.values(), key=lambda r: r.attempts, reverse=True)
                    rec["realized_top_passer"] = passers[0].player_id if passers and passers[0].attempts > 0 else None
                    rows.append(rec)
                    diag["eligible_team_games"] += 1
                    if rec["qb_played"] == 0:
                        diag["qb_dnp"] += 1
                    elif rec["realized_top_passer"] != qb:
                        diag["qb_not_primary_passer"] += 1
            # ---- update histories AFTER the game
            tatt = sum(r.attempts for r in cur.values())
            tcmp = sum(r.completions for r in cur.values())
            trush = sum(r.carries for r in cur.values())
            team_hist[team].append({"att": tatt, "cmp": tcmp, "rush": trush})
            team_def[team].append(sum(r.attempts for r in by_gt.get((gid, opp), [])))
            # rostered ACT players with no stat line dressed but recorded nothing (or were
            # benched): append a zero game so stale usage decays causally for FUTURE games.
            for pid in pool:
                if pid not in cur and len(phist[pid]):
                    phist[pid].append({st: 0.0 for st in STATS})
            for pid, r in cur.items():
                phist[pid].append({st: float(getattr(r, st)) for st in STATS})
                if isinstance(r.position, str):
                    ppos[pid] = r.position
                plast[pid] = (team, gi)
    panel = pd.DataFrame(rows)
    return panel, dict(diag), g


# ---------------------------------------------------------------- lines
LEGS = {
    # leg name: (slot, stat, feature builder key)
    "qb_att": ("qb", "attempts"), "qb_cmp": ("qb", "completions"), "qb_pyd": ("qb", "passing_yards"),
    "c1_rec": ("c1", "receptions"), "c2_rec": ("c2", "receptions"), "c3_rec": ("c3", "receptions"),
    "c1_ryd": ("c1", "receiving_yards"), "c2_ryd": ("c2", "receiving_yards"), "c3_ryd": ("c3", "receiving_yards"),
    "rb_car": ("rb", "carries"),
}


def fit_lines(panel, is_mask):
    out = panel.copy()
    info = {}
    for leg, (slot, stat) in LEGS.items():
        y = out[f"{slot}_{stat}"].astype(float)
        y = y.where(out[f"{slot}_played"].fillna(0) == 1, np.nan)  # DNP/void excluded from fit
        feats = [out[f"{slot}_roll_{stat}"].astype(float)]
        if slot == "qb":
            feats += [out["team_roll_att"], out["opp_roll_att_allowed"], out["team_fav_spread"], out["total_line"]]
        elif slot.startswith("c"):
            feats += [out[f"{slot}_roll_targets"], out["team_roll_att"], out["opp_roll_att_allowed"], out["team_fav_spread"], out["total_line"]]
        else:
            feats += [out["team_roll_rush"], out["team_fav_spread"], out["total_line"]]
        X = np.column_stack([np.ones(len(out))] + [f.to_numpy(dtype=float) for f in feats])
        ok = np.isfinite(X).all(1) & np.isfinite(y.to_numpy())
        tr = ok & is_mask
        beta, *_ = np.linalg.lstsq(X[tr], y.to_numpy()[tr], rcond=None)
        pred = np.where(ok, X @ beta, np.nan)
        out[f"{leg}_pred"] = pred
        out[f"{leg}_y"] = y
        out[f"{leg}_resid"] = y - pred
        # discrete .5 line: shift chosen on IS only
        best, berr = 0.0, 9.0
        yi, pi = y.to_numpy()[tr], pred[tr]
        for dlt in np.linspace(-3, 3, 241):
            hr = float(np.mean(yi > (np.floor(pi + dlt) + 0.5)))
            if abs(hr - 0.5) < berr:
                berr, best = abs(hr - 0.5), float(dlt)
        out[f"{leg}_disc"] = np.floor(pred + best) + 0.5
        oos = ok & ~is_mask
        yo, po = y.to_numpy()[oos], pred[oos]
        info[leg] = {"beta": [round(float(b), 4) for b in beta], "disc_shift": best,
                     "r2_is": float(1 - np.sum((yi - pi) ** 2) / np.sum((yi - yi.mean()) ** 2)),
                     "r2_oos": float(1 - np.sum((yo - po) ** 2) / np.sum((yo - po.mean()) ** 2)),
                     "mae_oos": float(np.mean(np.abs(yo - po)))}
    return out, info


def leg_bools(df, legs, regime, rng):
    O, U = {}, {}
    for leg in legs:
        y = df[f"{leg}_y"].to_numpy(float)
        if regime == "cal_disc_50":
            line = df[f"{leg}_disc"].to_numpy(float)
            O[leg] = y > line
            U[leg] = y < line
        else:
            q = {"oos_exact_50": 0.5, "oos_exact_485": 0.485, "oos_exact_470": 0.47}[regime]
            res = df[f"{leg}_resid"].to_numpy(float) + rng.normal(0, 1e-6, len(df))
            O[leg] = res > np.quantile(res, 1 - q)
            U[leg] = res < np.quantile(res, q)
    return O, U


def summarize(name, hits, clusters, pm, leg_hrs, rng, extra=None):
    hits = np.asarray(hits)
    rois = payout(hits, pm)
    lo, hi = boot_ci(rois, np.asarray(clusters), rng)
    bt, bs = breakevens(hits, pm)
    top = max(pm)
    ptop = float(np.mean(hits == top))
    d = {"name": name, "n": int(len(hits)), "n_clusters": int(len(np.unique(clusters))),
         "mean_leg_hr": float(np.mean(leg_hrs)) if leg_hrs else float("nan"),
         "roi": float(np.mean(rois)), "ci_lo": lo, "ci_hi": hi, "p_top": ptop,
         "lift": ptop / max(float(np.prod(leg_hrs)), 1e-12) if leg_hrs else float("nan"),
         "be_top": bt, "be_scale": bs,
         "hit_dist": {int(k): float(np.mean(hits == k)) for k in range(top + 1)},
         "hc_top_only": {f"{h:.2f}": float(np.mean(payout(hits, pm, top_hc=h))) for h in (0.85, 0.75, 0.65, 0.55)},
         "hc_all_rungs": {f"{h:.2f}": float(np.mean(payout(hits, pm, scale=h))) for h in (0.85, 0.75, 0.65, 0.55)}}
    if extra:
        d.update(extra)
    return d


def main():
    rng = np.random.default_rng(SEED)
    DATA.mkdir(parents=True, exist_ok=True)
    panel, diag, games = build_panel()
    panel.to_parquet(PANEL, compression="zstd", index=False)
    print("panel", panel.shape, diag, PANEL.stat().st_size)

    # wide game-level: side A = away, side B = home
    A = panel[panel.is_home == 0].add_prefix("A_")
    B = panel[panel.is_home == 1].add_prefix("B_")
    W = A.merge(B, left_on="A_game_id", right_on="B_game_id", how="inner")
    W["game_id"] = W["A_game_id"]
    W["season"] = W["A_season"]
    W["week"] = W["A_week"]
    W["cluster"] = W["season"].astype(str) + "_" + W["week"].astype(str).str.zfill(2)
    # rename leg columns to side_leg
    # Build leg columns on wide frame
    def wide_leg(df):
        for side in ("A", "B"):
            for leg, (slot, stat) in LEGS.items():
                df[f"{side}_{leg}_y"] = df.get(f"{side}_{slot}_{stat}")
                df[f"{side}_{leg}_roll"] = df.get(f"{side}_{slot}_roll_{stat}")
        return df
    # simpler: compute lines on long panel then pivot
    is_mask_long = panel.season.isin(IS_SEASONS).to_numpy()
    lp, linfo = fit_lines(panel, is_mask_long)
    cols = ["game_id", "team"] + [c for c in lp.columns if any(c.startswith(l + "_") and c.split(l + "_")[1] in ("pred", "y", "resid", "disc") for l in LEGS)]
    la = lp[lp.is_home == 0][cols].drop(columns="team").add_prefix("A_")
    lb = lp[lp.is_home == 1][cols].drop(columns="team").add_prefix("B_")
    W = W.merge(la, left_on="game_id", right_on="A_game_id").merge(lb, left_on="game_id", right_on="B_game_id")

    # validity: all required selected players played (DNP => prop voided)
    need = ["qb", "c1", "c2", "c3", "rb"]
    valid = np.ones(len(W), bool)
    for side in ("A", "B"):
        for sl in need:
            valid &= W[f"{side}_{sl}_played"].fillna(0).to_numpy() == 1
        for leg in LEGS:
            valid &= np.isfinite(W[f"{side}_{leg}_pred"].to_numpy(float))
    diag["wide_games_both_eligible"] = int(len(W))
    diag["wide_games_valid_played"] = int(valid.sum())
    W = W[valid].reset_index(drop=True)
    is_mask = W.season.isin(IS_SEASONS).to_numpy()
    OOS = W[~is_mask].reset_index(drop=True)
    IS = W[is_mask].reset_index(drop=True)
    diag["is_games"] = int(len(IS)); diag["oos_games"] = int(len(OOS))
    diag["oos_by_season"] = {int(k): int(v) for k, v in OOS.season.value_counts().sort_index().items()}
    diag["is_by_season"] = {int(k): int(v) for k, v in IS.season.value_counts().sort_index().items()}
    print(diag)

    results = {"diag": diag, "line_models": linfo, "regimes": {}, "by_season": {}, "corr": {}, "pairs": {}}

    all_legs = [f"{s}_{l}" for s in ("A", "B") for l in LEGS]

    # ---------- correlations on OOS residuals
    res_mat = np.column_stack([OOS[f"{l}_resid"].to_numpy(float) for l in all_legs])
    ranks = np.column_stack([pd.Series(res_mat[:, j]).rank().to_numpy() for j in range(res_mat.shape[1])])
    rho = np.corrcoef(ranks, rowvar=False)
    legO, legU = leg_bools(OOS, all_legs, "oos_exact_485", rng)
    bm = np.column_stack([legO[l].astype(float) for l in all_legs])
    phi = np.corrcoef(bm, rowvar=False)
    idx = {l: i for i, l in enumerate(all_legs)}
    def pair(a, b):
        return {"rho": round(float(rho[idx[a], idx[b]]), 4), "phi": round(float(phi[idx[a], idx[b]]), 4)}
    cp = {}
    for s, o in (("A", "B"), ("B", "A")):
        for c in ("c1", "c2", "c3"):
            cp[f"{s}_qb_cmp~{s}_{c}_rec"] = pair(f"{s}_qb_cmp", f"{s}_{c}_rec")
            cp[f"{s}_qb_att~{s}_{c}_rec"] = pair(f"{s}_qb_att", f"{s}_{c}_rec")
            cp[f"{s}_qb_pyd~{s}_{c}_ryd"] = pair(f"{s}_qb_pyd", f"{s}_{c}_ryd")
        for c in ("c1", "c2", "c3"):
            cp[f"{s}_qb_cmp~{o}_{c}_rec"] = pair(f"{s}_qb_cmp", f"{o}_{c}_rec")
            cp[f"{s}_qb_att~{o}_{c}_rec"] = pair(f"{s}_qb_att", f"{o}_{c}_rec")
        cp[f"{s}_qb_cmp~{o}_qb_cmp"] = pair(f"{s}_qb_cmp", f"{o}_qb_cmp")
        cp[f"{s}_qb_att~{o}_qb_att"] = pair(f"{s}_qb_att", f"{o}_qb_att")
        cp[f"{s}_qb_pyd~{o}_qb_pyd"] = pair(f"{s}_qb_pyd", f"{o}_qb_pyd")
        cp[f"{s}_qb_cmp~{o}_rb_car"] = pair(f"{s}_qb_cmp", f"{o}_rb_car")
        cp[f"{s}_qb_att~{s}_qb_cmp"] = pair(f"{s}_qb_att", f"{s}_qb_cmp")
        cp[f"{s}_rb_car~{s}_qb_cmp"] = pair(f"{s}_rb_car", f"{s}_qb_cmp")
        for c in ("c1", "c2"):
            cp[f"{s}_{c}_rec~{o}_{c}_rec"] = pair(f"{s}_{c}_rec", f"{o}_{c}_rec")
    for i in range(1, 4):
        for j in range(i + 1, 4):
            cp[f"A_c{i}_rec~A_c{j}_rec"] = pair(f"A_c{i}_rec", f"A_c{j}_rec")
    results["corr"]["pairs"] = cp
    results["corr"]["legs"] = all_legs
    results["corr"]["rho_matrix"] = [[round(float(x), 3) for x in r] for r in rho]
    results["corr"]["phi_matrix"] = [[round(float(x), 3) for x in r] for r in phi]
    # team total pass volume link
    tt = OOS["A_qb_att_y"] + OOS["B_qb_att_y"]
    results["corr"]["game_total_attempts_std"] = float(tt.std())

    # ---------- topologies
    def evaluate(D, regime, rng):
        L_O, L_U = leg_bools(D, all_legs, regime, rng)
        cl = D["cluster"].to_numpy()
        n = len(D)
        out = {}
        I = lambda x: x.astype(int)
        hr = lambda *xs: [float(np.mean(x)) for x in xs]

        # shuffled cross-game control within (season, week): each leg from a different game
        def ctrl(legs_list):
            hits = np.zeros(0, int); cc = []
            for c in np.unique(cl):
                m = np.where(cl == c)[0]
                if len(m) < len(legs_list):
                    continue
                perm = rng.permutation(m)
                h = np.zeros(len(m), int)
                for j, lg in enumerate(legs_list):
                    h += I(lg[np.roll(perm, -j)])
                hits = np.concatenate([hits, h]); cc += [c] * len(m)
            return hits, np.array(cc)

        # 1-game shootout / slog
        for tag, q in (("VOL", "qb_cmp"), ("ATT", "qb_att")):
            legsO = [L_O[f"A_{q}"], L_O["A_c1_rec"], L_O["A_c2_rec"], L_O[f"B_{q}"], L_O["B_c1_rec"], L_O["B_c2_rec"]]
            legsU = [L_U[f"A_{q}"], L_U["A_c1_rec"], L_U["A_c2_rec"], L_U[f"B_{q}"], L_U["B_c1_rec"], L_U["B_c2_rec"]]
            hO = sum(I(x) for x in legsO); hU = sum(I(x) for x in legsU)
            cO, cOc = ctrl(legsO)
            out[f"NFL-{tag}-1G-O"] = summarize(f"NFL-{tag}-1G-O", hO, cl, PAY_PP6, hr(*legsO), rng)
            out[f"NFL-{tag}-1G-U"] = summarize(f"NFL-{tag}-1G-U", hU, cl, PAY_PP6, hr(*legsU), rng)
            if tag == "VOL":
                out["CTRL-6P-O"] = summarize("CTRL-6P-O", cO, cOc, PAY_PP6, hr(*legsO), rng)
                # 5-pick versions: QB-A cmp + 2A rec + QB-B cmp + B c1 rec
                l5O = legsO[:5]; l5U = legsU[:5]
                h5O = sum(I(x) for x in l5O); h5U = sum(I(x) for x in l5U)
                out["NFL-VOL-5P-O-PP"] = summarize("NFL-VOL-5P-O-PP", h5O, cl, PAY_PP5, hr(*l5O), rng)
                out["NFL-VOL-5P-O-UD"] = summarize("NFL-VOL-5P-O-UD", h5O, cl, PAY_UD5, hr(*l5O), rng)
                out["NFL-VOL-5P-U-PP"] = summarize("NFL-VOL-5P-U-PP", h5U, cl, PAY_PP5, hr(*l5U), rng)
                out["NFL-VOL-5P-U-UD"] = summarize("NFL-VOL-5P-U-UD", h5U, cl, PAY_UD5, hr(*l5U), rng)
                # 3-receiver variant per side not possible with 6 picks; instead QB + 3 rec one team + QB + 1 rec other (4+2 within game)
                l42 = [L_O["A_qb_cmp"], L_O["A_c1_rec"], L_O["A_c2_rec"], L_O["A_c3_rec"], L_O["B_qb_cmp"], L_O["B_c1_rec"]]
                out["NFL-VOL-1G-42-SAME"] = summarize("NFL-VOL-1G-42-SAME", sum(I(x) for x in l42), cl, PAY_PP6, hr(*l42), rng)
        # yardage benchmark
        yO = [L_O["A_qb_pyd"], L_O["A_c1_ryd"], L_O["A_c2_ryd"], L_O["B_qb_pyd"], L_O["B_c1_ryd"], L_O["B_c2_ryd"]]
        yU = [L_U["A_qb_pyd"], L_U["A_c1_ryd"], L_U["A_c2_ryd"], L_U["B_qb_pyd"], L_U["B_c1_ryd"], L_U["B_c2_ryd"]]
        out["NFL-YDS-1G-O"] = summarize("NFL-YDS-1G-O", sum(I(x) for x in yO), cl, PAY_PP6, hr(*yO), rng)
        out["NFL-YDS-1G-U"] = summarize("NFL-YDS-1G-U", sum(I(x) for x in yU), cl, PAY_PP6, hr(*yU), rng)

        # asymmetric script: underdog = passing team (A*), favorite = running team (B*)
        fa = D["A_team_fav_spread"].to_numpy(float)  # >0 => A favored
        dog_is_A = fa < 0
        fav_is_A = fa > 0
        okg = fa != 0
        def pick(sideA_arr, sideB_arr, use_A):
            return np.where(use_A, sideA_arr, sideB_arr)
        for tag, q in (("VOL", "qb_cmp"), ("ATT", "qb_att")):
            dog = [pick(L_O[f"A_{q}"], L_O[f"B_{q}"], dog_is_A)] + [pick(L_O[f"A_c{k}_rec"], L_O[f"B_c{k}_rec"], dog_is_A) for k in (1, 2, 3)]
            fav = [pick(L_O["A_rb_car"], L_O["B_rb_car"], fav_is_A), pick(L_U[f"A_{q}"], L_U[f"B_{q}"], fav_is_A)]
            h = sum(I(x) for x in dog + fav)
            out[f"NFL-{tag}-1G-42"] = summarize(f"NFL-{tag}-1G-42", h[okg], cl[okg], PAY_PP6, hr(*[x[okg] for x in dog + fav]), rng)
            # reverse orientation control: favorite passing MORE, dog RB carries MORE, dog QB LESS
            dog2 = [pick(L_O[f"A_{q}"], L_O[f"B_{q}"], fav_is_A)] + [pick(L_O[f"A_c{k}_rec"], L_O[f"B_c{k}_rec"], fav_is_A) for k in (1, 2, 3)]
            fav2 = [pick(L_O["A_rb_car"], L_O["B_rb_car"], dog_is_A), pick(L_U[f"A_{q}"], L_U[f"B_{q}"], dog_is_A)]
            h2 = sum(I(x) for x in dog2 + fav2)
            out[f"NFL-{tag}-1G-42-REV"] = summarize(f"NFL-{tag}-1G-42-REV", h2[okg], cl[okg], PAY_PP6, hr(*[x[okg] for x in dog2 + fav2]), rng)

        # 2-game pairs within (season, week)
        prng = np.random.default_rng(SEED + 7)
        pairs = []
        for c in np.unique(cl):
            m = np.where(cl == c)[0]
            if len(m) < 2:
                continue
            m = m.copy(); prng.shuffle(m)
            for i in range(0, len(m) - 1, 2):
                pairs.append((m[i], m[i + 1]))
        if pairs:
            i1 = np.array([p[0] for p in pairs]); i2 = np.array([p[1] for p in pairs]); pc = cl[i1]
            for tag, q, rc in (("VOL", "qb_cmp", "rec"), ("ATT", "qb_att", "rec"), ("YDS", "qb_pyd", "ryd")):
                for side in ("A", "B"):
                    for dname, LB in (("O", L_O), ("U", L_U)):
                        if tag == "YDS" and dname == "U":
                            continue
                        legs = [LB[f"{side}_{q}"], LB[f"{side}_c1_{rc}"], LB[f"{side}_c2_{rc}"]]
                        h = sum(I(x[i1]) + I(x[i2]) for x in legs)
                        nm = f"NFL-{tag}-2G-{dname}-{side}"
                        out[nm] = summarize(nm, h, pc, PAY_PP6, hr(*[x[i1] for x in legs], *[x[i2] for x in legs]), rng)
                # pooled A and B
            # 4TEAM hybrid: game1 away QB + 3 rec MORE, game2 away QB + c1 rec MORE
            for tag, q, rc in (("VOL", "qb_cmp", "rec"), ("ATT", "qb_att", "rec")):
                legs1 = [L_O[f"A_{q}"], L_O[f"A_c1_{rc}"], L_O[f"A_c2_{rc}"], L_O[f"A_c3_{rc}"]]
                legs2 = [L_O[f"A_{q}"], L_O[f"A_c1_{rc}"]]
                h = sum(I(x[i1]) for x in legs1) + sum(I(x[i2]) for x in legs2)
                out[f"NFL-{tag}-4TEAM"] = summarize(f"NFL-{tag}-4TEAM", h, pc, PAY_PP6, hr(*[x[i1] for x in legs1], *[x[i2] for x in legs2]), rng)
            out["_n_pairs"] = len(pairs)
        return out

    for reg in REGIMES:
        results["regimes"][reg] = evaluate(OOS, reg, np.random.default_rng(SEED + 1))
        print(reg, {k: (round(v["roi"], 4), round(v["be_scale"], 3)) for k, v in results["regimes"][reg].items() if isinstance(v, dict)})
    for ssn in sorted(OOS.season.unique()):
        sub = OOS[OOS.season == ssn].reset_index(drop=True)
        ev = evaluate(sub, "oos_exact_485", np.random.default_rng(SEED + 2))
        results["by_season"][int(ssn)] = {k: {"roi": v["roi"], "n": v["n"], "be_scale": v["be_scale"], "ci_lo": v["ci_lo"], "ci_hi": v["ci_hi"]} for k, v in ev.items() if isinstance(v, dict)}
    # IS reference
    results["is_485"] = {k: {"roi": v["roi"], "n": v["n"], "be_scale": v["be_scale"]} for k, v in evaluate(IS, "oos_exact_485", np.random.default_rng(SEED + 3)).items() if isinstance(v, dict)}
    # leg hit rates OOS per regime
    lhr = {}
    for reg in REGIMES:
        LO, LU = leg_bools(OOS, all_legs, reg, np.random.default_rng(SEED + 4))
        lhr[reg] = {l: [float(LO[l].mean()), float(LU[l].mean())] for l in all_legs}
    results["leg_hit_rates"] = lhr
    # discrete push rates
    pr = {}
    for l in all_legs:
        pr[l] = float(np.mean(OOS[f"{l}_y"].to_numpy(float) == OOS[f"{l}_disc"].to_numpy(float)))
    results["disc_push_rate"] = pr
    # DNP sensitivity: include DNP as losses (0 stats) instead of void
    if LIVE.exists():
        with gzip.open(LIVE, "rt") as f:
            results["live_board"] = json.load(f)
    SUMMARY.write_text(json.dumps(results, indent=1, default=float))
    print("saved", SUMMARY, SUMMARY.stat().st_size)


if __name__ == "__main__":
    main()
