#!/usr/bin/env python3
"""NFL spreads & totals: causal EPA/efficiency model vs nflverse closing lines.

$0 offline falsification. Reads/caches free nflverse files under data/spl98/.
Writes data/spl98/results.json. No live orders, no paid APIs.
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "spl98"
CACHE.mkdir(parents=True, exist_ok=True)
SCHED_URL = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.parquet"
SEASONS_PBP = list(range(2015, 2027))
FIRST_FEATURE_SEASON = 2016
OOS_SEASONS = list(range(2021, 2027))
THRESHOLDS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
N_BOOT = 2000
RNG = np.random.default_rng(98)
RELOC = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}


def fetch(url, dest):
    if not dest.exists() or dest.stat().st_size == 0:
        urllib.request.urlretrieve(url, dest)
    return dest


def norm_team(s):
    return s.map(lambda t: RELOC.get(t, t) if isinstance(t, str) else t)


# ---------------------------------------------------------------- data
def load_schedule():
    g = pd.read_csv(fetch(SCHED_URL, CACHE / "games.csv"), low_memory=False)
    g = g[g.season >= 2015].copy()
    g["home_team_n"] = norm_team(g.home_team)
    g["away_team_n"] = norm_team(g.away_team)
    return g


def verify_sign(g):
    s = g[g.home_score.notna() & g.spread_line.notna() & g.home_moneyline.notna() & g.away_moneyline.notna()]
    margin = s.home_score - s.away_score
    hf = s[s.home_moneyline < s.away_moneyline]
    af = s[s.home_moneyline > s.away_moneyline]
    out = {
        "n_games": int(len(s)),
        "corr_spread_line_vs_home_margin": float(np.corrcoef(s.spread_line, margin)[0, 1]),
        "corr_spread_line_vs_result_col": float(np.corrcoef(s.spread_line, s.result)[0, 1]),
        "mean_spread_line_when_home_fav_by_moneyline": float(hf.spread_line.mean()),
        "n_home_fav_by_moneyline": int(len(hf)),
        "mean_spread_line_when_away_fav_by_moneyline": float(af.spread_line.mean()),
        "n_away_fav_by_moneyline": int(len(af)),
        "share_home_fav_ml_with_positive_spread_line": float((hf.spread_line > 0).mean()),
        "examples": s[["game_id", "home_score", "away_score", "result", "home_moneyline", "away_moneyline", "spread_line"]]
        .head(6).to_dict("records"),
    }
    # Convention: positive spread_line => home favored by that many points.
    assert out["corr_spread_line_vs_home_margin"] > 0.3
    assert out["mean_spread_line_when_home_fav_by_moneyline"] > 0 > out["mean_spread_line_when_away_fav_by_moneyline"]
    out["convention"] = "positive spread_line = home favored; home covers if (home_score - away_score) - spread_line > 0"
    return out


def team_game_stats():
    cols = ["game_id", "season", "week", "posteam", "defteam", "epa", "success", "play_type", "yards_gained",
            "interception", "fumble", "fumble_lost", "fumbled_1_team", "yardline_100", "fixed_drive",
            "fixed_drive_result", "qb_dropback"]
    frames = []
    for y in SEASONS_PBP:
        frames.append(pd.read_parquet(fetch(PBP_URL.format(y=y), CACHE / f"play_by_play_{y}.parquet"), columns=cols))
    p = pd.concat(frames, ignore_index=True)
    p["posteam"] = norm_team(p.posteam)
    p["defteam"] = norm_team(p.defteam)
    p["fumbled_1_team"] = norm_team(p.fumbled_1_team)

    pl = p[p.play_type.isin(["pass", "run"]) & p.posteam.notna() & p.epa.notna()].copy()
    pl["is_pass"] = (pl.play_type == "pass").astype(float)
    pl["is_rush"] = (pl.play_type == "run").astype(float)
    pl["expl"] = (((pl.play_type == "pass") & (pl.yards_gained >= 20)) | ((pl.play_type == "run") & (pl.yards_gained >= 10))).astype(float)
    pl["to"] = ((pl.interception == 1) | (pl.fumble_lost == 1)).astype(float)
    pl["epa_pass"] = pl.epa.where(pl.is_pass == 1)
    pl["epa_rush"] = pl.epa.where(pl.is_rush == 1)
    off = pl.groupby(["game_id", "posteam"]).agg(
        plays=("epa", "size"), epa=("epa", "mean"), epa_pass=("epa_pass", "mean"), epa_rush=("epa_rush", "mean"),
        sr=("success", "mean"), expl=("expl", "mean"), to=("to", "sum"), pass_rate=("is_pass", "mean"),
        n_pass=("is_pass", "sum"), n_rush=("is_rush", "sum"),
    ).reset_index().rename(columns={"posteam": "team"})

    # fumbles by fumbling team across all plays (incl. special teams)
    fu = p[(p.fumble == 1) & p.fumbled_1_team.notna()]
    fum = fu.groupby(["game_id", "fumbled_1_team"]).agg(fum=("fumble", "size"), fum_lost=("fumble_lost", "sum")).reset_index()
    fum = fum.rename(columns={"fumbled_1_team": "team"})

    # red-zone trips: drives reaching yardline_100 <= 20; TD = drive result Touchdown
    d = p[p.posteam.notna() & p.fixed_drive.notna()]
    dr = d.groupby(["game_id", "fixed_drive", "posteam"]).agg(min_yl=("yardline_100", "min"), res=("fixed_drive_result", "first")).reset_index()
    rz = dr[dr.min_yl <= 20].groupby(["game_id", "posteam"]).agg(rz_trips=("res", "size"), rz_td=("res", lambda s: (s == "Touchdown").sum())).reset_index()
    rz = rz.rename(columns={"posteam": "team"})

    tg = off.merge(fum, on=["game_id", "team"], how="left").merge(rz, on=["game_id", "team"], how="left")
    for c in ["fum", "fum_lost", "rz_trips", "rz_td"]:
        tg[c] = tg[c].fillna(0.0)
    meta = p.groupby("game_id").agg(season=("season", "first"), week=("week", "first")).reset_index()
    tg = tg.merge(meta, on="game_id")
    return tg


# ---------------------------------------------------------------- causal features
METRICS = ["epa", "epa_pass", "epa_rush", "sr", "expl", "to_rate", "fum", "fum_lost", "rz_td_rate", "plays", "pass_rate"]
HALFLIFE = 6.0
ALPHA = 1 - 0.5 ** (1 / HALFLIFE)
SEASON_CARRY = 0.6  # weight kept on prior EWMA at season rollover
PRIOR_GAMES = 4.0   # shrinkage of season-to-date toward EWMA prior


def build_team_snapshots(tg, games):
    """For every (game_id, team) return pregame features using only games in strictly earlier weeks."""
    # opponent stats = the other team row in same game
    tg = tg.copy()
    tg["to_rate"] = tg["to"] / tg["plays"]
    tg["rz_td_rate"] = np.where(tg.rz_trips > 0, tg.rz_td / tg.rz_trips.clip(lower=1), np.nan)
    opp = tg[["game_id", "team", "epa", "epa_pass", "epa_rush", "sr", "expl", "to_rate", "rz_td_rate"]].rename(
        columns={"team": "opp", **{c: "d_" + c for c in ["epa", "epa_pass", "epa_rush", "sr", "expl", "to_rate", "rz_td_rate"]}})
    tg = tg.merge(opp, on="game_id")
    tg = tg[tg.team != tg.opp]
    # fumbles forced = opponent fumbles
    of = tg[["game_id", "team", "fum", "fum_lost"]].rename(columns={"team": "opp", "fum": "opp_fum", "fum_lost": "opp_fum_lost"})
    tg = tg.merge(of, on=["game_id", "opp"])
    tg = tg[tg.team != tg.opp]

    off_m = ["epa", "epa_pass", "epa_rush", "sr", "expl", "to_rate", "rz_td_rate", "plays", "pass_rate"]
    def_m = ["d_epa", "d_epa_pass", "d_epa_rush", "d_sr", "d_expl", "d_to_rate", "d_rz_td_rate"]
    all_m = off_m + def_m

    tg = tg.sort_values(["season", "week", "game_id", "team"]).reset_index(drop=True)
    ew, std_sum, std_n = {}, {}, {}
    league_sum = {m: 0.0 for m in all_m}
    league_n = {m: 0 for m in all_m}
    # luck accumulators: season-to-date and trailing (EW) fumble counts
    luck = {}
    snaps = []
    cur_season = None
    for (season, week), wk in tg.groupby(["season", "week"], sort=True):
        if cur_season is None or season != cur_season:
            lg = {m: (league_sum[m] / league_n[m] if league_n[m] else np.nan) for m in all_m}
            for t in list(ew.keys()):
                for m in all_m:
                    if np.isfinite(lg[m]) and np.isfinite(ew[t].get(m, np.nan)):
                        ew[t][m] = SEASON_CARRY * ew[t][m] + (1 - SEASON_CARRY) * lg[m]
            std_sum, std_n = {}, {}
            for t in luck:
                luck[t]["season"] = dict(fum=0.0, fum_lost=0.0, opp_fum=0.0, opp_fum_lost=0.0)
            cur_season = season
        # snapshot BEFORE updating with this week's games
        for _, r in wk.iterrows():
            t = r.team
            e = ew.get(t, {})
            ss = std_sum.get(t, {})
            sn = std_n.get(t, 0)
            row = {"game_id": r.game_id, "team": t, "std_games": sn}
            for m in all_m:
                ev = e.get(m, np.nan)
                if not np.isfinite(ev):
                    ev = league_sum[m] / league_n[m] if league_n[m] else np.nan
                row["ew_" + m] = ev
                if sn > 0 and m in ss:
                    sv = ss[m] / max(sn, 1)
                    w = sn / (sn + PRIOR_GAMES)
                    row["bl_" + m] = w * sv + (1 - w) * ev if np.isfinite(sv) else ev
                else:
                    row["bl_" + m] = ev
            L = luck.get(t, {"season": dict(fum=0.0, fum_lost=0.0, opp_fum=0.0, opp_fum_lost=0.0),
                             "trail": dict(fum=0.0, fum_lost=0.0, opp_fum=0.0, opp_fum_lost=0.0),
                             "prev": dict(fum=0.0, fum_lost=0.0, opp_fum=0.0, opp_fum_lost=0.0)})
            for scope in ["season", "trail", "prev"]:
                f = L[scope]
                # own fumble luck: share of own fumbles lost (league ~0.45-0.5); opponent fumbles recovered by us
                row[f"{scope}_fum_lost_share"] = f["fum_lost"] / f["fum"] if f["fum"] > 0 else 0.5
                row[f"{scope}_opp_fum_rec_share"] = f["opp_fum_lost"] / f["opp_fum"] if f["opp_fum"] > 0 else 0.5
                row[f"{scope}_fum_n"] = f["fum"] + f["opp_fum"]
                # net fumble luck: opponent fumbles we recovered minus own fumbles lost, per fumble
                tot = f["fum"] + f["opp_fum"]
                row[f"{scope}_net_fum_luck"] = ((f["opp_fum_lost"] - f["fum_lost"]) / tot) if tot > 0 else 0.0
            snaps.append(row)
        # update with this week's games
        for _, r in wk.iterrows():
            t = r.team
            ew.setdefault(t, {})
            std_sum.setdefault(t, {})
            for m in all_m:
                v = r[m]
                if pd.isna(v):
                    continue
                v = float(v)
                prev = ew[t].get(m, np.nan)
                ew[t][m] = v if not np.isfinite(prev) else (1 - ALPHA) * prev + ALPHA * v
                std_sum[t][m] = std_sum[t].get(m, 0.0) + v
                league_sum[m] += v
                league_n[m] += 1
            std_n[t] = std_n.get(t, 0) + 1
            L = luck.setdefault(t, {"season": dict(fum=0.0, fum_lost=0.0, opp_fum=0.0, opp_fum_lost=0.0),
                                    "trail": dict(fum=0.0, fum_lost=0.0, opp_fum=0.0, opp_fum_lost=0.0),
                                    "prev": dict(fum=0.0, fum_lost=0.0, opp_fum=0.0, opp_fum_lost=0.0)})
            for scope, decay in [("season", 1.0), ("trail", 0.85)]:
                for k_src, k_dst in [("fum", "fum"), ("fum_lost", "fum_lost"), ("opp_fum", "opp_fum"), ("opp_fum_lost", "opp_fum_lost")]:
                    L[scope][k_dst] = decay * L[scope][k_dst] + float(r[k_src])
            for k_src in ["fum", "fum_lost", "opp_fum", "opp_fum_lost"]:
                L["prev"][k_src] += float(r[k_src])
    return pd.DataFrame(snaps)


def qb_features(g):
    """QB continuity from schedule starting-QB ids, using only prior games of the team."""
    rows = []
    for side in ["home", "away"]:
        rows.append(g[["game_id", "season", "week", f"{side}_team_n", f"{side}_qb_id"]].rename(
            columns={f"{side}_team_n": "team", f"{side}_qb_id": "qb"}).assign(side=side))
    t = pd.concat(rows).sort_values(["season", "week", "game_id"])
    out = []
    last_qb, season_starts, prev_season_primary = {}, {}, {}
    cur_season = None
    for (season, week), wk in t.groupby(["season", "week"], sort=True):
        if cur_season is None or season != cur_season:
            prev_season_primary = {}
            for tm, d in season_starts.items():
                if d:
                    prev_season_primary[tm] = max(d, key=d.get)
            season_starts = {}
            cur_season = season
        for _, r in wk.iterrows():
            tm = r.team
            lq = last_qb.get(tm)
            starts = season_starts.get(tm, {})
            primary = max(starts, key=starts.get) if starts else prev_season_primary.get(tm)
            out.append({
                "game_id": r.game_id, "side": r.side,
                "qb_changed_last": float(lq is not None and r.qb != lq),
                "qb_not_primary": float(primary is not None and r.qb != primary),
            })
        for _, r in wk.iterrows():
            tm = r.team
            last_qb[tm] = r.qb
            season_starts.setdefault(tm, {})
            season_starts[tm][r.qb] = season_starts[tm].get(r.qb, 0) + 1
    o = pd.DataFrame(out)
    h = o[o.side == "home"].drop(columns="side").rename(columns=lambda c: c if c == "game_id" else "home_" + c)
    a = o[o.side == "away"].drop(columns="side").rename(columns=lambda c: c if c == "game_id" else "away_" + c)
    return h.merge(a, on="game_id")


def build_game_frame():
    g = load_schedule()
    sign = verify_sign(g)
    tg = team_game_stats()
    snaps = build_team_snapshots(tg, g)
    feat_cols = [c for c in snaps.columns if c not in ("game_id", "team")]
    h = snaps.rename(columns={c: "h_" + c for c in feat_cols}).rename(columns={"team": "h_team"})
    a = snaps.rename(columns={c: "a_" + c for c in feat_cols}).rename(columns={"team": "a_team"})
    g = g.merge(h, left_on=["game_id", "home_team_n"], right_on=["game_id", "h_team"], how="left")
    g = g.merge(a, left_on=["game_id", "away_team_n"], right_on=["game_id", "a_team"], how="left")
    g = g.merge(qb_features(g), on="game_id", how="left")

    g["margin"] = g.home_score - g.away_score
    g["total_pts"] = g.home_score + g.away_score
    g["indoor"] = g.roof.isin(["dome", "closed"]).astype(float)
    g["retractable_open"] = (g.roof == "open").astype(float)
    wind = g.wind.astype(float)
    out_med = wind[(g.indoor == 0)].median()
    g["wind_eff"] = np.where(g.indoor == 1, 0.0, wind.fillna(out_med))
    temp = g.temp.astype(float)
    g["temp_eff"] = np.where(g.indoor == 1, 70.0, temp.fillna(temp[g.indoor == 0].median()))
    g["cold"] = ((g.indoor == 0) & (g.temp_eff <= 32)).astype(float)
    g["wind_15"] = (g.wind_eff >= 15).astype(float)
    g["neutral"] = (g.location == "Neutral").astype(float)
    g["rest_diff"] = g.home_rest - g.away_rest
    g["home_short_week"] = (g.home_rest <= 5).astype(float)
    g["away_short_week"] = (g.away_rest <= 5).astype(float)
    g["thursday"] = (g.weekday == "Thursday").astype(float)
    g["div_game"] = g.div_game.astype(float)
    g["postseason"] = (g.game_type != "REG").astype(float)
    g["week_num"] = g.week.astype(float)
    g["early_season"] = (g.week <= 4).astype(float)
    return g, sign


SPREAD_DIFFS = ["epa", "epa_pass", "epa_rush", "sr", "expl", "to_rate", "rz_td_rate",
                "d_epa", "d_epa_pass", "d_epa_rush", "d_sr", "d_expl", "d_to_rate", "d_rz_td_rate"]
LUCK = ["season_net_fum_luck", "trail_net_fum_luck", "prev_net_fum_luck", "season_fum_lost_share", "season_opp_fum_rec_share"]


def spread_features(g):
    X = pd.DataFrame(index=g.index)
    for kind in ["ew", "bl"]:
        for m in SPREAD_DIFFS:
            X[f"{kind}_{m}_diff"] = g[f"h_{kind}_{m}"] - g[f"a_{kind}_{m}"]
    for m in LUCK:
        X[f"{m}_diff"] = g[f"h_{m}"] - g[f"a_{m}"]
    for c in ["rest_diff", "home_short_week", "away_short_week", "thursday", "div_game", "neutral", "postseason",
              "early_season", "home_qb_changed_last", "away_qb_changed_last", "home_qb_not_primary", "away_qb_not_primary",
              "wind_eff", "indoor"]:
        X[c] = g[c]
    return X


def total_features(g):
    X = pd.DataFrame(index=g.index)
    for kind in ["ew", "bl"]:
        for m in ["epa", "epa_pass", "epa_rush", "sr", "expl", "to_rate", "rz_td_rate", "plays", "pass_rate",
                  "d_epa", "d_epa_pass", "d_epa_rush", "d_sr", "d_expl", "d_to_rate", "d_rz_td_rate"]:
            X[f"{kind}_{m}_sum"] = g[f"h_{kind}_{m}"] + g[f"a_{kind}_{m}"]
    for m in ["season_net_fum_luck", "trail_net_fum_luck"]:
        X[f"{m}_sum"] = g[f"h_{m}"] + g[f"a_{m}"]
    for c in ["wind_eff", "wind_15", "temp_eff", "cold", "indoor", "retractable_open", "div_game", "postseason",
              "early_season", "thursday", "neutral", "home_qb_not_primary", "away_qb_not_primary",
              "home_qb_changed_last", "away_qb_changed_last", "rest_diff"]:
        X[c] = g[c]
    X["rest_sum"] = g.home_rest + g.away_rest
    return X


# ---------------------------------------------------------------- models
def ridge_fit_predict(Xtr, ytr, Xte, alpha):
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
    sd[sd == 0] = 1.0
    med = np.nanmedian(Xtr, 0)
    def prep(X):
        X = np.where(np.isnan(X), med, X)
        return (X - mu) / sd
    A, B = prep(Xtr), prep(Xte)
    ym = ytr.mean()
    n, k = A.shape
    beta = np.linalg.solve(A.T @ A + alpha * np.eye(k), A.T @ (ytr - ym))
    return B @ beta + ym, beta


RIDGE_GRID = [1.0, 10.0, 100.0, 1000.0, 10000.0]
LGB_GRID = [dict(num_leaves=7, min_data_in_leaf=40), dict(num_leaves=15, min_data_in_leaf=60), dict(num_leaves=31, min_data_in_leaf=100)]


def lgb_fit_predict(Xtr, ytr, Xva, yva, Xte, params):
    p = dict(objective="regression", learning_rate=0.03, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=5.0, verbosity=-1, num_threads=1, seed=98, deterministic=True, **params)
    dtr = lgb.Dataset(Xtr, ytr)
    if Xva is not None:
        dva = lgb.Dataset(Xva, yva, reference=dtr)
        booster = lgb.train(p, dtr, num_boost_round=2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        it = booster.best_iteration
    else:
        it = params.get("_rounds", 300)
        booster = lgb.train(p, dtr, num_boost_round=it)
    return booster.predict(Xte, num_iteration=it), it


def walk_forward(g, X, y_fund, y_resid, market, label):
    """Weekly walk-forward. Hyperparams chosen on the last fully completed prior season (inner validation)."""
    g = g.reset_index(drop=True)
    X = X.reset_index(drop=True)
    preds = {k: np.full(len(g), np.nan) for k in ["fund_ridge", "fund_lgb", "resid_ridge", "resid_lgb"]}
    chosen = []
    season_params = {}
    for season in range(2018, 2027):
        # inner validation: season-1; inner train: FIRST_FEATURE_SEASON..season-2
        itr = (g.season >= FIRST_FEATURE_SEASON) & (g.season <= season - 2)
        iva = g.season == season - 1
        if season - 2 < FIRST_FEATURE_SEASON:
            itr = (g.season == FIRST_FEATURE_SEASON)
            iva = g.season == FIRST_FEATURE_SEASON + 1
        best = {}
        for tgt_name, y in [("fund", y_fund), ("resid", y_resid)]:
            scores = {}
            for al in RIDGE_GRID:
                pv, _ = ridge_fit_predict(X[itr].values, y[itr], X[iva].values, al)
                scores[("ridge", al)] = np.mean((pv - y[iva]) ** 2)
            for gp in LGB_GRID:
                pv, it = lgb_fit_predict(X[itr].values, y[itr], X[iva].values, y[iva], X[iva].values, gp)
                scores[("lgb", tuple(sorted(gp.items())), it)] = np.mean((pv - y[iva]) ** 2)
            br = min([k for k in scores if k[0] == "ridge"], key=lambda k: scores[k])
            bl = min([k for k in scores if k[0] == "lgb"], key=lambda k: scores[k])
            best[tgt_name] = dict(ridge_alpha=br[1], lgb_params=dict(bl[1]), lgb_rounds=int(bl[2]))
        season_params[season] = best
        chosen.append({"season": season, **{k: {"ridge_alpha": v["ridge_alpha"], "lgb_params": v["lgb_params"], "lgb_rounds": v["lgb_rounds"]} for k, v in best.items()}})
        weeks = sorted(g.loc[g.season == season, "week"].unique())
        for wk in weeks:
            te = (g.season == season) & (g.week == wk)
            tr = (g.season >= FIRST_FEATURE_SEASON) & ((g.season < season) | ((g.season == season) & (g.week < wk)))
            for tgt_name, y in [("fund", y_fund), ("resid", y_resid)]:
                bp = best[tgt_name]
                pr, _ = ridge_fit_predict(X[tr].values, y[tr], X[te].values, bp["ridge_alpha"])
                preds[f"{tgt_name}_ridge"][te.values] = pr
                gp = dict(bp["lgb_params"])
                gp["_rounds"] = max(bp["lgb_rounds"], 20)
                pl, _ = lgb_fit_predict(X[tr].values, y[tr], None, None, X[te].values, gp)
                preds[f"{tgt_name}_lgb"][te.values] = pl
    return preds, chosen


def fit_blend_weight(pred_edge_val, actual_resid_val):
    """w minimizing MSE of w*pred_edge vs actual residual, clipped to [0, 1.5]."""
    m = np.isfinite(pred_edge_val) & np.isfinite(actual_resid_val)
    x, y = pred_edge_val[m], actual_resid_val[m]
    denom = np.sum(x * x)
    w = float(np.sum(x * y) / denom) if denom > 0 else 0.0
    return float(np.clip(w, 0.0, 1.5))


# ---------------------------------------------------------------- scoring
def payout(odds):
    odds = np.asarray(odds, dtype=float)
    return np.where(odds < 0, 100.0 / np.abs(odds), odds / 100.0)


def bet_stats(win, push, profit_per_unit):
    n = len(win)
    dec = ~push
    wins = int(np.sum(win & dec))
    losses = int(np.sum(~win & dec))
    return dict(n_bets=int(n), pushes=int(np.sum(push)), wins=wins, losses=losses,
                win_rate=(wins / (wins + losses)) if wins + losses else np.nan,
                roi=float(np.mean(profit_per_unit)) if n else np.nan,
                units=float(np.sum(profit_per_unit)))


def cluster_boot(df, stat_fn, n_boot=N_BOOT):
    keys = (df.season.astype(str) + "_" + df.week.astype(str)).values
    uk, inv = np.unique(keys, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(uk))]
    vals = []
    for _ in range(n_boot):
        pick = RNG.integers(0, len(uk), len(uk))
        ii = np.concatenate([idx_by[j] for j in pick])
        vals.append(stat_fn(df.iloc[ii]))
    vals = np.array(vals, dtype=float)
    return vals


def ci(vals):
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return [np.nan, np.nan]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def evaluate_market(oos, edge_col, kind, actual_odds=True):
    """kind: 'spread' or 'total'. edge>0 => bet home / over."""
    res = {}
    e = oos[edge_col].values
    if kind == "spread":
        outcome = (oos.margin - oos.spread_line).values  # >0 home covers
        odds_pos, odds_neg = oos.home_spread_odds.values, oos.away_spread_odds.values
    else:
        outcome = (oos.total_pts - oos.total_line).values  # >0 over
        odds_pos, odds_neg = oos.over_odds.values, oos.under_odds.values
    rows = []
    for th in THRESHOLDS:
        bet = np.abs(e) >= th if th > 0 else np.abs(e) > 1e-9
        bet &= np.isfinite(e) & np.isfinite(outcome)
        if bet.sum() == 0:
            continue
        side_pos = e[bet] > 0
        out = outcome[bet]
        push = out == 0
        win = np.where(side_pos, out > 0, out < 0)
        d = pd.DataFrame({"season": oos.season.values[bet], "week": oos.week.values[bet], "win": win, "push": push})
        for label, prof in [("-110", np.where(push, 0.0, np.where(win, 100 / 110, -1.0))),
                            ("-105", np.where(push, 0.0, np.where(win, 100 / 105, -1.0)))]:
            d["profit"] = prof
            st = bet_stats(win, push, prof)
            bs_roi = cluster_boot(d, lambda s: s.profit.mean())
            bs_wr = cluster_boot(d, lambda s: (s.win & ~s.push).sum() / max((~s.push).sum(), 1))
            st["roi_ci95"] = ci(bs_roi)
            st["win_rate_ci95"] = ci(bs_wr)
            st["p_roi_le_0"] = float(np.mean(bs_roi <= 0))
            rows.append(dict(threshold=th, price=label, **st))
        if actual_odds:
            ao = np.where(side_pos, odds_pos[bet], odds_neg[bet])
            ao = np.where(np.isfinite(ao), ao, -110.0)
            prof = np.where(push, 0.0, np.where(win, payout(ao), -1.0))
            d["profit"] = prof
            st = bet_stats(win, push, prof)
            st["roi_ci95"] = ci(cluster_boot(d, lambda s: s.profit.mean()))
            st["mean_odds"] = float(np.mean(ao))
            rows.append(dict(threshold=th, price="listed_close", **st))
    res["thresholds"] = rows
    # by season at threshold 1.0 and 0.0
    by = []
    for th in [0.0, 1.0, 2.0]:
        bet = (np.abs(e) >= th if th > 0 else np.abs(e) > 1e-9) & np.isfinite(e) & np.isfinite(outcome)
        side_pos = e > 0
        for s in OOS_SEASONS:
            m = bet & (oos.season.values == s)
            if m.sum() == 0:
                continue
            out = outcome[m]
            push = out == 0
            win = np.where(side_pos[m], out > 0, out < 0)
            prof = np.where(push, 0.0, np.where(win, 100 / 110, -1.0))
            st = bet_stats(win, push, prof)
            by.append(dict(threshold=th, season=int(s), **st))
    res["by_season"] = by
    return res


def accuracy(oos, pred_col, target, market_col):
    m = np.isfinite(oos[pred_col]) & np.isfinite(oos[target]) & np.isfinite(oos[market_col])
    d = oos[m]
    pm, mk, y = d[pred_col].values, d[market_col].values, d[target].values
    out = dict(n=int(len(d)),
               model_rmse=float(np.sqrt(np.mean((pm - y) ** 2))), market_rmse=float(np.sqrt(np.mean((mk - y) ** 2))),
               model_mae=float(np.mean(np.abs(pm - y))), market_mae=float(np.mean(np.abs(mk - y))))
    dd = pd.DataFrame({"season": d.season.values, "week": d.week.values, "me": (pm - y) ** 2, "ke": (mk - y) ** 2,
                       "ma": np.abs(pm - y), "ka": np.abs(mk - y)})
    out["rmse_diff_model_minus_market"] = out["model_rmse"] - out["market_rmse"]
    out["rmse_diff_ci95"] = ci(cluster_boot(dd, lambda s: np.sqrt(s.me.mean()) - np.sqrt(s.ke.mean())))
    out["mae_diff_ci95"] = ci(cluster_boot(dd, lambda s: s.ma.mean() - s.ka.mean()))
    # correlation of model edge with market residual
    edge = pm - mk
    resid = y - mk
    out["corr_edge_vs_market_resid"] = float(np.corrcoef(edge, resid)[0, 1]) if np.std(edge) > 0 else np.nan
    # calibration slope of actual on model prediction
    out["calib_slope_actual_on_model"] = float(np.polyfit(pm, y, 1)[0]) if np.std(pm) > 0 else np.nan
    by = []
    for s in OOS_SEASONS:
        k = d.season.values == s
        if k.sum():
            by.append(dict(season=int(s), n=int(k.sum()), model_rmse=float(np.sqrt(np.mean((pm[k] - y[k]) ** 2))),
                           market_rmse=float(np.sqrt(np.mean((mk[k] - y[k]) ** 2)))))
    out["by_season"] = by
    return out


def key_number_breakdown(oos, edge_col):
    e = oos[edge_col].values
    line = oos.spread_line.abs().values
    outcome = (oos.margin - oos.spread_line).values
    rows = []
    for name, mask in [("line_3", line == 3), ("line_7", line == 7), ("line_2.5_to_3.5", (line >= 2.5) & (line <= 3.5)),
                       ("line_6.5_to_7.5", (line >= 6.5) & (line <= 7.5)), ("other", ~(((line >= 2.5) & (line <= 3.5)) | ((line >= 6.5) & (line <= 7.5))))]:
        for th in [0.0, 1.5]:
            bet = mask & (np.abs(e) >= th if th > 0 else np.abs(e) > 1e-9) & np.isfinite(e)
            if bet.sum() == 0:
                continue
            out = outcome[bet]
            push = out == 0
            win = np.where(e[bet] > 0, out > 0, out < 0)
            prof = np.where(push, 0.0, np.where(win, 100 / 110, -1.0))
            d = pd.DataFrame({"season": oos.season.values[bet], "week": oos.week.values[bet], "profit": prof})
            st = bet_stats(win, push, prof)
            st["roi_ci95"] = ci(cluster_boot(d, lambda s: s.profit.mean(), 1000))
            rows.append(dict(bucket=name, threshold=th, **st))
    # model crosses key number: market line and model margin on opposite sides of 3 / 7 (home perspective)
    return rows


def subsignal_tests(oos):
    out = {}
    # wind totals: outdoor wind >= 15 -> bet under; >= 20 too
    for wth in [12, 15, 20]:
        m = (oos.indoor == 0) & (oos.wind_eff >= wth) & oos.total_line.notna()
        d = oos[m]
        outc = (d.total_pts - d.total_line).values
        push = outc == 0
        win = outc < 0  # under
        prof = np.where(push, 0.0, np.where(win, 100 / 110, -1.0))
        dd = pd.DataFrame({"season": d.season.values, "week": d.week.values, "profit": prof})
        st = bet_stats(win, push, prof)
        if len(d) > 5:
            st["roi_ci95"] = ci(cluster_boot(dd, lambda s: s.profit.mean(), 1000))
        st["mean_total_minus_line"] = float(np.mean(outc)) if len(d) else np.nan
        by = []
        for s in OOS_SEASONS:
            k = d.season.values == s
            if k.sum():
                by.append(dict(season=int(s), n=int(k.sum()), under_wins=int(np.sum(win[k] & ~push[k])), over_wins=int(np.sum(~win[k] & ~push[k]))))
        st["by_season"] = by
        out[f"wind_under_outdoor_wind_ge_{wth}"] = st
    # cold
    m = (oos.cold == 1) & oos.total_line.notna()
    d = oos[m]
    outc = (d.total_pts - d.total_line).values
    push = outc == 0
    win = outc < 0
    prof = np.where(push, 0.0, np.where(win, 100 / 110, -1.0))
    st = bet_stats(win, push, prof)
    if len(d) > 5:
        st["roi_ci95"] = ci(cluster_boot(pd.DataFrame({"season": d.season.values, "week": d.week.values, "profit": prof}), lambda s: s.profit.mean(), 1000))
    out["cold_under_outdoor_temp_le_32"] = st
    # fumble luck mean reversion ATS: fade teams with high trailing net fumble luck
    for scope in ["season", "trail", "prev"]:
        diff = (oos[f"h_{scope}_net_fum_luck"] - oos[f"a_{scope}_net_fum_luck"]).values
        nmin = np.minimum(oos[f"h_{scope}_fum_n"].values, oos[f"a_{scope}_fum_n"].values)
        for q in [0.5, 0.75]:
            thr = np.nanquantile(np.abs(diff), q)
            m = (np.abs(diff) >= thr) & (nmin >= 3) & np.isfinite(diff) & (oos.week.values > 4 if scope != "prev" else True)
            outc = (oos.margin - oos.spread_line).values
            # fade the luckier team: if home luckier (diff>0) bet away
            bet_home = diff < 0
            mm = m & np.isfinite(outc)
            push = outc[mm] == 0
            win = np.where(bet_home[mm], outc[mm] > 0, outc[mm] < 0)
            prof = np.where(push, 0.0, np.where(win, 100 / 110, -1.0))
            dd = pd.DataFrame({"season": oos.season.values[mm], "week": oos.week.values[mm], "profit": prof})
            st = bet_stats(win, push, prof)
            if mm.sum() > 5:
                st["roi_ci95"] = ci(cluster_boot(dd, lambda s: s.profit.mean(), 1000))
            # regression check: corr of luck diff with future ATS margin
            st["corr_luck_diff_vs_home_ats_margin"] = float(np.corrcoef(diff[mm], outc[mm])[0, 1]) if mm.sum() > 5 else np.nan
            out[f"fade_fumble_luck_{scope}_top{int((1 - q) * 100)}pct"] = st
    return out


def main():
    g, sign = build_game_frame()
    g = g[g.home_score.notna() & g.spread_line.notna() & g.total_line.notna() & (g.season >= FIRST_FEATURE_SEASON)].copy()
    g = g.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    Xs = spread_features(g)
    Xt = total_features(g)
    margin = g.margin.values.astype(float)
    total = g.total_pts.values.astype(float)
    sp = g.spread_line.values.astype(float)
    tl = g.total_line.values.astype(float)

    sp_preds, sp_params = walk_forward(g, Xs, margin, margin - sp, sp, "spread")
    # residual models: add market line as feature
    Xs_r = Xs.copy(); Xs_r["spread_line"] = sp
    sp_preds_r, sp_params_r = walk_forward(g, Xs_r, margin, margin - sp, sp, "spread_resid")
    Xt_f = Xt
    Xt_r = Xt.copy(); Xt_r["total_line"] = tl
    tt_preds, tt_params = walk_forward(g, Xt_f, total, total - tl, tl, "total")
    tt_preds_r, tt_params_r = walk_forward(g, Xt_r, total, total - tl, tl, "total_resid")

    # predicted margins / totals for each model
    P = pd.DataFrame(index=g.index)
    P["spread_fund_ridge"] = sp_preds["fund_ridge"]
    P["spread_fund_lgb"] = sp_preds["fund_lgb"]
    P["spread_resid_ridge"] = sp + sp_preds_r["resid_ridge"]
    P["spread_resid_lgb"] = sp + sp_preds_r["resid_lgb"]
    P["total_fund_ridge"] = tt_preds["fund_ridge"]
    P["total_fund_lgb"] = tt_preds["fund_lgb"]
    P["total_resid_ridge"] = tl + tt_preds_r["resid_ridge"]
    P["total_resid_lgb"] = tl + tt_preds_r["resid_lgb"]
    P["spread_fund_avg"] = P[["spread_fund_ridge", "spread_fund_lgb"]].mean(axis=1)
    P["spread_resid_avg"] = P[["spread_resid_ridge", "spread_resid_lgb"]].mean(axis=1)
    P["total_fund_avg"] = P[["total_fund_ridge", "total_fund_lgb"]].mean(axis=1)
    P["total_resid_avg"] = P[["total_resid_ridge", "total_resid_lgb"]].mean(axis=1)

    # market-shrunk blends: weight chosen on the prior season's walk-forward predictions
    blend_w = {}
    for name in ["spread_fund_avg", "spread_resid_avg", "total_fund_avg", "total_resid_avg",
                 "spread_fund_ridge", "spread_resid_ridge", "total_fund_ridge", "total_resid_ridge"]:
        mk = sp if name.startswith("spread") else tl
        y = margin if name.startswith("spread") else total
        blended = np.full(len(g), np.nan)
        ws = {}
        for season in OOS_SEASONS:
            va = (g.season == season - 1).values
            w = fit_blend_weight(P[name].values[va] - mk[va], (y - mk)[va])
            ws[season] = w
            te = (g.season == season).values
            blended[te] = mk[te] + w * (P[name].values[te] - mk[te])
        P[name + "_blend"] = blended
        blend_w[name] = ws

    for c in P.columns:
        g[c] = P[c]
    oos = g[g.season.isin(OOS_SEASONS)].copy()

    results = {
        "sign_check": sign,
        "n_model_games_2016_2026": int(len(g)),
        "n_oos_games": int(len(oos)),
        "oos_by_season": {int(k): int(v) for k, v in oos.groupby("season").size().items()},
        "oos_date_range": [str(oos.gameday.min()), str(oos.gameday.max())],
        "n_spread_features": int(Xs.shape[1]),
        "n_total_features": int(Xt.shape[1]),
        "spread_features": list(Xs.columns),
        "total_features": list(Xt.columns),
        "params_spread_fund": sp_params,
        "params_spread_resid": sp_params_r,
        "params_total_fund": tt_params,
        "params_total_resid": tt_params_r,
        "blend_weights": {k: {int(a): b for a, b in v.items()} for k, v in blend_w.items()},
        "listed_spread_odds_oos": {"home_median": float(oos.home_spread_odds.median()), "away_median": float(oos.away_spread_odds.median()),
                                   "home_mean": float(oos.home_spread_odds.mean())},
        "listed_total_odds_oos": {"over_median": float(oos.over_odds.median()), "under_median": float(oos.under_odds.median())},
        "accuracy": {},
        "betting": {},
    }
    for c in [c for c in P.columns if c.startswith("spread")]:
        results["accuracy"][c] = accuracy(oos, c, "margin", "spread_line")
        oos["edge_" + c] = oos[c] - oos.spread_line
        results["betting"][c] = evaluate_market(oos, "edge_" + c, "spread")
    for c in [c for c in P.columns if c.startswith("total")]:
        results["accuracy"][c] = accuracy(oos, c, "total_pts", "total_line")
        oos["edge_" + c] = oos[c] - oos.total_line
        results["betting"][c] = evaluate_market(oos, "edge_" + c, "total")

    # key numbers for main spread models
    results["key_numbers"] = {c: key_number_breakdown(oos, "edge_" + c) for c in ["spread_fund_avg", "spread_resid_avg", "spread_resid_avg_blend", "spread_fund_avg_blend"]}
    results["subsignals"] = subsignal_tests(oos)

    # market benchmark: home/away bias & over/under base rates
    ats = (oos.margin - oos.spread_line)
    tot = (oos.total_pts - oos.total_line)
    results["base_rates"] = {
        "home_cover_rate_excl_push": float((ats > 0).sum() / (ats != 0).sum()),
        "away_cover_rate_excl_push": float((ats < 0).sum() / (ats != 0).sum()),
        "spread_pushes": int((ats == 0).sum()),
        "over_rate_excl_push": float((tot > 0).sum() / (tot != 0).sum()),
        "under_rate_excl_push": float((tot < 0).sum() / (tot != 0).sum()),
        "total_pushes": int((tot == 0).sum()),
        "always_home_roi_-110": float(np.mean(np.where(ats == 0, 0, np.where(ats > 0, 100 / 110, -1)))),
        "always_away_roi_-110": float(np.mean(np.where(ats == 0, 0, np.where(ats < 0, 100 / 110, -1)))),
        "always_over_roi_-110": float(np.mean(np.where(tot == 0, 0, np.where(tot > 0, 100 / 110, -1)))),
        "always_under_roi_-110": float(np.mean(np.where(tot == 0, 0, np.where(tot < 0, 100 / 110, -1)))),
        "margin_sd": float(oos.margin.std()),
        "market_margin_resid_sd": float(ats.std()),
        "total_sd": float(oos.total_pts.std()),
        "market_total_resid_sd": float(tot.std()),
    }
    oos.to_parquet(CACHE / "oos_predictions.parquet")
    g.to_parquet(CACHE / "all_predictions.parquet")
    with open(CACHE / "results.json", "w") as f:
        json.dump(results, f, indent=1, default=float)
    print("done", len(oos))


if __name__ == "__main__":
    main()

