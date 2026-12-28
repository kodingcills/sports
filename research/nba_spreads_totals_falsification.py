#!/usr/bin/env python3
"""NBA spreads & totals: causal rest/B2B, travel/altitude, strength and 3PT-luck features vs closing lines.

$0 offline falsification. Reads free llimllib/nba_data parquet dumps (stats.nba.com logs + ESPN/SBR/OddsAPI
closing lines) cached under data/spl102/. Writes data/spl102/results.json. No live orders, no paid APIs.
"""
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "spl102"
CACHE.mkdir(parents=True, exist_ok=True)
BASE = "https://basketball-data.billmill.org/nba"
TABLES = ["betting_lines", "games", "team_game_logs", "team_seasons"]
SEASONS = list(range(2018, 2028))          # 2017-18 (warm-up) .. 2026-27 to date
FIRST_MODEL_SEASON = 2019                  # 2018-19
OOS_SEASONS = list(range(2022, 2028))      # 2021-22 .. 2026-27 to date
THRESHOLDS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
N_BOOT = 2000
RNG = np.random.default_rng(102)
HALFLIFE = 10.0
ALPHA = 1 - 0.5 ** (1 / HALFLIFE)
SEASON_CARRY = 0.5
PRIOR_GAMES = 6.0

ARENA = {  # lat, lon of home arenas (no NBA relocation 2017-2026)
    "ATL": (33.7573, -84.3963), "BOS": (42.3662, -71.0621), "BKN": (40.6826, -73.9754), "CHA": (35.2251, -80.8392),
    "CHI": (41.8807, -87.6742), "CLE": (41.4965, -81.6882), "DAL": (32.7905, -96.8103), "DEN": (39.7487, -105.0077),
    "DET": (42.3411, -83.0553), "GSW": (37.7680, -122.3877), "HOU": (29.7508, -95.3621), "IND": (39.7640, -86.1555),
    "LAC": (34.0430, -118.2673), "LAL": (34.0430, -118.2673), "MEM": (35.1382, -90.0506), "MIA": (25.7814, -80.1870),
    "MIL": (43.0451, -87.9172), "MIN": (44.9795, -93.2761), "NOP": (29.9490, -90.0821), "NYK": (40.7505, -73.9934),
    "OKC": (35.4634, -97.5151), "ORL": (28.5392, -81.3839), "PHI": (39.9012, -75.1720), "PHX": (33.4457, -112.0712),
    "POR": (45.5316, -122.6668), "SAC": (38.5802, -121.4997), "SAS": (29.4270, -98.4375), "TOR": (43.6435, -79.3791),
    "UTA": (40.7683, -111.9011), "WAS": (38.8981, -77.0209),
}
ALTITUDE = {"DEN", "UTA"}


def haversine_miles(a, b):
    lat1, lon1, lat2, lon2 = map(np.radians, [a[0], a[1], b[0], b[1]])
    d = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(3958.8 * 2 * np.arcsin(np.sqrt(d)))


# ---------------------------------------------------------------- data
def download():
    meta = {}
    for t in TABLES:
        dest = CACHE / f"{t}.parquet"
        if dest.exists() and dest.stat().st_size > 0:
            continue
        frames = []
        for s in SEASONS:
            url = f"{BASE}/{ {'betting_lines': 'odds/betting_lines', 'games': 'stats/games', 'team_game_logs': 'stats/team_game_logs', 'team_seasons': 'stats/team_seasons'}[t] }/season={s}/data.parquet"
            tmp = CACHE / f"_tmp_{t}_{s}.parquet"
            try:
                urllib.request.urlretrieve(url, tmp)
                df = pd.read_parquet(tmp)
                df["season"] = s
                frames.append(df)
            except Exception as e:  # season missing
                print("skip", url, e)
            finally:
                if tmp.exists():
                    tmp.unlink()
        pd.concat(frames, ignore_index=True).to_parquet(dest)
    return meta


def load_games():
    g = pd.read_parquet(CACHE / "games.parquet")
    b = pd.read_parquet(CACHE / "betting_lines.parquet")
    tl = pd.read_parquet(CACHE / "team_game_logs.parquet")
    ts = pd.read_parquet(CACHE / "team_seasons.parquet")
    ab = ts[ts.is_nba == True][["team_id", "nba_abbrev"]].drop_duplicates()
    ab["team_id"] = ab.team_id.astype(str)
    id2ab = dict(zip(ab.team_id, ab.nba_abbrev))

    g = g[g.game_type == "regular_season"].copy()
    g["home_team_id"] = g.home_team_id.astype("string")
    g["away_team_id"] = g.away_team_id.astype("string")
    b = b.copy()
    b["home_team_id"] = b.home_team_id.astype("string")
    b["away_team_id"] = b.away_team_id.astype("string")
    # neutral-site games: games table has no home designation; use the betting line's designation
    bh = b.dropna(subset=["home_team_id"]).drop_duplicates("game_id").set_index("game_id")
    neutral = g.neutral_site.fillna(False).astype(bool) | g.home_team_id.isna()
    g.loc[neutral, "home_team_id"] = g.loc[neutral, "game_id"].map(bh.home_team_id)
    g.loc[neutral, "away_team_id"] = g.loc[neutral, "game_id"].map(bh.away_team_id)
    g["neutral"] = neutral.astype(float)

    tl = tl.copy()
    tl["team_id"] = tl.team_id.astype(str)
    tl["opp_team_id"] = tl.opp_team_id.astype(str)
    rows = []
    tlg = {k: v for k, v in tl.groupby("game_id")}
    for r in g.itertuples():
        t = tlg.get(r.game_id)
        if t is None or len(t) != 2 or pd.isna(r.home_team_id):
            continue
        h = t[t.team_id == r.home_team_id]
        a = t[t.team_id == r.away_team_id]
        if len(h) != 1 or len(a) != 1:
            continue
        h, a = h.iloc[0], a.iloc[0]
        rows.append(dict(game_id=r.game_id, season=int(r.season), game_date=pd.Timestamp(r.game_date),
                         home_id=r.home_team_id, away_id=r.away_team_id, neutral=r.neutral,
                         hp=float(h.pts), ap=float(a.pts),
                         h_ortg=h.off_rating, a_ortg=a.off_rating, h_pace=h.pace, a_pace=a.pace,
                         h_fg3m=h.fg3m, h_fg3a=h.fg3a, a_fg3m=a.fg3m, a_fg3a=a.fg3a))
    gm = pd.DataFrame(rows)
    gm["home_ab"] = gm.home_id.map(id2ab)
    gm["away_ab"] = gm.away_id.map(id2ab)
    assert gm.home_ab.notna().all() and gm.away_ab.notna().all()

    # closing line priority: Odds API consensus > sportsbookreview > DraftKings > ESPN BET
    pri = {"The Odds API consensus": 0, "sportsbookreview.com": 1, "DraftKings": 2, "Draft Kings": 2, "ESPN BET": 3}
    bb = b[b.close_spread.notna() | b.close_total.notna()].copy()
    bb["pri"] = bb.provider.map(pri).fillna(9)
    bb = bb.sort_values(["game_id", "pri"]).drop_duplicates("game_id")
    bb = bb[["game_id", "provider", "home_team_id", "close_spread", "close_total", "open_spread", "open_total",
             "close_home_moneyline", "close_away_moneyline", "close_home_spread_odds", "close_away_spread_odds"]]
    gm = gm.merge(bb, on="game_id", how="left")
    # if the line's home designation disagrees with ours, flip spread sign
    flip = gm.home_team_id.notna() & (gm.home_team_id != gm.home_id)
    gm.loc[flip, "close_spread"] = -gm.loc[flip, "close_spread"]
    gm["n_flipped"] = int(flip.sum())
    gm["margin"] = gm.hp - gm.ap
    gm["total_pts"] = gm.hp + gm.ap
    gm["mkt_margin"] = -gm.close_spread  # close_spread is home handicap: negative = home favored
    return gm.sort_values(["game_date", "game_id"]).reset_index(drop=True), int(flip.sum())


def verify_sign(gm):
    s = gm[gm.close_spread.notna()]
    ml = s[s.close_home_moneyline.notna() & s.close_away_moneyline.notna()]
    hf = ml[ml.close_home_moneyline < ml.close_away_moneyline]
    af = ml[ml.close_home_moneyline > ml.close_away_moneyline]
    out = dict(
        n_games_with_close_spread=int(len(s)),
        corr_close_spread_vs_home_margin=float(np.corrcoef(s.close_spread, s.margin)[0, 1]),
        corr_neg_close_spread_vs_home_margin=float(np.corrcoef(-s.close_spread, s.margin)[0, 1]),
        n_with_close_moneylines=int(len(ml)),
        mean_close_spread_when_home_fav_by_ml=float(hf.close_spread.mean()),
        mean_close_spread_when_away_fav_by_ml=float(af.close_spread.mean()),
        rmse_neg_close_spread_vs_margin=float(np.sqrt(np.mean((s.margin + s.close_spread) ** 2))),
        mean_margin=float(s.margin.mean()), mean_neg_close_spread=float((-s.close_spread).mean()),
    )
    assert out["corr_close_spread_vs_home_margin"] < -0.3
    assert out["mean_close_spread_when_home_fav_by_ml"] < 0 < out["mean_close_spread_when_away_fav_by_ml"]
    out["convention"] = "close_spread = home handicap (negative = home favored); home covers if margin + close_spread > 0"
    return out


# ---------------------------------------------------------------- causal features
METRICS = ["pd", "ortg", "drtg", "net", "pace", "fg3p", "opp_fg3p", "fg3r", "opp_fg3r"]


def team_rows(gm):
    rows = []
    for r in gm.itertuples():
        venue = r.home_ab  # neutral-site approximation: designated home arena city
        for side in ["h", "a"]:
            if side == "h":
                team, opp, pts, opts, ortg, pace, m3, a3, om3, oa3, home = (
                    r.home_ab, r.away_ab, r.hp, r.ap, r.h_ortg, r.h_pace, r.h_fg3m, r.h_fg3a, r.a_fg3m, r.a_fg3a, 1.0)
            else:
                team, opp, pts, opts, ortg, pace, m3, a3, om3, oa3, home = (
                    r.away_ab, r.home_ab, r.ap, r.hp, r.a_ortg, r.a_pace, r.a_fg3m, r.a_fg3a, r.h_fg3m, r.h_fg3a, 0.0)
            if r.neutral == 1.0:
                home = 0.5
            rows.append(dict(game_id=r.game_id, season=r.season, game_date=r.game_date, team=team, opp=opp, venue=venue,
                             home=home, pts=pts, opts=opts, ortg=ortg, pace=pace, fg3m=m3, fg3a=a3, ofg3m=om3, ofg3a=oa3))
    t = pd.DataFrame(rows)
    t["pd"] = t.pts - t.opts
    t["drtg"] = np.nan
    # drtg = opponent ortg
    o = t[["game_id", "team", "ortg"]].rename(columns={"team": "opp", "ortg": "drtg_"})
    t = t.drop(columns=["drtg"]).merge(o, on=["game_id", "opp"])
    t = t.rename(columns={"drtg_": "drtg"})
    t["net"] = t.ortg - t.drtg
    t["fg3p"] = t.fg3m / t.fg3a.replace(0, np.nan)
    t["opp_fg3p"] = t.ofg3m / t.ofg3a.replace(0, np.nan)
    t["fg3r"] = t.fg3a
    t["opp_fg3r"] = t.ofg3a
    return t.sort_values(["game_date", "game_id", "team"]).reset_index(drop=True)


def build_snapshots(t):
    ew, ss, sn = {}, {}, {}
    lg_sum = {m: 0.0 for m in METRICS}
    lg_n = {m: 0 for m in METRICS}
    season_3 = {}   # team -> [fg3m, fg3a, ofg3m, ofg3a]
    hist = {}       # team -> list of (date, venue, home)
    snaps = []
    cur_season = None
    for date, day in t.groupby("game_date", sort=True):
        season = int(day.season.iloc[0])
        if cur_season is None or season != cur_season:
            lg = {m: (lg_sum[m] / lg_n[m] if lg_n[m] else np.nan) for m in METRICS}
            for tm in ew:
                for m in METRICS:
                    if np.isfinite(lg[m]) and np.isfinite(ew[tm].get(m, np.nan)):
                        ew[tm][m] = lg[m] + SEASON_CARRY * (ew[tm][m] - lg[m])
            ss, sn, season_3, hist = {}, {}, {}, {}
            cur_season = season
        for r in day.itertuples():
            tm = r.team
            e = ew.get(tm, {})
            row = {"game_id": r.game_id, "team": tm, "std_games": sn.get(tm, 0)}
            for m in METRICS:
                lgv = lg_sum[m] / lg_n[m] if lg_n[m] else np.nan
                ev = e.get(m, np.nan)
                if not np.isfinite(ev):
                    ev = lgv
                row["ew_" + m] = ev
                n = sn.get(tm, 0)
                if n > 0 and m in ss.get(tm, {}):
                    sv = ss[tm][m] / n
                    w = n / (n + PRIOR_GAMES)
                    row["std_" + m] = w * sv + (1 - w) * ev
                else:
                    row["std_" + m] = ev
                row["lg_" + m] = lgv
            s3 = season_3.get(tm, [0.0, 0.0, 0.0, 0.0])
            row["s3_pct"] = s3[0] / s3[1] if s3[1] > 0 else np.nan
            row["s3_opp_pct"] = s3[2] / s3[3] if s3[3] > 0 else np.nan
            row["s3_att"] = s3[1]
            # schedule
            h = hist.get(tm, [])
            if h:
                pdate, pvenue, phome = h[-1]
                rest = (date - pdate).days - 1
                travel = haversine_miles(ARENA[pvenue], ARENA[r.venue])
                prev_road = phome == 0.0
            else:
                rest, travel, prev_road = 7, 0.0, False
            rest_c = float(min(max(rest, 0), 4))
            dates = [d for d, _, _ in h]
            n4 = 1 + sum(1 for d in dates if 1 <= (date - d).days <= 3)
            n6 = 1 + sum(1 for d in dates if 1 <= (date - d).days <= 5)
            is_road = r.home == 0.0
            row.update(rest=rest_c, b2b=float(rest == 0), rest3p=float(rest >= 3),
                       b2b_road=float(rest == 0 and is_road),
                       b2b_road_road=float(rest == 0 and is_road and prev_road),
                       three_in_four=float(n4 >= 3), four_in_six=float(n6 >= 4),
                       travel_k=travel / 1000.0, travel_b2b_k=(travel / 1000.0) if rest == 0 else 0.0,
                       road=float(is_road), season_opener=float(len(h) == 0))
            row["alt_visitor"] = float(is_road and r.venue in ALTITUDE)
            row["alt_visitor_b2b"] = float(is_road and r.venue in ALTITUDE and rest == 0)
            snaps.append(row)
        # update after snapshotting the whole day
        for r in day.itertuples():
            tm = r.team
            ew.setdefault(tm, {})
            ss.setdefault(tm, {})
            for m in METRICS:
                v = getattr(r, m)
                if pd.isna(v):
                    continue
                v = float(v)
                prev = ew[tm].get(m, np.nan)
                ew[tm][m] = v if not np.isfinite(prev) else (1 - ALPHA) * prev + ALPHA * v
                ss[tm][m] = ss[tm].get(m, 0.0) + v
                lg_sum[m] += v
                lg_n[m] += 1
            sn[tm] = sn.get(tm, 0) + 1
            s3 = season_3.setdefault(tm, [0.0, 0.0, 0.0, 0.0])
            s3[0] += float(r.fg3m); s3[1] += float(r.fg3a); s3[2] += float(r.ofg3m); s3[3] += float(r.ofg3a)
            hist.setdefault(tm, []).append((date, r.venue, r.home))
    return pd.DataFrame(snaps)


def build_frame():
    download()
    gm, n_flip = load_games()
    sign = verify_sign(gm)
    sign["n_lines_flipped_for_home_designation"] = n_flip
    t = team_rows(gm)
    snaps = build_snapshots(t)
    fc = [c for c in snaps.columns if c not in ("game_id", "team")]
    h = snaps.rename(columns={c: "h_" + c for c in fc}).rename(columns={"team": "home_ab"})
    a = snaps.rename(columns={c: "a_" + c for c in fc}).rename(columns={"team": "away_ab"})
    gm = gm.merge(h, on=["game_id", "home_ab"], how="left").merge(a, on=["game_id", "away_ab"], how="left")
    gm["rest_diff"] = gm.h_rest - gm.a_rest
    gm["week"] = ((gm.game_date - gm.groupby("season").game_date.transform("min")).dt.days // 7).astype(int)
    # 3PT luck: season-to-date 3P% minus EWMA 3P% (hot/cold shooting), and opponent 3P% allowed minus EWMA
    for s in ["h", "a"]:
        gm[f"{s}_3p_luck"] = gm[f"{s}_s3_pct"] - gm[f"{s}_ew_fg3p"]
        gm[f"{s}_opp3p_luck"] = gm[f"{s}_s3_opp_pct"] - gm[f"{s}_ew_opp_fg3p"]
        # net shooting luck: own hot shooting + opponents cold shooting against them
        gm[f"{s}_net3_luck"] = gm[f"{s}_3p_luck"] - gm[f"{s}_opp3p_luck"]
    return gm, sign


SPREAD_SCHED = ["h_b2b", "a_b2b", "h_b2b_road", "a_b2b_road", "h_b2b_road_road", "a_b2b_road_road",
                "h_three_in_four", "a_three_in_four", "h_four_in_six", "a_four_in_six", "rest_diff",
                "h_rest3p", "a_rest3p", "h_travel_k", "a_travel_k", "h_travel_b2b_k", "a_travel_b2b_k",
                "a_alt_visitor", "a_alt_visitor_b2b", "neutral"]


def spread_features(g):
    X = pd.DataFrame(index=g.index)
    for kind in ["ew", "std"]:
        for m in ["pd", "ortg", "drtg", "net", "fg3p", "opp_fg3p", "fg3r"]:
            X[f"{kind}_{m}_diff"] = g[f"h_{kind}_{m}"] - g[f"a_{kind}_{m}"]
    for c in ["3p_luck", "opp3p_luck", "net3_luck"]:
        X[f"{c}_diff"] = g[f"h_{c}"] - g[f"a_{c}"]
    for c in SPREAD_SCHED:
        X[c] = g[c]
    X["min_std_games"] = np.minimum(g.h_std_games, g.a_std_games)
    return X.astype(float)


def total_features(g, market=False):
    X = pd.DataFrame(index=g.index)
    for kind in ["ew", "std"]:
        for m in ["ortg", "drtg", "pace", "fg3p", "opp_fg3p", "fg3r", "opp_fg3r", "pd"]:
            X[f"{kind}_{m}_sum"] = g[f"h_{kind}_{m}"] + g[f"a_{kind}_{m}"]
    for c in ["3p_luck", "opp3p_luck"]:
        X[f"{c}_sum"] = g[f"h_{c}"] + g[f"a_{c}"]
    for c in ["b2b", "three_in_four", "four_in_six", "travel_k", "rest"]:
        X[f"{c}_sum"] = g[f"h_{c}"] + g[f"a_{c}"]
    X["a_alt_visitor"] = g.a_alt_visitor
    X["lg_pace"] = g.h_lg_pace
    X["neutral"] = g.neutral
    if market:
        X["close_total"] = g.close_total
    return X.astype(float)


# ---------------------------------------------------------------- models
def ridge_fit_predict(Xtr, ytr, Xte, alpha):
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
    sd[sd == 0] = 1.0
    med = np.nanmedian(Xtr, 0)
    med = np.where(np.isfinite(med), med, 0.0)

    def prep(X):
        X = np.where(np.isnan(X), med, X)
        return (X - mu) / sd
    A, B = prep(Xtr), prep(Xte)
    ym = ytr.mean()
    k = A.shape[1]
    beta = np.linalg.solve(A.T @ A + alpha * np.eye(k), A.T @ (ytr - ym))
    return B @ beta + ym


RIDGE_GRID = [1.0, 10.0, 100.0, 1000.0, 10000.0]
LGB_GRID = [dict(num_leaves=7, min_data_in_leaf=60), dict(num_leaves=15, min_data_in_leaf=100),
            dict(num_leaves=31, min_data_in_leaf=200)]


def lgb_fit_predict(Xtr, ytr, Xva, yva, Xte, params):
    p = dict(objective="regression", learning_rate=0.03, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=5.0, verbosity=-1, num_threads=1, seed=102, deterministic=True)
    p.update({k: v for k, v in params.items() if not k.startswith("_")})
    dtr = lgb.Dataset(Xtr, ytr)
    if Xva is not None:
        dva = lgb.Dataset(Xva, yva, reference=dtr)
        booster = lgb.train(p, dtr, num_boost_round=3000, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
        it = booster.best_iteration
        return booster.predict(Xte, num_iteration=it), it
    it = params.get("_rounds", 300)
    booster = lgb.train(p, dtr, num_boost_round=it)
    return booster.predict(Xte, num_iteration=it), it


def walk_forward(g, X, y_fund, y_resid):
    """Weekly walk-forward; hyperparameters picked on the last completed prior season."""
    g = g.reset_index(drop=True)
    X = X.reset_index(drop=True)
    y_fund = np.asarray(y_fund, float)
    y_resid = np.asarray(y_resid, float)
    preds = {k: np.full(len(g), np.nan) for k in ["fund_ridge", "fund_lgb", "resid_ridge", "resid_lgb"]}
    chosen = []
    for season in range(FIRST_MODEL_SEASON + 1, 2028):
        itr = (g.season >= FIRST_MODEL_SEASON) & (g.season <= season - 2)
        iva = g.season == season - 1
        if season - 2 < FIRST_MODEL_SEASON:
            itr = g.season == FIRST_MODEL_SEASON
            iva = g.season == FIRST_MODEL_SEASON  # degenerate only for season 2020; not scored OOS
        best = {}
        for tgt, y in [("fund", y_fund), ("resid", y_resid)]:
            sc = {}
            for al in RIDGE_GRID:
                pv = ridge_fit_predict(X[itr].values, y[itr.values], X[iva].values, al)
                sc[("ridge", al)] = float(np.mean((pv - y[iva.values]) ** 2))
            for gp in LGB_GRID:
                pv, it = lgb_fit_predict(X[itr].values, y[itr.values], X[iva].values, y[iva.values], X[iva].values, gp)
                sc[("lgb", tuple(sorted(gp.items())), it)] = float(np.mean((pv - y[iva.values]) ** 2))
            br = min([k for k in sc if k[0] == "ridge"], key=lambda k: sc[k])
            bl = min([k for k in sc if k[0] == "lgb"], key=lambda k: sc[k])
            best[tgt] = dict(ridge_alpha=br[1], lgb_params=dict(bl[1]), lgb_rounds=int(bl[2]))
        chosen.append({"season": season, **{k: v for k, v in best.items()}})
        for wk in sorted(g.loc[g.season == season, "week"].unique()):
            te = (g.season == season) & (g.week == wk)
            tr = (g.season >= FIRST_MODEL_SEASON) & ((g.season < season) | ((g.season == season) & (g.week < wk)))
            for tgt, y in [("fund", y_fund), ("resid", y_resid)]:
                bp = best[tgt]
                preds[f"{tgt}_ridge"][te.values] = ridge_fit_predict(X[tr].values, y[tr.values], X[te.values], bp["ridge_alpha"])
                gp = dict(bp["lgb_params"])
                gp["_rounds"] = max(bp["lgb_rounds"], 20)
                preds[f"{tgt}_lgb"][te.values], _ = lgb_fit_predict(X[tr].values, y[tr.values], None, None, X[te.values], gp)
    return preds, chosen


def blend_weight(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    d = np.sum(x[m] ** 2)
    return float(np.clip(np.sum(x[m] * y[m]) / d, 0.0, 1.5)) if d > 0 else 0.0


# ---------------------------------------------------------------- scoring
def bet_stats(win, push, prof):
    wins = int(np.sum(win & ~push))
    losses = int(np.sum(~win & ~push))
    return dict(n_bets=int(len(win)), pushes=int(np.sum(push)), wins=wins, losses=losses,
                win_rate=(wins / (wins + losses)) if wins + losses else np.nan,
                roi=float(np.mean(prof)) if len(prof) else np.nan, units=float(np.sum(prof)))


def cluster_boot(dates, fn, n_boot=N_BOOT):
    uk, inv = np.unique(dates, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(uk))]
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = RNG.integers(0, len(uk), len(uk))
        out[b] = fn(np.concatenate([idx_by[j] for j in pick]))
    return out


def ci(v):
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def settle(side_pos, outcome, price):
    push = outcome == 0
    win = np.where(side_pos, outcome > 0, outcome < 0)
    prof = np.where(push, 0.0, np.where(win, 100.0 / price, -1.0))
    return win, push, prof


def evaluate(oos, edge, outcome, label):
    res = {"thresholds": [], "by_season": []}
    dates = oos.game_date.astype(str).values
    for th in THRESHOLDS:
        bet = (np.abs(edge) >= th if th > 0 else np.abs(edge) > 1e-9) & np.isfinite(edge) & np.isfinite(outcome)
        if bet.sum() < 5:
            continue
        for price in [110.0, 105.0]:
            win, push, prof = settle(edge[bet] > 0, outcome[bet], price)
            st = bet_stats(win, push, prof)
            d = dates[bet]
            st["roi_ci95"] = ci(cluster_boot(d, lambda ii: prof[ii].mean()))
            st["win_rate_ci95"] = ci(cluster_boot(d, lambda ii: (win[ii] & ~push[ii]).sum() / max((~push[ii]).sum(), 1)))
            res["thresholds"].append(dict(threshold=th, price=f"-{int(price)}", **st))
    for th in [0.0, 1.0, 2.0]:
        bet = (np.abs(edge) >= th if th > 0 else np.abs(edge) > 1e-9) & np.isfinite(edge) & np.isfinite(outcome)
        for s in OOS_SEASONS:
            m = bet & (oos.season.values == s)
            if m.sum() == 0:
                continue
            win, push, prof = settle(edge[m] > 0, outcome[m], 110.0)
            res["by_season"].append(dict(threshold=th, season=int(s), **bet_stats(win, push, prof)))
    return res


def accuracy(oos, pred, target, market):
    m = np.isfinite(pred) & np.isfinite(target) & np.isfinite(market)
    pm, y, mk = pred[m], target[m], market[m]
    dates = oos.game_date.astype(str).values[m]
    out = dict(n=int(m.sum()), model_rmse=float(np.sqrt(np.mean((pm - y) ** 2))),
               market_rmse=float(np.sqrt(np.mean((mk - y) ** 2))),
               model_mae=float(np.mean(np.abs(pm - y))), market_mae=float(np.mean(np.abs(mk - y))))
    out["rmse_diff_model_minus_market"] = out["model_rmse"] - out["market_rmse"]
    out["rmse_diff_ci95"] = ci(cluster_boot(dates, lambda ii: np.sqrt(np.mean((pm[ii] - y[ii]) ** 2)) - np.sqrt(np.mean((mk[ii] - y[ii]) ** 2))))
    e, r = pm - mk, y - mk
    out["corr_edge_vs_market_resid"] = float(np.corrcoef(e, r)[0, 1]) if np.std(e) > 0 else np.nan
    by = []
    for s in OOS_SEASONS:
        k = oos.season.values[m] == s
        if k.sum():
            by.append(dict(season=int(s), n=int(k.sum()), model_rmse=float(np.sqrt(np.mean((pm[k] - y[k]) ** 2))),
                           market_rmse=float(np.sqrt(np.mean((mk[k] - y[k]) ** 2)))))
    out["by_season"] = by
    return out


def sub_eval(oos, mask, side_pos, outcome, extra=None):
    m = np.asarray(mask, bool) & np.isfinite(outcome)
    if m.sum() < 5:
        return dict(n_bets=int(m.sum()))
    win, push, prof = settle(np.asarray(side_pos, bool)[m], outcome[m], 110.0)
    st = bet_stats(win, push, prof)
    d = oos.game_date.astype(str).values[m]
    st["roi_ci95"] = ci(cluster_boot(d, lambda ii: prof[ii].mean()))
    st["win_rate_ci95"] = ci(cluster_boot(d, lambda ii: (win[ii] & ~push[ii]).sum() / max((~push[ii]).sum(), 1)))
    _, _, prof105 = settle(np.asarray(side_pos, bool)[m], outcome[m], 105.0)
    st["roi_-105"] = float(prof105.mean())
    st["roi_-105_ci95"] = ci(cluster_boot(d, lambda ii: prof105[ii].mean()))
    st["mean_outcome_for_bet_side"] = float(np.mean(np.where(np.asarray(side_pos, bool)[m], outcome[m], -outcome[m])))
    by = []
    for s in OOS_SEASONS:
        k = oos.season.values[m] == s
        if k.sum():
            by.append(dict(season=int(s), n=int(k.sum()), win_rate=bet_stats(win[k], push[k], prof[k])["win_rate"],
                           roi=float(prof[k].mean())))
    st["by_season"] = by
    if extra:
        st.update(extra)
    return st


def subsignals(oos):
    out = {}
    ats = (oos.margin + oos.close_spread).values  # >0 home covers
    tot = (oos.total_pts - oos.close_total).values
    hb, ab = oos.h_b2b.values == 1, oos.a_b2b.values == 1
    # B2B road fatigue: bet against a road team on a B2B when opponent is rested (not B2B)
    m = (oos.a_b2b_road.values == 1) & ~hb
    out["away_b2b_road_vs_rested_home__bet_home"] = sub_eval(oos, m, np.ones(len(oos), bool), ats)
    m = (oos.h_b2b_road.values == 1) & ~ab  # home team on B2B after a road game
    out["home_b2b_after_road_vs_rested_away__bet_away"] = sub_eval(oos, m, np.zeros(len(oos), bool), ats)
    m = (oos.a_b2b_road_road.values == 1) & ~hb
    out["away_b2b_road_road_vs_rested_home__bet_home"] = sub_eval(oos, m, np.ones(len(oos), bool), ats)
    # any B2B mismatch
    m = hb & ~ab
    out["home_b2b_away_rested__bet_away"] = sub_eval(oos, m, np.zeros(len(oos), bool), ats)
    m = ab & ~hb
    out["away_b2b_home_rested__bet_home"] = sub_eval(oos, m, np.ones(len(oos), bool), ats)
    # 3-in-4 fade
    h3, a3 = oos.h_three_in_four.values == 1, oos.a_three_in_four.values == 1
    out["home_3in4_away_not__bet_away"] = sub_eval(oos, h3 & ~a3, np.zeros(len(oos), bool), ats)
    out["away_3in4_home_not__bet_home"] = sub_eval(oos, a3 & ~h3, np.ones(len(oos), bool), ats)
    h4, a4 = oos.h_four_in_six.values == 1, oos.a_four_in_six.values == 1
    out["home_4in6_away_not__bet_away"] = sub_eval(oos, h4 & ~a4, np.zeros(len(oos), bool), ats)
    out["away_4in6_home_not__bet_home"] = sub_eval(oos, a4 & ~h4, np.ones(len(oos), bool), ats)
    # rest advantage >= 2 days: bet more rested team
    rd = oos.rest_diff.values
    out["rest_adv_home_ge2__bet_home"] = sub_eval(oos, rd >= 2, np.ones(len(oos), bool), ats)
    out["rest_adv_away_ge2__bet_away"] = sub_eval(oos, rd <= -2, np.zeros(len(oos), bool), ats)
    m = np.abs(rd) >= 2
    out["rest_adv_either_ge2__bet_rested"] = sub_eval(oos, m, rd > 0, ats)
    m = np.abs(rd) >= 1
    out["rest_adv_either_ge1__bet_rested"] = sub_eval(oos, m, rd > 0, ats)
    # high altitude
    av = oos.a_alt_visitor.values == 1
    out["altitude_visitor_all__bet_home"] = sub_eval(oos, av, np.ones(len(oos), bool), ats)
    out["altitude_visitor_b2b__bet_home"] = sub_eval(oos, oos.a_alt_visitor_b2b.values == 1, np.ones(len(oos), bool), ats)
    out["altitude_visitor_b2b__bet_under"] = sub_eval(oos, oos.a_alt_visitor_b2b.values == 1, np.zeros(len(oos), bool), tot)
    both_b2b = hb & ab
    out["both_b2b__bet_under"] = sub_eval(oos, both_b2b, np.zeros(len(oos), bool), tot)
    any_b2b = hb | ab
    out["any_b2b__bet_under"] = sub_eval(oos, any_b2b, np.zeros(len(oos), bool), tot)
    # 3PT luck regression (season-to-date), only after >= 10 games each
    ok = (oos.h_std_games.values >= 10) & (oos.a_std_games.values >= 10)
    for col in ["net3_luck", "3p_luck", "opp3p_luck"]:
        diff = (oos[f"h_{col}"] - oos[f"a_{col}"]).values
        for q in [0.5, 0.8]:
            thr = np.nanquantile(np.abs(diff[ok & np.isfinite(diff)]), q)
            m = ok & np.isfinite(diff) & (np.abs(diff) >= thr)
            # fade the luckier team: home luckier (diff>0) -> bet away
            st = sub_eval(oos, m, diff < 0, ats)
            mm = m & np.isfinite(ats)
            st["corr_luckdiff_vs_home_ats"] = float(np.corrcoef(diff[mm], ats[mm])[0, 1]) if mm.sum() > 5 else np.nan
            out[f"fade_3pt_{col}_top{int(round((1 - q) * 100))}pct"] = st
    # totals: both teams hot from 3 -> fade over? bet under when combined luck high
    ls = (oos.h_3p_luck + oos.a_3p_luck).values
    thr = np.nanquantile(ls[ok & np.isfinite(ls)], 0.8)
    out["both_hot_3pt_top20__bet_under"] = sub_eval(oos, ok & (ls >= thr), np.zeros(len(oos), bool), tot)
    thr_lo = np.nanquantile(ls[ok & np.isfinite(ls)], 0.2)
    out["both_cold_3pt_bottom20__bet_over"] = sub_eval(oos, ok & (ls <= thr_lo), np.ones(len(oos), bool), tot)
    return out


def main():
    gm, sign = build_frame()
    cov = {}
    for s, d in gm.groupby("season"):
        cov[int(s)] = dict(games=int(len(d)), close_spread=int(d.close_spread.notna().sum()),
                           close_total=int(d.close_total.notna().sum()),
                           providers=d.provider.value_counts().to_dict(),
                           first=str(d.game_date.min().date()), last=str(d.game_date.max().date()))
    g = gm[(gm.season >= FIRST_MODEL_SEASON) & gm.close_spread.notna() & gm.close_total.notna()].copy().reset_index(drop=True)
    results = {"sign_check": sign, "coverage": cov, "n_model_games": int(len(g))}

    Xs = spread_features(g)
    spread_resid = (g.margin + g.close_spread).values
    ps, cs = walk_forward(g, Xs, g.margin.values, spread_resid)
    Xt = total_features(g, market=False)
    Xtr_ = total_features(g, market=True)
    total_resid = (g.total_pts - g.close_total).values
    pt_f, ct_f = walk_forward(g, Xt, g.total_pts.values, total_resid)
    pt_r, ct_r = walk_forward(g, Xtr_, g.total_pts.values, total_resid)
    results["hyperparams"] = {"spread": cs, "total_fund": ct_f, "total_resid": ct_r}

    for k, v in ps.items():
        g["spread_" + k] = v
    g["total_fund_ridge"], g["total_fund_lgb"] = pt_f["fund_ridge"], pt_f["fund_lgb"]
    g["total_resid_ridge"], g["total_resid_lgb"] = pt_r["resid_ridge"], pt_r["resid_lgb"]
    g["spread_fund_avg"] = g[["spread_fund_ridge", "spread_fund_lgb"]].mean(axis=1)
    g["spread_resid_avg"] = g[["spread_resid_ridge", "spread_resid_lgb"]].mean(axis=1)
    g["total_fund_avg"] = g[["total_fund_ridge", "total_fund_lgb"]].mean(axis=1)
    g["total_resid_avg"] = g[["total_resid_ridge", "total_resid_lgb"]].mean(axis=1)

    # blends: market + w * model edge, w fit on the prior season's walk-forward predictions
    blend_w = {}
    for name, edge_col, resid in [
        ("spread_fund_avg", None, spread_resid), ("spread_resid_avg", "spread_resid_avg", spread_resid),
        ("total_fund_avg", None, total_resid), ("total_resid_avg", "total_resid_avg", total_resid)]:
        g[name + "_blend_edge"] = np.nan
        blend_w[name] = {}
        for s in range(FIRST_MODEL_SEASON + 2, 2028):
            prev = (g.season == s - 1).values
            cur = (g.season == s).values
            if name.startswith("spread_fund"):
                pe = (g.spread_fund_avg - g.mkt_margin).values
            elif name.startswith("total_fund"):
                pe = (g.total_fund_avg - g.close_total).values
            else:
                pe = g[edge_col].values
            w = blend_weight(pe[prev], resid[prev])
            blend_w[name][int(s)] = w
            g.loc[cur, name + "_blend_edge"] = w * pe[cur]
    results["blend_weights"] = blend_w

    oos = g[g.season.isin(OOS_SEASONS)].copy().reset_index(drop=True)
    ats = (oos.margin + oos.close_spread).values
    tot = (oos.total_pts - oos.close_total).values
    results["oos"] = dict(n=int(len(oos)), seasons=OOS_SEASONS,
                          by_season={int(s): int((oos.season == s).sum()) for s in OOS_SEASONS},
                          first=str(oos.game_date.min().date()), last=str(oos.game_date.max().date()))
    results["accuracy"], results["betting"] = {}, {}
    spread_models = {
        "spread_fund_ridge": oos.spread_fund_ridge.values, "spread_fund_lgb": oos.spread_fund_lgb.values,
        "spread_fund_avg": oos.spread_fund_avg.values,
        "spread_resid_ridge": (oos.mkt_margin + oos.spread_resid_ridge).values,
        "spread_resid_lgb": (oos.mkt_margin + oos.spread_resid_lgb).values,
        "spread_resid_avg": (oos.mkt_margin + oos.spread_resid_avg).values,
        "spread_fund_avg_blend": (oos.mkt_margin + oos.spread_fund_avg_blend_edge).values,
        "spread_resid_avg_blend": (oos.mkt_margin + oos.spread_resid_avg_blend_edge).values,
    }
    for name, pred in spread_models.items():
        results["accuracy"][name] = accuracy(oos, pred, oos.margin.values, oos.mkt_margin.values)
        results["betting"][name] = evaluate(oos, pred - oos.mkt_margin.values, ats, name)
    total_models = {
        "total_fund_ridge": oos.total_fund_ridge.values, "total_fund_lgb": oos.total_fund_lgb.values,
        "total_fund_avg": oos.total_fund_avg.values,
        "total_resid_ridge": (oos.close_total + oos.total_resid_ridge).values,
        "total_resid_lgb": (oos.close_total + oos.total_resid_lgb).values,
        "total_resid_avg": (oos.close_total + oos.total_resid_avg).values,
        "total_fund_avg_blend": (oos.close_total + oos.total_fund_avg_blend_edge).values,
        "total_resid_avg_blend": (oos.close_total + oos.total_resid_avg_blend_edge).values,
    }
    for name, pred in total_models.items():
        results["accuracy"][name] = accuracy(oos, pred, oos.total_pts.values, oos.close_total.values)
        results["betting"][name] = evaluate(oos, pred - oos.close_total.values, tot, name)

    results["base_rates"] = dict(
        home_cover_rate_excl_push=float((ats > 0).sum() / (ats != 0).sum()),
        spread_pushes=int((ats == 0).sum()),
        over_rate_excl_push=float((tot > 0).sum() / (tot != 0).sum()),
        total_pushes=int((tot == 0).sum()),
        always_home_roi__110=float(np.mean(np.where(ats == 0, 0, np.where(ats > 0, 100 / 110, -1)))),
        always_away_roi__110=float(np.mean(np.where(ats == 0, 0, np.where(ats < 0, 100 / 110, -1)))),
        always_over_roi__110=float(np.mean(np.where(tot == 0, 0, np.where(tot > 0, 100 / 110, -1)))),
        always_under_roi__110=float(np.mean(np.where(tot == 0, 0, np.where(tot < 0, 100 / 110, -1)))),
        margin_sd=float(oos.margin.std()), ats_resid_sd=float(np.std(ats)),
        total_sd=float(oos.total_pts.std()), total_resid_sd=float(np.std(tot)),
    )
    results["subsignals"] = subsignals(oos)
    # feature sanity
    results["feature_sanity"] = dict(
        share_home_b2b=float(oos.h_b2b.mean()), share_away_b2b=float(oos.a_b2b.mean()),
        share_away_b2b_road=float(oos.a_b2b_road.mean()), share_away_alt_visitor=float(oos.a_alt_visitor.mean()),
        mean_away_travel_k=float(oos.a_travel_k.mean()), mean_home_travel_k=float(oos.h_travel_k.mean()),
        corr_rest_diff_vs_ats=float(np.corrcoef(oos.rest_diff, ats)[0, 1]),
    )
    oos.to_parquet(CACHE / "oos_predictions.parquet")
    g.to_parquet(CACHE / "all_predictions.parquet")
    with open(CACHE / "results.json", "w") as f:
        json.dump(results, f, indent=1, default=float)
    print("done", len(oos))


if __name__ == "__main__":
    main()

