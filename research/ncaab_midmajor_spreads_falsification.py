#!/usr/bin/env python3
"""NCAAB opponent-adjusted efficiency, fatigue and mid-major spreads/totals falsification (2018-19 .. 2026-27).

$0 offline falsification. Data (cached under data/spl113/, gitignored):
  * ESPN men's college basketball schedules via sportsdataverse-data release
    espn_mens_college_basketball_schedules (scores, neutral site, dates, conference ids)
  * ESPN game team splits (possessions, 3PT makes/attempts) via release
    espn_mens_college_basketball_game_team_splits
  * ESPN standings via release espn_mens_college_basketball_standings (team -> conference per season)
  * ESPN core API odds per event (sports.core.api.espn.com .../events/{id}/competitions/{id}/odds),
    all providers; consensus = median across real sportsbooks (model providers and live-odds excluded).
Writes data/spl113/results.json and data/spl113/features_preds.parquet. No live orders, no paid APIs.
"""
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import sparse

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "spl113"
CACHE.mkdir(parents=True, exist_ok=True)
REL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
SEASONS = list(range(2018, 2028))
FIRST_MODEL_SEASON = 2019
OOS_SEASONS = list(range(2022, 2028))
THRESHOLDS = [0.0, 1.0, 2.0, 3.0, 4.0]
N_BOOT = 2000
RNG = np.random.default_rng(113)
POWER_CONF_IDS = {2, 8, 4, 7, 23, 21}  # ACC, Big 12, Big East, Big Ten, SEC, Pac-12
NON_BOOK = {"teamrankings", "accuscore", "numberfire", "consensus"}
RIDGE_ADJ = 150.0      # ridge penalty on team effects (per-100-poss scale, possession weights ~70)
PRIOR_POSS = 700.0     # prior-season rating enters as pseudo-possessions (~10 games)


# ---------------------------------------------------------------- data
def download():
    for s in SEASONS:
        for name, url in [
            (f"sched_{s}.parquet", f"{REL}/espn_mens_college_basketball_schedules/mbb_schedule_{s}.parquet"),
            (f"splits_{s}.parquet", f"{REL}/espn_mens_college_basketball_game_team_splits/game_team_splits_{s}.parquet"),
            (f"standings_{s}.parquet", f"{REL}/espn_mens_college_basketball_standings/standings_{s}.parquet"),
        ]:
            dest = CACHE / name
            if not dest.exists() or dest.stat().st_size < 1000:
                urllib.request.urlretrieve(url, dest)
    od = CACHE / "odds"
    od.mkdir(exist_ok=True)
    ids = []
    for s in SEASONS:
        d = pd.read_parquet(CACHE / f"sched_{s}.parquet")
        ids += [int(x) for x in d.loc[d.status_type_completed == True, "game_id"]]  # noqa: E712

    def num(x):
        try:
            if x is None:
                return None
            t = str(x).replace("+", "").strip()
            if t.upper() in ("EVEN", "PK"):
                return 0.0
            return float(t)
        except Exception:
            return None

    def get(gid):
        p = od / f"{gid}.json"
        if p.exists():
            return 0
        u = ("https://sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball/"
             f"events/{gid}/competitions/{gid}/odds")
        for k in range(4):
            try:
                j = json.loads(urllib.request.urlopen(u, timeout=40).read())
                rows = []
                for it in j.get("items", []):
                    h = it.get("homeTeamOdds") or {}
                    a = it.get("awayTeamOdds") or {}
                    rows.append(dict(
                        provider=(it.get("provider") or {}).get("name"), spread=it.get("spread"),
                        details=it.get("details"), over_under=it.get("overUnder"),
                        home_close_ps=num((h.get("close") or {}).get("pointSpread", {}).get("american")),
                        home_open_ps=num((h.get("open") or {}).get("pointSpread", {}).get("american")),
                        close_total=num((it.get("close") or {}).get("total", {}).get("american")),
                        open_total=num((it.get("open") or {}).get("total", {}).get("american")),
                        home_spread_odds=h.get("spreadOdds"), away_spread_odds=a.get("spreadOdds"),
                        home_ml=h.get("moneyLine"), away_ml=a.get("moneyLine"), home_fav=h.get("favorite")))
                json.dump(rows, open(p, "w"))
                return 1
            except Exception:
                time.sleep(1 + k)
        return -1

    todo = [g for g in ids if not (od / f"{g}.json").exists()]
    if todo:
        with ThreadPoolExecutor(10) as ex:
            list(ex.map(get, todo))


def conf_map(season):
    st = pd.read_parquet(CACHE / f"standings_{season}.parquet")
    st = st[["team_id", "group_id", "group_name"]].drop_duplicates()
    st = st[st.group_name != "College Basketball Crown"]
    st = st.drop_duplicates("team_id")
    return {int(t): (int(g), n) for t, g, n in zip(st.team_id, st.group_id, st.group_name)}


def load_games():
    frames = []
    audit = {}
    for s in SEASONS:
        sc = pd.read_parquet(CACHE / f"sched_{s}.parquet")
        n_all = len(sc)
        sc = sc[sc.status_type_completed == True].copy()  # noqa: E712
        cm = conf_map(s)
        sc["home_id"] = sc.home_id.astype(int)
        sc["away_id"] = sc.away_id.astype(int)
        d1 = sc.home_id.isin(cm) & sc.away_id.isin(cm)
        sp = pd.read_parquet(CACHE / f"splits_{s}.parquet")
        sp["game_id"] = sp.game_id.astype("int64")
        sp["team_id"] = sp.team_id.astype(int)
        cols = ["game_id", "team_id", "points", "possessions", "fg3_fga", "fg3_fgm"]
        h = sp[cols].rename(columns={c: f"h_{c}" for c in cols[2:]})
        a = sp[cols].rename(columns={c: f"a_{c}" for c in cols[2:]})
        g = sc[["game_id", "game_date", "season", "season_type", "neutral_site", "home_id", "away_id",
                "home_score", "away_score", "home_abbreviation", "away_abbreviation",
                "home_display_name", "away_display_name", "venue_id"]].copy()
        g["game_id"] = g.game_id.astype("int64")
        g["d1"] = d1.values
        g = g.merge(h, left_on=["game_id", "home_id"], right_on=["game_id", "team_id"], how="left").drop(columns="team_id")
        g = g.merge(a, left_on=["game_id", "away_id"], right_on=["game_id", "team_id"], how="left").drop(columns="team_id")
        g["home_conf_id"] = g.home_id.map(lambda t: cm.get(t, (-1, ""))[0])
        g["away_conf_id"] = g.away_id.map(lambda t: cm.get(t, (-1, ""))[0])
        g["home_conf"] = g.home_id.map(lambda t: cm.get(t, (-1, "non-D1"))[1])
        g["away_conf"] = g.away_id.map(lambda t: cm.get(t, (-1, "non-D1"))[1])
        audit[s] = dict(schedule_rows=int(n_all), completed=int(len(sc)), d1_vs_d1=int(d1.sum()),
                        dup_game_ids=int(sc.game_id.duplicated().sum()))
        frames.append(g)
    g = pd.concat(frames, ignore_index=True)
    g["game_date"] = pd.to_datetime(g.game_date)
    g["home_score"] = pd.to_numeric(g.home_score, errors="coerce")
    g["away_score"] = pd.to_numeric(g.away_score, errors="coerce")
    g = g[g.home_score.notna() & g.away_score.notna() & (g.home_score != g.away_score)].copy()
    g["neutral"] = g.neutral_site.fillna(False).astype(bool).astype(int)
    for side in "ha":
        p = pd.to_numeric(g[f"{side}_possessions"], errors="coerce")
        g[f"{side}_possessions"] = p.where((p >= 40) & (p <= 120))
    g["poss"] = (g.h_possessions + g.a_possessions) / 2
    ok_pts = (g.h_points == g.home_score) & (g.a_points == g.away_score)
    audit["splits_points_match_share"] = float(ok_pts[g.h_points.notna()].mean())
    audit["poss_available_share_d1"] = float(g.loc[g.d1, "poss"].notna().mean())
    g = g.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    return g, audit


def load_odds(g):
    rows = []
    prov_count = {}
    sign_chk = dict(checked=0, spread_field_matches_details=0, spread_field_opposite_details=0,
                    close_matches_details=0, close_present=0)
    for r in g.itertuples():
        p = CACHE / "odds" / f"{int(r.game_id)}.json"
        if not p.exists():
            continue
        try:
            items = json.load(open(p))
        except Exception:
            continue
        hab = str(r.home_abbreviation).upper()
        aab = str(r.away_abbreviation).upper()
        for it in items:
            prov = (it.get("provider") or "").strip()
            if not prov or "live" in prov.lower() or prov.lower() in NON_BOOK:
                continue
            prov_count[prov] = prov_count.get(prov, 0) + 1
            det = (it.get("details") or "").strip()
            det_home = None
            if det.upper() == "EVEN":
                det_home = 0.0
            elif " " in det:
                ab, val = det.rsplit(" ", 1)
                try:
                    v = float(val)
                    if ab.upper() == hab and hab != aab:
                        det_home = v
                    elif ab.upper() == aab and hab != aab:
                        det_home = -v
                except ValueError:
                    pass
            sp = it.get("spread")
            try:
                sp = float(sp) if sp is not None else None
            except Exception:
                sp = None
            cl = it.get("home_close_ps")
            # 2022-23 ESPN BET "close.pointSpread" holds the spread juice (-125 etc.), not the line
            if cl is not None and abs(cl) > 60:
                cl = None
            if det_home is not None and sp is not None:
                sign_chk["checked"] += 1
                if abs(sp - det_home) < 1e-6:
                    sign_chk["spread_field_matches_details"] += 1
                elif abs(sp + det_home) < 1e-6 and det_home != 0:
                    sign_chk["spread_field_opposite_details"] += 1
            if cl is not None:
                sign_chk["close_present"] += 1
                if det_home is not None and abs(cl - det_home) < 1e-6:
                    sign_chk["close_matches_details"] += 1
            if cl is not None:
                hs = cl
            elif det_home is not None:
                hs = det_home
            else:
                hs = sp
            tot = it.get("close_total")
            if tot is not None and not (80 <= tot <= 220):
                tot = None
            if tot is None:
                try:
                    tot = float(it.get("over_under")) if it.get("over_under") is not None else None
                except Exception:
                    tot = None
            rows.append(dict(game_id=int(r.game_id), provider=prov, home_spread=hs, total=tot,
                             open_home_spread=it.get("home_open_ps"), open_total=it.get("open_total"),
                             from_close=cl is not None))
    o = pd.DataFrame(rows)
    o = o[o.home_spread.isna() | (o.home_spread.abs() <= 60)]
    o.loc[o.total.notna() & ((o.total < 80) | (o.total > 220)), "total"] = np.nan
    agg = o.groupby("game_id").agg(close_spread=("home_spread", "median"), close_total=("total", "median"),
                                  n_books_spread=("home_spread", "count"), n_books_total=("total", "count"),
                                  open_spread=("open_home_spread", "median"), open_total=("open_total", "median"),
                                  close_share=("from_close", "mean")).reset_index()
    return agg, o, dict(provider_rows=prov_count, sign_check=sign_chk)


# ---------------------------------------------------------------- ratings
def fit_adj(obs, teams, prior_off, prior_def, prior_pace_t):
    """Ridge opponent adjustment. obs: off, de, poss, h (home indicator for offense), oe."""
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    m = len(obs)
    oi = obs.off.map(idx).values
    di = obs.de.map(idx).values
    w = obs.poss.values.astype(float)
    # efficiency: columns [O_1..O_n, D_1..D_n, mu, hca]; oe = mu + O_off - D_def + hca * h
    rows = np.concatenate([np.arange(m), np.arange(m), np.arange(m), np.arange(m)])
    cols = np.concatenate([oi, n + di, np.full(m, 2 * n), np.full(m, 2 * n + 1)])
    vals = np.concatenate([np.ones(m), -np.ones(m), np.ones(m), obs.h.values.astype(float)])
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(m, 2 * n + 2))
    y = obs.oe.values.astype(float)
    pr = np.arange(2 * n)
    Xp = sparse.csr_matrix((np.ones(2 * n), (pr, pr)), shape=(2 * n, 2 * n + 2))
    yp = np.concatenate([prior_off, prior_def])
    wp = np.full(2 * n, PRIOR_POSS / 10.0)
    Xa = sparse.vstack([X, Xp]).tocsr()
    ya = np.concatenate([y, yp])
    wa = np.concatenate([w, wp])
    pen = np.concatenate([np.full(2 * n, RIDGE_ADJ), [1e-6, 1e-6]])  # tiny ridge keeps mu/hca solvable when all prior games are neutral
    A = (Xa.T @ sparse.diags(wa) @ Xa).toarray() + np.diag(pen)
    b = Xa.T @ (wa * ya)
    beta = np.linalg.solve(A, b)
    O, D, mu, hca = beta[:n], beta[n:2 * n], beta[2 * n], beta[2 * n + 1]
    # pace: poss = mu_p + P_off + P_def
    rows = np.concatenate([np.arange(m), np.arange(m), np.arange(m)])
    cols = np.concatenate([oi, di, np.full(m, n)])
    vals = np.ones(3 * m)
    Xp2 = sparse.csr_matrix((vals, (rows, cols)), shape=(m, n + 1))
    pr = np.arange(n)
    Xpp = sparse.csr_matrix((np.ones(n), (pr, pr)), shape=(n, n + 1))
    Xa = sparse.vstack([Xp2, Xpp]).tocsr()
    ya = np.concatenate([obs.poss.values.astype(float), prior_pace_t])
    wa = np.concatenate([np.ones(m), np.full(n, PRIOR_POSS / 70.0)])
    A = (Xa.T @ sparse.diags(wa) @ Xa).toarray() + np.diag(np.concatenate([np.full(n, 3.0), [0.0]]))
    bp = np.linalg.solve(A, Xa.T @ (wa * ya))
    P, mu_p = bp[:n], bp[n]
    return dict(O=O, D=D, mu=mu, hca=hca, P=P, mu_p=mu_p, idx=idx)


def season_obs(gs):
    gs = gs[gs.poss.notna()]
    h = pd.DataFrame(dict(game_id=gs.game_id.values, date=gs.game_date.values, off=gs.home_id.values,
                          de=gs.away_id.values, poss=gs.poss.values, h=(1 - gs.neutral.values),
                          pts=gs.home_score.values))
    a = pd.DataFrame(dict(game_id=gs.game_id.values, date=gs.game_date.values, off=gs.away_id.values,
                          de=gs.home_id.values, poss=gs.poss.values, h=-(1 - gs.neutral.values),
                          pts=gs.away_score.values))
    o = pd.concat([h, a], ignore_index=True)
    o["oe"] = 100.0 * o.pts / o.poss
    return o


def build_ratings(g):
    """Daily snapshots: ratings for games on date D use only games with date < D (same season) + shrunk prior season."""
    out = []
    season_final = {}
    for s in SEASONS:
        gs = g[(g.season == s)]
        obs = season_obs(gs)
        teams = sorted(set(gs.home_id) | set(gs.away_id))
        n = len(teams)
        prev = season_final.get(s - 1)
        if prev is None:
            po, pd_, pp = np.zeros(n), np.zeros(n), np.zeros(n)
        else:
            po = np.array([prev["O"].get(t, 0.0) for t in teams]) * 0.7
            pd_ = np.array([prev["D"].get(t, 0.0) for t in teams]) * 0.7
            pp = np.array([prev["P"].get(t, 0.0) for t in teams]) * 0.7
        dates = np.sort(gs.game_date.unique())
        for d in dates:
            prior = obs[obs.date < d]
            if len(prior) < 2:
                fit = dict(O=po, D=pd_, mu=100.0, hca=3.0, P=pp, mu_p=69.0, idx={t: i for i, t in enumerate(teams)})
            else:
                fit = fit_adj(prior, teams, po, pd_, pp)
            gd = gs[gs.game_date == d]
            gp_prior = prior.groupby("off").size().to_dict()
            for r in gd.itertuples():
                ih, ia = fit["idx"][r.home_id], fit["idx"][r.away_id]
                out.append(dict(game_id=r.game_id, h_adj_o=fit["O"][ih], h_adj_d=fit["D"][ih],
                                a_adj_o=fit["O"][ia], a_adj_d=fit["D"][ia],
                                h_pace=fit["P"][ih], a_pace=fit["P"][ia], lg_eff=fit["mu"], lg_pace=fit["mu_p"],
                                hca_fit=fit["hca"], h_prior_games=gp_prior.get(r.home_id, 0),
                                a_prior_games=gp_prior.get(r.away_id, 0)))
        if len(obs) > 2:
            f = fit_adj(obs, teams, po, pd_, pp)
            season_final[s] = dict(O={t: f["O"][i] for t, i in f["idx"].items()},
                                   D={t: f["D"][i] for t, i in f["idx"].items()},
                                   P={t: f["P"][i] for t, i in f["idx"].items()})
    return pd.DataFrame(out)


def build_team_history(g):
    """Per team-game causal schedule/fatigue/3PT features from strictly earlier dates."""
    h = pd.DataFrame(dict(game_id=g.game_id, season=g.season, date=g.game_date, team=g.home_id, opp=g.away_id,
                          home=1 - g.neutral, pf=g.home_score, pa=g.away_score,
                          fg3m=g.h_fg3_fgm, fg3a=g.h_fg3_fga, ofg3m=g.a_fg3_fgm, ofg3a=g.a_fg3_fga))
    a = pd.DataFrame(dict(game_id=g.game_id, season=g.season, date=g.game_date, team=g.away_id, opp=g.home_id,
                          home=-(1 - g.neutral), pf=g.away_score, pa=g.home_score,
                          fg3m=g.a_fg3_fgm, fg3a=g.a_fg3_fga, ofg3m=g.h_fg3_fgm, ofg3a=g.h_fg3_fga))
    t = pd.concat([h.assign(side="h"), a.assign(side="a")], ignore_index=True)
    t = t.sort_values(["team", "season", "date", "game_id"]).reset_index(drop=True)
    feats = []
    for (team, season), grp in t.groupby(["team", "season"], sort=False):
        dates = grp.date.values
        for i in range(len(grp)):
            d = dates[i]
            prev = grp.iloc[:i]
            prev = prev[prev.date.values < d]
            if len(prev) == 0:
                feats.append(dict(rest=10.0, b2b=0, games_last3=0, games_last7=0, season_games=0,
                                  fg3p=np.nan, ofg3p=np.nan, fg3a_pg=np.nan))
                continue
            last = prev.date.values[-1]
            rest = float((d - last) / np.timedelta64(1, "D"))
            dd = (d - prev.date.values) / np.timedelta64(1, "D")
            f3a = prev.fg3a.sum()
            of3a = prev.ofg3a.sum()
            feats.append(dict(rest=min(rest, 14.0), b2b=int(rest <= 1.0), games_last3=int((dd <= 3).sum()),
                              games_last7=int((dd <= 7).sum()), season_games=len(prev),
                              fg3p=(prev.fg3m.sum() / f3a) if f3a > 0 else np.nan,
                              ofg3p=(prev.ofg3m.sum() / of3a) if of3a > 0 else np.nan,
                              fg3a_pg=prev.fg3a.mean()))
    t = pd.concat([t, pd.DataFrame(feats)], axis=1)
    lg = []
    for season, grp in t.groupby("season"):
        gg = g[(g.season == season)]
        daily = gg.groupby("game_date")[["h_fg3_fgm", "h_fg3_fga", "a_fg3_fgm", "a_fg3_fga"]].sum()
        cm = (daily.h_fg3_fgm + daily.a_fg3_fgm).cumsum().shift(1)
        ca = (daily.h_fg3_fga + daily.a_fg3_fga).cumsum().shift(1)
        lgp = (cm / ca)
        lg.append(pd.DataFrame(dict(season=season, date=lgp.index, lg_fg3p=lgp.values)))
    lg = pd.concat(lg)
    t = t.merge(lg, on=["season", "date"], how="left")
    t["fg3_luck"] = t.fg3p - t.lg_fg3p
    t["ofg3_luck"] = t.ofg3p - t.lg_fg3p
    return t


def build_frame():
    g, audit = load_games()
    odds, odds_long, oaudit = load_odds(g)
    audit.update(oaudit)
    rat = build_ratings(g)
    th = build_team_history(g)
    g = g.merge(rat, on="game_id", how="left").merge(odds, on="game_id", how="left")
    keep = ["game_id", "rest", "b2b", "games_last3", "games_last7", "season_games", "fg3_luck", "ofg3_luck", "fg3a_pg"]
    for side in "ha":
        sub = th[th.side == side][keep].rename(columns={c: f"{side}_{c}" for c in keep if c != "game_id"})
        g = g.merge(sub, on="game_id", how="left")
    g["margin"] = g.home_score - g.away_score
    g["total_pts"] = g.home_score + g.away_score
    g["h_power"] = g.home_conf_id.isin(POWER_CONF_IDS)
    g["a_power"] = g.away_conf_id.isin(POWER_CONF_IDS)
    g["tier"] = np.where(g.h_power & g.a_power, "power",
                         np.where(~g.h_power & ~g.a_power, "midlow", "mixed"))
    g["month"] = g.game_date.dt.month
    g["early"] = g.month.isin([11, 12])
    g["week"] = ((g.game_date - g.groupby("season").game_date.transform("min")).dt.days // 7).astype(int)
    key = g.season.astype(str) + "_" + g.game_date.astype(str) + "_" + g.home_id.astype(str) + "_" + g.away_id.astype(str)
    audit["dup_same_teams_same_date"] = int(key.duplicated().sum())
    return g, audit, odds_long


# ---------------------------------------------------------------- features
def spread_features(g):
    X = pd.DataFrame(index=g.index)
    X["adj_net_diff"] = (g.h_adj_o + g.h_adj_d) - (g.a_adj_o + g.a_adj_d)
    X["adj_o_diff"] = g.h_adj_o - g.a_adj_o
    X["adj_d_diff"] = g.h_adj_d - g.a_adj_d
    X["home_court"] = 1 - g.neutral
    X["pace_sum"] = g.h_pace + g.a_pace
    X["rest_diff"] = g.h_rest - g.a_rest
    X["b2b_diff"] = g.h_b2b - g.a_b2b
    X["g3_diff"] = g.h_games_last3 - g.a_games_last3
    X["g7_diff"] = g.h_games_last7 - g.a_games_last7
    X["fg3_luck_diff"] = g.h_fg3_luck - g.a_fg3_luck
    X["ofg3_luck_diff"] = g.h_ofg3_luck - g.a_ofg3_luck
    X["min_season_games"] = np.minimum(g.h_season_games, g.a_season_games)
    X["midlow"] = (g.tier == "midlow").astype(int)
    X["power"] = (g.tier == "power").astype(int)
    X["adj_net_diff_x_midlow"] = X.adj_net_diff * X.midlow
    X["conf_game"] = (g.home_conf_id == g.away_conf_id).astype(int)
    return X.astype(float)


def total_features(g, market=False):
    X = pd.DataFrame(index=g.index)
    X["adj_o_sum"] = g.h_adj_o + g.a_adj_o
    X["adj_d_sum"] = g.h_adj_d + g.a_adj_d
    X["pace_sum"] = g.h_pace + g.a_pace
    X["lg_eff"] = g.lg_eff
    X["lg_pace"] = g.lg_pace
    X["neutral"] = g.neutral
    for c in ["rest", "b2b", "games_last3", "games_last7"]:
        X[f"{c}_sum"] = g[f"h_{c}"] + g[f"a_{c}"]
    X["fg3_luck_sum"] = g.h_fg3_luck + g.a_fg3_luck
    X["ofg3_luck_sum"] = g.h_ofg3_luck + g.a_ofg3_luck
    X["min_season_games"] = np.minimum(g.h_season_games, g.a_season_games)
    X["midlow"] = (g.tier == "midlow").astype(int)
    X["power"] = (g.tier == "power").astype(int)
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
LGB_GRID = [dict(num_leaves=7, min_data_in_leaf=100), dict(num_leaves=15, min_data_in_leaf=200),
            dict(num_leaves=31, min_data_in_leaf=400)]


def lgb_fit_predict(Xtr, ytr, Xva, yva, Xte, params):
    p = dict(objective="regression", learning_rate=0.03, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=5.0, verbosity=-1, num_threads=1, seed=113, deterministic=True)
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
            iva = g.season == FIRST_MODEL_SEASON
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
        chosen.append({"season": season, **best})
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


# ---------------------------------------------------------------- scoring
def bet_stats(win, push, prof):
    wins = int(np.sum(win & ~push))
    losses = int(np.sum(~win & ~push))
    return dict(n_bets=int(len(win)), pushes=int(np.sum(push)), wins=wins, losses=losses,
                win_rate=(wins / (wins + losses)) if wins + losses else np.nan,
                roi=float(np.mean(prof)) if len(prof) else np.nan, units=float(np.sum(prof)))


def cluster_boot(dates, fn, n_boot=N_BOOT):
    uk, inv = np.unique(dates, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv, minlength=len(uk))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = RNG.integers(0, len(uk), len(uk))
        ii = np.concatenate([order[starts[j]:starts[j] + counts[j]] for j in pick])
        out[b] = fn(ii)
    return out


def ci(v):
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def settle(side_pos, outcome, price):
    push = outcome == 0
    win = np.where(side_pos, outcome > 0, outcome < 0)
    prof = np.where(push, 0.0, np.where(win, 100.0 / price, -1.0))
    return win, push, prof


def evaluate(oos, edge, outcome, thresholds=THRESHOLDS, boot=True):
    res = {"thresholds": [], "by_season": []}
    dates = oos.game_date.astype(str).values
    edge = np.asarray(edge, float)
    outcome = np.asarray(outcome, float)
    for th in thresholds:
        bet = (np.abs(edge) >= th if th > 0 else np.abs(edge) > 1e-9) & np.isfinite(edge) & np.isfinite(outcome)
        if bet.sum() < 5:
            continue
        for price in [110.0, 105.0]:
            win, push, prof = settle(edge[bet] > 0, outcome[bet], price)
            st = bet_stats(win, push, prof)
            if boot:
                d = dates[bet]
                st["roi_ci95"] = ci(cluster_boot(d, lambda ii: prof[ii].mean()))
                st["win_rate_ci95"] = ci(cluster_boot(d, lambda ii: (win[ii] & ~push[ii]).sum() / max((~push[ii]).sum(), 1)))
            res["thresholds"].append(dict(threshold=th, price=f"-{int(price)}", **st))
    for th in [0.0, 2.0]:
        bet = (np.abs(edge) >= th if th > 0 else np.abs(edge) > 1e-9) & np.isfinite(edge) & np.isfinite(outcome)
        for s in OOS_SEASONS:
            m = bet & (oos.season.values == s)
            if m.sum() == 0:
                continue
            win, push, prof = settle(edge[m] > 0, outcome[m], 110.0)
            res["by_season"].append(dict(threshold=th, season=int(s), **bet_stats(win, push, prof)))
    return res


def accuracy(oos, pred, target, market):
    pred, target, market = np.asarray(pred, float), np.asarray(target, float), np.asarray(market, float)
    m = np.isfinite(pred) & np.isfinite(target) & np.isfinite(market)
    pm, y, mk = pred[m], target[m], market[m]
    dates = oos.game_date.astype(str).values[m]
    out = dict(n=int(m.sum()), model_rmse=float(np.sqrt(np.mean((pm - y) ** 2))),
               market_rmse=float(np.sqrt(np.mean((mk - y) ** 2))),
               model_mae=float(np.mean(np.abs(pm - y))), market_mae=float(np.mean(np.abs(mk - y))))
    out["rmse_diff_model_minus_market"] = out["model_rmse"] - out["market_rmse"]
    out["rmse_diff_ci95"] = ci(cluster_boot(dates, lambda ii: np.sqrt(np.mean((pm[ii] - y[ii]) ** 2)) - np.sqrt(np.mean((mk[ii] - y[ii]) ** 2))))
    e, r = pm - mk, y - mk
    out["corr_edge_vs_market_resid"] = float(np.corrcoef(e, r)[0, 1]) if np.std(e) > 0 and len(e) > 2 else np.nan
    by = []
    for s in OOS_SEASONS:
        k = oos.season.values[m] == s
        if k.sum():
            by.append(dict(season=int(s), n=int(k.sum()), model_rmse=float(np.sqrt(np.mean((pm[k] - y[k]) ** 2))),
                           market_rmse=float(np.sqrt(np.mean((mk[k] - y[k]) ** 2)))))
    out["by_season"] = by
    return out


def sub_eval(oos, mask, side_pos, outcome):
    m = np.asarray(mask, bool) & np.isfinite(outcome)
    if m.sum() < 5:
        return dict(n_bets=int(m.sum()))
    side_pos = np.asarray(side_pos, bool)
    win, push, prof = settle(side_pos[m], outcome[m], 110.0)
    st = bet_stats(win, push, prof)
    d = oos.game_date.astype(str).values[m]
    st["roi_ci95"] = ci(cluster_boot(d, lambda ii: prof[ii].mean()))
    _, _, prof105 = settle(side_pos[m], outcome[m], 105.0)
    st["roi_-105"] = float(prof105.mean())
    by = []
    for s in OOS_SEASONS:
        k = oos.season.values[m] == s
        if k.sum():
            by.append(dict(season=int(s), n=int(k.sum()), roi=float(prof[k].mean())))
    st["by_season"] = by
    return st


def subsignals(oos):
    out = {}
    ats = (oos.margin + oos.close_spread).values
    tot = (oos.total_pts - oos.close_total).values
    for tier in ["all", "power", "midlow", "mixed"]:
        tm = np.ones(len(oos), bool) if tier == "all" else (oos.tier.values == tier)
        hb, ab = oos.h_b2b.values == 1, oos.a_b2b.values == 1
        out[f"{tier}__home_b2b_away_rested__bet_away"] = sub_eval(oos, tm & hb & ~ab, np.zeros(len(oos), bool), ats)
        out[f"{tier}__away_b2b_home_rested__bet_home"] = sub_eval(oos, tm & ab & ~hb, np.ones(len(oos), bool), ats)
        rd = (oos.h_rest - oos.a_rest).values
        out[f"{tier}__rest_adv_ge2__bet_rested"] = sub_eval(oos, tm & (np.abs(rd) >= 2), rd > 0, ats)
        h3 = oos.h_games_last3.values >= 2
        a3 = oos.a_games_last3.values >= 2
        out[f"{tier}__home_2plus_in_prev3d_away_not__bet_away"] = sub_eval(oos, tm & h3 & ~a3, np.zeros(len(oos), bool), ats)
        out[f"{tier}__away_2plus_in_prev3d_home_not__bet_home"] = sub_eval(oos, tm & a3 & ~h3, np.ones(len(oos), bool), ats)
        ok = tm & (oos.h_season_games.values >= 8) & (oos.a_season_games.values >= 8)
        diff = ((oos.h_fg3_luck - oos.a_fg3_luck) - (oos.h_ofg3_luck - oos.a_ofg3_luck)).values
        fin = ok & np.isfinite(diff)
        thr = np.nanquantile(np.abs(diff[fin]), 0.8) if fin.sum() > 10 else np.inf
        m = fin & (np.abs(diff) >= thr)
        out[f"{tier}__fade_net3pt_luck_top20pct"] = sub_eval(oos, m, diff < 0, ats)
        out[f"{tier}__both_b2b__bet_under"] = sub_eval(oos, tm & hb & ab, np.zeros(len(oos), bool), tot)
        ls = (oos.h_fg3_luck + oos.a_fg3_luck).values
        finl = ok & np.isfinite(ls)
        if finl.sum() > 10:
            hi = np.nanquantile(ls[finl], 0.8)
            lo = np.nanquantile(ls[finl], 0.2)
            out[f"{tier}__both_hot_3pt_top20__bet_under"] = sub_eval(oos, finl & (ls >= hi), np.zeros(len(oos), bool), tot)
            out[f"{tier}__both_cold_3pt_bottom20__bet_over"] = sub_eval(oos, finl & (ls <= lo), np.ones(len(oos), bool), tot)
    out["all__always_home"] = sub_eval(oos, np.ones(len(oos), bool), np.ones(len(oos), bool), ats)
    out["all__always_favorite"] = sub_eval(oos, oos.close_spread.values != 0, oos.close_spread.values < 0, ats)
    out["all__always_underdog"] = sub_eval(oos, oos.close_spread.values != 0, oos.close_spread.values > 0, ats)
    out["all__always_under"] = sub_eval(oos, np.ones(len(oos), bool), np.zeros(len(oos), bool), tot)
    out["all__always_over"] = sub_eval(oos, np.ones(len(oos), bool), np.ones(len(oos), bool), tot)
    return out


def main():
    t0 = time.time()
    download()
    g, audit, odds_long = build_frame()
    print("frame", len(g), round(time.time() - t0), flush=True)
    d1 = g[g.d1].copy()
    cov = []
    for s in SEASONS:
        k = d1[d1.season == s]
        cov.append(dict(season=int(s), d1_games=int(len(k)), with_spread=int(k.close_spread.notna().sum()),
                        with_total=int(k.close_total.notna().sum()),
                        median_books=float(k.n_books_spread.median()) if k.n_books_spread.notna().any() else 0,
                        close_field_share=float(k.close_share.mean()) if k.close_share.notna().any() else 0,
                        tier_counts={str(a): int(b) for a, b in k[k.close_spread.notna()].tier.value_counts().items()},
                        date_min=str(k.game_date.min().date()), date_max=str(k.game_date.max().date())))
    audit["coverage_by_season"] = cov
    k = d1[d1.close_spread.notna()]
    audit["corr_margin_vs_neg_close_spread"] = float(np.corrcoef(k.margin, -k.close_spread)[0, 1])
    kt = k[k.close_total.notna()]
    audit["corr_total_vs_close_total"] = float(np.corrcoef(kt.total_pts, kt.close_total)[0, 1])
    fav_home = k.close_spread < 0
    audit["home_favorite_share"] = float(fav_home.mean())
    audit["home_favorite_win_share"] = float((k.margin[fav_home] > 0).mean())
    audit["mean_margin_plus_close_spread"] = float((k.margin + k.close_spread).mean())
    audit["corr_by_season"] = {int(s): float(np.corrcoef(kk.margin, -kk.close_spread)[0, 1]) for s, kk in k.groupby("season")}
    # opening line check where available
    ko = k[k.open_spread.notna()]
    if len(ko) > 10:
        audit["open_spread_check"] = dict(n=int(len(ko)), corr_margin_vs_neg_open=float(np.corrcoef(ko.margin, -ko.open_spread)[0, 1]),
                                          corr_open_close=float(np.corrcoef(ko.open_spread, ko.close_spread)[0, 1]))
    m = d1[d1.close_spread.notna()].copy().reset_index(drop=True)
    Xs = spread_features(m)
    ps, chosen_s = walk_forward(m, Xs, m.margin.values, (m.margin + m.close_spread).values)
    for kk, v in ps.items():
        m[f"sp_{kk}"] = v
    m["sp_fund_avg"] = m[["sp_fund_ridge", "sp_fund_lgb"]].mean(axis=1)
    m["sp_resid_avg"] = m[["sp_resid_ridge", "sp_resid_lgb"]].mean(axis=1)
    print("spread models", round(time.time() - t0), flush=True)
    mt = m[m.close_total.notna()].copy().reset_index(drop=True)
    Xt = total_features(mt, market=False)
    pt, chosen_t = walk_forward(mt, Xt, mt.total_pts.values, (mt.total_pts - mt.close_total).values)
    for kk, v in pt.items():
        mt[f"tt_{kk}"] = v
    Xtm = total_features(mt, market=True)
    ptm, chosen_tm = walk_forward(mt, Xtm, mt.total_pts.values, (mt.total_pts - mt.close_total).values)
    for kk, v in ptm.items():
        mt[f"ttm_{kk}"] = v
    for pre in ["tt", "ttm"]:
        mt[f"{pre}_fund_avg"] = mt[[f"{pre}_fund_ridge", f"{pre}_fund_lgb"]].mean(axis=1)
        mt[f"{pre}_resid_avg"] = mt[[f"{pre}_resid_ridge", f"{pre}_resid_lgb"]].mean(axis=1)
    print("total models", round(time.time() - t0), flush=True)

    res = dict(audit=audit, spread_hyperparams=chosen_s, total_hyperparams=chosen_t, total_market_hyperparams=chosen_tm)
    oos = m[m.season.isin(OOS_SEASONS)].copy()
    oost = mt[mt.season.isin(OOS_SEASONS)].copy()
    res["n_model_sample"] = int(len(m))
    res["n_model_sample_totals"] = int(len(mt))
    res["n_oos_spread"] = int(len(oos))
    res["n_oos_total"] = int(len(oost))
    res["oos_by_season"] = {int(a): int(b) for a, b in oos.season.value_counts().sort_index().items()}
    res["oos_by_tier"] = {str(a): int(b) for a, b in oos.tier.value_counts().items()}

    slices = {
        "overall": lambda d: np.ones(len(d), bool),
        "power": lambda d: d.tier.values == "power",
        "midlow": lambda d: d.tier.values == "midlow",
        "mixed": lambda d: d.tier.values == "mixed",
        "neutral": lambda d: d.neutral.values == 1,
        "non_neutral": lambda d: d.neutral.values == 0,
        "early_nov_dec": lambda d: d.early.values,
        "conf_play_jan_mar": lambda d: ~d.early.values,
        "midlow_early": lambda d: (d.tier.values == "midlow") & d.early.values,
        "midlow_conf_play": lambda d: (d.tier.values == "midlow") & ~d.early.values,
        "midlow_neutral": lambda d: (d.tier.values == "midlow") & (d.neutral.values == 1),
    }
    res["spread_accuracy"] = {}
    res["spread_bets"] = {}
    for sl, fn in slices.items():
        o = oos[fn(oos)]
        res["spread_accuracy"][sl] = {}
        res["spread_bets"][sl] = {}
        for mdl in ["fund_ridge", "fund_lgb", "fund_avg", "resid_ridge", "resid_lgb", "resid_avg"]:
            if mdl.startswith("fund"):
                pred = o[f"sp_{mdl}"].values
                edge = pred + o.close_spread.values
            else:
                edge = o[f"sp_{mdl}"].values
                pred = edge - o.close_spread.values
            res["spread_accuracy"][sl][mdl] = accuracy(o, pred, o.margin.values, -o.close_spread.values)
            res["spread_bets"][sl][mdl] = evaluate(o, edge, (o.margin + o.close_spread).values,
                                                 boot=sl in ("overall", "power", "midlow", "mixed"))
        print("spread slice", sl, round(time.time() - t0), flush=True)
    res["total_accuracy"] = {}
    res["total_bets"] = {}
    for sl, fn in slices.items():
        o = oost[fn(oost)]
        res["total_accuracy"][sl] = {}
        res["total_bets"][sl] = {}
        for pre in ["tt", "ttm"]:
            for mdl in ["fund_ridge", "fund_lgb", "fund_avg", "resid_ridge", "resid_lgb", "resid_avg"]:
                name = mdl if pre == "tt" else "mkt_" + mdl
                if mdl.startswith("fund"):
                    pred = o[f"{pre}_{mdl}"].values
                    edge = pred - o.close_total.values
                else:
                    edge = o[f"{pre}_{mdl}"].values
                    pred = edge + o.close_total.values
                res["total_accuracy"][sl][name] = accuracy(o, pred, o.total_pts.values, o.close_total.values)
                res["total_bets"][sl][name] = evaluate(o, edge, (o.total_pts - o.close_total).values,
                                                     boot=sl in ("overall", "power", "midlow", "mixed"))
        print("total slice", sl, round(time.time() - t0), flush=True)
    res["subsignals"] = subsignals(oos)
    exp_margin = ((oos.h_adj_o + oos.h_adj_d) - (oos.a_adj_o + oos.a_adj_d)) * (oos.lg_pace + (oos.h_pace + oos.a_pace) / 2) / 100 \
        + oos.hca_fit * (1 - oos.neutral)
    res["raw_adj_eff_accuracy"] = {sl: accuracy(oos[fn(oos)], exp_margin[fn(oos)].values, oos[fn(oos)].margin.values,
                                              -oos[fn(oos)].close_spread.values)
                                  for sl, fn in slices.items() if sl in ("overall", "power", "midlow", "mixed")}
    m.to_parquet(CACHE / "features_preds.parquet")
    mt.to_parquet(CACHE / "features_preds_totals.parquet")
    json.dump(res, open(CACHE / "results.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print("done", round(time.time() - t0))


if __name__ == "__main__":
    main()
