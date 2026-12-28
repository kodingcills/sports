#!/usr/bin/env python3
"""NCAA Football (FBS) opponent-adjusted efficiency, SP+-style margin/turnover luck spreads & totals falsification.

$0 offline falsification, 2016-2026 seasons (2016 = prior-season ratings only), held-out OOS 2021-2026.
Data (cached under data/spl115/, gitignored):
  * sportsdataverse-data release cfb_schedules (ESPN schedules: scores, divisions, conferences, neutral site, week)
  * release espn_cfb_team_box (team box scores: yards, attempts, turnovers, fumbles lost, INTs)
  * release espn_cfb_adv_turnover (total fumbles, fumble recoveries, expected turnovers)
  * release espn_cfb_betting (sportsdataverse closing spread/total; cross-check)
  * ESPN core API .../college-football/events/{id}/competitions/{id}/odds (all providers, open/close where stored)
Writes data/spl115/results.json and data/spl115/features_preds.parquet. No live orders, no paid APIs.
"""
import json
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import sparse
from scipy.stats import norm

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "spl115"
CACHE.mkdir(parents=True, exist_ok=True)
REL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
SEASONS = list(range(2016, 2027))
FIRST_MODEL_SEASON = 2017
OOS_SEASONS = list(range(2021, 2027))
THRESHOLDS = [0.0, 1.0, 2.0, 3.0]
N_BOOT = 2000
RNG = np.random.default_rng(115)
NON_BOOK = {"teamrankings", "accuscore", "numberfire", "consensus", "sportsinsights", "opening"}
POWER_CONFS_P5 = {"ACC", "Big 12", "Big Ten", "SEC", "Pac-12"}
POWER_CONFS_P4 = {"ACC", "Big 12", "Big Ten", "SEC"}
RIDGE_ADJ = 3.0        # ridge penalty on team effects (game-weighted)
PRIOR_GAMES = 4.0      # prior-season rating weight in games
SHRINK_PRIOR = 0.65    # year-to-year carry-over of team ratings


# ---------------------------------------------------------------- data
def download():
    for s in SEASONS:
        for name, url in [
            (f"cfb_schedules_{s}.parquet", f"{REL}/cfb_schedules/cfb_schedules_{s}.parquet"),
            (f"team_box_{s}.parquet", f"{REL}/espn_cfb_team_box/team_box_{s}.parquet"),
            (f"adv_turnover_{s}.parquet", f"{REL}/espn_cfb_adv_turnover/adv_turnover_{s}.parquet"),
            (f"betting_{s}.parquet", f"{REL}/espn_cfb_betting/betting_{s}.parquet"),
        ]:
            dest = CACHE / name
            if not dest.exists() or dest.stat().st_size < 1000:
                urllib.request.urlretrieve(url, dest)
    dist = CACHE / "odds_providers.parquet"
    if dist.exists():
        return
    raw = CACHE / "odds_raw"
    raw.mkdir(exist_ok=True)
    ids = []
    for s in SEASONS:
        sc = pd.read_parquet(CACHE / f"cfb_schedules_{s}.parquet")
        f = sc[((sc.home_division == "fbs") | (sc.away_division == "fbs")) & (sc.completed == True)]  # noqa: E712
        ids += [int(x) for x in f.game_id]
    ids = sorted(set(ids))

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
        p = raw / f"{gid}.json"
        if p.exists():
            return 0
        u = ("https://sports.core.api.espn.com/v2/sports/football/leagues/college-football/"
             f"events/{gid}/competitions/{gid}/odds")
        for k in range(5):
            try:
                j = json.loads(urllib.request.urlopen(u, timeout=40).read())
                rows = []
                for it in j.get("items", []):
                    h = it.get("homeTeamOdds") or {}
                    a = it.get("awayTeamOdds") or {}

                    def ps(side, when):
                        return num(((side.get(when) or {}).get("pointSpread") or {}).get("american"))

                    def tot(when):
                        return num(((it.get(when) or {}).get("total") or {}).get("american"))
                    rows.append(dict(provider=(it.get("provider") or {}).get("name"), spread=it.get("spread"),
                                     details=it.get("details"), over_under=it.get("overUnder"),
                                     h_open_ps=ps(h, "open"), h_close_ps=ps(h, "close"), h_cur_ps=ps(h, "current"),
                                     a_open_ps=ps(a, "open"), a_close_ps=ps(a, "close"), a_cur_ps=ps(a, "current"),
                                     open_total=tot("open"), close_total=tot("close"), cur_total=tot("current"),
                                     home_fav=h.get("favorite")))
                json.dump(rows, open(p, "w"))
                time.sleep(0.05)
                return 1
            except Exception:
                time.sleep(1 + 2 * k)
        return -1

    todo = [g for g in ids if not (raw / f"{g}.json").exists()]
    if todo:
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(get, todo))
    recs = []
    for gid in ids:
        p = raw / f"{gid}.json"
        if not p.exists():
            continue
        try:
            rows = json.load(open(p))
        except Exception:
            continue
        for r in rows:
            r["game_id"] = gid
            recs.append(r)
    pd.DataFrame(recs).to_parquet(dist, index=False)
    shutil.rmtree(raw)  # raw provider JSONs are distilled; keep the cache compact


def is_power(conf, team, season):
    if team == "Notre Dame":
        return True
    if season <= 2023:
        return conf in POWER_CONFS_P5
    return conf in POWER_CONFS_P4


def _split(x, i, sep="/"):
    try:
        return float(str(x).split(sep)[i])
    except Exception:
        return np.nan


def load_games():
    frames, audit = [], {}
    for s in SEASONS:
        sc = pd.read_parquet(CACHE / f"cfb_schedules_{s}.parquet")
        n_all = len(sc)
        sc = sc[(sc.completed == True) & sc.home_points.notna() & sc.away_points.notna()].copy()  # noqa: E712
        part = (sc.home_division == "fbs") | (sc.away_division == "fbs")
        sc = sc[part].copy()
        tb = pd.read_parquet(CACHE / f"team_box_{s}.parquet")
        b = pd.DataFrame(dict(game_id=tb.game_id.astype("int64"), team_id=tb.team_id.astype(int),
                              yards=pd.to_numeric(tb.totalYards, errors="coerce"),
                              pass_yds=pd.to_numeric(tb.netPassingYards, errors="coerce"),
                              rush_yds=pd.to_numeric(tb.rushingYards, errors="coerce"),
                              pass_att=tb.completionAttempts.map(lambda x: _split(x, 1)),
                              rush_att=pd.to_numeric(tb.rushingAttempts, errors="coerce"),
                              first_downs=pd.to_numeric(tb.firstDowns, errors="coerce"),
                              turnovers=pd.to_numeric(tb.turnovers, errors="coerce"),
                              fumbles_lost=pd.to_numeric(tb.fumblesLost, errors="coerce"),
                              ints=pd.to_numeric(tb.interceptions, errors="coerce")))
        b["plays"] = b.pass_att + b.rush_att
        at = pd.read_parquet(CACHE / f"adv_turnover_{s}.parquet")
        at = pd.DataFrame(dict(game_id=at.game_id.astype("int64"), team_id=at.team_id.astype(int),
                               total_fumbles=pd.to_numeric(at.total_fumbles, errors="coerce"),
                               fum_lost_adv=pd.to_numeric(at.fumbles_lost, errors="coerce"),
                               exp_to=pd.to_numeric(at.expected_turnovers, errors="coerce")))
        at = at.drop_duplicates(["game_id", "team_id"])
        b = b.drop_duplicates(["game_id", "team_id"]).merge(at, on=["game_id", "team_id"], how="left")
        g = sc[["game_id", "season", "week", "season_type", "start_date", "neutral_site", "conference_game",
                "home_id", "home_team", "home_abbreviation", "home_division", "home_conference", "home_points",
                "away_id", "away_team", "away_abbreviation", "away_division", "away_conference", "away_points"]].copy()
        g["game_id"] = g.game_id.astype("int64")
        g["home_id"] = g.home_id.astype(int)
        g["away_id"] = g.away_id.astype(int)
        stat_cols = [c for c in b.columns if c not in ("game_id", "team_id")]
        for side in ["home", "away"]:
            bb = b.rename(columns={c: f"{side[0]}_{c}" for c in stat_cols})
            g = g.merge(bb, left_on=["game_id", f"{side}_id"], right_on=["game_id", "team_id"], how="left").drop(columns="team_id")
        audit[s] = dict(schedule_rows=int(n_all), fbs_participant_completed=int(len(sc)),
                        fbs_vs_fbs=int(((sc.home_division == "fbs") & (sc.away_division == "fbs")).sum()),
                        dup_game_ids=int(sc.game_id.duplicated().sum()),
                        box_missing=int((g.h_yards.isna() | g.a_yards.isna()).sum()))
        frames.append(g)
    g = pd.concat(frames, ignore_index=True)
    g["kick"] = pd.to_datetime(g.start_date, utc=True)
    g["game_date"] = g.kick.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    g["month"] = g.game_date.dt.month
    g["neutral"] = g.neutral_site.fillna(False).astype(bool).astype(int)
    g["conf_game"] = g.conference_game.fillna(False).astype(bool).astype(int)
    g["fbs_game"] = (g.home_division == "fbs") & (g.away_division == "fbs")
    g["h_power"] = [is_power(c, t, s) for c, t, s in zip(g.home_conference, g.home_team, g.season)]
    g["a_power"] = [is_power(c, t, s) for c, t, s in zip(g.away_conference, g.away_team, g.season)]
    g["tier"] = np.where(g.h_power & g.a_power, "p4", np.where(~g.h_power & ~g.a_power, "g5", "mixed"))
    g["postseason"] = (g.season_type != "regular").astype(int)
    g = g.sort_values(["kick", "game_id"]).reset_index(drop=True)
    key = g.season.astype(str) + "_" + g.game_date.astype(str) + "_" + g.home_id.astype(str) + "_" + g.away_id.astype(str)
    audit["dup_same_teams_same_date"] = int(key.duplicated().sum())
    audit["ties"] = int((g.home_points == g.away_points).sum())
    return g, audit


def load_odds(g):
    """Consensus close/open from ESPN core API provider rows; sign from details text."""
    op = pd.read_parquet(CACHE / "odds_providers.parquet")
    meta = g.set_index("game_id")[["home_abbreviation", "away_abbreviation", "season"]]
    audit = dict(provider_rows=int(len(op)), juice_like_close_spread_rows=0, details_parsed=0,
                 spread_field_matches_details=0, spread_field_opposite_details=0)
    rows = []
    for r in op.itertuples():
        if r.game_id not in meta.index:
            continue
        prov = (r.provider or "").strip()
        pl = prov.lower()
        if not prov or "live" in pl:
            continue
        hab = str(meta.at[r.game_id, "home_abbreviation"]).upper()
        aab = str(meta.at[r.game_id, "away_abbreviation"]).upper()
        det = (r.details or "").strip() if isinstance(r.details, str) else ""
        det_home = None
        if det.upper() in ("EVEN", "PK"):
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
        if det_home is not None and pl not in NON_BOOK:
            audit["details_parsed"] += 1
            if r.spread is not None and np.isfinite(r.spread):
                if abs(r.spread - det_home) < 1e-6:
                    audit["spread_field_matches_details"] += 1
                elif abs(r.spread + det_home) < 1e-6 and det_home != 0:
                    audit["spread_field_opposite_details"] += 1
        # current/close home spread: prefer details (home perspective); fall back to spread field
        cur = det_home
        if cur is None and r.spread is not None and np.isfinite(r.spread) and abs(r.spread) <= 70:
            cur = float(r.spread)
        close = cur
        hc = r.h_close_ps
        if hc is not None and np.isfinite(hc):
            if abs(hc) > 70:
                audit["juice_like_close_spread_rows"] += 1
            elif det_home is None or abs(hc - det_home) <= 3.0:
                close = float(hc)
        # opening
        opn = None
        ho = r.h_open_ps
        if ho is not None and np.isfinite(ho) and abs(ho) <= 70:
            opn = float(ho)
        if pl == "opening":
            opn = cur
            close = np.nan
            cur = np.nan
        ou = r.over_under if r.over_under is not None and np.isfinite(r.over_under) else np.nan
        ct = r.close_total if r.close_total is not None and np.isfinite(r.close_total) else np.nan
        if np.isfinite(ct) and 25 <= ct <= 110:
            ou_close = ct
        else:
            ou_close = ou
        ot = r.open_total if r.open_total is not None and np.isfinite(r.open_total) else np.nan
        if pl == "opening":
            ot = ou
            ou_close = np.nan
        rows.append(dict(game_id=r.game_id, provider=prov, is_book=pl not in NON_BOOK, is_open_prov=pl == "opening",
                         close_spread=close, open_spread=opn, close_total=ou_close, open_total=ot))
    L = pd.DataFrame(rows)
    books = L[L.is_book]
    agg = books.groupby("game_id").agg(close_spread=("close_spread", "median"), close_total=("close_total", "median"),
                                       n_books=("close_spread", "count"),
                                       open_spread_books=("open_spread", "median"),
                                       open_total_books=("open_total", "median")).reset_index()
    opn = L[L.is_open_prov].groupby("game_id").agg(open_spread_prov=("open_spread", "median"),
                                                   open_total_prov=("open_total", "median")).reset_index()
    agg = agg.merge(opn, on="game_id", how="outer")
    agg["open_spread"] = agg.open_spread_books.fillna(agg.open_spread_prov)
    agg["open_total"] = agg.open_total_books.fillna(agg.open_total_prov)
    # sanity bounds
    agg.loc[agg.close_spread.abs() > 70, "close_spread"] = np.nan
    agg.loc[(agg.close_total < 25) | (agg.close_total > 110), "close_total"] = np.nan
    agg.loc[agg.open_spread.abs() > 70, "open_spread"] = np.nan
    agg.loc[(agg.open_total < 25) | (agg.open_total > 110), "open_total"] = np.nan
    # release cross-check
    rel = []
    for s in SEASONS:
        b = pd.read_parquet(CACHE / f"betting_{s}.parquet")
        rel.append(b[["game_id", "home_team_spread", "over_under"]].assign(game_id=lambda d: d.game_id.astype("int64")))
    rel = pd.concat(rel).drop_duplicates("game_id")
    agg = agg.merge(rel, on="game_id", how="outer")
    fl = []
    for s_ in SEASONS:
        b_ = pd.read_parquet(CACHE / f"betting_{s_}.parquet")
        fl.append(b_[["game_id", "game_spread_available", "over_under_available", "odds_source"]].assign(
            game_id=lambda d: d.game_id.astype("int64")))
    fl = pd.concat(fl).drop_duplicates("game_id")
    agg = agg.merge(fl, on="game_id", how="left")
    # release rows flagged unavailable (source 'default') are not real lines
    agg.loc[agg.game_spread_available == False, "home_team_spread"] = np.nan  # noqa: E712
    agg.loc[agg.over_under_available == False, "over_under"] = np.nan  # noqa: E712
    chk = agg[agg.close_spread.notna() & agg.home_team_spread.notna()]
    audit["release_crosscheck_n"] = int(len(chk))
    audit["release_crosscheck_within_1pt"] = float(((chk.close_spread - chk.home_team_spread).abs() <= 1.0).mean())
    audit["release_crosscheck_corr"] = float(np.corrcoef(chk.close_spread, chk.home_team_spread)[0, 1])
    # fallback to release line where API has none
    audit["close_spread_from_release_fallback"] = int((agg.close_spread.isna() & agg.home_team_spread.notna()).sum())
    agg["close_spread"] = agg.close_spread.fillna(agg.home_team_spread)
    agg["close_total"] = agg.close_total.fillna(agg.over_under)
    audit["providers"] = L.provider.value_counts().to_dict()
    return agg[["game_id", "close_spread", "close_total", "open_spread", "open_total", "n_books"]], audit, L


# ---------------------------------------------------------------- team-game table
def team_games(g):
    rows = []
    for side, opp in [("h", "a"), ("a", "h")]:
        d = pd.DataFrame(dict(
            game_id=g.game_id, season=g.season, date=g.game_date, kick=g.kick,
            team=g[f"{'home' if side == 'h' else 'away'}_id"], opp=g[f"{'away' if side == 'h' else 'home'}_id"],
            home_flag=(1 - g.neutral) * (1 if side == "h" else -1),
            pts=g.home_points if side == "h" else g.away_points,
            pts_against=g.away_points if side == "h" else g.home_points,
            yards=g[f"{side}_yards"], opp_yards=g[f"{opp}_yards"],
            plays=g[f"{side}_plays"], opp_plays=g[f"{opp}_plays"],
            pass_yds=g[f"{side}_pass_yds"], pass_att=g[f"{side}_pass_att"],
            opp_pass_yds=g[f"{opp}_pass_yds"], opp_pass_att=g[f"{opp}_pass_att"],
            rush_yds=g[f"{side}_rush_yds"], rush_att=g[f"{side}_rush_att"],
            opp_rush_yds=g[f"{opp}_rush_yds"], opp_rush_att=g[f"{opp}_rush_att"],
            turnovers=g[f"{side}_turnovers"], opp_turnovers=g[f"{opp}_turnovers"],
            fumbles_lost=g[f"{side}_fumbles_lost"], total_fumbles=g[f"{side}_total_fumbles"],
            opp_fumbles_lost=g[f"{opp}_fumbles_lost"], opp_total_fumbles=g[f"{opp}_total_fumbles"],
            ints=g[f"{side}_ints"], opp_ints=g[f"{opp}_ints"],
        ))
        d["side"] = side
        rows.append(d)
    t = pd.concat(rows, ignore_index=True)
    t["margin"] = t.pts - t.pts_against
    ok_plays = (t.plays >= 35) & (t.plays <= 120) & (t.opp_plays >= 35) & (t.opp_plays <= 120)
    t["ypp"] = np.where(ok_plays, t.yards / t.plays, np.nan)
    t["opp_ypp"] = np.where(ok_plays, t.opp_yards / t.opp_plays, np.nan)
    t["pass_ypa"] = np.where(t.pass_att >= 5, t.pass_yds / t.pass_att, np.nan)
    t["opp_pass_ypa"] = np.where(t.opp_pass_att >= 5, t.opp_pass_yds / t.opp_pass_att, np.nan)
    t["rush_ypc"] = np.where(t.rush_att >= 5, t.rush_yds / t.rush_att, np.nan)
    t["opp_rush_ypc"] = np.where(t.opp_rush_att >= 5, t.opp_rush_yds / t.opp_rush_att, np.nan)
    t["game_plays"] = np.where(ok_plays, (t.plays + t.opp_plays) / 2, np.nan)
    # fumble luck: own fumbles lost minus 50% of own fumbles; negative = lucky (recovered more than half)
    t["fum_luck_lost"] = t.fumbles_lost - 0.5 * t.total_fumbles
    t["opp_fum_luck_lost"] = t.opp_fumbles_lost - 0.5 * t.opp_total_fumbles
    # net fumble-recovery luck for the team: opponent lost more than half - own lost more than half
    t["fum_rec_luck"] = t.opp_fum_luck_lost - t.fum_luck_lost
    t["to_margin"] = t.opp_turnovers - t.turnovers
    return t


def add_luck(t):
    """Luck residuals using only strictly earlier dates (league conversion of yardage edge -> margin)."""
    t = t.sort_values(["date", "game_id"]).reset_index(drop=True)
    t["yd_edge"] = t.yards - t.opp_yards
    dates = np.sort(t.date.unique())
    # expanding regression margin ~ yd_edge + home_flag on strictly earlier dates (all seasons pooled, causal)
    beta_by_date = {}
    xs, ys = [], []
    for d in dates:
        prior = t[t.date < d]
        p = prior[prior.yd_edge.notna() & prior.margin.notna()]
        if len(p) >= 200:
            X = np.column_stack([np.ones(len(p)), p.yd_edge.values, p.home_flag.values])
            beta = np.linalg.lstsq(X, p.margin.values, rcond=None)[0]
            sd = float(np.std(p.margin.values - X @ beta))
        else:
            beta, sd = np.array([0.0, 0.075, 2.5]), 16.0
        beta_by_date[d] = (beta, sd)
    b0 = t.date.map(lambda d: beta_by_date[d][0][0]).astype(float)
    b1 = t.date.map(lambda d: beta_by_date[d][0][1]).astype(float)
    bh = t.date.map(lambda d: beta_by_date[d][0][2]).astype(float)
    sd = t.date.map(lambda d: beta_by_date[d][1]).astype(float)
    t["exp_margin_yds"] = b0 + b1 * t.yd_edge + bh * t.home_flag
    t["margin_luck"] = t.margin - t.exp_margin_yds
    t["exp_win"] = norm.cdf(t.exp_margin_yds / sd)
    t["win"] = (t.margin > 0).astype(float)
    t["we_luck"] = t.win - t.exp_win  # post-game win expectancy residual (SP+-style second-order luck)
    # turnover margin vs yard-implied expectation: expected TO margin from prior league relation
    t["to_luck"] = t.to_margin  # TO margin itself is largely random; deviation from 0 is the luck proxy
    return t


# ---------------------------------------------------------------- opponent-adjusted ratings
METRICS = ["pts", "ypp", "pass_ypa", "rush_ypc"]


def fit_adj(obs, teams, metric, prior_off, prior_def):
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    o = obs[obs[metric].notna()]
    m = len(o)
    oi = o.off.map(idx).values
    di = o.de.map(idx).values
    rows = np.concatenate([np.arange(m)] * 4)
    cols = np.concatenate([oi, n + di, np.full(m, 2 * n), np.full(m, 2 * n + 1)])
    vals = np.concatenate([np.ones(m), -np.ones(m), np.ones(m), o.h.values.astype(float)])
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(m, 2 * n + 2))
    y = o[metric].values.astype(float)
    pr = np.arange(2 * n)
    Xp = sparse.csr_matrix((np.ones(2 * n), (pr, pr)), shape=(2 * n, 2 * n + 2))
    Xa = sparse.vstack([X, Xp]).tocsr()
    ya = np.concatenate([y, prior_off, prior_def])
    wa = np.concatenate([np.ones(m), np.full(2 * n, PRIOR_GAMES)])
    pen = np.concatenate([np.full(2 * n, RIDGE_ADJ), [1e-6, 1e-6]])
    A = (Xa.T @ sparse.diags(wa) @ Xa).toarray() + np.diag(pen)
    beta = np.linalg.solve(A, Xa.T @ (wa * ya))
    return beta[:n], beta[n:2 * n], beta[2 * n], beta[2 * n + 1], idx


def fit_pace(obs, teams, prior_pace):
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    o = obs[obs.game_plays.notna()]
    m = len(o)
    oi = o.off.map(idx).values
    di = o.de.map(idx).values
    rows = np.concatenate([np.arange(m)] * 3)
    cols = np.concatenate([oi, n + di, np.full(m, 2 * n)])
    X = sparse.csr_matrix((np.ones(3 * m), (rows, cols)), shape=(m, 2 * n + 1))
    pr = np.arange(2 * n)
    Xp = sparse.csr_matrix((np.ones(2 * n), (pr, pr)), shape=(2 * n, 2 * n + 1))
    Xa = sparse.vstack([X, Xp]).tocsr()
    ya = np.concatenate([o.game_plays.values.astype(float), prior_pace, prior_pace])
    wa = np.concatenate([np.ones(m), np.full(2 * n, PRIOR_GAMES)])
    A = (Xa.T @ sparse.diags(wa) @ Xa).toarray() + np.diag(np.concatenate([np.full(2 * n, RIDGE_ADJ), [1e-6]]))
    beta = np.linalg.solve(A, Xa.T @ (wa * ya))
    return beta[:n], beta[n:2 * n], beta[2 * n]


def season_obs(gs, t):
    tg = t[t.game_id.isin(gs.game_id)]
    o = pd.DataFrame(dict(game_id=tg.game_id.values, date=tg.date.values, off=tg.team.values, de=tg.opp.values,
                          h=tg.home_flag.values, pts=tg.pts.values, ypp=tg.ypp.values, pass_ypa=tg.pass_ypa.values,
                          rush_ypc=tg.rush_ypc.values, game_plays=tg.game_plays.values))
    return o


def build_ratings(g, t):
    """Daily snapshots: ratings for games on date D use only games with date < D in the same season + shrunk prior season."""
    out = []
    season_final = {}
    for s in SEASONS:
        gs = g[g.season == s]
        obs = season_obs(gs, t)
        teams = sorted(set(gs.home_id) | set(gs.away_id))
        n = len(teams)
        prev = season_final.get(s - 1)
        pri = {}
        for mtc in METRICS:
            if prev is None:
                pri[mtc] = (np.zeros(n), np.zeros(n))
            else:
                pri[mtc] = (np.array([prev[mtc][0].get(x, 0.0) for x in teams]) * SHRINK_PRIOR,
                            np.array([prev[mtc][1].get(x, 0.0) for x in teams]) * SHRINK_PRIOR)
        pp = np.zeros(n) if prev is None else np.array([prev["pace"].get(x, 0.0) for x in teams]) * SHRINK_PRIOR
        for d in np.sort(gs.game_date.unique()):
            prior = obs[obs.date < d]
            fits = {}
            for mtc in METRICS:
                if prior[mtc].notna().sum() < 20:
                    fits[mtc] = (pri[mtc][0], pri[mtc][1], float(obs[mtc].mean()) if obs[mtc].notna().any() else 0.0, 0.0,
                                 {x: i for i, x in enumerate(teams)})
                else:
                    fits[mtc] = fit_adj(prior, teams, mtc, *pri[mtc])
            if prior.game_plays.notna().sum() < 20:
                pace = (pp, pp, 68.0)
            else:
                pace = fit_pace(prior, teams, pp)
            idx = fits["pts"][4]
            gd = gs[gs.game_date == d]
            gp_prior = prior.groupby("off").size().to_dict()
            for r in gd.itertuples():
                ih, ia = idx[r.home_id], idx[r.away_id]
                rec = dict(game_id=r.game_id, hca_fit=fits["pts"][3], lg_pts=fits["pts"][2],
                           h_prior_games=gp_prior.get(r.home_id, 0), a_prior_games=gp_prior.get(r.away_id, 0),
                           h_pace=pace[0][ih] + pace[1][ih], a_pace=pace[0][ia] + pace[1][ia], lg_pace=pace[2])
                for mtc in METRICS:
                    O, D = fits[mtc][0], fits[mtc][1]
                    rec[f"h_o_{mtc}"] = O[ih]
                    rec[f"h_d_{mtc}"] = D[ih]
                    rec[f"a_o_{mtc}"] = O[ia]
                    rec[f"a_d_{mtc}"] = D[ia]
                out.append(rec)
        if len(obs) > 20:
            fin = {}
            for mtc in METRICS:
                O, D, _, _, idx = fit_adj(obs, teams, mtc, *pri[mtc])
                fin[mtc] = ({x: O[i] for x, i in idx.items()}, {x: D[i] for x, i in idx.items()})
            P1, P2, _ = fit_pace(obs, teams, pp)
            fin["pace"] = {x: P1[i] + P2[i] for i, x in enumerate(teams)}
            season_final[s] = fin
    return pd.DataFrame(out)


def build_team_history(t):
    """Season-to-date luck and schedule features from strictly earlier dates."""
    t = t.sort_values(["team", "season", "kick", "game_id"]).reset_index(drop=True)
    out = []
    for (team, season), d in t.groupby(["team", "season"], sort=False):
        d = d.reset_index(drop=True)
        for i, r in d.iterrows():
            prev = d[(d.date < r.date)]
            rec = dict(game_id=r.game_id, side=r.side, season_games=len(prev))
            if len(prev):
                last = prev.kick.max()
                rec["rest"] = float((r.kick - last).total_seconds() / 86400.0)
                for c in ["margin_luck", "we_luck", "to_margin", "fum_rec_luck", "margin"]:
                    rec[c] = float(prev[c].mean()) if prev[c].notna().any() else np.nan
                # last-game luck (for fading teams coming off lucky wins)
                lp = prev.iloc[-1]
                rec["last_margin_luck"] = float(lp.margin_luck) if np.isfinite(lp.margin_luck) else np.nan
                rec["last_to_margin"] = float(lp.to_margin) if np.isfinite(lp.to_margin) else np.nan
                rec["last_win"] = float(lp.win)
            else:
                rec["rest"] = np.nan
                for c in ["margin_luck", "we_luck", "to_margin", "fum_rec_luck", "margin", "last_margin_luck",
                          "last_to_margin", "last_win"]:
                    rec[c] = np.nan
            out.append(rec)
    h = pd.DataFrame(out)
    h["bye"] = (h.rest >= 12.5).astype(float)
    h["short_week"] = (h.rest <= 5.5).astype(float)
    h.loc[h.rest.isna(), ["bye", "short_week"]] = 0.0
    h["rest_c"] = h.rest.fillna(7.0).clip(3, 21)
    return h


def build_frame():
    g, audit = load_games()
    odds, oaudit, odds_long = load_odds(g)
    audit.update(oaudit)
    t = add_luck(team_games(g))
    rat = build_ratings(g, t)
    th = build_team_history(t)
    g = g.merge(rat, on="game_id", how="left").merge(odds, on="game_id", how="left")
    keep = ["game_id", "rest_c", "bye", "short_week", "season_games", "margin_luck", "we_luck", "to_margin",
            "fum_rec_luck", "last_margin_luck", "last_to_margin", "last_win"]
    for side in "ha":
        sub = th[th.side == side][keep].rename(columns={c: f"{side}_{c}" for c in keep if c != "game_id"})
        g = g.merge(sub, on="game_id", how="left")
    g["margin"] = g.home_points - g.away_points
    g["total_pts"] = g.home_points + g.away_points
    g["early"] = g.month.isin([8, 9])
    g["late"] = g.month.isin([10, 11, 12])
    fg = g[g.fbs_game & g.close_spread.notna()]
    audit["fbs_vs_fbs_with_spread"] = int(len(fg))
    audit["dup_game_ids_model"] = int(fg.game_id.duplicated().sum())
    audit["corr_margin_neg_close_spread"] = float(np.corrcoef(fg.margin, -fg.close_spread)[0, 1])
    cov = fg.margin + fg.close_spread
    audit["home_cover_rate"] = float((cov > 0).sum() / (cov != 0).sum())
    ft = g[g.fbs_game & g.close_total.notna()]
    audit["corr_total_close_total"] = float(np.corrcoef(ft.total_pts, ft.close_total)[0, 1])
    audit["open_spread_available_fbs"] = int(fg.open_spread.notna().sum())
    by = []
    for s in SEASONS:
        f = fg[fg.season == s]
        c = f.margin + f.close_spread
        by.append(dict(season=int(s), fbs_games=int(g[(g.season == s) & g.fbs_game].shape[0]), with_spread=int(len(f)),
                       with_total=int((g[(g.season == s) & g.fbs_game].close_total.notna()).sum()),
                       with_open=int(f.open_spread.notna().sum()), median_books=float(f.n_books.median()) if len(f) else np.nan,
                       corr=float(np.corrcoef(f.margin, -f.close_spread)[0, 1]) if len(f) > 2 else np.nan,
                       home_cover=float((c > 0).sum() / max((c != 0).sum(), 1)),
                       last_date=str(g[g.season == s].game_date.max().date())))
    audit["by_season"] = by
    return g, audit


# ---------------------------------------------------------------- features
def spread_features(g):
    X = pd.DataFrame(index=g.index)
    for mtc in METRICS:
        X[f"net_{mtc}_diff"] = (g[f"h_o_{mtc}"] + g[f"h_d_{mtc}"]) - (g[f"a_o_{mtc}"] + g[f"a_d_{mtc}"])
    X["off_pts_diff"] = g.h_o_pts - g.a_o_pts
    X["def_pts_diff"] = g.h_d_pts - g.a_d_pts
    X["home_field"] = 1 - g.neutral
    X["pace_sum"] = g.h_pace + g.a_pace
    X["rest_diff"] = g.h_rest_c - g.a_rest_c
    X["bye_diff"] = g.h_bye - g.a_bye
    X["short_week_diff"] = g.h_short_week - g.a_short_week
    X["margin_luck_diff"] = g.h_margin_luck - g.a_margin_luck
    X["we_luck_diff"] = g.h_we_luck - g.a_we_luck
    X["to_margin_diff"] = g.h_to_margin - g.a_to_margin
    X["fum_luck_diff"] = g.h_fum_rec_luck - g.a_fum_rec_luck
    X["last_margin_luck_diff"] = g.h_last_margin_luck - g.a_last_margin_luck
    X["min_season_games"] = np.minimum(g.h_season_games, g.a_season_games)
    X["conf_game"] = g.conf_game
    X["postseason"] = g.postseason
    X["p4"] = (g.tier == "p4").astype(int)
    X["g5"] = (g.tier == "g5").astype(int)
    X["net_pts_diff_x_g5"] = X.net_pts_diff * X.g5
    X["early"] = g.early.astype(int)
    X["net_pts_diff_x_early"] = X.net_pts_diff * X.early
    return X.astype(float)


def total_features(g, market=False):
    X = pd.DataFrame(index=g.index)
    for mtc in METRICS:
        X[f"o_{mtc}_sum"] = g[f"h_o_{mtc}"] + g[f"a_o_{mtc}"]
        X[f"d_{mtc}_sum"] = g[f"h_d_{mtc}"] + g[f"a_d_{mtc}"]
    X["lg_pts"] = g.lg_pts
    X["pace_sum"] = g.h_pace + g.a_pace
    X["lg_pace"] = g.lg_pace
    X["neutral"] = g.neutral
    X["bye_sum"] = g.h_bye + g.a_bye
    X["short_week_sum"] = g.h_short_week + g.a_short_week
    X["margin_luck_sum"] = g.h_margin_luck + g.a_margin_luck
    X["to_margin_sum"] = g.h_to_margin + g.a_to_margin
    X["fum_luck_sum"] = g.h_fum_rec_luck + g.a_fum_rec_luck
    X["min_season_games"] = np.minimum(g.h_season_games, g.a_season_games)
    X["conf_game"] = g.conf_game
    X["postseason"] = g.postseason
    X["p4"] = (g.tier == "p4").astype(int)
    X["g5"] = (g.tier == "g5").astype(int)
    X["early"] = g.early.astype(int)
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
LGB_GRID = [dict(num_leaves=7, min_data_in_leaf=50), dict(num_leaves=15, min_data_in_leaf=100),
            dict(num_leaves=31, min_data_in_leaf=200)]


def lgb_fit_predict(Xtr, ytr, Xva, yva, Xte, params):
    p = dict(objective="regression", learning_rate=0.03, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=5.0, verbosity=-1, num_threads=1, seed=115, deterministic=True)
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
    for season in range(FIRST_MODEL_SEASON + 1, 2027):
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
        for wk in sorted(g.loc[g.season == season, "wk_order"].unique()):
            te = (g.season == season) & (g.wk_order == wk)
            tr = (g.season >= FIRST_MODEL_SEASON) & ((g.season < season) | ((g.season == season) & (g.wk_order < wk)))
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


def block_ids(oos):
    return (oos.season.astype(str) + "_" + oos.wk_order.astype(str)).values


def evaluate(oos, edge, outcome, thresholds=THRESHOLDS, boot=True, seasons=None):
    seasons = OOS_SEASONS if seasons is None else seasons
    res = {"thresholds": [], "by_season": []}
    blocks = block_ids(oos)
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
                d = blocks[bet]
                st["roi_ci95"] = ci(cluster_boot(d, lambda ii: prof[ii].mean()))
                st["win_rate_ci95"] = ci(cluster_boot(d, lambda ii: (win[ii] & ~push[ii]).sum() / max((~push[ii]).sum(), 1)))
            res["thresholds"].append(dict(threshold=th, price=f"-{int(price)}", **st))
    for th in [0.0, 2.0]:
        bet = (np.abs(edge) >= th if th > 0 else np.abs(edge) > 1e-9) & np.isfinite(edge) & np.isfinite(outcome)
        for s in seasons:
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
    blocks = block_ids(oos)[m]
    out = dict(n=int(m.sum()), model_rmse=float(np.sqrt(np.mean((pm - y) ** 2))),
               market_rmse=float(np.sqrt(np.mean((mk - y) ** 2))),
               model_mae=float(np.mean(np.abs(pm - y))), market_mae=float(np.mean(np.abs(mk - y))))
    out["rmse_diff_model_minus_market"] = out["model_rmse"] - out["market_rmse"]
    out["rmse_diff_ci95"] = ci(cluster_boot(blocks, lambda ii: np.sqrt(np.mean((pm[ii] - y[ii]) ** 2)) - np.sqrt(np.mean((mk[ii] - y[ii]) ** 2))))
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
    d = block_ids(oos)[m]
    st["roi_ci95"] = ci(cluster_boot(d, lambda ii: prof[ii].mean()))
    bs = cluster_boot(d, lambda ii: prof[ii].mean(), n_boot=1000)
    st["p_boot_roi_le_0"] = float(np.mean(bs <= 0))
    _, _, prof105 = settle(side_pos[m], outcome[m], 105.0)
    st["roi_-105"] = float(prof105.mean())
    by = []
    for s in OOS_SEASONS:
        k = oos.season.values[m] == s
        if k.sum():
            by.append(dict(season=int(s), n=int(k.sum()), roi=float(prof[k].mean())))
    st["by_season"] = by
    return st


def subsignals(oos, pre):
    out = {}
    ats = (oos.margin + oos.close_spread).values
    tot = (oos.total_pts - oos.close_total).values
    n = len(oos)
    home_dog = oos.close_spread.values > 0
    for tier in ["all", "p4", "g5", "mixed"]:
        tm = np.ones(n, bool) if tier == "all" else (oos.tier.values == tier)
        # turnover-luck: season-to-date turnover margin differential; fade the luckier team
        tdiff = (oos.h_to_margin - oos.a_to_margin).values
        ok = tm & np.isfinite(tdiff) & (oos.h_season_games.values >= 3) & (oos.a_season_games.values >= 3)
        for q in [0.8, 0.9]:
            thr = np.nanquantile(np.abs(tdiff[ok]), q) if ok.sum() > 10 else np.inf
            out[f"{tier}__fade_season_to_margin_luck_top{int(round((1 - q) * 100))}pct"] = sub_eval(oos, ok & (np.abs(tdiff) >= thr), tdiff < 0, ats)
        # fumble recovery luck
        fdiff = (oos.h_fum_rec_luck - oos.a_fum_rec_luck).values
        okf = tm & np.isfinite(fdiff) & (oos.h_season_games.values >= 3) & (oos.a_season_games.values >= 3)
        thr = np.nanquantile(np.abs(fdiff[okf]), 0.8) if okf.sum() > 10 else np.inf
        out[f"{tier}__fade_fumble_recovery_luck_top20pct"] = sub_eval(oos, okf & (np.abs(fdiff) >= thr), fdiff < 0, ats)
        # margin luck (actual margin - yardage-implied margin)
        mdiff = (oos.h_margin_luck - oos.a_margin_luck).values
        okm = tm & np.isfinite(mdiff) & (oos.h_season_games.values >= 3) & (oos.a_season_games.values >= 3)
        thr = np.nanquantile(np.abs(mdiff[okm]), 0.8) if okm.sum() > 10 else np.inf
        out[f"{tier}__fade_margin_luck_top20pct"] = sub_eval(oos, okm & (np.abs(mdiff) >= thr), mdiff < 0, ats)
        # fade teams coming off a lucky win (last game won with big positive margin luck / turnover margin)
        hl = (oos.h_last_win.values == 1) & (oos.h_last_to_margin.values >= 2)
        al = (oos.a_last_win.values == 1) & (oos.a_last_to_margin.values >= 2)
        out[f"{tier}__fade_team_off_lucky_to_win__home_lucky"] = sub_eval(oos, tm & hl & ~al, np.zeros(n, bool), ats)
        out[f"{tier}__fade_team_off_lucky_to_win__away_lucky"] = sub_eval(oos, tm & al & ~hl, np.ones(n, bool), ats)
        # bye week edge
        hb, ab = oos.h_bye.values == 1, oos.a_bye.values == 1
        out[f"{tier}__home_bye_away_not__bet_home"] = sub_eval(oos, tm & hb & ~ab, np.ones(n, bool), ats)
        out[f"{tier}__away_bye_home_not__bet_away"] = sub_eval(oos, tm & ab & ~hb, np.zeros(n, bool), ats)
        hs, as_ = oos.h_short_week.values == 1, oos.a_short_week.values == 1
        out[f"{tier}__home_short_week_away_not__bet_away"] = sub_eval(oos, tm & hs & ~as_, np.zeros(n, bool), ats)
        out[f"{tier}__away_short_week_home_not__bet_home"] = sub_eval(oos, tm & as_ & ~hs, np.ones(n, bool), ats)
        # totals: both off bye -> ?
        out[f"{tier}__either_bye__bet_under"] = sub_eval(oos, tm & (hb | ab), np.zeros(n, bool), tot)
    # G5 home underdogs
    g5h = (oos.home_division.values == "fbs") & ~oos.h_power.values & (oos.neutral.values == 0)
    out["g5_home_underdog__bet_home"] = sub_eval(oos, g5h & home_dog, np.ones(n, bool), ats)
    out["g5_home_underdog_vs_g5__bet_home"] = sub_eval(oos, g5h & home_dog & (oos.tier.values == "g5"), np.ones(n, bool), ats)
    out["g5_home_underdog_vs_p4__bet_home"] = sub_eval(oos, g5h & home_dog & (oos.tier.values == "mixed"), np.ones(n, bool), ats)
    out["g5_home_underdog_small_dog_le7__bet_home"] = sub_eval(oos, g5h & home_dog & (oos.close_spread.values <= 7), np.ones(n, bool), ats)
    out["all__home_underdog__bet_home"] = sub_eval(oos, home_dog & (oos.neutral.values == 0), np.ones(n, bool), ats)
    # baselines
    out["all__always_home"] = sub_eval(oos, np.ones(n, bool), np.ones(n, bool), ats)
    out["all__always_favorite"] = sub_eval(oos, oos.close_spread.values != 0, oos.close_spread.values < 0, ats)
    out["all__always_underdog"] = sub_eval(oos, oos.close_spread.values != 0, oos.close_spread.values > 0, ats)
    out["all__always_under"] = sub_eval(oos, np.ones(n, bool), np.zeros(n, bool), tot)
    out["all__always_over"] = sub_eval(oos, np.ones(n, bool), np.ones(n, bool), tot)
    # open-to-close movement
    has_open = oos.open_spread.notna().values
    mv = (oos.close_spread - oos.open_spread).values  # negative = line moved toward home
    for k in [1.0, 2.0, 3.0]:
        m = has_open & (np.abs(mv) >= k)
        out[f"open_close__follow_spread_move_ge{int(k)}"] = sub_eval(oos, m, mv < 0, ats)
        out[f"open_close__fade_spread_move_ge{int(k)}"] = sub_eval(oos, m, mv > 0, ats)
    # settle at open: does the model's edge vs close also beat the open? (residual ridge edge sign, bet at open)
    e = oos["resid_ridge"].values
    ats_open = (oos.margin + oos.open_spread).values
    for th in [0.0, 1.0, 2.0]:
        m = has_open & np.isfinite(e) & ((np.abs(e) >= th) if th > 0 else (np.abs(e) > 1e-9))
        out[f"open_close__resid_ridge_edge_ge{int(th)}__settled_at_open"] = sub_eval(oos, m, e > 0, ats_open)
        out[f"open_close__resid_ridge_edge_ge{int(th)}__settled_at_close"] = sub_eval(oos, m, e > 0, ats)
    tmv = (oos.close_total - oos.open_total).values
    has_ot = oos.open_total.notna().values
    for k in [1.0, 2.0, 3.0]:
        m = has_ot & (np.abs(tmv) >= k)
        out[f"open_close__follow_total_move_ge{int(k)}"] = sub_eval(oos, m, tmv > 0, tot)
        out[f"open_close__fade_total_move_ge{int(k)}"] = sub_eval(oos, m, tmv < 0, tot)
    # pre-OOS check of each sub-signal (2018-2020) for stability
    return out


def bh_adjust(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out


def main():
    t0 = time.time()
    download()
    print("download done", round(time.time() - t0), flush=True)
    g, audit = build_frame()
    print("frame", len(g), round(time.time() - t0), flush=True)
    g["wk_order"] = g.week.astype(int) + 100 * g.postseason
    m = g[g.fbs_game & g.close_spread.notna() & (g.season >= FIRST_MODEL_SEASON)].copy().reset_index(drop=True)
    Xs = spread_features(m)
    preds, chosen = walk_forward(m, Xs, m.margin.values, (m.margin + m.close_spread).values)
    for k, v in preds.items():
        m[k] = v
    m["fund_avg"] = (m.fund_ridge + m.fund_lgb) / 2
    m["resid_avg"] = (m.resid_ridge + m.resid_lgb) / 2
    print("spread models", round(time.time() - t0), flush=True)
    mt = g[g.fbs_game & g.close_total.notna() & (g.season >= FIRST_MODEL_SEASON)].copy().reset_index(drop=True)
    tp, chosen_t = {}, {}
    for market in [False, True]:
        Xt = total_features(mt, market=market)
        p, ch = walk_forward(mt, Xt, mt.total_pts.values, (mt.total_pts - mt.close_total).values)
        pre = "ttm" if market else "tt"
        for k, v in p.items():
            mt[f"{pre}_{k}"] = v
        mt[f"{pre}_fund_avg"] = (mt[f"{pre}_fund_ridge"] + mt[f"{pre}_fund_lgb"]) / 2
        mt[f"{pre}_resid_avg"] = (mt[f"{pre}_resid_ridge"] + mt[f"{pre}_resid_lgb"]) / 2
        chosen_t[pre] = ch
    print("total models", round(time.time() - t0), flush=True)

    oos = m[m.season.isin(OOS_SEASONS)].copy()
    oost = mt[mt.season.isin(OOS_SEASONS)].copy()
    slices = {
        "overall": lambda d: np.ones(len(d), bool),
        "p4": lambda d: (d.tier == "p4").values,
        "g5": lambda d: (d.tier == "g5").values,
        "mixed": lambda d: (d.tier == "mixed").values,
        "aug_sep": lambda d: d.early.values,
        "oct_dec": lambda d: d.late.values,
        "jan_bowls": lambda d: (d.month == 1).values,
        "conference_games": lambda d: (d.conf_game == 1).values,
        "neutral": lambda d: (d.neutral == 1).values,
        "p4_early": lambda d: (d.tier == "p4").values & d.early.values,
        "g5_early": lambda d: (d.tier == "g5").values & d.early.values,
        "p4_late": lambda d: (d.tier == "p4").values & d.late.values,
        "g5_late": lambda d: (d.tier == "g5").values & d.late.values,
    }
    res = dict(audit=audit, chosen_spread=chosen, chosen_totals=chosen_t,
               n_model_spread=int(len(m)), n_oos_spread=int(len(oos)), n_model_total=int(len(mt)),
               n_oos_total=int(len(oost)),
               oos_tier_counts=oos.tier.value_counts().to_dict(),
               oos_period_counts=dict(aug_sep=int(oos.early.sum()), oct_dec=int(oos.late.sum()), jan=int((oos.month == 1).sum())))
    res["spread_accuracy"], res["spread_bets"] = {}, {}
    for sl, fn in slices.items():
        o = oos[fn(oos)]
        res["spread_accuracy"][sl], res["spread_bets"][sl] = {}, {}
        for mdl in ["fund_ridge", "fund_lgb", "fund_avg", "resid_ridge", "resid_lgb", "resid_avg"]:
            if mdl.startswith("fund"):
                pred = o[mdl].values
                edge = pred + o.close_spread.values
            else:
                edge = o[mdl].values
                pred = edge - o.close_spread.values
            res["spread_accuracy"][sl][mdl] = accuracy(o, pred, o.margin.values, -o.close_spread.values)
            res["spread_bets"][sl][mdl] = evaluate(o, edge, (o.margin + o.close_spread).values,
                                                  boot=sl in ("overall", "p4", "g5", "mixed", "aug_sep", "oct_dec"))
        print("spread slice", sl, round(time.time() - t0), flush=True)
    res["total_accuracy"], res["total_bets"] = {}, {}
    for sl, fn in slices.items():
        o = oost[fn(oost)]
        res["total_accuracy"][sl], res["total_bets"][sl] = {}, {}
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
                                                      boot=sl in ("overall", "p4", "g5", "mixed", "aug_sep", "oct_dec"))
        print("total slice", sl, round(time.time() - t0), flush=True)

    # pre-OOS stability 2018-2020 for model bets
    pre = m[m.season.isin([2018, 2019, 2020])].copy()
    res["pre_oos_spread_bets"] = {}
    for mdl in ["fund_avg", "resid_ridge", "resid_avg"]:
        edge = (pre[mdl] + pre.close_spread).values if mdl.startswith("fund") else pre[mdl].values
        res["pre_oos_spread_bets"][mdl] = evaluate(pre, edge, (pre.margin + pre.close_spread).values, boot=False,
                                                  seasons=[2018, 2019, 2020])
    pret = mt[mt.season.isin([2018, 2019, 2020])].copy()
    res["pre_oos_total_bets"] = {}
    for mdl in ["tt_fund_avg", "tt_resid_ridge", "ttm_resid_ridge"]:
        edge = (pret[mdl] - pret.close_total).values if "fund" in mdl else pret[mdl].values
        res["pre_oos_total_bets"][mdl] = evaluate(pret, edge, (pret.total_pts - pret.close_total).values, boot=False,
                                                 seasons=[2018, 2019, 2020])

    subs = subsignals(oos, pre)
    # pre-OOS sub-signal ROI for stability
    pre_subs = subsignals_pre(pre)
    names = [k for k, v in subs.items() if v.get("n_bets", 0) >= 30 and "p_boot_roi_le_0" in v]
    pv = [subs[k]["p_boot_roi_le_0"] for k in names]
    adj = bh_adjust(pv) if names else []
    for k, q in zip(names, adj):
        subs[k]["bh_q"] = float(q)
        subs[k]["bonferroni_p"] = float(min(1.0, subs[k]["p_boot_roi_le_0"] * len(names)))
    for k in subs:
        if k in pre_subs:
            subs[k]["pre_oos_2018_2020"] = {kk: pre_subs[k].get(kk) for kk in ["n_bets", "roi", "win_rate"]}
    res["subsignals"] = subs
    res["n_subsignal_tests"] = len(names)

    # raw adjusted rating accuracy
    exp_margin = ((oos.h_o_pts + oos.h_d_pts) - (oos.a_o_pts + oos.a_d_pts)) + oos.hca_fit * (1 - oos.neutral)
    res["raw_adj_pts_accuracy"] = {sl: accuracy(oos[fn(oos)], exp_margin[fn(oos)].values, oos[fn(oos)].margin.values,
                                              -oos[fn(oos)].close_spread.values)
                                  for sl, fn in slices.items() if sl in ("overall", "p4", "g5", "mixed")}
    m.to_parquet(CACHE / "features_preds.parquet")
    mt.to_parquet(CACHE / "features_preds_totals.parquet")
    json.dump(res, open(CACHE / "results.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print("done", round(time.time() - t0))


def subsignals_pre(pre):
    return subsignals(pre, None)


if __name__ == "__main__":
    main()
