#!/usr/bin/env python3
"""MLB starting-pitcher, bullpen-fatigue and park-factor model vs closing moneylines and totals (2018-2026).

$0 offline falsification. Data (cached under data/spl107/, gitignored):
  - Retrosheet box-score files (Chadwick Bureau mirror): scores, starting pitchers, every pitcher's line
    (outs, ER, R, K, BB, HBP, HR) -> starter skill and bullpen usage.
  - MLB Stats API schedule: official dates, probable pitchers, venues, doubleheaders, home designation.
  - ESPN public odds API (sports.core.api.espn.com): closing moneylines and totals per sportsbook.
No live orders, no paid APIs.
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import brentq, minimize

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "spl107"
SEASONS = list(range(2018, 2027))
OOS_SEASONS = list(range(2021, 2027))
FIRST_TRAIN_SEASON = 2018
ML_EV_THRESHOLDS = [0.0, 0.01, 0.02, 0.03, 0.05]
TOT_THRESHOLDS = [0.0, 0.25, 0.5, 0.75, 1.0]
N_BOOT = 2000
RNG = np.random.default_rng(107)

R2E = {'ANA': 'LAA', 'ARI': 'ARI', 'ATH': 'ATH', 'ATL': 'ATL', 'BAL': 'BAL', 'BOS': 'BOS', 'CHA': 'CHW', 'CHN': 'CHC',
       'CIN': 'CIN', 'CLE': 'CLE', 'COL': 'COL', 'DET': 'DET', 'HOU': 'HOU', 'KCA': 'KC', 'LAN': 'LAD', 'MIA': 'MIA',
       'MIL': 'MIL', 'MIN': 'MIN', 'NYA': 'NYY', 'NYN': 'NYM', 'OAK': 'ATH', 'PHI': 'PHI', 'PIT': 'PIT', 'SDN': 'SD',
       'SEA': 'SEA', 'SFN': 'SF', 'SLN': 'STL', 'TBA': 'TB', 'TEX': 'TEX', 'TOR': 'TOR', 'WAS': 'WSH'}


# ---------------------------------------------------------------- odds helpers
def am_to_dec(ml):
    ml = np.asarray(ml, float)
    return np.where(ml > 0, 1 + ml / 100.0, 1 + 100.0 / np.abs(ml))


def am_to_imp(ml):
    return 1.0 / am_to_dec(ml)


def dec_to_am(d):
    d = np.asarray(d, float)
    return np.where(d >= 2.0, (d - 1) * 100.0, -100.0 / (d - 1))


def power_devig(ph, pa):
    """Power method: find k s.t. ph^k + pa^k = 1."""
    out = np.full(len(ph), np.nan)
    for i, (a, b) in enumerate(zip(ph, pa)):
        if not (np.isfinite(a) and np.isfinite(b)) or a <= 0 or b <= 0:
            continue
        if a + b <= 1.0:
            out[i] = a / (a + b)
            continue
        try:
            k = brentq(lambda k: a ** k + b ** k - 1.0, 0.5, 3.0)
            out[i] = a ** k
        except Exception:
            out[i] = a / (a + b)
    return out


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


EXCLUDE_PROVIDERS = {"teamrankings", "consensus", "numberfire", "Holland Casino"}


def load_espn_odds():
    rows = []
    for f in glob.glob(str(CACHE / "espn_odds" / "*.json")):
        eid = os.path.basename(f)[:-5]
        for it in json.load(open(f)):
            it = dict(it)
            it["event_id"] = eid
            rows.append(it)
    o = pd.DataFrame(rows)
    o["is_live"] = o.provider.str.contains("Live", case=False)
    o = o[~o.is_live & ~o.provider.isin(EXCLUDE_PROVIDERS)].copy()
    # closing price: explicit close field when ESPN provides it (2024-2026), else the listed line
    o["h_ml"] = o.home_ml_close.where(o.home_ml_close.notna(), o.home_ml)
    o["a_ml"] = o.away_ml_close.where(o.away_ml_close.notna(), o.away_ml)
    o["used_close_field"] = o.home_ml_close.notna() & o.away_ml_close.notna()
    o["tot"] = pd.to_numeric(o.ou_close.where(o.ou_close.notna(), o.ou), errors="coerce")
    o["ov"] = pd.to_numeric(o.over_close.where(o.over_close.notna(), o.over), errors="coerce")
    o["un"] = pd.to_numeric(o.under_close.where(o.under_close.notna(), o.under), errors="coerce")
    bad_ml = o.h_ml.isna() | o.a_ml.isna() | (o.h_ml.abs() < 100) | (o.a_ml.abs() < 100)
    o.loc[bad_ml, ["h_ml", "a_ml"]] = np.nan
    o.loc[~o.tot.between(4, 20), "tot"] = np.nan
    o.loc[(o.ov.abs() < 100) | o.ov.isna(), "ov"] = np.nan
    o.loc[(o.un.abs() < 100) | o.un.isna(), "un"] = np.nan
    o["h_dec"] = am_to_dec(o.h_ml)
    o["a_dec"] = am_to_dec(o.a_ml)
    o["o_dec"] = am_to_dec(o.ov)
    o["u_dec"] = am_to_dec(o.un)
    recs = []
    for eid, g in o.groupby("event_id"):
        r = {"event_id": eid, "n_books_ml": int(g.h_ml.notna().sum()), "n_books_tot": int(g.tot.notna().sum()),
             "providers": ",".join(sorted(g.provider.unique())), "used_close_field": bool(g.used_close_field.any())}
        gm = g[g.h_ml.notna()]
        if len(gm):
            r["home_ml"] = float(dec_to_am(np.median(gm.h_dec)))
            r["away_ml"] = float(dec_to_am(np.median(gm.a_dec)))
            ih, ia = am_to_imp(gm.h_ml.values), am_to_imp(gm.a_ml.values)
            r["ml_overround"] = float(np.median(ih + ia - 1))
        gt = g[g.tot.notna()]
        if len(gt):
            r["close_total"] = float(np.median(gt.tot))
            # prices from books quoting the median total, else all books
            same = gt[gt.tot == r["close_total"]]
            src = same if len(same) else gt
            r["over_odds"] = float(dec_to_am(np.median(src.o_dec.dropna()))) if src.o_dec.notna().any() else np.nan
            r["under_odds"] = float(dec_to_am(np.median(src.u_dec.dropna()))) if src.u_dec.notna().any() else np.nan
        recs.append(r)
    return pd.DataFrame(recs), o


# ---------------------------------------------------------------- game table
def build_games():
    M = pd.read_parquet(CACHE / "matched_schedule.parquet")
    M = M.sort_values(["gamePk", "gameDate"]).drop_duplicates("gamePk")
    G = pd.read_parquet(CACHE / "retro_games.parquet")
    cols = ["gid", "site", "number", "visteam", "hometeam", "away_runs", "home_runs", "daynight", "temp"] + \
           [c for c in G.columns if c.startswith(("a_sp", "h_sp", "a_bp", "h_bp"))]
    df = M.merge(G[cols], on="gid", how="inner")
    odds, raw = load_espn_odds()
    df = df.merge(odds, on="event_id", how="left")
    df["gd"] = pd.to_datetime(df.officialDate)
    df["start_utc"] = pd.to_datetime(df.gameDate, utc=True)
    df["home_code"] = df.home_e
    df["away_code"] = df.away_e
    # retro home designation can differ from the official (betting) designation in 30 relocated games
    flip = df.retro_home_flip.fillna(0).astype(int) == 1
    df["retro_flip"] = flip
    for c in [c for c in G.columns if c.startswith(("a_sp", "h_sp", "a_bp", "h_bp"))]:
        pass
    if flip.any():
        a_cols = [c for c in df.columns if c.startswith("a_") and not c.endswith("_e") and c not in ("a_ml",)]
        for ac in a_cols:
            hc = "h_" + ac[2:]
            if hc in df.columns:
                tmp = df.loc[flip, ac].copy()
                df.loc[flip, ac] = df.loc[flip, hc].values
                df.loc[flip, hc] = tmp.values
        tmp = df.loc[flip, "away_runs"].copy()
        df.loc[flip, "away_runs"] = df.loc[flip, "home_runs"].values
        df.loc[flip, "home_runs"] = tmp.values
    df["home_win"] = (df.home_runs > df.away_runs).astype(float)
    df["ties"] = int((df.home_runs == df.away_runs).sum())
    df = df[df.home_runs != df.away_runs].copy()
    df["total_runs"] = df.home_runs + df.away_runs
    df["p_home_close"] = power_devig(am_to_imp(df.home_ml.values), am_to_imp(df.away_ml.values))
    df["dh_game2"] = (df.gameNumber == 2).astype(float)
    df["is_dh"] = df.dh.isin(["S", "Y"]).astype(float)
    df = df.sort_values(["gd", "start_utc", "gamePk"]).reset_index(drop=True)
    return df, raw


# ---------------------------------------------------------------- causal features
SP_PRIOR_OUTS = 60.0     # 20 IP of league-average prior
TEAM_PRIOR_G = 20.0
PARK_PRIOR_G = 60.0


def build_features(df):
    P = pd.read_parquet(CACHE / "retro_pitching.parquet")
    # league rates by season (for shrinkage targets), computed from all starts
    lg = {}
    for s, ps in P.groupby("season"):
        st = ps[ps.seq == 1]
        lg[int(s)] = dict(era=27 * st.er.sum() / st.outs.sum(), ra9=27 * st.r.sum() / st.outs.sum(),
                          fip_raw=(13 * st.hr.sum() + 3 * (st.bb.sum() + st.hbp.sum()) - 2 * st.k.sum()) / (st.outs.sum() / 3),
                          k=st.k.sum() / st.bfp.sum(), bb=st.bb.sum() / st.bfp.sum(),
                          whip=3 * (st.bb.sum() + st.h.sum()) / st.outs.sum())
    fip_const = {s: lg[s]["era"] - lg[s]["fip_raw"] for s in lg}
    prev_season = {s: (s - 1 if (s - 1) in lg else s) for s in SEASONS}

    # pitcher start logs keyed by gid+side using retro orientation; map to official orientation via df
    games_by_date = df.groupby("gd")
    dates = sorted(df.gd.unique())

    pit_season = {}    # (pid, season) -> dict sums
    pit_hist = {}      # pid -> list of (season, outs, er, r, k, bb, hbp, hr, h, bfp) most recent last
    pit_last = {}      # pid -> last start date
    pit_prev = {}      # (pid, season) -> previous-season line dict
    team_games = {}    # team -> list of dicts
    team_last = {}
    bp_daily = {}      # (team, date) -> relief outs
    park_hist = {}     # park -> list of (season, total_runs)
    lg_runs = {}       # season -> [sum runs, n]

    feats = {}

    def sp_features(pid, season, gd):
        ps = prev_season[season]
        L = lg[ps]
        hist = pit_hist.get(pid, [])
        # previous-season prior
        prv = [h for h in hist if h[0] == season - 1]
        if prv:
            o = sum(h[1] for h in prv)
            base_ra9 = (27 * sum(h[3] for h in prv) + SP_PRIOR_OUTS * L["ra9"]) / (o + SP_PRIOR_OUTS)
            base_fip = ((13 * sum(h[7] for h in prv) + 3 * (sum(h[5] for h in prv) + sum(h[6] for h in prv)) - 2 * sum(h[4] for h in prv))
                        / (o / 3 + SP_PRIOR_OUTS / 3)) + fip_const[ps] if o > 0 else L["era"]
        else:
            base_ra9, base_fip = L["ra9"], L["era"]
        std = [h for h in hist if h[0] == season]
        o = sum(h[1] for h in std)
        er = sum(h[2] for h in std); r = sum(h[3] for h in std); k = sum(h[4] for h in std)
        bb = sum(h[5] for h in std); hbp = sum(h[6] for h in std); hr = sum(h[7] for h in std)
        h = sum(h[8] for h in std); bfp = sum(h[9] for h in std)
        po = SP_PRIOR_OUTS
        era = (27 * er + po * L["era"]) / (o + po)
        ra9 = (27 * r + po * base_ra9) / (o + po)
        fip = (13 * hr + 3 * (bb + hbp) - 2 * k + (po / 3) * (base_fip - fip_const[ps])) / (o / 3 + po / 3) + fip_const[ps]
        kp = (k + 60 * L["k"]) / (bfp + 60)
        bbp = (bb + 60 * L["bb"]) / (bfp + 60)
        whip = (3 * (bb + h) + po * L["whip"]) / (o + po)
        last10 = hist[-10:]
        o10 = sum(x[1] for x in last10)
        ra9_10 = (27 * sum(x[3] for x in last10) + po * base_ra9) / (o10 + po)
        fip10 = (13 * sum(x[7] for x in last10) + 3 * (sum(x[5] for x in last10) + sum(x[6] for x in last10)) - 2 * sum(x[4] for x in last10)
                 + (po / 3) * (base_fip - fip_const[ps])) / (o10 / 3 + po / 3) + fip_const[ps]
        ip_per_start = (o / 3) / len(std) if std else np.nan
        rest = (gd - pit_last[pid]).days if pid in pit_last else np.nan
        return dict(sp_era_std=era, sp_ra9_std=ra9, sp_fip_std=fip, sp_k_std=kp, sp_bb_std=bbp, sp_whip_std=whip,
                    sp_ra9_10=ra9_10, sp_fip_10=fip10, sp_prev_ra9=base_ra9, sp_prev_fip=base_fip,
                    sp_starts_std=float(len(std)), sp_ip_per_start=ip_per_start,
                    sp_rest=float(min(rest, 15)) if np.isfinite(rest) else np.nan,
                    sp_short_rest=float(rest <= 4) if np.isfinite(rest) else 0.0)

    def team_features(team, season, gd, is_home):
        hist = team_games.get(team, [])
        std = [x for x in hist if x["season"] == season]
        last30 = hist[-30:]
        n = len(std)
        rs = np.mean([x["rs"] for x in std]) if n else np.nan
        ra = np.mean([x["ra"] for x in std]) if n else np.nan
        # shrink season-to-date toward last season mean or 4.5
        prv = [x for x in hist if x["season"] == season - 1]
        prs = np.mean([x["rs"] for x in prv]) if prv else 4.5
        pra = np.mean([x["ra"] for x in prv]) if prv else 4.5
        rs_s = (np.sum([x["rs"] for x in std]) + TEAM_PRIOR_G * prs) / (n + TEAM_PRIOR_G)
        ra_s = (np.sum([x["ra"] for x in std]) + TEAM_PRIOR_G * pra) / (n + TEAM_PRIOR_G)
        rs30 = np.mean([x["rs"] for x in last30]) if last30 else prs
        ra30 = np.mean([x["ra"] for x in last30]) if last30 else pra
        split = [x for x in std if x["home"] == is_home]
        rs_split = (np.sum([x["rs"] for x in split]) + 10 * rs_s) / (len(split) + 10)
        wpct = (np.sum([x["w"] for x in std]) + 10 * 0.5) / (n + 20)
        rest = (gd - team_last[team]).days - 1 if team in team_last and team_games[team][-1]["season"] == season else np.nan
        # bullpen usage in prior calendar days (strictly before gd)
        def bp(days):
            return sum(bp_daily.get((team, gd - pd.Timedelta(days=d)), 0.0) for d in range(1, days + 1)) / 3.0
        # bullpen quality: relief runs allowed per 9 IP over last 30 team games
        bp_outs = sum(x["bp_outs"] for x in last30)
        bp_r = sum(x["bp_r"] for x in last30)
        bp_ra9 = (27 * bp_r + 30 * 4.3) / (bp_outs + 30)
        return dict(rs_std=rs_s, ra_std=ra_s, rs_30=rs30, ra_30=ra30, rs_split=rs_split, wpct_std=wpct,
                    games_std=float(n), team_rest=float(min(rest, 5)) if np.isfinite(rest) else np.nan,
                    bp_ip_1=bp(1), bp_ip_3=bp(3), bp_ip_5=bp(5), bp_ra9_30=bp_ra9)

    def park_factor(park, season):
        hist = park_hist.get(park, [])
        if not hist:
            return 1.0, 0.0
        recent = hist[-240:]
        ratios = []
        for s, tr in recent:
            base = lg_runs.get(s)
            if base and base[1] > 0:
                ratios.append(tr / (base[0] / base[1]))
        if not ratios:
            return 1.0, 0.0
        pf = (np.sum(ratios) + PARK_PRIOR_G * 1.0) / (len(ratios) + PARK_PRIOR_G)
        return float(pf), float(len(ratios))

    # index pitching lines by gid
    P_by_gid = {gid: g for gid, g in P.groupby("gid")}

    for gd in dates:
        day = games_by_date.get_group(gd)
        # snapshot
        for r in day.itertuples():
            f = {}
            season = int(r.season)
            for side, team, sp in [("h", r.home_code, r.h_sp), ("a", r.away_code, r.a_sp)]:
                for k, v in sp_features(sp, season, gd).items():
                    f[f"{side}_{k}"] = v
                for k, v in team_features(team, season, gd, side == "h").items():
                    f[f"{side}_{k}"] = v
            pf, npf = park_factor(r.site, season)
            f["park_factor"] = pf
            f["park_games"] = npf
            feats[r.gamePk] = f
        # update with this date's games (after all snapshots)
        for r in day.itertuples():
            season = int(r.season)
            pg = P_by_gid.get(r.gid)
            if pg is None:
                continue
            # retro side 0 = visitor (retro designation). Determine official orientation.
            retro_flip = bool(r.retro_flip)
            for side, team in [("h", r.home_code), ("a", r.away_code)]:
                retro_side = {"h": 1, "a": 0}[side]
                if retro_flip:
                    retro_side = 1 - retro_side
                ps = pg[pg.side == retro_side]
                st = ps[ps.seq == 1]
                if len(st):
                    st = st.iloc[0]
                    rec = (season, st.outs, st.er, st.r, st.k, st.bb, st.hbp, st.hr, st.h, st.bfp)
                    pit_hist.setdefault(st.pid, []).append(rec)
                    pit_last[st.pid] = gd
                rp = ps[ps.seq > 1]
                key = (team, gd)
                bp_daily[key] = bp_daily.get(key, 0.0) + float(rp.outs.sum())
                rs = r.home_runs if side == "h" else r.away_runs
                ra = r.away_runs if side == "h" else r.home_runs
                team_games.setdefault(team, []).append(dict(season=season, rs=rs, ra=ra, home=(side == "h"),
                                                           w=float(rs > ra), bp_outs=float(rp.outs.sum()), bp_r=float(rp.r.sum())))
                team_last[team] = gd
            park_hist.setdefault(r.site, []).append((season, r.total_runs))
            lr = lg_runs.setdefault(season, [0.0, 0])
            lr[0] += r.total_runs
            lr[1] += 1
    F = pd.DataFrame.from_dict(feats, orient="index")
    F.index.name = "gamePk"
    out = df.merge(F.reset_index(), on="gamePk", how="left")
    return out


# ---------------------------------------------------------------- models
def design(g, kind):
    X = pd.DataFrame(index=g.index)
    if kind == "ml":
        for c in ["sp_fip_std", "sp_ra9_std", "sp_fip_10", "sp_ra9_10", "sp_k_std", "sp_bb_std", "sp_whip_std",
                  "sp_prev_fip", "sp_rest", "sp_short_rest", "sp_ip_per_start", "rs_std", "ra_std", "rs_30", "ra_30",
                  "rs_split", "wpct_std", "bp_ip_1", "bp_ip_3", "bp_ip_5", "bp_ra9_30", "team_rest"]:
            X[c + "_diff"] = g["h_" + c] - g["a_" + c]
        X["dh_game2"] = g.dh_game2
        X["is_dh"] = g.is_dh
    else:
        for c in ["sp_fip_std", "sp_ra9_std", "sp_fip_10", "sp_ra9_10", "sp_k_std", "sp_bb_std", "sp_whip_std",
                  "sp_prev_fip", "sp_ip_per_start", "rs_std", "ra_std", "rs_30", "ra_30", "bp_ip_1", "bp_ip_3",
                  "bp_ip_5", "bp_ra9_30", "team_rest"]:
            X[c + "_sum"] = g["h_" + c] + g["a_" + c]
        X["park_factor"] = g.park_factor
        X["dh_game2"] = g.dh_game2
        X["season_idx"] = g.season - 2018
    return X.astype(float)


def _prep_fit(X):
    med = np.nanmedian(X, 0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xi = np.where(np.isnan(X), med, X)
    mu, sd = Xi.mean(0), Xi.std(0)
    sd[sd == 0] = 1.0
    return med, mu, sd


def _prep_apply(X, med, mu, sd):
    Xi = np.where(np.isnan(X), med, X)
    return (Xi - mu) / sd


def ridge_fit_predict(Xtr, ytr, Xte, alpha):
    med, mu, sd = _prep_fit(Xtr)
    A, B = _prep_apply(Xtr, med, mu, sd), _prep_apply(Xte, med, mu, sd)
    ym = ytr.mean()
    k = A.shape[1]
    beta = np.linalg.solve(A.T @ A + alpha * np.eye(k), A.T @ (ytr - ym))
    return B @ beta + ym


def logit_fit_predict(Xtr, ytr, Xte, alpha, off_tr=None, off_te=None):
    """Ridge-penalized logistic regression (optionally with a fixed offset), Newton via L-BFGS."""
    med, mu, sd = _prep_fit(Xtr)
    A = np.column_stack([np.ones(len(Xtr)), _prep_apply(Xtr, med, mu, sd)])
    B = np.column_stack([np.ones(len(Xte)), _prep_apply(Xte, med, mu, sd)])
    otr = np.zeros(len(Xtr)) if off_tr is None else off_tr
    ote = np.zeros(len(Xte)) if off_te is None else off_te
    pen = np.ones(A.shape[1]); pen[0] = 0.0

    def f(w):
        z = otr + A @ w
        p = sigmoid(z)
        ll = np.sum(np.logaddexp(0, z) - ytr * z) + 0.5 * alpha * np.sum(pen * w * w)
        grad = A.T @ (p - ytr) + alpha * pen * w
        return ll, grad
    res = minimize(f, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B")
    return sigmoid(ote + B @ res.x)


RIDGE_GRID = [1.0, 10.0, 100.0, 1000.0]
LOGIT_GRID = [1.0, 10.0, 100.0, 1000.0]
LGB_GRID = [dict(num_leaves=7, min_data_in_leaf=100), dict(num_leaves=15, min_data_in_leaf=200),
            dict(num_leaves=31, min_data_in_leaf=400)]


def lgb_fit_predict(Xtr, ytr, Xva, yva, Xte, params, objective, init_tr=None, init_va=None, init_te=None):
    p = dict(objective=objective, learning_rate=0.03, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=5.0, verbosity=-1, num_threads=1, seed=107, deterministic=True)
    p.update({k: v for k, v in params.items() if not k.startswith("_")})
    dtr = lgb.Dataset(Xtr, ytr, init_score=init_tr)
    if Xva is not None:
        dva = lgb.Dataset(Xva, yva, reference=dtr, init_score=init_va)
        booster = lgb.train(p, dtr, num_boost_round=3000, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
        it = booster.best_iteration
    else:
        it = params.get("_rounds", 300)
        booster = lgb.train(p, dtr, num_boost_round=it)
    raw = booster.predict(Xte, num_iteration=it, raw_score=True)
    if init_te is not None:
        raw = raw + init_te
    return (sigmoid(raw) if objective == "binary" else raw), it


def walk_forward(g, Xm, Xt):
    """Monthly walk-forward. Hyperparameters chosen on the previous completed season (trained on seasons before it)."""
    g = g.reset_index(drop=True)
    n = len(g)
    preds = {k: np.full(n, np.nan) for k in ["ml_fund_logit", "ml_fund_lgb", "ml_resid_logit", "ml_resid_lgb",
                                             "tot_fund_ridge", "tot_fund_lgb", "tot_resid_ridge", "tot_resid_lgb"]}
    chosen = []
    season = g.season.values
    month = g.gd.dt.to_period("M").astype(str).values
    y_home = g.home_win.values
    off = logit(g.p_home_close.values)
    y_tot = g.total_runs.values
    y_tres = (g.total_runs - g.close_total).values
    Xm = Xm.values.astype(float)
    Xt_f = Xt.values.astype(float)
    Xt_r = np.column_stack([Xt_f, g.close_total.values])
    ml_ok = np.isfinite(g.p_home_close.values)
    tot_ok = np.isfinite(g.close_total.values)

    for s in OOS_SEASONS:
        va_season = s - 1
        itr_ml = (season >= FIRST_TRAIN_SEASON) & (season < va_season) & ml_ok
        iva_ml = (season == va_season) & ml_ok
        itr_t = (season >= FIRST_TRAIN_SEASON) & (season < va_season) & tot_ok
        iva_t = (season == va_season) & tot_ok
        best = {}
        # moneyline
        for tgt in ["fund", "resid"]:
            sc = {}
            for al in LOGIT_GRID:
                if tgt == "fund":
                    pv = logit_fit_predict(Xm[itr_ml], y_home[itr_ml], Xm[iva_ml], al)
                else:
                    pv = logit_fit_predict(Xm[itr_ml], y_home[itr_ml], Xm[iva_ml], al, off[itr_ml], off[iva_ml])
                sc[("logit", al)] = logloss(y_home[iva_ml], pv)
            for gp in LGB_GRID:
                if tgt == "fund":
                    pv, it = lgb_fit_predict(Xm[itr_ml], y_home[itr_ml], Xm[iva_ml], y_home[iva_ml], Xm[iva_ml], gp, "binary")
                else:
                    pv, it = lgb_fit_predict(Xm[itr_ml], y_home[itr_ml], Xm[iva_ml], y_home[iva_ml], Xm[iva_ml], gp, "binary",
                                             off[itr_ml], off[iva_ml], off[iva_ml])
                sc[("lgb", tuple(sorted(gp.items())), it)] = logloss(y_home[iva_ml], pv)
            bl = min([k for k in sc if k[0] == "logit"], key=lambda k: sc[k])
            bg = min([k for k in sc if k[0] == "lgb"], key=lambda k: sc[k])
            best["ml_" + tgt] = dict(alpha=bl[1], lgb_params=dict(bg[1]), lgb_rounds=int(bg[2]),
                                     val_logit=sc[bl], val_lgb=sc[bg])
        # totals
        for tgt, y in [("fund", y_tot), ("resid", y_tres)]:
            X = Xt_f if tgt == "fund" else Xt_r
            sc = {}
            for al in RIDGE_GRID:
                pv = ridge_fit_predict(X[itr_t], y[itr_t], X[iva_t], al)
                sc[("ridge", al)] = float(np.mean((pv - y[iva_t]) ** 2))
            for gp in LGB_GRID:
                pv, it = lgb_fit_predict(X[itr_t], y[itr_t], X[iva_t], y[iva_t], X[iva_t], gp, "regression")
                sc[("lgb", tuple(sorted(gp.items())), it)] = float(np.mean((pv - y[iva_t]) ** 2))
            br = min([k for k in sc if k[0] == "ridge"], key=lambda k: sc[k])
            bg = min([k for k in sc if k[0] == "lgb"], key=lambda k: sc[k])
            best["tot_" + tgt] = dict(alpha=br[1], lgb_params=dict(bg[1]), lgb_rounds=int(bg[2]),
                                      val_ridge=sc[br], val_lgb=sc[bg])
        chosen.append(dict(season=int(s), **best))
        for mth in sorted(set(month[season == s])):
            te = (season == s) & (month == mth)
            tr_mask = (season >= FIRST_TRAIN_SEASON) & ((season < s) | ((season == s) & (month < mth)))
            # moneyline
            trm, tem = tr_mask & ml_ok, te & ml_ok
            for tgt in ["fund", "resid"]:
                bp = best["ml_" + tgt]
                if tgt == "fund":
                    preds["ml_fund_logit"][tem] = logit_fit_predict(Xm[trm], y_home[trm], Xm[tem], bp["alpha"])
                    gp = dict(bp["lgb_params"]); gp["_rounds"] = max(bp["lgb_rounds"], 20)
                    preds["ml_fund_lgb"][tem], _ = lgb_fit_predict(Xm[trm], y_home[trm], None, None, Xm[tem], gp, "binary")
                else:
                    preds["ml_resid_logit"][tem] = logit_fit_predict(Xm[trm], y_home[trm], Xm[tem], bp["alpha"], off[trm], off[tem])
                    gp = dict(bp["lgb_params"]); gp["_rounds"] = max(bp["lgb_rounds"], 20)
                    preds["ml_resid_lgb"][tem], _ = lgb_fit_predict(Xm[trm], y_home[trm], None, None, Xm[tem], gp, "binary",
                                                                   off[trm], None, off[tem])
            # totals
            trt, tet = tr_mask & tot_ok, te & tot_ok
            for tgt, y in [("fund", y_tot), ("resid", y_tres)]:
                X = Xt_f if tgt == "fund" else Xt_r
                bp = best["tot_" + tgt]
                preds[f"tot_{tgt}_ridge"][tet] = ridge_fit_predict(X[trt], y[trt], X[tet], bp["alpha"])
                gp = dict(bp["lgb_params"]); gp["_rounds"] = max(bp["lgb_rounds"], 20)
                preds[f"tot_{tgt}_lgb"][tet], _ = lgb_fit_predict(X[trt], y[trt], None, None, X[tet], gp, "regression")
        print("season done", s, flush=True)
    for k, v in preds.items():
        g[k] = v
    return g, chosen


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ---------------------------------------------------------------- scoring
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


def ml_accuracy(oos, p_model):
    y = oos.home_win.values
    pm = np.asarray(p_model, float)
    mk = oos.p_home_close.values
    m = np.isfinite(pm) & np.isfinite(mk)
    y, pm, mk = y[m], pm[m], mk[m]
    dates = oos.gd.astype(str).values[m]
    ll_m = -(y * np.log(np.clip(pm, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - pm, 1e-6, 1)))
    ll_k = -(y * np.log(mk) + (1 - y) * np.log(1 - mk))
    d = ll_m - ll_k
    out = dict(n=int(m.sum()), model_logloss=float(ll_m.mean()), market_logloss=float(ll_k.mean()),
               logloss_diff_model_minus_market=float(d.mean()),
               logloss_diff_ci95=ci(cluster_boot(dates, lambda ii: d[ii].mean())),
               model_brier=float(np.mean((pm - y) ** 2)), market_brier=float(np.mean((mk - y) ** 2)),
               model_acc=float(np.mean((pm > 0.5) == (y == 1))), market_acc=float(np.mean((mk > 0.5) == (y == 1))),
               corr_model_vs_market=float(np.corrcoef(pm, mk)[0, 1]))
    by = []
    for s in OOS_SEASONS:
        k = oos.season.values[m] == s
        if k.sum():
            by.append(dict(season=int(s), n=int(k.sum()), model_logloss=float(ll_m[k].mean()),
                           market_logloss=float(ll_k[k].mean()), diff=float(d[k].mean())))
    out["by_season"] = by
    return out


def ml_bets(oos, p_model):
    """Flat 1 unit on a side when model EV at the closing price exceeds the threshold."""
    pm = np.asarray(p_model, float)
    dh, da = am_to_dec(oos.home_ml.values), am_to_dec(oos.away_ml.values)
    ev_h, ev_a = pm * dh - 1, (1 - pm) * da - 1
    y = oos.home_win.values
    dates = oos.gd.astype(str).values
    res = {"thresholds": [], "by_season": []}
    for th in ML_EV_THRESHOLDS:
        ok = np.isfinite(pm) & np.isfinite(dh) & np.isfinite(da)
        bet_h = ok & (ev_h > th) & (ev_h >= ev_a)
        bet_a = ok & (ev_a > th) & (ev_a > ev_h)
        bet = bet_h | bet_a
        if bet.sum() < 5:
            res["thresholds"].append(dict(ev_threshold=th, n_bets=int(bet.sum())))
            continue
        win = np.where(bet_h, y == 1, y == 0)
        prof = np.where(win, np.where(bet_h, dh, da) - 1, -1.0)
        b = bet
        st = dict(ev_threshold=th, n_bets=int(b.sum()), home_bets=int(bet_h.sum()), away_bets=int(bet_a.sum()),
                  win_rate=float(win[b].mean()), roi=float(prof[b].mean()), units=float(prof[b].sum()),
                  avg_decimal=float(np.where(bet_h, dh, da)[b].mean()))
        pb, db = prof[b], dates[b]
        st["roi_ci95"] = ci(cluster_boot(db, lambda ii: pb[ii].mean()))
        # closing-line value proxy: model side vs devig close probability
        res["thresholds"].append(st)
        for s in OOS_SEASONS:
            k = b & (oos.season.values == s)
            if k.sum():
                res["by_season"].append(dict(ev_threshold=th, season=int(s), n_bets=int(k.sum()),
                                             win_rate=float(win[k].mean()), roi=float(prof[k].mean())))
    return res


def tot_accuracy(oos, pred, market_override=None):
    y = oos.total_runs.values
    pm = np.asarray(pred, float)
    mk = oos.close_total.values
    m = np.isfinite(pm) & np.isfinite(mk) & np.isfinite(y)
    y, pm, mk = y[m], pm[m], mk[m]
    dates = oos.gd.astype(str).values[m]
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


def settle_total(bet_over, total_runs, line, over_odds, under_odds, fallback=110.0):
    diff = total_runs - line
    push = diff == 0
    win = np.where(bet_over, diff > 0, diff < 0)
    price = np.where(bet_over, over_odds, under_odds)
    price = np.where(np.isfinite(price) & (np.abs(price) >= 100), price, -fallback)
    prof = np.where(push, 0.0, np.where(win, am_to_dec(price) - 1, -1.0))
    return win, push, prof, price


def tot_bets(oos, pred_total):
    edge = np.asarray(pred_total, float) - oos.close_total.values
    dates = oos.gd.astype(str).values
    res = {"thresholds": [], "by_season": []}
    for th in TOT_THRESHOLDS:
        bet = (np.abs(edge) >= th if th > 0 else np.abs(edge) > 1e-9) & np.isfinite(edge)
        if bet.sum() < 5:
            continue
        win, push, prof, price = settle_total(edge > 0, oos.total_runs.values, oos.close_total.values,
                                              oos.over_odds.values, oos.under_odds.values)
        b = bet
        dec = int((~push[b]).sum())
        st = dict(threshold_runs=th, n_bets=int(b.sum()), pushes=int(push[b].sum()), over_bets=int((edge[b] > 0).sum()),
                  win_rate=float((win[b] & ~push[b]).sum() / max(dec, 1)), roi=float(prof[b].mean()), units=float(prof[b].sum()),
                  mean_price=float(np.mean(price[b])))
        pb, db = prof[b], dates[b]
        st["roi_ci95"] = ci(cluster_boot(db, lambda ii: pb[ii].mean()))
        # same bets at flat -110
        _, _, prof110, _ = settle_total(edge > 0, oos.total_runs.values, oos.close_total.values,
                                        np.full(len(oos), -110.0), np.full(len(oos), -110.0))
        st["roi_at_-110"] = float(prof110[b].mean())
        res["thresholds"].append(st)
        for s in OOS_SEASONS:
            k = b & (oos.season.values == s)
            if k.sum():
                dd = int((~push[k]).sum())
                res["by_season"].append(dict(threshold_runs=th, season=int(s), n_bets=int(k.sum()),
                                             win_rate=float((win[k] & ~push[k]).sum() / max(dd, 1)), roi=float(prof[k].mean())))
    return res


def ml_side_eval(oos, mask, bet_home):
    m = np.asarray(mask, bool) & np.isfinite(oos.home_ml.values) & np.isfinite(oos.away_ml.values)
    if m.sum() < 5:
        return dict(n_bets=int(m.sum()))
    bh = np.asarray(bet_home, bool)
    dh, da = am_to_dec(oos.home_ml.values), am_to_dec(oos.away_ml.values)
    y = oos.home_win.values
    win = np.where(bh, y == 1, y == 0)
    prof = np.where(win, np.where(bh, dh, da) - 1, -1.0)
    mk = oos.p_home_close.values
    side_p = np.where(bh, mk, 1 - mk)
    d = oos.gd.astype(str).values[m]
    pb = prof[m]
    st = dict(n_bets=int(m.sum()), win_rate=float(win[m].mean()), roi=float(pb.mean()), units=float(pb.sum()),
              market_expected_win_rate=float(np.nanmean(side_p[m])), home_share=float(bh[m].mean()))
    st["roi_ci95"] = ci(cluster_boot(d, lambda ii: pb[ii].mean()))
    by = []
    for s in SEASONS:
        k = m & (oos.season.values == s)
        if k.sum():
            by.append(dict(season=int(s), n=int(k.sum()), win_rate=float(win[k].mean()), roi=float(prof[k].mean())))
    st["by_season"] = by
    return st


def tot_side_eval(oos, mask, bet_over):
    m = np.asarray(mask, bool) & np.isfinite(oos.close_total.values)
    if m.sum() < 5:
        return dict(n_bets=int(m.sum()))
    bo = np.asarray(bet_over, bool) if np.ndim(bet_over) else np.full(len(oos), bool(bet_over))
    win, push, prof, price = settle_total(bo, oos.total_runs.values, oos.close_total.values, oos.over_odds.values, oos.under_odds.values)
    d = oos.gd.astype(str).values[m]
    pb = prof[m]
    dec = int((~push[m]).sum())
    st = dict(n_bets=int(m.sum()), pushes=int(push[m].sum()), win_rate=float((win[m] & ~push[m]).sum() / max(dec, 1)),
              roi=float(pb.mean()), units=float(pb.sum()))
    st["roi_ci95"] = ci(cluster_boot(d, lambda ii: pb[ii].mean()))
    by = []
    for s in SEASONS:
        k = m & (oos.season.values == s)
        if k.sum():
            dd = int((~push[k]).sum())
            by.append(dict(season=int(s), n=int(k.sum()), win_rate=float((win[k] & ~push[k]).sum() / max(dd, 1)), roi=float(prof[k].mean())))
    st["by_season"] = by
    return st


def subsignals(g):
    """Standalone signals scored on OOS seasons and, for stability, on every season."""
    oos = g[g.season.isin(OOS_SEASONS)].reset_index(drop=True)
    allt = g[g.season.isin(SEASONS)].reset_index(drop=True)
    out = {}

    def both(fn):
        return dict(oos=fn(oos), all_2018_2026=fn(allt))

    for thr in [12.0, 15.0]:
        hb, ab = allt.h_bp_ip_3.values >= thr, allt.a_bp_ip_3.values >= thr
        # fade the team whose bullpen is heavily used: opponent bullpen >= thr IP in last 3 days, own bullpen < thr
        # evaluated on each frame separately below
        def f_ml(x, thr=thr):
            h, a = x.h_bp_ip_3.values >= thr, x.a_bp_ip_3.values >= thr
            m = h ^ a
            return ml_side_eval(x, m, bet_home=~h[np.arange(len(x))] & m | (a & ~h))
        def f_ml(x, thr=thr):
            h, a = x.h_bp_ip_3.values >= thr, x.a_bp_ip_3.values >= thr
            m = h ^ a
            bet_home = a & ~h   # away bullpen tired -> bet home
            return ml_side_eval(x, m, bet_home)
        def f_tot(x, thr=thr):
            m = (x.h_bp_ip_3.values >= thr) | (x.a_bp_ip_3.values >= thr)
            return tot_side_eval(x, m, True)
        out[f"bullpen_fade_opp_ge{int(thr)}ip_3d__ml"] = both(f_ml)
        out[f"bullpen_heavy_any_ge{int(thr)}ip_3d__over"] = both(f_tot)
    # bullpen fatigue differential >= 6 IP over last 3 days
    def f_diff(x):
        d = x.a_bp_ip_3.values - x.h_bp_ip_3.values
        m = np.abs(d) >= 6
        return ml_side_eval(x, m, bet_home=d > 0)
    out["bullpen_ip3_diff_ge6__ml_bet_fresher"] = both(f_diff)
    # previous-day heavy usage (>= 6 IP yesterday)
    def f_prev1(x):
        h, a = x.h_bp_ip_1.values >= 6, x.a_bp_ip_1.values >= 6
        m = h ^ a
        return ml_side_eval(x, m, bet_home=a & ~h)
    out["bullpen_fade_opp_ge6ip_prev_day__ml"] = both(f_prev1)

    # ace vs back-end starter mismatch: starter quality = shrunk FIP blend (season-to-date & previous season)
    def q(x, side):
        return 0.5 * x[f"{side}_sp_fip_std"].values + 0.5 * x[f"{side}_sp_prev_fip"].values
    for pct in [0.25, 0.15]:
        def f_ace(x, pct=pct):
            qh, qa = q(x, "h"), q(x, "a")
            # thresholds from prior-season distribution would be ideal; use expanding causal quantiles per season
            m = np.zeros(len(x), bool)
            bet_home = np.zeros(len(x), bool)
            for s in sorted(x.season.unique()):
                prior = g[g.season < s]
                if len(prior) < 500:
                    prior = g[g.season == s]  # fallback only for 2018 (not OOS)
                pool = np.concatenate([q(prior, "h"), q(prior, "a")])
                lo, hi = np.nanquantile(pool, pct), np.nanquantile(pool, 1 - pct)
                idx = x.season.values == s
                home_ace = idx & (qh <= lo) & (qa >= hi)
                away_ace = idx & (qa <= lo) & (qh >= hi)
                m |= home_ace | away_ace
                bet_home |= home_ace
            return ml_side_eval(x, m, bet_home)
        out[f"ace_vs_backend_top_bottom_{int(pct*100)}pct__ml_bet_ace"] = both(f_ace)
    # starter quality gap vs market: big gap but market disagrees? simple: bet better starter (by FIP blend)
    def f_better(x):
        d = q(x, "a") - q(x, "h")  # >0 home starter better
        thr = np.nanquantile(np.abs(d), 0.75)
        m = np.abs(d) >= thr
        return ml_side_eval(x, m, bet_home=d > 0)
    out["better_starter_top_quartile_gap__ml"] = both(f_better)

    # high park factor totals
    for thr in [1.05, 1.10]:
        def f_hp(x, thr=thr):
            m = (x.park_factor.values >= thr) & (x.park_games.values >= 60)
            return tot_side_eval(x, m, True)
        out[f"high_park_factor_ge{thr}__over"] = both(f_hp)
    for thr in [0.95, 0.92]:
        def f_lp(x, thr=thr):
            m = (x.park_factor.values <= thr) & (x.park_games.values >= 60)
            return tot_side_eval(x, m, False)
        out[f"low_park_factor_le{thr}__under"] = both(f_lp)
    # park factor vs market: market total relative to league? bet over when park factor high and total below league? skip.
    return out


# ---------------------------------------------------------------- main
def main():
    df, raw = build_games()
    g = build_features(df)
    g.to_parquet(CACHE / "features.parquet")
    results = {"coverage": {}, "validation": {}}
    for s, d in g.groupby("season"):
        results["coverage"][int(s)] = dict(games=int(len(d)), with_close_ml=int(d.p_home_close.notna().sum()),
                                           with_close_total=int(d.close_total.notna().sum()),
                                           with_total_prices=int((d.over_odds.notna() & d.under_odds.notna()).sum()),
                                           median_books_ml=float(d.n_books_ml.median()) if d.n_books_ml.notna().any() else None,
                                           share_close_field=float(d.used_close_field.fillna(False).astype(bool).mean()),
                                           median_ml_overround=float(d.ml_overround.median()) if d.ml_overround.notna().any() else None,
                                           home_win_rate=float(d.home_win.mean()), mean_total_runs=float(d.total_runs.mean()),
                                           mean_close_total=float(d.close_total.mean()))
    # validation: market calibration
    m = g.p_home_close.notna()
    results["validation"]["home_win_rate"] = float(g.home_win.mean())
    results["validation"]["mean_p_home_close"] = float(g.p_home_close[m].mean())
    results["validation"]["market_logloss_all"] = logloss(g.home_win[m].values, g.p_home_close[m].values)
    fav_home = g.p_home_close > 0.5
    results["validation"]["favorite_win_rate"] = float(np.where(fav_home, g.home_win == 1, g.home_win == 0)[m].mean())
    results["validation"]["corr_close_total_vs_total_runs"] = float(g[["close_total", "total_runs"]].corr().iloc[0, 1])
    results["validation"]["retro_home_flips"] = int(g.retro_flip.sum())
    # statsapi final score check
    results["validation"]["score_mismatch_statsapi_vs_retro"] = int(((g.hs != g.home_runs) | (g.as_ != g.away_runs)).sum())
    # oddsportal cross-check (moneylines, 2018-2024)
    try:
        o = pd.read_parquet(CACHE / "hf_oronto.parquet")
        o["gd"] = pd.to_datetime(o.game_date)
        name2e = {'Atlanta Braves': 'ATL', 'Baltimore Orioles': 'BAL', 'Houston Astros': 'HOU', 'Los Angeles Dodgers': 'LAD',
                  'Cleveland Guardians': 'CLE', 'Tampa Bay Rays': 'TB', 'Minnesota Twins': 'MIN', 'Chicago White Sox': 'CHW',
                  'Colorado Rockies': 'COL', 'Arizona Diamondbacks': 'ARI', 'San Diego Padres': 'SD', 'San Francisco Giants': 'SF',
                  'Detroit Tigers': 'DET', 'New York Yankees': 'NYY', 'Chicago Cubs': 'CHC', 'St. Louis Cardinals': 'STL',
                  'Los Angeles Angels': 'LAA', 'Toronto Blue Jays': 'TOR', 'Cincinnati Reds': 'CIN', 'Miami Marlins': 'MIA',
                  'Kansas City Royals': 'KC', 'Athletics': 'ATH', 'Washington Nationals': 'WSH', 'New York Mets': 'NYM',
                  'Pittsburgh Pirates': 'PIT', 'Seattle Mariners': 'SEA', 'Boston Red Sox': 'BOS', 'Milwaukee Brewers': 'MIL',
                  'Philadelphia Phillies': 'PHI', 'Texas Rangers': 'TEX', 'Oakland Athletics': 'ATH', 'Cleveland Indians': 'CLE'}
        o["home_e"] = o.home_team_abbr.map(name2e); o["away_e"] = o.away_team_abbr.map(name2e)
        o["p_op"] = power_devig(am_to_imp(o.home_odds.values), am_to_imp(o.away_odds.values))
        o = o.drop_duplicates(["gd", "home_e", "away_e", "home_score", "away_score"])
        mm = g.merge(o[["gd", "home_e", "away_e", "home_score", "away_score", "p_op"]],
                     left_on=["gd", "home_code", "away_code", "home_runs", "away_runs"],
                     right_on=["gd", "home_e", "away_e", "home_score", "away_score"], how="inner")
        mm = mm[mm.p_home_close.notna() & mm.p_op.notna()]
        xc = {}
        for s, d in mm.groupby("season"):
            xc[int(s)] = dict(n=int(len(d)), corr=float(np.corrcoef(d.p_home_close, d.p_op)[0, 1]),
                              mean_abs_diff=float(np.mean(np.abs(d.p_home_close - d.p_op))),
                              logloss_espn=logloss(d.home_win.values, d.p_home_close.values),
                              logloss_oddsportal=logloss(d.home_win.values, d.p_op.values))
        results["validation"]["oddsportal_crosscheck"] = xc
    except Exception as e:
        results["validation"]["oddsportal_crosscheck_error"] = str(e)
    # feature sanity
    fs = {}
    d = g[g.p_home_close.notna()]
    fs["corr_sp_fip_diff_vs_home_win"] = float((d.h_sp_fip_std - d.a_sp_fip_std).corr(d.home_win))
    fs["corr_sp_fip_diff_vs_market_logit"] = float((d.h_sp_fip_std - d.a_sp_fip_std).corr(pd.Series(logit(d.p_home_close.values), index=d.index)))
    fs["corr_wpct_diff_vs_market_logit"] = float((d.h_wpct_std - d.a_wpct_std).corr(pd.Series(logit(d.p_home_close.values), index=d.index)))
    fs["corr_park_factor_vs_total_runs"] = float(d.park_factor.corr(d.total_runs))
    fs["corr_park_factor_vs_close_total"] = float(d.park_factor.corr(d.close_total))
    fs["mean_bp_ip_3"] = float(d.h_bp_ip_3.mean())
    fs["share_bp_ip3_ge12"] = float((d.h_bp_ip_3 >= 12).mean())
    fs["share_bp_ip3_ge15"] = float((d.h_bp_ip_3 >= 15).mean())
    fs["share_dh_game2"] = float(d.dh_game2.mean())
    results["feature_sanity"] = fs

    Xm = design(g, "ml")
    Xt = design(g, "tot")
    g, chosen = walk_forward(g, Xm, Xt)
    results["hyperparameters"] = chosen
    oos = g[g.season.isin(OOS_SEASONS)].reset_index(drop=True)
    oos["ml_fund_avg"] = 0.5 * (oos.ml_fund_logit + oos.ml_fund_lgb)
    oos["ml_resid_avg"] = 0.5 * (oos.ml_resid_logit + oos.ml_resid_lgb)
    oos["tot_fund_avg"] = 0.5 * (oos.tot_fund_ridge + oos.tot_fund_lgb)
    oos["tot_resid_avg_pred"] = oos.close_total + 0.5 * (oos.tot_resid_ridge + oos.tot_resid_lgb)
    oos["tot_resid_ridge_pred"] = oos.close_total + oos.tot_resid_ridge
    oos["tot_resid_lgb_pred"] = oos.close_total + oos.tot_resid_lgb
    results["oos_games"] = int(len(oos))
    results["oos_games_with_ml"] = int(oos.p_home_close.notna().sum())
    results["oos_games_with_total"] = int(oos.close_total.notna().sum())
    results["ml_accuracy"], results["ml_betting"] = {}, {}
    for name in ["ml_fund_logit", "ml_fund_lgb", "ml_fund_avg", "ml_resid_logit", "ml_resid_lgb", "ml_resid_avg"]:
        results["ml_accuracy"][name] = ml_accuracy(oos, oos[name].values)
        results["ml_betting"][name] = ml_bets(oos, oos[name].values)
    results["tot_accuracy"], results["tot_betting"] = {}, {}
    for name in ["tot_fund_ridge", "tot_fund_lgb", "tot_fund_avg", "tot_resid_ridge_pred", "tot_resid_lgb_pred", "tot_resid_avg_pred"]:
        results["tot_accuracy"][name] = tot_accuracy(oos, oos[name].values)
        results["tot_betting"][name] = tot_bets(oos, oos[name].values)
    # baselines
    om = oos[oos.p_home_close.notna()]
    dh, da = am_to_dec(om.home_ml.values), am_to_dec(om.away_ml.values)
    results["baselines"] = dict(
        always_home_roi=float(np.mean(np.where(om.home_win == 1, dh - 1, -1))),
        always_away_roi=float(np.mean(np.where(om.home_win == 0, da - 1, -1))),
        always_favorite_roi=float(np.mean(np.where(np.where(om.p_home_close > 0.5, om.home_win == 1, om.home_win == 0),
                                                   np.where(om.p_home_close > 0.5, dh, da) - 1, -1))),
        always_underdog_roi=float(np.mean(np.where(np.where(om.p_home_close > 0.5, om.home_win == 0, om.home_win == 1),
                                                   np.where(om.p_home_close > 0.5, da, dh) - 1, -1))),
    )
    ot = oos[oos.close_total.notna()]
    _, _, po, _ = settle_total(np.ones(len(ot), bool), ot.total_runs.values, ot.close_total.values, ot.over_odds.values, ot.under_odds.values)
    _, _, pu, _ = settle_total(np.zeros(len(ot), bool), ot.total_runs.values, ot.close_total.values, ot.over_odds.values, ot.under_odds.values)
    results["baselines"]["always_over_roi"] = float(po.mean())
    results["baselines"]["always_under_roi"] = float(pu.mean())
    results["baselines"]["total_push_rate"] = float((ot.total_runs == ot.close_total).mean())
    results["subsignals"] = subsignals(g)
    oos.to_parquet(CACHE / "oos_predictions.parquet")
    g.to_parquet(CACHE / "all_predictions.parquet")
    with open(CACHE / "results.json", "w") as f:
        json.dump(results, f, indent=1, default=float)
    print("done", len(oos))


if __name__ == "__main__":
    main()
