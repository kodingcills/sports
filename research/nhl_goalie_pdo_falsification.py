#!/usr/bin/env python3
"""NHL goalie, back-to-back fatigue and PDO luck-regression model vs closing moneylines and totals (2018-2026).

$0 offline falsification. Data (cached under data/spl109/, gitignored):
  - MoneyPuck free all-teams game-by-game CSV: goals, shots on goal, shot attempts, xG (all situations and 5v5).
  - NHL public API (api-web.nhle.com): club schedules (dates, start times, venues, scores) and game boxscores
    (starting goalies via the `starter` flag, shots against and saves).
  - ESPN public scoreboard + odds API: closing moneylines and totals per sportsbook.
  - SportsbookReviewsOnline closing moneylines/totals (GitHub mirror ethanbell528-cmd/fda-project-1) for 2018-19
    (no ESPN NHL odds) and as an independent check of the ESPN prices for 2019-20 .. 2022-23.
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
CACHE = ROOT / "data" / "spl109"
SEASONS = list(range(2018, 2027))          # 2018-19 .. 2026-27 to date
OOS_SEASONS = list(range(2021, 2027))      # 2021-22 .. 2026-27 to date
FIRST_TRAIN_SEASON = 2018
ML_EV_THRESHOLDS = [0.0, 0.01, 0.02, 0.03, 0.05]
TOT_THRESHOLDS = [0.0, 0.25, 0.5, 0.75, 1.0]
N_BOOT = 2000
RNG = np.random.default_rng(109)

ARENA = {  # lat, lon of each franchise's home arena
    "ANA": (33.8078, -117.8765), "ARI": (33.5319, -112.2612), "BOS": (42.3662, -71.0621),
    "BUF": (42.8750, -78.8764), "CAR": (35.8033, -78.7219), "CBJ": (39.9690, -83.0061),
    "CGY": (51.0374, -114.0519), "CHI": (41.8807, -87.6742), "COL": (39.7487, -105.0077),
    "DAL": (32.7905, -96.8103), "DET": (42.3411, -83.0553), "EDM": (53.5469, -113.4979),
    "FLA": (26.1584, -80.3256), "LAK": (34.0430, -118.2673), "MIN": (44.9447, -93.1011),
    "MTL": (45.4961, -73.5693), "NJD": (40.7336, -74.1711), "NSH": (36.1592, -86.7785),
    "NYI": (40.7117, -73.7262), "NYR": (40.7505, -73.9934), "OTT": (45.2969, -75.9272),
    "PHI": (39.9012, -75.1720), "PIT": (40.4395, -79.9892), "SEA": (47.6221, -122.3540),
    "SJS": (37.3328, -121.9012), "STL": (38.6267, -90.2026), "TBL": (27.9427, -82.4518),
    "TOR": (43.6435, -79.3791), "UTA": (40.7683, -111.9011), "VAN": (49.2778, -123.1089),
    "VGK": (36.1029, -115.1784), "WPG": (49.8927, -97.1436), "WSH": (38.8981, -77.0209),
}


def haversine_km(a, b):
    lat1, lon1, lat2, lon2 = map(np.radians, [a[0], a[1], b[0], b[1]])
    d = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(6371.0 * 2 * np.arcsin(np.sqrt(d)))


# ---------------------------------------------------------------- odds helpers
def am_to_dec(ml):
    ml = np.asarray(ml, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ml > 0, 1 + ml / 100.0, 1 + 100.0 / np.abs(ml))


def am_to_imp(ml):
    return 1.0 / am_to_dec(ml)


def dec_to_am(d):
    d = np.asarray(d, float)
    return np.where(d >= 2.0, (d - 1) * 100.0, -100.0 / (d - 1))


def power_devig(ph, pa):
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
    o["h_ml"] = o.home_ml_close.where(o.home_ml_close.notna(), o.home_ml)
    o["a_ml"] = o.away_ml_close.where(o.away_ml_close.notna(), o.away_ml)
    o["used_close_field"] = o.home_ml_close.notna() & o.away_ml_close.notna()
    o["tot"] = pd.to_numeric(o.ou_close.where(o.ou_close.notna(), o.ou), errors="coerce")
    o["ov"] = pd.to_numeric(o.over_close.where(o.over_close.notna(), o.over), errors="coerce")
    o["un"] = pd.to_numeric(o.under_close.where(o.under_close.notna(), o.under), errors="coerce")
    bad_ml = o.h_ml.isna() | o.a_ml.isna() | (o.h_ml.abs() < 100) | (o.a_ml.abs() < 100)
    o.loc[bad_ml, ["h_ml", "a_ml"]] = np.nan
    o.loc[~o.tot.between(3.5, 9.5), "tot"] = np.nan
    o.loc[(o.ov.abs() < 100) | o.ov.isna(), "ov"] = np.nan
    o.loc[(o.un.abs() < 100) | o.un.isna(), "un"] = np.nan
    # ESPN mixes 3-way REGULATION (60-minute) moneylines into the NHL odds list for 2019-20 .. 2023-24:
    # Bet365, DraftKings, Unibet, Titanbets, Holland Casino, Betfair and others often quote both sides as
    # plus-money or near pick'em prices whose implied probabilities sum to < 1 (the draw is the third outcome).
    # A 2-way moneyline (incl. OT/shootout) always has implied probabilities summing to > 1.
    imp_sum = am_to_imp(o.h_ml.values) + am_to_imp(o.a_ml.values)
    o["three_way"] = o.h_ml.notna() & (imp_sum < 1.0)
    o.loc[o.three_way, ["h_ml", "a_ml"]] = np.nan
    # totals quoted alongside a 3-way moneyline are regulation totals; totals with no moneyline are kept only
    # when the same provider quotes a 2-way moneyline elsewhere is unknown -> drop them as well.
    o.loc[o.three_way | o.h_ml.isna(), ["tot", "ov", "un"]] = np.nan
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
            same = gt[gt.tot == r["close_total"]]
            src = same if len(same) else gt
            r["over_odds"] = float(dec_to_am(np.median(src.o_dec.dropna()))) if src.o_dec.notna().any() else np.nan
            r["under_odds"] = float(dec_to_am(np.median(src.u_dec.dropna()))) if src.u_dec.notna().any() else np.nan
        recs.append(r)
    return pd.DataFrame(recs), o


def load_sbr():
    f = pd.read_csv(CACHE / "fda_nhl.csv", low_memory=False)
    f = f[(f.sport == "nhl") & (f.game_type == "regular") & (f.season >= 2018)]
    h = f[f.home_away == "H"][["game_id", "team", "opponent", "moneyline", "total_line", "score_for", "score_against"]]
    a = f[f.home_away == "A"][["game_id", "moneyline"]]
    s = h.merge(a, on="game_id", suffixes=("_h", "_a"))
    s = s.rename(columns={"game_id": "gid", "moneyline_h": "sbr_home_ml", "moneyline_a": "sbr_away_ml",
                          "total_line": "sbr_total"})
    return s


# ---------------------------------------------------------------- game table
def build_games():
    N = pd.read_parquet(CACHE / "nhl_games.parquet")
    mp = pd.read_csv(CACHE / "espn_nhl_map.csv", dtype={"eid": str})
    mp = mp.rename(columns={"eid": "event_id"})
    N = N.merge(mp, on="gid", how="left")
    odds, raw = load_espn_odds()
    N = N.merge(odds, on="event_id", how="left")
    sbr = load_sbr()
    N = N.merge(sbr[["gid", "sbr_home_ml", "sbr_away_ml", "sbr_total", "score_for", "score_against"]], on="gid", how="left")
    N["odds_source"] = np.where(N.home_ml.notna(), "espn", np.where(N.sbr_home_ml.notna(), "sbr", "none"))
    N["home_ml"] = N.home_ml.where(N.home_ml.notna(), N.sbr_home_ml)
    N["away_ml"] = N.away_ml.where(N.away_ml.notna(), N.sbr_away_ml)
    N["total_source"] = np.where(N.close_total.notna(), "espn", np.where(N.sbr_total.notna(), "sbr", "none"))
    N["close_total"] = N.close_total.where(N.close_total.notna(), N.sbr_total)
    N["home_win"] = (N.home_goals > N.away_goals).astype(float)
    N["total_goals"] = N.home_goals + N.away_goals
    N["p_home_close"] = power_devig(am_to_imp(N.home_ml.values), am_to_imp(N.away_ml.values))
    N["start_utc"] = pd.to_datetime(N.start_utc, utc=True)
    N = N.sort_values(["gd", "start_utc", "gid"]).reset_index(drop=True)
    return N, raw


# ---------------------------------------------------------------- causal features
GOALIE_PRIOR_SHOTS = 300.0
TEAM_PRIOR_G = 10.0


def build_features(df):
    df = df.sort_values(["gd", "start_utc", "gid"]).reset_index(drop=True)
    # league rates by season for shrinkage targets
    lg = {}
    for s, d in df.groupby("season"):
        shots = np.nansum(d.h_sa) + np.nansum(d.a_sa)
        goals = np.nansum(d.h_ga) + np.nansum(d.a_ga)
        lg[int(s)] = dict(sv=1 - goals / shots if shots else 0.905,
                          gf=np.nanmean(np.r_[d.h_gf, d.a_gf]), sf=np.nanmean(np.r_[d.h_sf, d.a_sf]),
                          xgf=np.nanmean(np.r_[d.h_xgf, d.a_xgf]))

    team_hist = {}     # team -> list of dicts (chronological, all seasons)
    team_dates = {}    # team -> list of (date, was_home, location_team)
    goalie_hist = {}   # goalie -> list of (season, shots, saves)
    team_starts = {}   # (team, season) -> {goalie: starts}
    feats = {}

    def team_feats(team, season, gd, is_home):
        hist = team_hist.get(team, [])
        std = [x for x in hist if x["season"] == season]
        prv = [x for x in hist if x["season"] == season - 1]
        L = lg.get(season - 1, lg[season])

        def agg(rows, key):
            return float(np.nansum([x[key] for x in rows])) if rows else 0.0

        def shrunk_pg(key, rows_std, rows_prv, prior_val):
            base = agg(key=key, rows=rows_prv) / len(rows_prv) if rows_prv else prior_val
            return (agg(rows_std, key) + TEAM_PRIOR_G * base) / (len(rows_std) + TEAM_PRIOR_G)

        f = {}
        for key in ["gf", "ga", "sf", "sa", "xgf", "xga", "cf", "ca"]:
            pv = L["gf"] if key in ("gf", "ga", "xgf", "xga") else (L["sf"] if key in ("sf", "sa") else 55.0)
            f[key + "_std"] = shrunk_pg(key, std, prv, pv)
        for w in (10, 20):
            last = hist[-w:]
            for key in ["gf", "ga", "sf", "sa", "xgf", "xga"]:
                f[f"{key}_{w}"] = agg(last, key) / len(last) if last else np.nan

        def pdo(rows):
            sf, sa = agg(rows, "sf5"), agg(rows, "sa5")
            if sf <= 0 or sa <= 0:
                return np.nan
            return agg(rows, "gf5") / sf + 1 - agg(rows, "ga5") / sa

        def pdo_all(rows):
            sf, sa = agg(rows, "sf"), agg(rows, "sa")
            if sf <= 0 or sa <= 0:
                return np.nan
            return agg(rows, "gf") / sf + 1 - agg(rows, "ga") / sa
        f["pdo_10"] = pdo(hist[-10:])
        f["pdo_20"] = pdo(hist[-20:])
        f["pdo_std"] = pdo(std) if len(std) >= 5 else pdo(hist[-20:])
        f["pdo_all_10"] = pdo_all(hist[-10:])
        f["sh_pct_20"] = agg(hist[-20:], "gf5") / agg(hist[-20:], "sf5") if agg(hist[-20:], "sf5") > 0 else np.nan
        f["sv_pct_20"] = 1 - agg(hist[-20:], "ga5") / agg(hist[-20:], "sa5") if agg(hist[-20:], "sa5") > 0 else np.nan
        # finishing / goaltending luck vs xG, last 20
        x20f, x20a = agg(hist[-20:], "xgf"), agg(hist[-20:], "xga")
        f["gf_minus_xgf_20"] = (agg(hist[-20:], "gf") - x20f) / len(hist[-20:]) if hist else np.nan
        f["ga_minus_xga_20"] = (agg(hist[-20:], "ga") - x20a) / len(hist[-20:]) if hist else np.nan
        f["xgf_share_20"] = x20f / (x20f + x20a) if (x20f + x20a) > 0 else np.nan
        f["games_std"] = float(len(std))
        # schedule
        dts = team_dates.get(team, [])
        if dts and dts[-1][3] == season:
            last_date, last_home, last_loc = dts[-1][0], dts[-1][1], dts[-1][2]
            rest = (gd - last_date).days - 1
        else:
            last_home, last_loc, rest = None, team, np.nan
        f["rest"] = float(min(rest, 6)) if np.isfinite(rest) else np.nan
        f["b2b"] = float(rest == 0) if np.isfinite(rest) else 0.0
        f["b2b_road"] = float(rest == 0 and (not is_home) and (last_home is False)) if np.isfinite(rest) else 0.0
        f["three_in_four"] = float(sum(1 for d in dts if 0 < (gd - d[0]).days <= 3 and d[3] == season) >= 2)
        cur_loc = team if is_home else None  # filled by caller for away via opponent
        f["_last_loc"] = last_loc
        f["games_last7"] = float(sum(1 for d in dts if 0 < (gd - d[0]).days <= 7 and d[3] == season))
        return f

    def goalie_feats(gid_goalie, team, season, gd):
        hist = goalie_hist.get(goalie, []) if (goalie := gid_goalie) is not None else []
        L = lg.get(season - 1, lg[season])["sv"]
        prv = [x for x in hist if x[0] == season - 1]
        base = (sum(x[2] for x in prv) + 200 * L) / (sum(x[1] for x in prv) + 200) if prv else L
        std = [x for x in hist if x[0] == season]
        sh, sv = sum(x[1] for x in std), sum(x[2] for x in std)
        sv_std = (sv + GOALIE_PRIOR_SHOTS * base) / (sh + GOALIE_PRIOR_SHOTS)
        last10 = hist[-10:]
        sv10 = (sum(x[2] for x in last10) + GOALIE_PRIOR_SHOTS * base) / (sum(x[1] for x in last10) + GOALIE_PRIOR_SHOTS)
        # starter status from prior starts
        cur = team_starts.get((team, season), {})
        n_team = sum(cur.values())
        if n_team >= 5:
            counts = cur
        else:
            prev = team_starts.get((team, season - 1), {})
            counts = {k: cur.get(k, 0) + 0.5 * prev.get(k, 0) for k in set(cur) | set(prev)}
        mine = counts.get(goalie, 0)
        best = max(counts.values()) if counts else 0
        share = mine / sum(counts.values()) if counts and sum(counts.values()) > 0 else np.nan
        backup = float(best > 0 and mine < best and (share if np.isfinite(share) else 0) < 0.40)
        if best == 0:
            backup = np.nan
        rest = (gd - hist[-1][3]).days if hist else np.nan
        return dict(g_sv_std=sv_std, g_sv_10=sv10, g_prev_sv=base, g_starts_std=float(len(std)),
                    g_start_share=share, g_backup=backup,
                    g_rest=float(min(rest, 14)) if np.isfinite(rest) else np.nan)

    for gd, day in df.groupby("gd", sort=True):
        for r in day.itertuples():
            f = {}
            season = int(r.season)
            tf = {}
            for side, team, opp, is_home, goalie in [("h", r.home, r.away, True, r.h_starter),
                                                     ("a", r.away, r.home, False, r.a_starter)]:
                t = team_feats(team, season, gd, is_home)
                last_loc = t.pop("_last_loc")
                cur_loc = r.home  # game location is the home team's arena (neutral sites rare)
                t["travel_km"] = haversine_km(ARENA[last_loc], ARENA[cur_loc]) if last_loc in ARENA and cur_loc in ARENA else np.nan
                tf[side] = t
                goalie = None if pd.isna(goalie) else int(goalie)
                for k, v in t.items():
                    f[f"{side}_{k}"] = v
                for k, v in goalie_feats(goalie, team, season, gd).items():
                    f[f"{side}_{k}"] = v
            feats[r.gid] = f
        # update after snapshotting the whole date
        for r in day.itertuples():
            season = int(r.season)
            for side, team, is_home in [("h", r.home, True), ("a", r.away, False)]:
                o = "a" if side == "h" else "h"
                rec = dict(season=season)
                for k in ["gf", "ga", "sf", "sa", "xgf", "xga", "cf", "ca"]:
                    rec[k] = getattr(r, f"{side}_{k}")
                rec["gf5"] = getattr(r, f"{side}_gf_5v5")
                rec["ga5"] = getattr(r, f"{side}_ga_5v5")
                rec["sf5"] = getattr(r, f"{side}_sf_5v5")
                rec["sa5"] = getattr(r, f"{side}_sa_5v5")
                team_hist.setdefault(team, []).append(rec)
                team_dates.setdefault(team, []).append((gd, is_home, r.home, season))
                gl = getattr(r, f"{side}_goalies")
                if isinstance(gl, str):
                    for pid, sa, sv, toi in json.loads(gl):
                        if sa and sa > 0:
                            goalie_hist.setdefault(int(pid), []).append((season, float(sa), float(sv), gd))
                st = getattr(r, f"{side}_starter")
                if not pd.isna(st):
                    d = team_starts.setdefault((team, season), {})
                    d[int(st)] = d.get(int(st), 0) + 1
    F = pd.DataFrame.from_dict(feats, orient="index")
    F.index.name = "gid"
    return df.merge(F.reset_index(), on="gid", how="left")


# ---------------------------------------------------------------- models
def design(g, kind):
    X = pd.DataFrame(index=g.index)
    team_cols = ["gf_std", "ga_std", "sf_std", "sa_std", "xgf_std", "xga_std", "cf_std", "ca_std",
                 "gf_10", "ga_10", "xgf_10", "xga_10", "gf_20", "ga_20", "xgf_20", "xga_20",
                 "pdo_10", "pdo_20", "pdo_std", "pdo_all_10", "sh_pct_20", "sv_pct_20",
                 "gf_minus_xgf_20", "ga_minus_xga_20", "xgf_share_20"]
    goalie_cols = ["g_sv_std", "g_sv_10", "g_prev_sv", "g_starts_std", "g_start_share", "g_backup", "g_rest"]
    sched_cols = ["rest", "b2b", "b2b_road", "three_in_four", "travel_km", "games_last7"]
    if kind == "ml":
        for c in team_cols + goalie_cols + sched_cols:
            X[c + "_diff"] = g["h_" + c] - g["a_" + c]
        X["h_b2b"] = g.h_b2b
        X["a_b2b"] = g.a_b2b
        X["h_backup"] = g.h_g_backup
        X["a_backup"] = g.a_g_backup
    else:
        for c in team_cols + goalie_cols + sched_cols:
            X[c + "_sum"] = g["h_" + c] + g["a_" + c]
            X[c + "_diff"] = g["h_" + c] - g["a_" + c]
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
             lambda_l2=5.0, verbosity=-1, num_threads=1, seed=109, deterministic=True)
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
    y_tot = g.total_goals.values
    y_tres = (g.total_goals - g.close_total).values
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
    y = oos.total_goals.values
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


def settle_total(bet_over, total_goals, line, over_odds, under_odds, fallback=110.0):
    diff = total_goals - line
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
        win, push, prof, price = settle_total(edge > 0, oos.total_goals.values, oos.close_total.values,
                                              oos.over_odds.values, oos.under_odds.values)
        b = bet
        dec = int((~push[b]).sum())
        st = dict(threshold_runs=th, n_bets=int(b.sum()), pushes=int(push[b].sum()), over_bets=int((edge[b] > 0).sum()),
                  win_rate=float((win[b] & ~push[b]).sum() / max(dec, 1)), roi=float(prof[b].mean()), units=float(prof[b].sum()),
                  mean_price=float(np.mean(price[b])))
        pb, db = prof[b], dates[b]
        st["roi_ci95"] = ci(cluster_boot(db, lambda ii: pb[ii].mean()))
        # same bets at flat -110
        _, _, prof110, _ = settle_total(edge > 0, oos.total_goals.values, oos.close_total.values,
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
    win, push, prof, price = settle_total(bo, oos.total_goals.values, oos.close_total.values, oos.over_odds.values, oos.under_odds.values)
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
    """Standalone signals scored on OOS seasons and, for stability, on every season with odds."""
    oos = g[g.season.isin(OOS_SEASONS)].reset_index(drop=True)
    allt = g[g.season.isin(SEASONS)].reset_index(drop=True)
    out = {}

    def both(fn):
        return dict(oos=fn(oos), all_2018_2026=fn(allt))

    # road B2B fade: away team on a road-road back-to-back -> bet home; home team on a B2B after a road game -> bet away
    def f_road_b2b(x):
        a_rr = x.a_b2b_road.values == 1
        # home team B2B whose previous game was on the road: home B2B and home travel previous? approximate with home b2b
        h_b = x.h_b2b.values == 1
        m = a_rr ^ h_b
        return ml_side_eval(x, m, bet_home=a_rr)
    out["road_b2b_fade__ml"] = both(f_road_b2b)

    def f_any_b2b(x):
        a_b, h_b = x.a_b2b.values == 1, x.h_b2b.values == 1
        m = a_b ^ h_b
        return ml_side_eval(x, m, bet_home=a_b)
    out["any_b2b_fade__ml"] = both(f_any_b2b)

    def f_road_b2b_backup(x):
        a = (x.a_b2b_road.values == 1) & (x.a_g_backup.values == 1) & ~(x.h_g_backup.values == 1)
        h = (x.h_b2b.values == 1) & (x.h_g_backup.values == 1) & ~(x.a_g_backup.values == 1) & ~(x.a_b2b_road.values == 1)
        m = a | h
        return ml_side_eval(x, m, bet_home=a)
    out["backup_goalie_road_b2b_fade__ml"] = both(f_road_b2b_backup)

    def f_backup(x):
        a, h = x.a_g_backup.values == 1, x.h_g_backup.values == 1
        m = a ^ h
        return ml_side_eval(x, m, bet_home=a)
    out["backup_goalie_fade__ml"] = both(f_backup)

    def f_backup_over(x):
        m = (x.a_g_backup.values == 1) | (x.h_g_backup.values == 1)
        return tot_side_eval(x, m, True)
    out["backup_goalie_any__over"] = both(f_backup_over)

    for col in ["pdo_10", "pdo_20", "pdo_std"]:
        def f_hi(x, col=col):
            a, h = x["a_" + col].values > 1.03, x["h_" + col].values > 1.03
            m = a ^ h
            return ml_side_eval(x, m, bet_home=a)

        def f_lo(x, col=col):
            a, h = x["a_" + col].values < 0.97, x["h_" + col].values < 0.97
            m = a ^ h
            return ml_side_eval(x, m, bet_home=~a)
        out[f"high_{col}_fade__ml"] = both(f_hi)
        out[f"low_{col}_back__ml"] = both(f_lo)

    def f_rest(x):
        d = x.h_rest.values - x.a_rest.values
        m = np.abs(d) >= 2
        return ml_side_eval(x, m, bet_home=d > 0)
    out["rest_advantage_ge2__ml_bet_rester"] = both(f_rest)

    def f_3in4(x):
        a, h = x.a_three_in_four.values == 1, x.h_three_in_four.values == 1
        m = a ^ h
        return ml_side_eval(x, m, bet_home=a)
    out["three_in_four_fade__ml"] = both(f_3in4)

    def f_goalie_sv(x):
        d = x.h_g_sv_std.values - x.a_g_sv_std.values
        m = np.abs(d) >= 0.010
        return ml_side_eval(x, m, bet_home=d > 0)
    out["goalie_sv_diff_ge_010__ml_bet_better_goalie"] = both(f_goalie_sv)

    # totals: both teams high PDO -> under (luck regresses); both low -> over
    def f_pdo_under(x):
        m = (x.h_pdo_10.values > 1.02) & (x.a_pdo_10.values > 1.02)
        return tot_side_eval(x, m, False)
    out["both_high_pdo10__under"] = both(f_pdo_under)

    def f_pdo_over(x):
        m = (x.h_pdo_10.values < 0.98) & (x.a_pdo_10.values < 0.98)
        return tot_side_eval(x, m, True)
    out["both_low_pdo10__over"] = both(f_pdo_over)

    def f_b2b_under(x):
        m = (x.h_b2b.values == 1) | (x.a_b2b.values == 1)
        return tot_side_eval(x, m, False)
    out["any_b2b__under"] = both(f_b2b_under)
    return out


def main():
    g, raw = build_games()
    g = build_features(g)
    g = g[g.season.isin(SEASONS)].reset_index(drop=True)
    Xm, Xt = design(g, "ml"), design(g, "tot")
    g, chosen = walk_forward(g, Xm, Xt)
    g["ml_fund_avg"] = (g.ml_fund_logit + g.ml_fund_lgb) / 2
    g["ml_resid_avg"] = (g.ml_resid_logit + g.ml_resid_lgb) / 2
    g["tot_fund_avg"] = (g.tot_fund_ridge + g.tot_fund_lgb) / 2
    for k in ["ridge", "lgb"]:
        g[f"tot_resid_{k}_pred"] = g.close_total + g[f"tot_resid_{k}"]
    g["tot_resid_avg_pred"] = g.close_total + (g.tot_resid_ridge + g.tot_resid_lgb) / 2
    oos = g[g.season.isin(OOS_SEASONS)].reset_index(drop=True)
    results = {"chosen_hyperparams": chosen}
    # data summary
    cov = []
    for s, d in g.groupby("season"):
        cov.append(dict(season=int(s), games=int(len(d)), ml_odds=int(d.home_ml.notna().sum()),
                        totals=int(d.close_total.notna().sum()), espn_ml=int((d.odds_source == "espn").sum()),
                        sbr_ml=int((d.odds_source == "sbr").sum()),
                        starters=int(d.h_starter.notna().sum()),
                        median_books_ml=float(d.n_books_ml.median()) if d.n_books_ml.notna().any() else None,
                        used_close_field_share=float(d.used_close_field.fillna(False).mean()),
                        median_overround=float(d.ml_overround.median()) if d.ml_overround.notna().any() else None))
    results["coverage"] = cov
    results["n_games"] = int(len(g))
    results["n_oos_games"] = int(len(oos))
    results["n_oos_ml"] = int(oos.p_home_close.notna().sum())
    results["n_oos_tot"] = int(oos.close_total.notna().sum())
    results["date_range"] = [str(g.gd.min().date()), str(g.gd.max().date())]
    # SBR vs ESPN cross-check
    xc = g[g.sbr_home_ml.notna() & g.home_ml.notna() & (g.odds_source == "espn")].copy()
    xc["p_sbr"] = power_devig(am_to_imp(xc.sbr_home_ml.values), am_to_imp(xc.sbr_away_ml.values))
    xres = {}
    for s, d in xc.groupby("season"):
        dd = d[d.p_sbr.notna() & d.p_home_close.notna()]
        xres[int(s)] = dict(n=int(len(dd)), corr=float(np.corrcoef(dd.p_home_close, dd.p_sbr)[0, 1]),
                            mean_abs_diff=float(np.mean(np.abs(dd.p_home_close - dd.p_sbr))),
                            logloss_espn=logloss(dd.home_win.values, dd.p_home_close.values),
                            logloss_sbr=logloss(dd.home_win.values, dd.p_sbr.values),
                            total_agree=float((dd.close_total == dd.sbr_total).mean()),
                            favorite_agree=float(((dd.p_home_close > 0.5) == (dd.p_sbr > 0.5)).mean()))
    results["espn_vs_sbr"] = xres
    # SBR orientation check: home rows scores
    sc = g[g.score_for.notna()]
    results["sbr_score_mismatch"] = int(((sc.score_for != sc.home_goals) | (sc.score_against != sc.away_goals)).sum())
    results["sbr_score_checked"] = int(len(sc))
    mk = g[g.p_home_close.notna()]
    results["market_calibration"] = dict(mean_p_home=float(mk.p_home_close.mean()), home_win_rate=float(mk.home_win.mean()),
                                         logloss=logloss(mk.home_win.values, mk.p_home_close.values))

    results["ml_accuracy"], results["ml_betting"] = {}, {}
    for name in ["ml_fund_logit", "ml_fund_lgb", "ml_fund_avg", "ml_resid_logit", "ml_resid_lgb", "ml_resid_avg"]:
        results["ml_accuracy"][name] = ml_accuracy(oos, oos[name].values)
        results["ml_betting"][name] = ml_bets(oos, oos[name].values)
    results["tot_accuracy"], results["tot_betting"] = {}, {}
    for name in ["tot_fund_ridge", "tot_fund_lgb", "tot_fund_avg", "tot_resid_ridge_pred", "tot_resid_lgb_pred", "tot_resid_avg_pred"]:
        results["tot_accuracy"][name] = tot_accuracy(oos, oos[name].values)
        results["tot_betting"][name] = tot_bets(oos, oos[name].values)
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
    _, _, po, _ = settle_total(np.ones(len(ot), bool), ot.total_goals.values, ot.close_total.values, ot.over_odds.values, ot.under_odds.values)
    _, _, pu, _ = settle_total(np.zeros(len(ot), bool), ot.total_goals.values, ot.close_total.values, ot.over_odds.values, ot.under_odds.values)
    results["baselines"]["always_over_roi"] = float(po.mean())
    results["baselines"]["always_under_roi"] = float(pu.mean())
    results["baselines"]["total_push_rate"] = float((ot.total_goals == ot.close_total).mean())
    results["baselines"]["share_tot_price_missing_fallback_-110"] = float((ot.over_odds.isna() | ot.under_odds.isna()).mean())
    results["subsignals"] = subsignals(g)
    results["feature_sanity"] = dict(
        share_home_b2b=float(oos.h_b2b.mean()), share_away_b2b=float(oos.a_b2b.mean()),
        share_away_b2b_road=float(oos.a_b2b_road.mean()),
        share_home_backup=float(np.nanmean(oos.h_g_backup)), share_away_backup=float(np.nanmean(oos.a_g_backup)),
        share_away_road_b2b_backup=float(((oos.a_b2b_road == 1) & (oos.a_g_backup == 1)).mean()),
        mean_pdo_10=float(np.nanmean(oos.h_pdo_10)), sd_pdo_10=float(np.nanstd(oos.h_pdo_10)),
        share_pdo10_gt_103=float(np.nanmean(oos.h_pdo_10 > 1.03)), share_pdo10_lt_097=float(np.nanmean(oos.h_pdo_10 < 0.97)),
        goalie_sv_std_sd=float(np.nanstd(oos.h_g_sv_std)),
    )
    # backup goalie sanity: do backups have worse save% and do teams win less with backups?
    rows = []
    for side in ["h", "a"]:
        rows.append(pd.DataFrame(dict(backup=oos[f"{side}_g_backup"], win=(oos.home_win if side == "h" else 1 - oos.home_win),
                                      p=(oos.p_home_close if side == "h" else 1 - oos.p_home_close))))
    bs = pd.concat(rows)
    results["backup_sanity"] = {str(k): dict(n=int(len(d)), win_rate=float(d.win.mean()), market_p=float(d.p.mean()))
                                for k, d in bs.groupby("backup")}
    oos.to_parquet(CACHE / "oos_predictions.parquet")
    g.to_parquet(CACHE / "all_predictions.parquet")
    with open(CACHE / "results.json", "w") as f:
        json.dump(results, f, indent=1, default=float)
    print("done", len(oos))


if __name__ == "__main__":
    main()
