#!/usr/bin/env python3
"""UFC fighter-Elo, age-cliff, reach and strike-differential model vs closing moneylines (2013-2026).

Offline falsification. $0 live capital, $0 BigQuery, $0 paid APIs.
Inputs (cached under data/spl111/, gitignored):
  - nlbair_wide.csv : github.com/nlbair/ufc-data data/ufc_all_fights_wide.csv (ufcstats results and
    fight stats, BestFightOdds opening line and closing range across books), 2013-02-16..2026-10-10.
  - shortlikeafox_ultimate_ufc_dataset_main_ufc-master.csv : ufc-master.csv mirror (cross-check of odds).
  - rfordatascience_..._ufc_fights.csv : TidyTuesday 2026-07-07 ufc_fights (ufcstats), used only for
    pre-2013-02-16 Elo / record warm-up.
Outputs: data/spl111/results.json and printed tables.
"""
import json, os, re, unicodedata, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.special import expit, logit

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "spl111")
SEED = 111
NBOOT = 2000
OOS_START = 2021


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub("[^a-z]", "", s)


def implied(o):
    o = np.asarray(o, float)
    return np.where(o < 0, -o / (-o + 100.0), 100.0 / (o + 100.0))


def dec(o):
    o = np.asarray(o, float)
    return np.where(o < 0, 1.0 + 100.0 / (-o), 1.0 + o / 100.0)


def dec_to_american(d):
    d = np.asarray(d, float)
    return np.where(d >= 2.0, (d - 1.0) * 100.0, -100.0 / (d - 1.0))


def power_devig(q1, q2):
    """Find k such that q1^k + q2^k = 1 (power method); returns p1."""
    q1 = np.asarray(q1, float); q2 = np.asarray(q2, float)
    out = np.empty(len(q1))
    for i in range(len(q1)):
        a, b = q1[i], q2[i]
        if not (np.isfinite(a) and np.isfinite(b)):
            out[i] = np.nan; continue
        if a + b <= 1.0:
            out[i] = a / (a + b); continue
        lo, hi = 1.0, 20.0
        for _ in range(80):
            k = 0.5 * (lo + hi)
            if a ** k + b ** k > 1.0:
                lo = k
            else:
                hi = k
        k = 0.5 * (lo + hi)
        p1, p2 = a ** k, b ** k
        out[i] = p1 / (p1 + p2)
    return out


# ----------------------------------------------------------------------------- data
def load():
    n = pd.read_csv(os.path.join(D, "nlbair_wide.csv"), low_memory=False)
    n["date"] = pd.to_datetime(n.event_date)
    keep = ["fight_id", "date", "event_name", "bout_division", "method", "finish_type", "result_f1", "result_f2",
            "winner", "is_finish", "f1_name", "f1_id", "f1_age", "f1_height_cm", "f1_reach_cm", "f1_stance",
            "f2_name", "f2_id", "f2_age", "f2_height_cm", "f2_reach_cm", "f2_stance", "has_odds",
            "f1_open", "f1_close_low", "f1_close_high", "f2_open", "f2_close_low", "f2_close_high",
            "fight_duration_sec"]
    for s in ("f1", "f2"):
        for c in ("tot_sig_str_landed", "tot_td_landed", "tot_td_att", "tot_sub_att", "tot_kd"):
            keep.append(f"{s}_{c}")
    n = n[keep].copy()
    return n


def odds_audit(n):
    a = {}
    m = pd.read_csv(os.path.join(D, "shortlikeafox_ultimate_ufc_dataset_main_ufc-master.csv"))
    m["date"] = pd.to_datetime(m.date)
    n = n.copy()
    n["pair"] = [tuple(sorted([norm(x), norm(y)])) for x, y in zip(n.f1_name, n.f2_name)]
    n["k1"] = n.f1_name.map(norm)
    m["pair"] = [tuple(sorted([norm(x), norm(y)])) for x, y in zip(m.R_fighter, m.B_fighter)]
    m["kr"] = m.R_fighter.map(norm)
    mm = m.merge(n, on="pair", suffixes=("_m", "_n"))
    mm = mm[(mm.date_m - mm.date_n).abs() <= pd.Timedelta(days=2)].drop_duplicates("pair")
    red_f1 = (mm.kr == mm.k1).values
    ri = implied(mm.R_odds)
    res = {}
    for c in ("open", "close_low", "close_high"):
        ro = np.where(red_f1, mm["f1_" + c], mm["f2_" + c])
        res[c] = float(np.nanmean(np.abs(ri - implied(ro))))
    mid1 = (implied(mm.f1_close_low) + implied(mm.f1_close_high)) / 2
    mid2 = (implied(mm.f2_close_low) + implied(mm.f2_close_high)) / 2
    res["close_mid"] = float(np.nanmean(np.abs(ri - np.where(red_f1, mid1, mid2))))
    a["master_rows"] = int(len(m)); a["master_matched"] = int(len(mm))
    a["mean_abs_implied_diff_master_R_vs_nlbair"] = res
    # winner agreement
    w_master_red = mm.Winner.eq("Red").values
    w_n_f1 = mm.winner.eq(1).values
    both = mm.Winner.isin(["Red", "Blue"]).values & mm.winner.isin([1, 2]).values
    agree = np.where(red_f1, w_master_red == w_n_f1, w_master_red != w_n_f1)
    a["winner_agreement_master_vs_nlbair"] = float(agree[both].mean()); a["winner_compared"] = int(both.sum())
    s_mid = mid1 + mid2
    a["close_mid_implied_sum_median"] = float(np.nanmedian(s_mid)); a["close_mid_implied_sum_share_lt1"] = float(np.nanmean(s_mid < 1))
    s_hi = implied(n.f1_close_high) + implied(n.f2_close_high)
    a["close_high_implied_sum_median"] = float(np.nanmedian(s_hi)); a["close_high_implied_sum_share_lt1"] = float(np.nanmean(s_hi < 1))
    s_lo = implied(n.f1_close_low) + implied(n.f2_close_low)
    a["close_low_implied_sum_median"] = float(np.nanmedian(s_lo))
    return a


# ----------------------------------------------------------------------------- causal features
class FS:
    __slots__ = ("elo", "fel", "n", "w", "l", "streak", "last", "sec", "sl", "sa", "tdl", "tda", "tdfl", "tdfa",
                 "sub", "kd", "fin_w", "ko_w", "name")

    def __init__(self, name=""):
        self.elo = 1500.0; self.fel = 1500.0; self.n = 0; self.w = 0; self.l = 0; self.streak = 0
        self.last = None; self.sec = 0.0; self.sl = 0.0; self.sa = 0.0
        self.tdl = 0.0; self.tda = 0.0; self.tdfl = 0.0; self.tdfa = 0.0
        self.sub = 0.0; self.kd = 0.0; self.fin_w = 0; self.ko_w = 0; self.name = name


def build_features(n):
    t = pd.read_csv(os.path.join(D, "rfordatascience_tidytuesday_main_data_2026_2026-07-07_ufc_fights.csv"))
    t["date"] = pd.to_datetime(t.date)
    pre = t[t.date < pd.Timestamp("2013-02-16")].copy()
    state = {}
    name2key = {}
    # warm-up on pre-2013 fights keyed by normalized name
    pre = pre.sort_values("date")
    for d, g in pre.groupby("date"):
        ups = []
        for _, r in g.iterrows():
            k1, k2 = "n:" + norm(r.f1_name), "n:" + norm(r.f2_name)
            s1 = state.setdefault(k1, FS(r.f1_name)); s2 = state.setdefault(k2, FS(r.f2_name))
            res = None
            if r.f1_result == "W": res = 1.0
            elif r.f1_result == "L": res = 0.0
            elif r.f1_result == "D": res = 0.5
            ups.append((k1, k2, res, str(r.method), d))
        for k1, k2, res, meth, d in ups:
            apply_result(state, k1, k2, res, meth, d, stats=None)
    # map warm-up names to nlbair ids
    idname = {}
    for _, r in n.iterrows():
        idname[r.f1_id] = r.f1_name; idname[r.f2_id] = r.f2_name
    for fid, nm in idname.items():
        k = "n:" + norm(nm)
        if k in state and norm(nm) != "brunosilva":
            state[fid] = state[k]
    n = n.sort_values(["date", "fight_id"]).reset_index(drop=True)
    rows = []
    for d, g in n.groupby("date", sort=True):
        ups = []
        for idx, r in g.iterrows():
            s1 = state.setdefault(r.f1_id, FS(r.f1_name)); s2 = state.setdefault(r.f2_id, FS(r.f2_name))
            rows.append(snapshot(r, s1, s2, d))
            res = None
            if r.result_f1 == "W": res = 1.0
            elif r.result_f1 == "L": res = 0.0
            elif r.result_f1 == "D": res = 0.5
            stats = dict(sec=r.fight_duration_sec,
                         s1_sl=r.f1_tot_sig_str_landed, s2_sl=r.f2_tot_sig_str_landed,
                         s1_tdl=r.f1_tot_td_landed, s1_tda=r.f1_tot_td_att,
                         s2_tdl=r.f2_tot_td_landed, s2_tda=r.f2_tot_td_att,
                         s1_sub=r.f1_tot_sub_att, s2_sub=r.f2_tot_sub_att,
                         s1_kd=r.f1_tot_kd, s2_kd=r.f2_tot_kd)
            ups.append((r.f1_id, r.f2_id, res, str(r.finish_type), d, stats))
        for k1, k2, res, meth, d, stats in ups:
            apply_result(state, k1, k2, res, meth, d, stats)
    f = pd.DataFrame(rows)
    return n.merge(f, on="fight_id", how="left")


def apply_result(state, k1, k2, res, meth, d, stats):
    s1 = state[k1]; s2 = state[k2]
    finish = meth.lower() in ("ko_tko", "submission", "ko/tko") or "ko" in meth.lower() or "submission" in meth.lower()
    ko = "ko" in meth.lower()
    if res is not None:
        e1 = 1.0 / (1.0 + 10 ** ((s2.elo - s1.elo) / 400.0))
        e2 = 1.0 / (1.0 + 10 ** ((s2.fel - s1.fel) / 400.0))
        K = 32.0
        s1.elo, s2.elo = s1.elo + K * (res - e1), s2.elo + K * ((1 - res) - (1 - e1))
        Kf = 40.0 if (finish and res != 0.5) else 24.0
        s1.fel, s2.fel = s1.fel + Kf * (res - e2), s2.fel + Kf * ((1 - res) - (1 - e2))
        for s, rr in ((s1, res), (s2, 1 - res)):
            s.n += 1
            if rr == 1.0:
                s.w += 1; s.streak = s.streak + 1 if s.streak > 0 else 1
                if finish:
                    s.fin_w += 1
                    if ko: s.ko_w += 1
            elif rr == 0.0:
                s.l += 1; s.streak = s.streak - 1 if s.streak < 0 else -1
    for s in (s1, s2):
        s.last = d
    if stats is not None and np.isfinite(stats["sec"]) and stats["sec"] > 0:
        sec = float(stats["sec"])
        s1.sec += sec; s2.sec += sec
        s1.sl += nz(stats["s1_sl"]); s1.sa += nz(stats["s2_sl"])
        s2.sl += nz(stats["s2_sl"]); s2.sa += nz(stats["s1_sl"])
        s1.tdl += nz(stats["s1_tdl"]); s1.tda += nz(stats["s1_tda"]); s1.tdfl += nz(stats["s2_tdl"]); s1.tdfa += nz(stats["s2_tda"])
        s2.tdl += nz(stats["s2_tdl"]); s2.tda += nz(stats["s2_tda"]); s2.tdfl += nz(stats["s1_tdl"]); s2.tdfa += nz(stats["s1_tda"])
        s1.sub += nz(stats["s1_sub"]); s2.sub += nz(stats["s2_sub"])
        s1.kd += nz(stats["s1_kd"]); s2.kd += nz(stats["s2_kd"])


def nz(x):
    return float(x) if np.isfinite(x) else 0.0


def fstats(s):
    mins = s.sec / 60.0
    out = {}
    out["ssl"] = s.sl / mins if mins > 0 else np.nan
    out["ssa"] = s.sa / mins if mins > 0 else np.nan
    out["sd"] = (s.sl - s.sa) / mins if mins > 0 else np.nan
    out["tdacc"] = (s.tdl + 1.0) / (s.tda + 2.5) if mins > 0 else np.nan
    out["tddef"] = 1.0 - (s.tdfl + 1.0) / (s.tdfa + 2.5) if mins > 0 else np.nan
    out["td15"] = s.tdl / mins * 15 if mins > 0 else np.nan
    out["sub15"] = s.sub / mins * 15 if mins > 0 else np.nan
    out["kd15"] = s.kd / mins * 15 if mins > 0 else np.nan
    out["finrate"] = s.fin_w / s.w if s.w > 0 else np.nan
    out["korate"] = s.ko_w / s.w if s.w > 0 else np.nan
    out["has_stats"] = 1.0 if mins > 0 else 0.0
    return out


def snapshot(r, s1, s2, d):
    o = {"fight_id": r.fight_id}
    for tag, s in (("1", s1), ("2", s2)):
        o["elo" + tag] = s.elo; o["fel" + tag] = s.fel
        o["nf" + tag] = s.n; o["wr" + tag] = (s.w + 1.0) / (s.n + 2.0)
        o["streak" + tag] = s.streak
        o["layoff" + tag] = (d - s.last).days if s.last is not None else np.nan
        o["debut" + tag] = 1.0 if s.n == 0 else 0.0
        for k, v in fstats(s).items():
            o[k + tag] = v
    return o


def design(df):
    X = pd.DataFrame(index=df.index)
    X["elo_diff"] = (df.elo1 - df.elo2) / 100.0
    X["fel_diff"] = (df.fel1 - df.fel2) / 100.0
    X["exp_diff"] = np.log1p(df.nf1) - np.log1p(df.nf2)
    X["exp_min"] = np.minimum(np.log1p(df.nf1), np.log1p(df.nf2))
    X["wr_diff"] = df.wr1 - df.wr2
    X["streak_diff"] = df.streak1.clip(-4, 4) - df.streak2.clip(-4, 4)
    l1 = df.layoff1.fillna(365.0).clip(upper=1500); l2 = df.layoff2.fillna(365.0).clip(upper=1500)
    X["layoff_diff"] = (np.log1p(l1) - np.log1p(l2))
    X["long_layoff_diff"] = (df.layoff1 > 365).astype(float) - (df.layoff2 > 365).astype(float)
    X["debut_diff"] = df.debut1 - df.debut2
    a1, a2 = df.f1_age, df.f2_age
    X["age_diff"] = a1 - a2
    X["age_mean"] = (a1 + a2) / 2.0 - 31.0
    X["age_sq_diff"] = ((a1 - 30.0) ** 2 - (a2 - 30.0) ** 2) / 10.0
    X["age35_diff"] = (a1 >= 35).astype(float) - (a2 >= 35).astype(float)
    X["cliff_diff"] = ((a1 >= 35) & (a2 < 32)).astype(float) - ((a2 >= 35) & (a1 < 32)).astype(float)
    r1 = df.f1_reach_cm.fillna(df.f1_height_cm); r2 = df.f2_reach_cm.fillna(df.f2_height_cm)
    X["reach_diff"] = (r1 - r2).fillna(0.0) / 5.0
    X["height_diff"] = (df.f1_height_cm - df.f2_height_cm).fillna(0.0) / 5.0
    st1 = df.f1_stance.fillna(""); st2 = df.f2_stance.fillna("")
    X["southpaw_diff"] = ((st1 == "Southpaw") & (st2 == "Orthodox")).astype(float) - ((st2 == "Southpaw") & (st1 == "Orthodox")).astype(float)
    X["switch_diff"] = (st1 == "Switch").astype(float) - (st2 == "Switch").astype(float)
    for k in ("sd", "ssl", "ssa", "tdacc", "tddef", "td15", "sub15", "kd15", "finrate", "korate"):
        v1 = df[k + "1"]; v2 = df[k + "2"]
        mu = pd.concat([v1, v2]).mean()
        X[k + "_diff"] = v1.fillna(mu) - v2.fillna(mu)
    X["stats_missing_diff"] = (1 - df.has_stats1) - (1 - df.has_stats2)
    X["women"] = df.bout_division.astype(str).str.contains("women").astype(float)
    X["five_rounds"] = 0.0
    return X


# ----------------------------------------------------------------------------- models
def fit_logit(X, y, offset=None, lam=1.0):
    X = np.asarray(X, float); y = np.asarray(y, float)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    n, p = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    pen = np.r_[0.0, np.full(p, lam)]

    def f(w):
        z = off + Xb @ w
        ll = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * np.sum(pen * w * w)
        g = Xb.T @ (expit(z) - y) + pen * w
        return ll, g
    r = minimize(f, np.zeros(p + 1), jac=True, method="L-BFGS-B")
    return r.x


def pred_logit(w, X, offset=None):
    X = np.asarray(X, float)
    off = np.zeros(len(X)) if offset is None else np.asarray(offset, float)
    return expit(off + w[0] + X @ w[1:])


LGB_PAR = dict(objective="binary", learning_rate=0.03, num_leaves=7, min_data_in_leaf=60, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=1, seed=SEED,
               deterministic=True)


def walk_forward(df, X):
    feats = list(X.columns)
    anti = [c for c in feats if c not in ("exp_min", "age_mean", "women", "five_rounds")]
    preds = {k: np.full(len(df), np.nan) for k in ("fund_logit", "fund_lgb", "res_logit", "res_lgb")}
    years = sorted(y for y in df.year.unique() if y >= OOS_START)
    for Y in years:
        tr = (df.year < Y) & (df.year >= 2013) & df.decided & df.p_close.notna()
        te = (df.year == Y) & df.decided & df.p_close.notna()
        if te.sum() == 0: continue
        Xtr = X[tr].copy(); Xte = X[te].copy()
        mu = Xtr.mean(); sd = Xtr.std().replace(0, 1.0)
        Ztr = ((Xtr - mu) / sd).fillna(0.0); Zte = ((Xte - mu) / sd).fillna(0.0)
        ytr = df.loc[tr, "y"].values
        # symmetry augmentation: mirror every training fight
        Ztr_m = Ztr.copy(); Ztr_m[anti] = -Ztr_m[anti]
        Za = np.vstack([Ztr.values, Ztr_m.values]); ya = np.r_[ytr, 1 - ytr]
        pc = df.loc[tr, "p_close"].values
        offa = logit(np.clip(np.r_[pc, 1 - pc], 1e-4, 1 - 1e-4))
        Zte_m = Zte.copy(); Zte_m[anti] = -Zte_m[anti]
        off_te = logit(np.clip(df.loc[te, "p_close"].values, 1e-4, 1 - 1e-4))
        # fundamental logistic
        w = fit_logit(Za, ya, None, lam=len(ya) * 0.002)
        p = 0.5 * (pred_logit(w, Zte.values) + 1 - pred_logit(w, Zte_m.values))
        preds["fund_logit"][te.values] = p
        # residual logistic (offset)
        w = fit_logit(Za, ya, offa, lam=len(ya) * 0.002)
        p = 0.5 * (pred_logit(w, Zte.values, off_te) + 1 - pred_logit(w, Zte_m.values, -off_te))
        preds["res_logit"][te.values] = p
        # lightgbm fundamental
        ds = lgb.Dataset(Za, ya, feature_name=feats)
        b = lgb.train(LGB_PAR, ds, num_boost_round=300)
        p = 0.5 * (b.predict(Zte.values) + 1 - b.predict(Zte_m.values))
        preds["fund_lgb"][te.values] = p
        # lightgbm residual with market offset as init_score
        ds = lgb.Dataset(Za, ya, feature_name=feats, init_score=offa)
        b = lgb.train(LGB_PAR, ds, num_boost_round=300)
        raw = b.predict(Zte.values, raw_score=True) + off_te
        raw_m = b.predict(Zte_m.values, raw_score=True) - off_te
        p = 0.5 * (expit(raw) + 1 - expit(raw_m))
        preds["res_lgb"][te.values] = p
    for k, v in preds.items():
        df["p_" + k] = v
    df["p_fund_avg"] = df[["p_fund_logit", "p_fund_lgb"]].mean(axis=1)
    df["p_res_avg"] = df[["p_res_logit", "p_res_lgb"]].mean(axis=1)
    return df


# ----------------------------------------------------------------------------- scoring
def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def cluster_boot(clusters, fn, nboot=NBOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    uc, inv = np.unique(clusters, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(uc))]
    vals = []
    for _ in range(nboot):
        pick = rng.integers(0, len(uc), len(uc))
        ii = np.concatenate([idx_by[j] for j in pick])
        v = fn(ii)
        if v is not None and np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def bet_eval(p1, d1, d2, y, thr):
    """Flat 1u. Bet side if p*dec-1 > thr. If both, take larger EV. Returns arrays over bets."""
    ev1 = p1 * d1 - 1; ev2 = (1 - p1) * d2 - 1
    b1 = (ev1 > thr) & (ev1 >= ev2)
    b2 = (ev2 > thr) & (ev2 > ev1)
    prof = np.where(b1, np.where(y == 1, d1 - 1, -1.0), np.where(b2, np.where(y == 0, d2 - 1, -1.0), 0.0))
    bet = b1 | b2
    side_dog = np.where(b1, d1 > d2, np.where(b2, d2 > d1, False))
    return bet, prof, side_dog


def roi_ci(bet, prof, clusters):
    nb = bet.sum()
    if nb == 0:
        return dict(bets=0)
    roi = prof[bet].sum() / nb
    def fn(ii):
        b = bet[ii]
        return prof[ii][b].sum() / b.sum() if b.sum() > 0 else None
    lo, hi = cluster_boot(clusters, fn)
    return dict(bets=int(nb), roi=float(roi), lo=lo, hi=hi, units=float(prof[bet].sum()),
                win=float(np.mean(prof[bet] > 0)))


def main():
    n = load()
    audit = odds_audit(n)
    df = build_features(n)
    df["year"] = df.date.dt.year
    df["decided"] = df.winner.isin([1, 2]) & ~df.finish_type.isin(["overturned"])
    df["y"] = (df.winner == 1).astype(float)
    # prices
    for s in ("f1", "f2"):
        df[s + "_dec_mid"] = (dec(df[s + "_close_low"]) + dec(df[s + "_close_high"])) / 2
        df[s + "_dec_worst"] = dec(df[s + "_close_low"])
        df[s + "_dec_best"] = dec(df[s + "_close_high"])
    q1 = implied(dec_to_american(df.f1_dec_mid)); q2 = implied(dec_to_american(df.f2_dec_mid))
    df["vig_mid"] = q1 + q2
    df["p_close"] = power_devig(q1, q2)
    df.loc[~df.has_odds.astype(bool), "p_close"] = np.nan
    df["f1_amer_mid"] = dec_to_american(df.f1_dec_mid); df["f2_amer_mid"] = dec_to_american(df.f2_dec_mid)
    df["p_open"] = power_devig(implied(df.f1_open), implied(df.f2_open))
    df["cluster"] = df.event_name.astype(str) + "|" + df.date.astype(str)

    X = design(df)
    df = walk_forward(df, X)

    ev = df[df.decided & df.p_close.notna()].copy()
    oos = ev[ev.year >= OOS_START].copy()
    res = {"audit": audit}
    cov = ev.groupby("year").agg(n_decided_odds=("fight_id", "size"), events=("cluster", "nunique"))
    allc = df.groupby("year").agg(n_all=("fight_id", "size"), odds=("has_odds", "sum"), decided=("decided", "sum"))
    res["coverage"] = allc.join(cov).fillna(0).astype(int).reset_index().to_dict("records")
    res["n_total_decided_with_odds"] = int(len(ev)); res["n_oos"] = int(len(oos))
    res["oos_events"] = int(oos.cluster.nunique())
    res["date_min"] = str(df.date.min().date()); res["date_max"] = str(df.date.max().date())
    res["excluded"] = dict(draws_nc_overturned=int((~df.decided).sum()), decided_no_odds=int((df.decided & df.p_close.isna()).sum()))
    # market checks
    fav_won = np.where(oos.p_close >= 0.5, oos.y == 1, oos.y == 0)
    res["market"] = dict(oos_logloss=float(ll(oos.y.values, oos.p_close.values).mean()),
                         oos_brier=float(((oos.y - oos.p_close) ** 2).mean()),
                         fav_win_rate=float(fav_won.mean()),
                         mean_fav_prob=float(np.maximum(oos.p_close, 1 - oos.p_close).mean()),
                         f1_win_rate=float(oos.y.mean()), mean_p_f1=float(oos.p_close.mean()),
                         vig_mid_median=float(oos.vig_mid.median()),
                         open_logloss=float(ll(oos.y.values, oos.p_open.values).mean()))
    # models
    models = ["fund_logit", "fund_lgb", "fund_avg", "res_logit", "res_lgb", "res_avg"]
    mres = {}
    cl = oos.cluster.values
    yv = oos.y.values
    llm = ll(yv, oos.p_close.values)
    for m in models:
        p = oos["p_" + m].values
        d = ll(yv, p) - llm
        lo, hi = cluster_boot(cl, lambda ii: d[ii].mean())
        row = dict(logloss=float(ll(yv, p).mean()), diff=float(d.mean()), diff_lo=lo, diff_hi=hi,
                   brier=float(((yv - p) ** 2).mean()))
        for price in ("mid", "worst", "best"):
            d1 = oos["f1_dec_" + price].values; d2 = oos["f2_dec_" + price].values
            for thr in (0.0, 0.02, 0.04, 0.06):
                bet, prof, dog = bet_eval(p, d1, d2, yv, thr)
                r = roi_ci(bet, prof, cl)
                if r.get("bets", 0) > 0:
                    r["dog_share"] = float(dog[bet].mean())
                row[f"roi_{price}_{thr:.2f}"] = r
        # yearly
        yr = {}
        for Y, g in oos.groupby("year"):
            bet, prof, _ = bet_eval(g["p_" + m].values, g.f1_dec_mid.values, g.f2_dec_mid.values, g.y.values, 0.0)
            yr[int(Y)] = dict(n=int(len(g)), diff=float((ll(g.y.values, g["p_" + m].values) - ll(g.y.values, g.p_close.values)).mean()),
                              bets=int(bet.sum()), roi=float(prof[bet].sum() / bet.sum()) if bet.sum() else None)
        row["yearly"] = yr
        mres[m] = row
    res["models"] = mres
    # market baselines ROI at mid
    base = {}
    for name, p in (("market_itself", oos.p_close.values),):
        for thr in (0.0,):
            bet, prof, _ = bet_eval(p, oos.f1_dec_mid.values, oos.f2_dec_mid.values, yv, thr)
            base[name] = roi_ci(bet, prof, cl)
    favp = np.where(oos.p_close >= 0.5, 0.999, 0.001)
    bet, prof, _ = bet_eval(favp, oos.f1_dec_mid.values, oos.f2_dec_mid.values, yv, -1.0)
    base["always_favorite"] = roi_ci(bet, prof, cl)
    dogp = 1 - favp
    bet, prof, _ = bet_eval(dogp, oos.f1_dec_mid.values, oos.f2_dec_mid.values, yv, -1.0)
    base["always_underdog"] = roi_ci(bet, prof, cl)
    res["baselines"] = base

    # ---------------- standalone sub-signals (OOS), settled at mid close
    subs = {}

    def settle(mask_side1, mask_side2, g, price="mid"):
        d1 = g["f1_dec_" + price].values; d2 = g["f2_dec_" + price].values; y = g.y.values
        prof = np.where(mask_side1, np.where(y == 1, d1 - 1, -1.0), np.where(mask_side2, np.where(y == 0, d2 - 1, -1.0), 0.0))
        bet = mask_side1 | mask_side2
        return bet, prof

    def summarize(name, s1, s2, price="mid", frame=None):
        g = oos if frame is None else frame
        bet, prof = settle(s1, s2, g, price)
        r = roi_ci(bet, prof, g.cluster.values)
        if r.get("bets"):
            # win rate and market expectation
            won = prof[bet] > 0
            r["win_rate"] = float(won.mean())
            imp_mid = np.where(s1, implied(dec_to_american(g.f1_dec_mid)), implied(dec_to_american(g.f2_dec_mid)))
            r["mean_implied_with_vig"] = float(imp_mid[bet].mean())
            pc = np.where(s1, g.p_close, 1 - g.p_close)
            r["mean_devig_prob"] = float(pc[bet].mean())
            yr = {}
            for Y in sorted(g.year.unique()):
                mY = (g.year == Y).values & bet
                yr[int(Y)] = dict(bets=int(mY.sum()), roi=float(prof[mY].sum() / mY.sum()) if mY.sum() else None)
            r["yearly"] = yr
            # in-sample 2014-2020 for the same rule
        return r

    ins = ev[(ev.year >= 2014) & (ev.year < OOS_START)]

    def both_periods(name, rule):
        out = {}
        for per, g in (("oos", oos), ("is_2014_2020", ins)):
            s1, s2 = rule(g)
            out[per] = summarize(name, s1, s2, "mid", g)
        s1, s2 = rule(oos)
        out["oos_worst_price"] = summarize(name, s1, s2, "worst", oos)
        out["oos_best_price"] = summarize(name, s1, s2, "best", oos)
        subs[name] = out

    a1, a2 = oos.f1_age, oos.f2_age
    both_periods("age_cliff_back_younger(<32 vs 35+)", lambda g: (((g.f1_age < 32) & (g.f2_age >= 35)).values, ((g.f2_age < 32) & (g.f1_age >= 35)).values))
    both_periods("age_cliff_back_older(35+ vs <32)", lambda g: (((g.f1_age >= 35) & (g.f2_age < 32)).values, ((g.f2_age >= 35) & (g.f1_age < 32)).values))
    both_periods("age_any_younger(diff>=3y)", lambda g: (((g.f2_age - g.f1_age) >= 3).values, ((g.f1_age - g.f2_age) >= 3).values))
    rr1 = oos.f1_reach_cm; rr2 = oos.f2_reach_cm
    both_periods("reach_adv_ge_10cm", lambda g: (((g.f1_reach_cm - g.f2_reach_cm) >= 10).values, ((g.f2_reach_cm - g.f1_reach_cm) >= 10).values))
    both_periods("reach_adv_ge_15cm", lambda g: (((g.f1_reach_cm - g.f2_reach_cm) >= 15).values, ((g.f2_reach_cm - g.f1_reach_cm) >= 15).values))
    both_periods("reach_adv_ge_10cm_underdog", lambda g: ((((g.f1_reach_cm - g.f2_reach_cm) >= 10) & (g.p_close < 0.5)).values, (((g.f2_reach_cm - g.f1_reach_cm) >= 10) & (g.p_close > 0.5)).values))
    both_periods("southpaw_vs_orthodox", lambda g: (((g.f1_stance == "Southpaw") & (g.f2_stance == "Orthodox")).values, ((g.f2_stance == "Southpaw") & (g.f1_stance == "Orthodox")).values))
    both_periods("long_layoff_fade(>365d vs <=365d)", lambda g: (((g.layoff2 > 365) & ~(g.layoff1 > 365)).values, ((g.layoff1 > 365) & ~(g.layoff2 > 365)).values))
    both_periods("long_layoff_back(>365d vs <=365d)", lambda g: (((g.layoff1 > 365) & ~(g.layoff2 > 365)).values, ((g.layoff2 > 365) & ~(g.layoff1 > 365)).values))
    both_periods("elo_favorite", lambda g: ((g.elo1 > g.elo2).values, (g.elo2 > g.elo1).values))

    # underdog / favorite calibration buckets by closing American odds (mid)
    buckets = {}
    for per, g in (("oos", oos), ("is_2014_2020", ins)):
        rows = []
        for side in ("f1", "f2"):
            am = g[side + "_amer_mid"].values
            dd = g[side + "_dec_mid"].values
            won = (g.y.values == 1) if side == "f1" else (g.y.values == 0)
            pc = g.p_close.values if side == "f1" else 1 - g.p_close.values
            rows.append(pd.DataFrame(dict(am=am, dec=dd, won=won, pc=pc, cluster=g.cluster.values, year=g.year.values,
                                          worst=g[side + "_dec_worst"].values)))
        L = pd.concat(rows, ignore_index=True)
        defs = [("fav_heavy(<=-300)", L.am <= -300), ("fav_-300_-150", (L.am > -300) & (L.am <= -150)),
                ("fav_-150_-100", (L.am > -150) & (L.am < 100)),
                ("dog_+100_+250", (L.am >= 100) & (L.am <= 250)), ("dog_+250_+", L.am > 250),
                ("all_favorites", L.am < 0), ("all_underdogs", L.am > 0)]
        out = {}
        for nm, msk in defs:
            s = L[msk]
            prof = np.where(s.won, s.dec - 1, -1.0)
            bet = np.ones(len(s), bool)
            r = roi_ci(bet, prof, s.cluster.values)
            r["win_rate"] = float(s.won.mean()); r["mean_devig_prob"] = float(s.pc.mean())
            r["mean_implied_with_vig"] = float(implied(dec_to_american(s.dec)).mean())
            pw = np.where(s.won, s.worst - 1, -1.0)
            r["roi_worst_price"] = float(pw.mean())
            r["yearly"] = {int(Y): float(np.where(ss.won, ss.dec - 1, -1.0).mean()) for Y, ss in s.groupby("year")}
            out[nm] = r
        buckets[per] = out
    res["odds_buckets"] = buckets
    res["subsignals"] = subs

    # calibration of residual avg model vs market
    cal = []
    for lo_, hi_ in zip(np.arange(0, 1, 0.1), np.arange(0.1, 1.01, 0.1)):
        for nm, p in (("market", oos.p_close.values), ("res_avg", oos.p_res_avg.values), ("fund_avg", oos.p_fund_avg.values)):
            m = (p >= lo_) & (p < hi_)
            if m.sum():
                cal.append(dict(model=nm, bin=f"{lo_:.1f}-{hi_:.1f}", n=int(m.sum()), mean_p=float(p[m].mean()), win=float(yv[m].mean())))
    res["calibration"] = cal
    # feature sanity: correlation of elo diff with outcome and market
    res["feature_checks"] = dict(
        corr_elo_diff_vs_market_logit=float(np.corrcoef(oos.elo1 - oos.elo2, logit(oos.p_close))[0, 1]),
        corr_reach_diff_vs_market_logit=float(pd.Series((oos.f1_reach_cm - oos.f2_reach_cm).values).corr(pd.Series(logit(oos.p_close).values))),
        share_debut_any=float(((oos.nf1 == 0) | (oos.nf2 == 0)).mean()),
    )
    df.to_csv(os.path.join(D, "features_preds.csv"), index=False)
    with open(os.path.join(D, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("audit", "n_total_decided_with_odds", "n_oos", "oos_events", "excluded", "market", "baselines", "feature_checks")}, indent=1, default=float))
    print(pd.DataFrame(res["coverage"]).to_string())
    for m in models:
        r = mres[m]
        print(f"\n== {m}: ll {r['logloss']:.5f} diff {r['diff']:+.5f} [{r['diff_lo']:+.5f},{r['diff_hi']:+.5f}]")
        for price in ("mid", "worst", "best"):
            print("  ", price, " | ".join(f"{t}: {fmt(r[f'roi_{price}_{t}'])}" for t in ("0.00", "0.02", "0.04", "0.06")))
        print("   yearly", {k: (round(v['diff'], 4), v['bets'], None if v['roi'] is None else round(v['roi'], 3)) for k, v in r["yearly"].items()})
    for nm, o in subs.items():
        print(f"\n-- {nm}")
        for k, r in o.items():
            print("   ", k, fmt(r), "win", round(r.get("win_rate", np.nan), 3), "devig", round(r.get("mean_devig_prob", np.nan), 3),
                  {y: (v['bets'], None if v['roi'] is None else round(v['roi'], 3)) for y, v in r.get("yearly", {}).items()} if k == "oos" else "")
    for per, o in buckets.items():
        print("\n== buckets", per)
        for nm, r in o.items():
            print("   ", nm, fmt(r), "win", round(r["win_rate"], 3), "devig", round(r["mean_devig_prob"], 3), "worst", round(r["roi_worst_price"], 3),
                  {y: round(v, 3) for y, v in r["yearly"].items()})


def fmt(r):
    if not r.get("bets"):
        return "0 bets"
    return f"{r['bets']} bets ROI {100*r['roi']:+.2f}% [{100*r['lo']:+.2f},{100*r['hi']:+.2f}]"


if __name__ == "__main__":
    main()
