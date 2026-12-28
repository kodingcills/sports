#!/usr/bin/env python3
"""Audit of the two weakly conditional NCAAB pockets from the mid-major spreads falsification (commit 9ff3405).

Pocket 1: power-conference net 3PT-luck fade (season-to-date net 3P% vs league, top-20% |gap|).
Pocket 2: spread residual-ridge model at |edge| >= 1 point.

$0 offline audit. Reads only cached data in data/spl113/ (no downloads). Writes small outputs to
data/spl114/ (gitignored). No live orders, no paid APIs, no BigQuery.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "spl113"
OUT = ROOT / "data" / "spl114"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "research"))

SEASONS = list(range(2018, 2028))
OOS = list(range(2022, 2028))
PRE = [2019, 2020, 2021]
ALLS = list(range(2019, 2028))
N_BOOT = 2000
N_PERM = 2000
RNG = np.random.default_rng(114)
WIN_PAYOUT = 100.0 / 110.0


# ------------------------------------------------------------------ helpers
def profit(side_home, ats, price=110.0):
    side_home = np.asarray(side_home, bool)
    ats = np.asarray(ats, float)
    push = ats == 0
    win = np.where(side_home, ats > 0, ats < 0)
    return np.where(push, 0.0, np.where(win, 100.0 / price, -1.0)), win, push


def _clusters(dates):
    uk, inv = np.unique(dates, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv, minlength=len(uk))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return uk, order, counts, starts


def boot_means(dates, prof, n_boot=N_BOOT, rng=None):
    rng = rng or RNG
    uk, order, counts, starts = _clusters(np.asarray(dates))
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uk), len(uk))
        ii = np.concatenate([order[starts[j]:starts[j] + counts[j]] for j in pick])
        out[b] = prof[ii].mean()
    return out


def summarize(dates, side_home, ats, boot=True):
    prof, win, push = profit(side_home, ats)
    prof105, _, _ = profit(side_home, ats, 105.0)
    n = len(prof)
    if n == 0:
        return dict(n_bets=0)
    dec = ~push
    st = dict(n_bets=int(n), pushes=int(push.sum()),
              win_rate=float((win & dec).sum() / max(dec.sum(), 1)),
              roi=float(prof.mean()), roi_105=float(prof105.mean()), units=float(prof.sum()))
    if boot and n >= 5:
        bm = boot_means(dates, prof)
        st["roi_ci95"] = [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]
        # one-sided date-clustered bootstrap p for ROI <= 0 (centred)
        st["p_boot_one_sided"] = float((1 + np.sum(bm - prof.mean() >= prof.mean())) / (len(bm) + 1))
    return st


def by_season(df, mask, side_home, ats):
    rows = []
    for s, k in df[mask].groupby("season"):
        idx = k.index.values
        prof, win, push = profit(side_home[idx], ats[idx])
        rows.append(dict(season=int(s), n=int(len(idx)), roi=float(prof.mean()),
                         win_rate=float((win & ~push).sum() / max((~push).sum(), 1))))
    return rows


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def bh(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    run = 1.0
    for r, i in enumerate(order):
        rank = m - r
        run = min(run, p[i] * m / rank)
        adj[i] = min(run, 1.0)
    return adj


# ------------------------------------------------------------------ data
def load_team_games():
    """Model frame from 9ff3405 plus ALL completed games (incl. vs non-D-I) for causal team histories,
    exactly as build_team_history() in the original script saw them."""
    import ncaab_midmajor_spreads_falsification as base
    m = pd.read_parquet(SRC / "features_preds.parquet")
    g, _ = base.load_games()
    frames = []
    for s in SEASONS:
        sp = pd.read_parquet(SRC / f"splits_{s}.parquet")
        sp["game_id"] = sp.game_id.astype("int64")
        sp["team_id"] = sp.team_id.astype(int)
        frames.append(sp[["game_id", "team_id", "fg3_fga", "fg3_fgm", "fga"]])
    sp = pd.concat(frames, ignore_index=True).drop_duplicates(["game_id", "team_id"])
    rows = []
    for side in "ha":
        tid = "home_id" if side == "h" else "away_id"
        oid = "away_id" if side == "h" else "home_id"
        d = g[["game_id", "season", "game_date", tid, oid]].rename(columns={tid: "team_id", oid: "opp_id"})
        d["side"] = side
        rows.append(d)
    t = pd.concat(rows, ignore_index=True)
    t = t.merge(sp.rename(columns={"fg3_fga": "a3", "fg3_fgm": "m3", "fga": "fga"}), on=["game_id", "team_id"], how="left")
    t = t.merge(sp.rename(columns={"team_id": "opp_id", "fg3_fga": "oa3", "fg3_fgm": "om3", "fga": "ofga"}),
                on=["game_id", "opp_id"], how="left")
    t = t.sort_values(["team_id", "season", "game_date", "game_id"]).reset_index(drop=True)
    return m, t, g


def rolling_features(t):
    """Causal per team-game features from strictly earlier dates in the same season (+ prior season totals)."""
    cols = ["a3", "m3", "oa3", "om3", "fga", "ofga"]
    for c in cols:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    # prior-season totals per team
    ps = t.groupby(["team_id", "season"])[["a3", "m3", "oa3", "om3"]].sum().reset_index()
    ps["season"] = ps.season + 1
    ps = ps.rename(columns={"a3": "p_a3", "m3": "p_m3", "oa3": "p_oa3", "om3": "p_om3"})
    out = []
    windows = [3, 5, 8, 10]
    for (team, season), grp in t.groupby(["team_id", "season"], sort=False):
        grp = grp.reset_index(drop=True)
        dates = grp.game_date.values
        arr = {c: np.nan_to_num(grp[c].values.astype(float)) for c in cols}
        recs = []
        for i in range(len(grp)):
            k = int(np.searchsorted(dates, dates[i], side="left"))  # games strictly earlier
            r = dict(n_prior=k)
            for c in cols:
                r["std_" + c] = float(arr[c][:k].sum())
            for w in windows:
                lo = max(k - w, 0)
                r[f"w{w}_n"] = k - lo
                for c in cols:
                    r[f"w{w}_" + c] = float(arr[c][lo:k].sum())
                # season-to-date excluding the last w games
                for c in ["a3", "m3", "oa3", "om3"]:
                    r[f"x{w}_" + c] = float(arr[c][:lo].sum())
            recs.append(r)
        out.append(pd.concat([grp[["game_id", "side", "team_id", "season"]], pd.DataFrame(recs)], axis=1))
    f = pd.concat(out, ignore_index=True)
    f = f.merge(ps, on=["team_id", "season"], how="left")
    return f


GALL = None


def league_to_date(m):
    lg = []
    for season, gg in GALL.groupby("season"):
        daily = gg.groupby("game_date")[["h_fg3_fgm", "h_fg3_fga", "a_fg3_fgm", "a_fg3_fga"]].sum()
        cm = (daily.h_fg3_fgm + daily.a_fg3_fgm).cumsum().shift(1)
        ca = (daily.h_fg3_fga + daily.a_fg3_fga).cumsum().shift(1)
        lg.append(pd.DataFrame(dict(season=season, game_date=cm.index, lg=(cm / ca).values)))
    return pd.concat(lg)


def safe_div(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def add_luck_features(m, f):
    lg = league_to_date(m)
    m = m.merge(lg, on=["season", "game_date"], how="left")
    # league prior-season 3P%
    lgp = {}
    for s in SEASONS:
        k = GALL[GALL.season == s]
        lgp[s + 1] = float((k.h_fg3_fgm.sum() + k.a_fg3_fgm.sum()) / (k.h_fg3_fga.sum() + k.a_fg3_fga.sum()))
    m["lg_prior"] = m.season.map(lgp)
    feat_cols = [c for c in f.columns if c not in ("game_id", "side", "team_id", "season")]
    for side in "ha":
        sub = f[f.side == side][["game_id"] + feat_cols].rename(columns={c: f"{side}_{c}" for c in feat_cols})
        m = m.merge(sub, on="game_id", how="left")
    for side in "ha":
        p = side + "_"
        lgv = m.lg.values
        # original definition (season-to-date vs league-to-date)
        m[p + "orig_off"] = safe_div(m[p + "std_m3"], m[p + "std_a3"]) - lgv
        m[p + "orig_def"] = safe_div(m[p + "std_om3"], m[p + "std_oa3"]) - lgv
        m[p + "std_3par"] = safe_div(m[p + "std_a3"], m[p + "std_fga"])
        m[p + "std_o3par"] = safe_div(m[p + "std_oa3"], m[p + "std_ofga"])
        m[p + "std_3pa_pg"] = safe_div(m[p + "std_a3"], m[p + "n_prior"])
        m[p + "std_o3pa_pg"] = safe_div(m[p + "std_oa3"], m[p + "n_prior"])
        prior_off = safe_div(m[p + "p_m3"], m[p + "p_a3"])
        prior_def = safe_div(m[p + "p_om3"], m[p + "p_oa3"])
        prior_off = np.where(np.isfinite(prior_off), prior_off, m.lg_prior.values)
        prior_def = np.where(np.isfinite(prior_def), prior_def, m.lg_prior.values)
        m[p + "prior_off"] = prior_off - m.lg_prior.values
        m[p + "prior_def"] = prior_def - m.lg_prior.values
        for w in [3, 5, 8, 10]:
            q = f"w{w}_"
            rp_off = safe_div(m[p + q + "m3"], m[p + q + "a3"])
            rp_def = safe_div(m[p + q + "om3"], m[p + q + "oa3"])
            m[p + f"w{w}_vs_lg_off"] = rp_off - lgv
            m[p + f"w{w}_vs_lg_def"] = rp_def - lgv
            # baseline = attempts-weighted blend of earlier-season (excluding window) and prior season (weight 150 att ~ 7 games)
            for comp, rp, pc in [("off", rp_off, prior_off), ("def", rp_def, prior_def)]:
                xm = m[p + f"x{w}_" + ("m3" if comp == "off" else "om3")].values
                xa = m[p + f"x{w}_" + ("a3" if comp == "off" else "oa3")].values
                base = (xm + 150.0 * pc) / (xa + 150.0)
                m[p + f"w{w}_luck_{comp}"] = rp - base
            m[p + f"w{w}_full"] = (m[p + f"w{w}_n"] >= w).astype(int)
        # season-to-date luck vs own baseline (prior season shrunk)
        std_off = safe_div(m[p + "std_m3"], m[p + "std_a3"])
        std_def = safe_div(m[p + "std_om3"], m[p + "std_oa3"])
        m[p + "std_luck_off"] = std_off - (m[p + "std_m3"].values * 0 + (np.nan_to_num(m[p + "p_m3"].values) + 150 * prior_off) / (np.nan_to_num(m[p + "p_a3"].values) + 150))
        m[p + "std_luck_def"] = std_def - ((np.nan_to_num(m[p + "p_om3"].values) + 150 * prior_def) / (np.nan_to_num(m[p + "p_oa3"].values) + 150))
    return m


def diff(m, name):
    return (m["h_" + name] - m["a_" + name]).values.astype(float)


def signal_defs():
    """name -> (off column suffix, def column suffix, window or None, min prior games)."""
    d = {"orig_std_vs_league": ("orig_off", "orig_def", None, 8)}
    for w in [3, 5, 8, 10]:
        d[f"w{w}_vs_league"] = (f"w{w}_vs_lg_off", f"w{w}_vs_lg_def", w, max(w, 5))
        d[f"w{w}_luck_vs_baseline"] = (f"w{w}_luck_off", f"w{w}_luck_def", w, w + 1)
    d["std_luck_vs_baseline"] = ("std_luck_off", "std_luck_def", None, 8)
    d["prior_season_3p"] = ("prior_off", "prior_def", None, 0)
    return d


def components(m, key):
    off_c, def_c, w, minp = signal_defs()[key]
    off = diff(m, off_c)
    dfn = diff(m, def_c)
    net = off - dfn
    ok = (m.h_n_prior.values >= minp) & (m.a_n_prior.values >= minp)
    if w is not None:
        ok &= (m[f"h_w{w}_full"].values == 1) & (m[f"a_w{w}_full"].values == 1)
    ok &= np.isfinite(net)
    return dict(net=net, off=off, deff=dfn, ok=ok)


# ------------------------------------------------------------------ main audit
def main():
    t0 = time.time()
    m, t, gall = load_team_games()
    global GALL
    GALL = gall
    f = rolling_features(t)
    m = add_luck_features(m, f)
    m = m.reset_index(drop=True)
    print("features", len(m), round(time.time() - t0), flush=True)
    res = {}
    ats = (m.margin + m.close_spread).values
    dates = m.game_date.astype(str).values
    power = m.tier.values == "power"
    oos = m.season.isin(OOS).values
    pre = m.season.isin(PRE).values
    allm = m.season.isin(ALLS).values

    # ---------- 0. reproduce original pocket
    c0 = components(m, "orig_std_vs_league")
    net0 = c0["net"]
    repro = {}
    for label, per in [("oos", oos), ("pre", pre), ("all", allm)]:
        for tier in ["power", "all", "midlow", "mixed"]:
            tm = np.ones(len(m), bool) if tier == "all" else (m.tier.values == tier)
            fin = per & tm & c0["ok"]
            thr = np.nanquantile(np.abs(net0[fin]), 0.8)
            msk = fin & (np.abs(net0) >= thr)
            st = summarize(dates[msk], net0[msk] < 0, ats[msk])
            st["threshold_abs"] = float(thr)
            st["by_season"] = by_season(m, pd.Series(msk, index=m.index), np.where(net0 < 0, True, False), ats)
            repro[f"{label}_{tier}"] = st
    # check original luck columns reproduce
    orig_net = ((m.h_fg3_luck - m.a_fg3_luck) - (m.h_ofg3_luck - m.a_ofg3_luck)).values
    res["repro_max_abs_diff_vs_stored_luck"] = float(np.nanmax(np.abs(orig_net - net0)[np.isfinite(orig_net) & np.isfinite(net0)]))
    res["reproduction"] = repro
    print("repro", round(time.time() - t0), flush=True)

    # original pocket mask (OOS power)
    fin_oos_p = oos & power & c0["ok"]
    thr_oos = np.nanquantile(np.abs(net0[fin_oos_p]), 0.8)
    pocket = fin_oos_p & (np.abs(net0) >= thr_oos)
    side_fade = net0 < 0

    # ---------- 1. mechanism decomposition
    dec = {}
    # 1a. correlation of original net with components and confounders
    comps = {
        "orig_off_diff": diff(m, "orig_off"),
        "orig_def_allowed_diff": diff(m, "orig_def"),
        "prior_off_diff": diff(m, "prior_off"),
        "prior_def_allowed_diff": diff(m, "prior_def"),
        "std_luck_off_diff": diff(m, "std_luck_off"),
        "std_luck_def_diff": diff(m, "std_luck_def"),
        "std_3par_diff": diff(m, "std_3par"),
        "std_o3par_allowed_diff": diff(m, "std_o3par"),
        "adj_net_diff": ((m.h_adj_o + m.h_adj_d) - (m.a_adj_o + m.a_adj_d)).values,
        "neg_close_spread": -m.close_spread.values,
    }
    cc = {}
    for k, v in comps.items():
        mm = fin_oos_p & np.isfinite(v)
        cc[k] = dict(corr_with_orig_net=float(np.corrcoef(net0[mm], v[mm])[0, 1]),
                     corr_with_ats=float(np.corrcoef(ats[mm], v[mm])[0, 1]),
                     spearman_with_ats=float(stats.spearmanr(ats[mm], v[mm])[0]))
    dec["correlations_oos_power_eligible"] = cc
    # variance decomposition of original net: regress on prior-season skill diffs
    mm = fin_oos_p & np.isfinite(comps["prior_off_diff"]) & np.isfinite(comps["prior_def_allowed_diff"])
    Xp = np.column_stack([np.ones(mm.sum()), comps["prior_off_diff"][mm], comps["prior_def_allowed_diff"][mm]])
    b, *_ = np.linalg.lstsq(Xp, net0[mm], rcond=None)
    fit = Xp @ b
    dec["orig_net_explained_by_prior_season_r2"] = float(1 - np.var(net0[mm] - fit) / np.var(net0[mm]))
    mm2 = fin_oos_p
    Xo = np.column_stack([np.ones(mm2.sum()), comps["orig_off_diff"][mm2]])
    dec["orig_net_var_share_off"] = float(np.var(comps["orig_off_diff"][mm2]) / np.var(net0[mm2]))
    dec["orig_net_var_share_def"] = float(np.var(comps["orig_def_allowed_diff"][mm2]) / np.var(net0[mm2]))

    # 1b. component strategies: same top-20% rule applied to each component, fade direction
    comp_strats = {}
    comp_signals = {
        "net_orig": net0,
        "off_orig (fade hot offensive 3P%)": comps["orig_off_diff"],
        "def_orig (fade team whose opponents shot cold)": -comps["orig_def_allowed_diff"],
        "off_luck_std_vs_baseline": comps["std_luck_off_diff"],
        "def_luck_std_vs_baseline": -comps["std_luck_def_diff"],
        "net_luck_std_vs_baseline": comps["std_luck_off_diff"] - comps["std_luck_def_diff"],
        "prior_season_net_3p (skill)": comps["prior_off_diff"] - comps["prior_def_allowed_diff"],
        "prior_season_off_3p": comps["prior_off_diff"],
        "prior_season_def_3p_allowed": -comps["prior_def_allowed_diff"],
        "std_3par_diff (shot profile)": comps["std_3par_diff"],
        "std_o3par_allowed_diff": comps["std_o3par_allowed_diff"],
    }
    for w in [3, 5, 8, 10]:
        comp_signals[f"w{w}_luck_net_vs_baseline"] = diff(m, f"w{w}_luck_off") - diff(m, f"w{w}_luck_def")
        comp_signals[f"w{w}_luck_off_vs_baseline"] = diff(m, f"w{w}_luck_off")
        comp_signals[f"w{w}_luck_def_vs_baseline"] = -diff(m, f"w{w}_luck_def")
    for name, sig in comp_signals.items():
        comp_strats[name] = {}
        for tier in ["power", "all", "midlow"]:
            tm = np.ones(len(m), bool) if tier == "all" else (m.tier.values == tier)
            for label, per in [("oos", oos), ("pre", pre)]:
                base_ok = (m.h_season_games.values >= 8) & (m.a_season_games.values >= 8)
                fin = per & tm & base_ok & np.isfinite(sig)
                if fin.sum() < 50:
                    continue
                thr = np.nanquantile(np.abs(sig[fin]), 0.8)
                msk = fin & (np.abs(sig) >= thr)
                st = summarize(dates[msk], sig[msk] < 0, ats[msk], boot=(tier == "power"))
                st["by_season"] = by_season(m, pd.Series(msk, index=m.index), sig < 0, ats)
                comp_strats[name][f"{label}_{tier}"] = st
    dec["component_strategies_top20"] = comp_strats

    # 1c. multivariate: ATS ~ orig net components + controls, OOS power eligible (and all seasons)
    def ols_cluster(y, X, cl):
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ b
        XtXi = np.linalg.pinv(X.T @ X)
        meat = np.zeros((X.shape[1], X.shape[1]))
        for u in np.unique(cl):
            k = cl == u
            s = X[k].T @ e[k]
            meat += np.outer(s, s)
        V = XtXi @ meat @ XtXi
        se = np.sqrt(np.diag(V))
        return b, se

    reg = {}
    for label, per in [("oos", oos), ("pre", pre), ("all", allm)]:
        for tier in ["power", "all"]:
            tm = np.ones(len(m), bool) if tier == "all" else (m.tier.values == tier)
            k = per & tm & c0["ok"]
            k &= np.isfinite(comps["prior_off_diff"]) & np.isfinite(comps["std_3par_diff"])
            names = ["const", "orig_off_diff", "orig_def_allowed_diff", "prior_off_diff", "prior_def_allowed_diff",
                     "std_3par_diff", "std_o3par_allowed_diff", "close_spread"]
            X = np.column_stack([np.ones(k.sum()), comps["orig_off_diff"][k], comps["orig_def_allowed_diff"][k],
                                 comps["prior_off_diff"][k], comps["prior_def_allowed_diff"][k],
                                 comps["std_3par_diff"][k], comps["std_o3par_allowed_diff"][k], m.close_spread.values[k]])
            b, se = ols_cluster(ats[k], X, dates[k])
            reg[f"{label}_{tier}"] = dict(n=int(k.sum()), coef={n: float(x) for n, x in zip(names, b)},
                                          se={n: float(x) for n, x in zip(names, se)},
                                          t={n: float(x / s) if s > 0 else np.nan for n, x, s in zip(names, b, se)})
            # restricted: net only
            X2 = np.column_stack([np.ones(k.sum()), net0[k]])
            b2, se2 = ols_cluster(ats[k], X2, dates[k])
            reg[f"{label}_{tier}"]["net_only"] = dict(slope=float(b2[1]), se=float(se2[1]), t=float(b2[1] / se2[1]))
            # luck-only (baseline) net
            nl = comps["std_luck_off_diff"] - comps["std_luck_def_diff"]
            X3 = np.column_stack([np.ones(k.sum()), nl[k]])
            b3, se3 = ols_cluster(ats[k], X3, dates[k])
            reg[f"{label}_{tier}"]["std_luck_baseline_net_only"] = dict(slope=float(b3[1]), se=float(se3[1]), t=float(b3[1] / se3[1]))
    dec["regressions_ats"] = reg

    # 1d. monotonicity: deciles / quintiles of net diff vs mean ATS margin and fade ROI
    mono = {}
    for key in ["orig_std_vs_league", "std_luck_vs_baseline", "w5_luck_vs_baseline", "prior_season_3p"]:
        c = components(m, key)
        sig = c["net"]
        mono[key] = {}
        for label, per in [("oos", oos), ("all", allm)]:
            k = per & power & c["ok"] & np.isfinite(sig)
            s = sig[k]
            a = ats[k]
            q = pd.qcut(pd.Series(s).rank(method="first"), 10, labels=False).values
            rows = []
            for dcl in range(10):
                kk = q == dcl
                # fade: if sig>0 bet away (ATS negative good) -> fade margin = -sign(sig)*ats
                fade_prof, _, _ = profit(s[kk] < 0, a[kk])
                rows.append(dict(decile=dcl + 1, n=int(kk.sum()), mean_signal=float(s[kk].mean()),
                                 mean_home_ats=float(a[kk].mean()), fade_roi=float(fade_prof.mean())))
            mono[key][label] = dict(rows=rows, spearman_signal_vs_ats=float(stats.spearmanr(s, a)[0]),
                                    spearman_p=float(stats.spearmanr(s, a)[1]), n=int(k.sum()))
    dec["monotonicity_power"] = mono
    res["decomposition"] = dec
    print("decomp", round(time.time() - t0), flush=True)

    # ---------- 1e. window/threshold grid (full)
    grid = []
    grid_store = {}
    for key in signal_defs():
        c = components(m, key)
        sig = c["net"]
        for tier in ["power", "all"]:
            tm = np.ones(len(m), bool) if tier == "all" else (m.tier.values == tier)
            for label, per in [("oos", oos), ("pre", pre)]:
                fin = per & tm & c["ok"]
                if fin.sum() < 50:
                    continue
                for tq in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]:
                    thr = np.nanquantile(np.abs(sig[fin]), tq) if tq > 0 else 0.0
                    msk = fin & (np.abs(sig) >= thr) & (np.abs(sig) > 1e-12)
                    prof, win, push = profit(sig[msk] < 0, ats[msk])
                    row = dict(signal=key, tier=tier, period=label, top_quantile_cut=tq, threshold_abs=float(thr),
                               n=int(msk.sum()), roi=float(prof.mean()) if msk.sum() else np.nan,
                               win_rate=float((win & ~push).sum() / max((~push).sum(), 1)) if msk.sum() else np.nan)
                    grid.append(row)
                    grid_store[(key, tier, label, tq)] = (msk, sig < 0)
    res["grid"] = grid
    print("grid", round(time.time() - t0), flush=True)

    # ---------- 2. multiple testing
    mt = {}
    # family of 41 sub-signals from 9ff3405, reconstructed
    fam = {}
    tot_res = (m.total_pts - m.close_total).values
    for tier in ["all", "power", "midlow", "mixed"]:
        tm = np.ones(len(m), bool) if tier == "all" else (m.tier.values == tier)
        hb, ab = m.h_b2b.values == 1, m.a_b2b.values == 1
        fam[f"{tier}__home_b2b_away_rested__bet_away"] = (oos & tm & hb & ~ab, np.zeros(len(m), bool), ats)
        fam[f"{tier}__away_b2b_home_rested__bet_home"] = (oos & tm & ab & ~hb, np.ones(len(m), bool), ats)
        rd = (m.h_rest - m.a_rest).values
        fam[f"{tier}__rest_adv_ge2__bet_rested"] = (oos & tm & (np.abs(rd) >= 2), rd > 0, ats)
        h3 = m.h_games_last3.values >= 2
        a3 = m.a_games_last3.values >= 2
        fam[f"{tier}__home_2plus_in_prev3d_away_not__bet_away"] = (oos & tm & h3 & ~a3, np.zeros(len(m), bool), ats)
        fam[f"{tier}__away_2plus_in_prev3d_home_not__bet_home"] = (oos & tm & a3 & ~h3, np.ones(len(m), bool), ats)
        ok = tm & c0["ok"]
        fin = oos & ok & np.isfinite(net0)
        thr = np.nanquantile(np.abs(net0[fin]), 0.8)
        fam[f"{tier}__fade_net3pt_luck_top20pct"] = (fin & (np.abs(net0) >= thr), net0 < 0, ats)
        fam[f"{tier}__both_b2b__bet_under"] = (oos & tm & hb & ab, np.zeros(len(m), bool), tot_res)
        ls = (m.h_fg3_luck + m.a_fg3_luck).values
        finl = oos & ok & np.isfinite(ls)
        hi, lo = np.nanquantile(ls[finl], 0.8), np.nanquantile(ls[finl], 0.2)
        fam[f"{tier}__both_hot_3pt_top20__bet_under"] = (finl & (ls >= hi), np.zeros(len(m), bool), tot_res)
        fam[f"{tier}__both_cold_3pt_bottom20__bet_over"] = (finl & (ls <= lo), np.ones(len(m), bool), tot_res)
    fam["all__always_home"] = (oos, np.ones(len(m), bool), ats)
    fam["all__always_favorite"] = (oos & (m.close_spread.values != 0), m.close_spread.values < 0, ats)
    fam["all__always_underdog"] = (oos & (m.close_spread.values != 0), m.close_spread.values > 0, ats)
    fam["all__always_under"] = (oos & np.isfinite(tot_res), np.zeros(len(m), bool), tot_res)
    fam["all__always_over"] = (oos & np.isfinite(tot_res), np.ones(len(m), bool), tot_res)
    # add residual ridge |edge|>=1 as a 42nd candidate (it was also selected from the same report)
    rr = m.sp_resid_ridge.values
    fam["model__spread_resid_ridge_abs_edge_ge1"] = (oos & (np.abs(rr) >= 1), rr > 0, ats)

    def fam_eval(fam):
        rows = []
        for name, (msk, side, outc) in fam.items():
            msk = np.asarray(msk, bool) & np.isfinite(outc)
            if msk.sum() < 5:
                rows.append(dict(signal=name, n=int(msk.sum()), roi=np.nan, p=np.nan, t=np.nan))
                continue
            prof, win, push = profit(np.asarray(side)[msk], outc[msk])
            bm = boot_means(dates[msk], prof, n_boot=N_BOOT)
            se = bm.std(ddof=1)
            tt = prof.mean() / se if se > 0 else np.nan
            p_boot = (1 + np.sum(bm - prof.mean() >= prof.mean())) / (len(bm) + 1)
            rows.append(dict(signal=name, n=int(msk.sum()), roi=float(prof.mean()), se=float(se), t=float(tt),
                             p=float(p_boot), roi_ci95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]))
        return rows

    fam_rows = fam_eval(fam)
    valid = [r for r in fam_rows if np.isfinite(r["p"])]
    pv = np.array([r["p"] for r in valid])
    hp, bp = holm(pv), bh(pv)
    for r, h_, b_ in zip(valid, hp, bp):
        r["p_holm"] = float(h_)
        r["q_bh"] = float(b_)
    mt["family_subsignals"] = fam_rows
    mt["family_size_tested"] = len(valid)
    print("family", round(time.time() - t0), flush=True)

    # family-wise max-ROI permutation: randomly reassign each bet's side? Better null: flip ATS sign per date cluster.
    # Outcome sign flip within date clusters preserves within-day correlation and pushes.
    def max_perm(fam, names, n_perm=N_PERM):
        idx_all = np.arange(len(m))
        ud, dinv = np.unique(dates, return_inverse=True)
        obs = {}
        packs = []
        for nm in names:
            msk, side, outc = fam[nm]
            msk = np.asarray(msk, bool) & np.isfinite(outc)
            if msk.sum() < 5:
                continue
            prof, _, _ = profit(np.asarray(side)[msk], outc[msk])
            obs[nm] = prof.mean()
            packs.append((nm, np.where(msk)[0], np.asarray(side)[msk], outc[msk]))
        maxnull = np.empty(n_perm)
        per_sig = {nm: np.empty(n_perm) for nm, *_ in packs}
        for b in range(n_perm):
            flip = RNG.choice([-1.0, 1.0], len(ud))
            best = -np.inf
            for nm, ii, side, outc in packs:
                o2 = outc * flip[dinv[ii]]
                prof, _, _ = profit(side, o2)
                per_sig[nm][b] = prof.mean()
                best = max(best, prof.mean())
            maxnull[b] = best
        out = {}
        for nm in obs:
            out[nm] = dict(roi=float(obs[nm]),
                           p_perm=float((1 + np.sum(per_sig[nm] >= obs[nm])) / (n_perm + 1)),
                           p_fwer_max=float((1 + np.sum(maxnull >= obs[nm])) / (n_perm + 1)))
        return out, dict(max_null_roi_p50=float(np.percentile(maxnull, 50)), max_null_roi_p95=float(np.percentile(maxnull, 95)))

    names41 = [k for k in fam if not k.startswith("model__")]
    fw, fwinfo = max_perm(fam, names41)
    mt["family_max_permutation_41"] = fw
    mt["family_max_permutation_41_info"] = fwinfo
    fw2, fwinfo2 = max_perm(fam, list(fam.keys()))
    mt["family_max_permutation_42_incl_resid"] = {k: fw2[k] for k in ["power__fade_net3pt_luck_top20pct", "model__spread_resid_ridge_abs_edge_ge1"]}
    print("perm family", round(time.time() - t0), flush=True)

    # grid multiple testing: OOS power grid cells; permutation by shuffling the signal? Use bootstrap p + Holm/BH,
    # plus a max-statistic permutation that permutes outcomes within date clusters.
    grid_rows = []
    cells = [(k, tq) for k in signal_defs() for tq in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9] if (k, "power", "oos", tq) in grid_store]
    packs = []
    for k, tq in cells:
        msk, side = grid_store[(k, "power", "oos", tq)]
        prof, _, _ = profit(side[msk], ats[msk])
        bm = boot_means(dates[msk], prof)
        p = (1 + np.sum(bm - prof.mean() >= prof.mean())) / (len(bm) + 1)
        grid_rows.append(dict(signal=k, cut=tq, n=int(msk.sum()), roi=float(prof.mean()), p=float(p)))
        packs.append((np.where(msk)[0], side[msk]))
    pv = np.array([r["p"] for r in grid_rows])
    for r, h_, b_ in zip(grid_rows, holm(pv), bh(pv)):
        r["p_holm"] = float(h_)
        r["q_bh"] = float(b_)
    ud, dinv = np.unique(dates, return_inverse=True)
    maxnull = np.empty(N_PERM)
    cnt = np.zeros(len(packs))
    for b in range(N_PERM):
        flip = RNG.choice([-1.0, 1.0], len(ud))
        best = -np.inf
        for j, (ii, side) in enumerate(packs):
            prof, _, _ = profit(side, ats[ii] * flip[dinv[ii]])
            cnt[j] += prof.mean() >= grid_rows[j]["roi"]
            best = max(best, prof.mean())
        maxnull[b] = best
    for j, r in enumerate(grid_rows):
        r["p_perm"] = float((1 + cnt[j]) / (N_PERM + 1))
        r["p_fwer_max"] = float((1 + np.sum(maxnull >= r["roi"])) / (N_PERM + 1))
    mt["grid_oos_power"] = grid_rows
    mt["grid_oos_power_maxnull"] = dict(p50=float(np.percentile(maxnull, 50)), p95=float(np.percentile(maxnull, 95)),
                                        n_cells=len(packs))
    # placebo: same original rule on random tier labels? Instead: permute pocket membership across power games within season
    res["multiple_testing"] = mt
    print("perm grid", round(time.time() - t0), flush=True)

    # studentized (max-t) family-wise test, date-cluster sign-flip permutation; tiny-n signals (n<30) excluded
    def studentized(signals, n_perm=N_PERM, min_n=30):
        ud, dinv = np.unique(dates, return_inverse=True)
        packs = []
        for nm, (msk, side, outc) in signals.items():
            msk = np.asarray(msk, bool) & np.isfinite(outc)
            if msk.sum() < min_n:
                continue
            packs.append((nm, np.where(msk)[0], np.asarray(side, bool)[msk], outc[msk]))
        obs_roi = []
        obs_t = []
        boots = []
        for nm, ii, side, outc in packs:
            prof, _, _ = profit(side, outc)
            bm = boot_means(dates[ii], prof)
            se = bm.std(ddof=1)
            obs_roi.append(prof.mean())
            obs_t.append(prof.mean() / se)
        null_t = np.zeros((n_perm, len(packs)))
        for b in range(n_perm):
            flip = RNG.choice([-1.0, 1.0], len(ud))
            for j, (nm, ii, side, outc) in enumerate(packs):
                prof, _, _ = profit(side, outc * flip[dinv[ii]])
                null_t[b, j] = (prof.mean() - (-0.0)) # raw
                null_t[b, j] = prof.mean()
        # studentize null by its own sd across permutations
        nsd = null_t.std(axis=0, ddof=1)
        nmean = null_t.mean(axis=0)
        zt = (null_t - nmean) / nsd
        maxz = zt.max(axis=1)
        out = {}
        for j, (nm, ii, side, outc) in enumerate(packs):
            z = (obs_roi[j] - nmean[j]) / nsd[j]
            out[nm] = dict(n=int(len(ii)), roi=float(obs_roi[j]), z=float(z),
                           p_perm=float((1 + np.sum(zt[:, j] >= z)) / (n_perm + 1)),
                           p_fwer_max_t=float((1 + np.sum(maxz >= z)) / (n_perm + 1)))
        return out, dict(n_signals=len(packs), max_null_z_p95=float(np.percentile(maxz, 95)))

    st41, info41 = studentized({k: v for k, v in fam.items() if not k.startswith("model__")})
    mt["family_studentized_max_t_41"] = st41
    mt["family_studentized_max_t_41_info"] = info41
    st42, info42 = studentized(fam)
    mt["family_studentized_max_t_42_incl_resid"] = {k: st42[k] for k in st42 if k in ("power__fade_net3pt_luck_top20pct", "model__spread_resid_ridge_abs_edge_ge1")}
    mt["family_studentized_max_t_42_info"] = info42
    grid_sigs = {}
    for (k, tq) in cells:
        msk, side = grid_store[(k, "power", "oos", tq)]
        grid_sigs[f"{k}|cut{tq}"] = (msk, side, ats)
    stg, infog = studentized(grid_sigs)
    mt["grid_studentized_max_t"] = stg
    mt["grid_studentized_max_t_info"] = infog
    # season-level sign consistency: pocket1 OOS seasons positive count, and binomial vs 50%
    print("studentized", round(time.time() - t0), flush=True)

    # ---------- 3. execution & microstructure for pocket 1
    ex = {}
    bet_home_p = side_fade  # True = bet home
    cs, os_ = m.close_spread.values, m.open_spread.values
    has_open = np.isfinite(os_)
    ats_open = (m.margin + m.open_spread).values
    # CLV in points for the bet side: positive = got a better line than the close
    clv = np.where(bet_home_p, os_ - cs, cs - os_)
    # line move toward bet side from open to close: same quantity
    def clv_block(msk, side_home):
        k = msk & has_open
        if k.sum() < 5:
            return dict(n=int(k.sum()))
        c = np.where(side_home[k], os_[k] - cs[k], cs[k] - os_[k])
        bm = boot_means(dates[k], c)
        pc, _, pushc = profit(side_home[k], ats[k])
        po, _, pusho = profit(side_home[k], ats_open[k])
        toward = float((c > 0).mean())
        against = float((c < 0).mean())
        return dict(n=int(k.sum()), mean_clv_pts=float(c.mean()),
                    clv_ci95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                    share_moved_toward_bet=toward, share_moved_against_bet=against,
                    roi_settled_close=float(pc.mean()), roi_settled_open=float(po.mean()),
                    mean_abs_line=float(np.abs(cs[k]).mean()))
    ex["pocket1_clv_oos_power"] = clv_block(pocket, bet_home_p)
    ex["pocket1_clv_all_seasons_power_fixed_thr"] = None
    # pocket defined per period with its own threshold for pre-period not possible for open (no opens before 2024)
    # all 2024-2027 power with OOS threshold? use per-season? Use the OOS-power threshold for 2024+ consistency: recompute on 2024-2027 eligible
    fin_o = has_open & power & c0["ok"]
    thr_o = np.nanquantile(np.abs(net0[fin_o]), 0.8)
    ex["pocket1_clv_2024_2027_power_own_top20"] = clv_block(fin_o & (np.abs(net0) >= thr_o), bet_home_p)
    ex["pocket1_clv_2024_2027_all_tiers_top20"] = None
    fin_oa = has_open & c0["ok"]
    thr_oa = np.nanquantile(np.abs(net0[fin_oa]), 0.8)
    ex["pocket1_clv_2024_2027_all_tiers_top20"] = clv_block(fin_oa & (np.abs(net0) >= thr_oa), bet_home_p)
    # CLV by season for pocket
    clv_season = []
    for s in [2024, 2025, 2026, 2027]:
        k = pocket & has_open & (m.season.values == s)
        if k.sum():
            c = np.where(bet_home_p[k], os_[k] - cs[k], cs[k] - os_[k])
            po, _, _ = profit(bet_home_p[k], ats_open[k])
            pc, _, _ = profit(bet_home_p[k], ats[k])
            clv_season.append(dict(season=int(s), n=int(k.sum()), mean_clv=float(c.mean()), roi_close=float(pc.mean()),
                                   roi_open=float(po.mean())))
    ex["pocket1_clv_by_season"] = clv_season
    # does the pocket bet WITH or AGAINST the move? Compare to market-move baseline: share of games where line moved
    ex["open_close_move_stats_power_2024_27"] = dict(
        n=int((has_open & power).sum()),
        mean_abs_move=float(np.nanmean(np.abs(cs - os_)[has_open & power])),
        share_moved=float(np.nanmean((cs != os_)[has_open & power])))

    # multi-book vs single-book
    nb = m.n_books_spread.values
    splits = {}
    def split_eval(msk, side_home, groups):
        out = {}
        for gname, gm in groups.items():
            k = msk & gm
            if k.sum() >= 5:
                out[gname] = summarize(dates[k], side_home[k], ats[k])
            else:
                out[gname] = dict(n_bets=int(k.sum()))
        return out
    month = m.month.values
    stype = m.season_type.values
    neutral = m.neutral.values == 1
    bet_is_fav = np.where(bet_home_p, cs < 0, cs > 0)
    groups1 = {
        "multibook_2022_2024(>=3 books)": oos & (nb >= 3),
        "singlebook_2025_2027(<3 books)": oos & (nb < 3),
        "bet_on_home": bet_home_p & ~neutral,
        "bet_on_away": ~bet_home_p & ~neutral,
        "neutral_site": neutral,
        "bet_on_favorite": bet_is_fav & (cs != 0),
        "bet_on_underdog": ~bet_is_fav & (cs != 0),
        "postseason_season_type3": stype == 3,
        "regular_season": stype == 2,
        "nov_dec": np.isin(month, [11, 12]),
        "jan_apr": ~np.isin(month, [11, 12]),
        "march_april": np.isin(month, [3, 4]),
        "conference_games": (m.home_conf_id.values == m.away_conf_id.values) & (stype == 2),
        "non_conference_regular": (m.home_conf_id.values != m.away_conf_id.values) & (stype == 2),
    }
    ex["pocket1_splits_oos"] = split_eval(pocket, bet_home_p, groups1)
    # pre period with its own threshold for stability comparison
    fin_pre_p = pre & power & c0["ok"]
    thr_pre = np.nanquantile(np.abs(net0[fin_pre_p]), 0.8)
    pocket_pre = fin_pre_p & (np.abs(net0) >= thr_pre)
    ex["pocket1_splits_pre"] = split_eval(pocket_pre, bet_home_p, {k: v for k, v in groups1.items() if not k.startswith(("multibook", "singlebook"))})
    ex["pocket1_by_season_oos"] = by_season(m, pd.Series(pocket, index=m.index), bet_home_p, ats)
    ex["pocket1_by_season_pre"] = by_season(m, pd.Series(pocket_pre, index=m.index), bet_home_p, ats)
    # books distribution for pocket
    ex["pocket1_n_books_by_season"] = {int(s): float(np.median(nb[pocket & (m.season.values == s)])) for s in OOS if (pocket & (m.season.values == s)).any()}
    # spread juice actually available: use stored? skip
    res["execution_pocket1"] = ex
    print("exec1", round(time.time() - t0), flush=True)

    # ---------- 4. residual ridge |edge| >= 1
    p2 = {}
    bet2 = oos & (np.abs(rr) >= 1) & np.isfinite(rr)
    side2 = rr > 0
    p2["oos_overall"] = summarize(dates[bet2], side2[bet2], ats[bet2])
    p2["by_season_oos"] = by_season(m, pd.Series(bet2, index=m.index), side2, ats)
    bet2_pre = pre & (np.abs(rr) >= 1) & np.isfinite(rr)
    p2["pre_overall"] = summarize(dates[bet2_pre], side2[bet2_pre], ats[bet2_pre])
    p2["by_season_pre"] = by_season(m, pd.Series(bet2_pre, index=m.index), side2, ats)
    bet_is_fav2 = np.where(side2, cs < 0, cs > 0)
    groups2 = dict(groups1)
    groups2.update({
        "bet_on_home": side2 & ~neutral, "bet_on_away": ~side2 & ~neutral,
        "bet_on_favorite": bet_is_fav2 & (cs != 0), "bet_on_underdog": ~bet_is_fav2 & (cs != 0),
        "tier_power": power, "tier_midlow": m.tier.values == "midlow", "tier_mixed": m.tier.values == "mixed",
        "edge_1_to_1.5": np.abs(rr) < 1.5, "edge_1.5_to_2": (np.abs(rr) >= 1.5) & (np.abs(rr) < 2), "edge_ge2": np.abs(rr) >= 2,
        "early_season_min_games_lt5": np.minimum(m.h_season_games.values, m.a_season_games.values) < 5,
        "min_games_5_to_9": (np.minimum(m.h_season_games.values, m.a_season_games.values) >= 5) & (np.minimum(m.h_season_games.values, m.a_season_games.values) < 10),
        "min_games_ge10": np.minimum(m.h_season_games.values, m.a_season_games.values) >= 10,
    })
    p2["splits_oos"] = split_eval(bet2, side2, groups2)
    p2["clv"] = clv_block(bet2, side2)
    cl2 = []
    for s in [2024, 2025, 2026, 2027]:
        k = bet2 & has_open & (m.season.values == s)
        if k.sum():
            c = np.where(side2[k], os_[k] - cs[k], cs[k] - os_[k])
            po, _, _ = profit(side2[k], ats_open[k])
            pc, _, _ = profit(side2[k], ats[k])
            cl2.append(dict(season=int(s), n=int(k.sum()), mean_clv=float(c.mean()), roi_close=float(pc.mean()), roi_open=float(po.mean())))
    p2["clv_by_season"] = cl2
    # threshold sensitivity of residual ridge
    thr_rows = []
    for th in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5]:
        for label, per in [("oos", oos), ("pre", pre)]:
            k = per & (np.abs(rr) >= th if th > 0 else np.abs(rr) > 1e-9) & np.isfinite(rr)
            prof, win, push = profit(side2[k], ats[k])
            thr_rows.append(dict(threshold=th, period=label, n=int(k.sum()), roi=float(prof.mean()),
                                 win_rate=float((win & ~push).sum() / max((~push).sum(), 1))))
    p2["threshold_sensitivity"] = thr_rows
    # overlap with pocket 1
    ov = bet2 & pocket
    p2["overlap_with_pocket1"] = dict(n=int(ov.sum()), roi=float(profit(side2[ov], ats[ov])[0].mean()) if ov.sum() else np.nan,
                                      share_of_pocket1=float(ov.sum() / max(pocket.sum(), 1)),
                                      agree_side_share=float((side2[ov] == bet_home_p[ov]).mean()) if ov.sum() else np.nan)
    res["pocket2"] = p2
    print("pocket2", round(time.time() - t0), flush=True)

    # ---------- 4b. what drives residual ridge |edge| >= 1: refit ridge variants
    import ncaab_midmajor_spreads_falsification as base
    X = base.spread_features(m)
    y_res = (m.margin + m.close_spread).values
    hp = {h["season"]: h["resid"]["ridge_alpha"] for h in json.load(open(SRC / "results.json"))["spread_hyperparams"]}

    def ridge_wf(Xf):
        pred = np.full(len(m), np.nan)
        coefs = {}
        Xv = Xf.values.astype(float)
        for season in range(base.FIRST_MODEL_SEASON + 1, 2028):
            for wk in sorted(m.loc[m.season == season, "week"].unique()):
                te = ((m.season == season) & (m.week == wk)).values
                tr = ((m.season >= base.FIRST_MODEL_SEASON) & ((m.season < season) | ((m.season == season) & (m.week < wk)))).values
                pred[te] = base.ridge_fit_predict(Xv[tr], y_res[tr], Xv[te], hp[season])
            # standardized coefficients fit on all data before this season (for interpretation)
            tr = ((m.season >= base.FIRST_MODEL_SEASON) & (m.season < season)).values
            A = Xv[tr].copy()
            med = np.nanmedian(A, 0)
            inds = np.where(np.isnan(A))
            A[inds] = np.take(med, inds[1])
            mu, sd = A.mean(0), A.std(0)
            sd[sd == 0] = 1
            A = (A - mu) / sd
            k = A.shape[1]
            beta = np.linalg.solve(A.T @ A + hp[season] * np.eye(k), A.T @ (y_res[tr] - y_res[tr].mean()))
            coefs[int(season)] = {c: float(b) for c, b in zip(Xf.columns, beta)}
        return pred, coefs

    variants = {
        "full": list(X.columns),
        "no_3pt_luck": [c for c in X.columns if c not in ("fg3_luck_diff", "ofg3_luck_diff")],
        "no_luck_no_rest": [c for c in X.columns if c not in ("fg3_luck_diff", "ofg3_luck_diff", "rest_diff", "b2b_diff", "g3_diff", "g7_diff")],
        "market_only_close_not_included__ratings_hca_tier": ["adj_net_diff", "adj_o_diff", "adj_d_diff", "home_court", "pace_sum",
                                                            "min_season_games", "midlow", "power", "adj_net_diff_x_midlow", "conf_game"],
        "luck_and_market_structure_only": ["fg3_luck_diff", "ofg3_luck_diff", "home_court", "min_season_games", "midlow", "power", "conf_game"],
    }
    p2v = {}
    stored = m.sp_resid_ridge.values
    for vn, cols in variants.items():
        pred, coefs = ridge_wf(X[cols])
        chk = float(np.nanmax(np.abs(pred - stored))) if vn == "full" else None
        out = dict(cols=cols, max_abs_diff_vs_stored_full=chk, coefs_by_season=coefs)
        for label, per in [("oos", oos), ("pre", pre)]:
            k = per & np.isfinite(pred) & (np.abs(pred) >= 1.0)
            st = summarize(dates[k], pred[k] > 0, ats[k])
            st["by_season"] = by_season(m, pd.Series(k, index=m.index), pred > 0, ats)
            out[label] = st
            kk = k & has_open
            if kk.sum() > 5:
                c = np.where(pred[kk] > 0, os_[kk] - cs[kk], cs[kk] - os_[kk])
                po, _, _ = profit(pred[kk] > 0, ats_open[kk])
                out[label + "_clv"] = dict(n=int(kk.sum()), mean_clv=float(c.mean()), roi_open=float(po.mean()))
            for bn, bm_ in [("multibook", nb >= 3), ("singlebook", nb < 3)]:
                kb = k & bm_
                if kb.sum() > 5:
                    out[label + "_" + bn] = summarize(dates[kb], pred[kb] > 0, ats[kb], boot=False)
        # agreement with full model bets
        kf = oos & np.isfinite(stored) & (np.abs(stored) >= 1)
        kv = oos & np.isfinite(pred) & (np.abs(pred) >= 1)
        out["oos_bet_overlap_with_full"] = dict(full_bets=int(kf.sum()), variant_bets=int(kv.sum()), both=int((kf & kv).sum()),
                                                corr_pred_full=float(np.corrcoef(pred[oos & np.isfinite(pred)], stored[oos & np.isfinite(pred)])[0, 1]))
        p2v[vn] = out
        print("variant", vn, round(time.time() - t0), flush=True)
    res["pocket2"]["ridge_variants"] = p2v

    # feature contribution decomposition on OOS |edge|>=1 bets: contribution = standardized coef * standardized feature
    full_coefs = p2v["full"]["coefs_by_season"]
    contrib = {c: np.full(len(m), np.nan) for c in X.columns}
    Xv = X.values.astype(float)
    for season in range(2020, 2028):
        tr = ((m.season >= base.FIRST_MODEL_SEASON) & (m.season < season)).values
        A = Xv[tr].copy()
        med = np.nanmedian(A, 0)
        inds = np.where(np.isnan(A))
        A[inds] = np.take(med, inds[1])
        mu, sd = A.mean(0), A.std(0)
        sd[sd == 0] = 1
        B = Xv.copy()
        inds = np.where(np.isnan(B))
        B[inds] = np.take(med, inds[1])
        Bs = (B - mu) / sd
        sel = (m.season == season).values
        for j, c in enumerate(X.columns):
            contrib[c][sel] = Bs[sel, j] * full_coefs[season][c]
    kb = oos & np.isfinite(stored) & (np.abs(stored) >= 1)
    groups_c = {
        "ratings (adj_net/o/d, x midlow)": ["adj_net_diff", "adj_o_diff", "adj_d_diff", "adj_net_diff_x_midlow"],
        "home_court": ["home_court"],
        "pace": ["pace_sum"],
        "rest/fatigue": ["rest_diff", "b2b_diff", "g3_diff", "g7_diff"],
        "3pt luck (off + opp allowed)": ["fg3_luck_diff", "ofg3_luck_diff"],
        "season progress": ["min_season_games"],
        "tier/conf flags": ["midlow", "power", "conf_game"],
    }
    cd = {}
    for gname, cols in groups_c.items():
        cc_ = np.sum([contrib[c][kb] for c in cols], axis=0)
        aligned = cc_ * np.sign(stored[kb])
        cd[gname] = dict(mean_abs_contribution=float(np.mean(np.abs(cc_))),
                         mean_contribution_in_bet_direction=float(np.mean(aligned)),
                         share_of_bets_where_group_supports_bet=float(np.mean(aligned > 0)))
    # dominant group per bet
    G = np.column_stack([np.sum([contrib[c][kb] for c in cols], axis=0) * np.sign(stored[kb]) for cols in groups_c.values()])
    dom = np.argmax(G, axis=1)
    cd["dominant_group_share"] = {gname: float(np.mean(dom == j)) for j, gname in enumerate(groups_c)}
    # ROI by dominant group
    prof_b, _, _ = profit(stored[kb] > 0, ats[kb])
    cd["roi_by_dominant_group"] = {gname: dict(n=int((dom == j).sum()), roi=float(prof_b[dom == j].mean()) if (dom == j).sum() else np.nan)
                                   for j, gname in enumerate(groups_c)}
    # neutral-site share among bets and HCA contribution
    cd["neutral_share_among_bets"] = float((m.neutral.values[kb] == 1).mean())
    cd["neutral_share_all_oos"] = float((m.neutral.values[oos] == 1).mean())
    cd["early_share_among_bets_min_games_lt5"] = float((np.minimum(m.h_season_games.values, m.a_season_games.values)[kb] < 5).mean())
    cd["early_share_all_oos_min_games_lt5"] = float((np.minimum(m.h_season_games.values, m.a_season_games.values)[oos] < 5).mean())
    # correlation of edge with open-to-close move (does edge follow the move?)
    ko = kb & has_open
    move_home = (os_ - cs)  # positive = close moved toward home
    cd["corr_edge_with_open_minus_close_home_persp"] = float(np.corrcoef(stored[ko], move_home[ko])[0, 1])
    res["pocket2"]["contribution_decomposition_oos"] = cd

    # ---------- fixed-threshold forward protocol candidates: thresholds frozen from OOS power distribution
    fwd = {}
    thr_fixed = float(thr_oos)
    fwd["pocket1_fixed_threshold_abs_net"] = thr_fixed
    k = power & c0["ok"] & (np.abs(net0) >= thr_fixed)
    fwd["pocket1_fixed_thr_by_season_all"] = by_season(m, pd.Series(k, index=m.index), side_fade, ats)
    # expanding-window threshold: threshold for season s = 80th pct of |net| over prior power eligible games (no look-ahead)
    exp_rows = []
    exp_mask = np.zeros(len(m), bool)
    for s_ in range(2020, 2028):
        hist = (m.season.values < s_) & (m.season.values >= 2019) & power & c0["ok"]
        if hist.sum() < 100:
            continue
        th = np.nanquantile(np.abs(net0[hist]), 0.8)
        kk = (m.season.values == s_) & power & c0["ok"] & (np.abs(net0) >= th)
        exp_mask |= kk
        prof, _, _ = profit(side_fade[kk], ats[kk])
        exp_rows.append(dict(season=int(s_), threshold=float(th), n=int(kk.sum()), roi=float(prof.mean()) if kk.sum() else np.nan))
    fwd["pocket1_expanding_threshold_by_season"] = exp_rows
    ko = exp_mask & oos
    fwd["pocket1_expanding_threshold_oos"] = summarize(dates[ko], side_fade[ko], ats[ko])
    # Jan-Apr only variant (post-hoc slice) with expanding threshold
    kj = ko & ~np.isin(month, [11, 12])
    fwd["pocket1_expanding_threshold_oos_jan_apr"] = summarize(dates[kj], side_fade[kj], ats[kj])
    kp = exp_mask & pre
    fwd["pocket1_expanding_threshold_pre"] = summarize(dates[kp], side_fade[kp], ats[kp])
    res["forward_protocol_inputs"] = fwd

    json.dump(res, open(OUT / "audit_results.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print("done part1", round(time.time() - t0))


if __name__ == "__main__":
    main()
