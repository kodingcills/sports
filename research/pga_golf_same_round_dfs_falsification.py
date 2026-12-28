#!/usr/bin/env python3
"""
Multi-year causal OOS falsification of PGA Tour same-round / same-wave (AM vs PM)
Round Strokes and Birdies DFS pick'em correlation stacks, 2015-2026.

Six distinct golfers in the same tournament round are individual competitors, but they share the
same course setup and weather. If a round plays harder than the lines expect, all six Round Strokes
legs move MORE (and Birdies LESS) together.

Data: ESPN public PGA Tour scoreboard JSON (hole-by-hole), compacted to data/spl167/pga_rounds.parquet.
Raw JSON was never written to disk (parsed in memory).
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path("/Users/tofuinparis/Projects/sports")
DATA_DIR = ROOT / "data" / "spl167"
PANEL = DATA_DIR / "pga_rounds.parquet"
SUMMARY = DATA_DIR / "results_summary.json.gz"

N_BOOT = 2000
N_REP = 25
SEED = 16701
ROLL_N = 30
MIN_PRIOR = 8
SHRINK_K = 5.0

PAYOUTS = {
    "PP6F": {6: 25.0, 5: 2.0, 4: 0.4},
    "PP6P": {6: 37.5},
    "PP5F": {5: 10.0, 4: 2.0, 3: 0.4},
    "UD5I": {5: 10.0, 4: 2.5},
}
REGIMES = ("oos_exact_50", "oos_exact_485", "oos_exact_470", "wy_exact_485", "cal_disc_50")


def slip_roi(hits, pay, top_hc=1.0, scale=1.0):
    top = max(pay)
    out = np.zeros(len(hits))
    for k, m in pay.items():
        out[hits == k] = m * scale * (top_hc if k == top else 1.0)
    return out - 1.0


def breakevens(hits, pay):
    top = max(pay)
    p_top = float(np.mean(hits == top))
    non_top = sum(float(np.mean(hits == k)) * m for k, m in pay.items() if k != top)
    tot = non_top + p_top * pay[top]
    return ((1.0 - non_top) / p_top if p_top > 0 else float("inf")), (1.0 / tot if tot > 0 else float("inf"))


def cluster_sums(vals, clusters):
    uc, inv = np.unique(clusters, return_inverse=True)
    return uc, np.bincount(inv, weights=vals, minlength=len(uc)), np.bincount(inv, minlength=len(uc)).astype(float)


def boot_ci(vals, clusters, rng):
    if len(vals) == 0:
        return float("nan"), float("nan")
    uc, s, n = cluster_sums(vals, clusters)
    if len(uc) < 2:
        return float(np.mean(vals)), float(np.mean(vals))
    idx = rng.integers(0, len(uc), size=(N_BOOT, len(uc)))
    bm = s[idx].sum(1) / np.maximum(n[idx].sum(1), 1.0)
    return float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


def diff_boot(v1, c1, v2, c2, rng):
    uc = np.unique(np.concatenate([c1, c2]))
    cmap = {c: i for i, c in enumerate(uc)}
    n_c = len(uc)

    def agg(v, c):
        i = np.array([cmap[x] for x in c])
        return np.bincount(i, weights=v, minlength=n_c), np.bincount(i, minlength=n_c).astype(float)
    s1, n1 = agg(v1, c1); s2, n2 = agg(v2, c2)
    idx = rng.integers(0, n_c, size=(N_BOOT, n_c))
    dd = s1[idx].sum(1) / np.maximum(n1[idx].sum(1), 1) - s2[idx].sum(1) / np.maximum(n2[idx].sum(1), 1)
    return float(np.mean(v1) - np.mean(v2)), float(np.quantile(dd, 0.025)), float(np.quantile(dd, 0.975))


def summarize(hits, cl_round, cl_tourn, pay_name, leg_hrs, rng, ctrl=None):
    pay = PAYOUTS[pay_name]
    top = max(pay)
    roi = slip_roi(hits, pay)
    lo, hi = boot_ci(roi, cl_round, rng)
    tlo, thi = boot_ci(roi, cl_tourn, rng)
    be_top, be_scale = breakevens(hits, pay)
    out = {
        "payout": pay_name, "n_slips": int(len(hits)),
        "n_round_clusters": int(len(np.unique(cl_round))), "n_tourn_clusters": int(len(np.unique(cl_tourn))),
        "mean_leg_hr": float(np.mean(leg_hrs)), "roi": float(np.mean(roi)),
        "ci_round": [lo, hi], "ci_tourn": [tlo, thi],
        "p_top": float(np.mean(hits == top)),
        "lift": float(np.mean(hits == top)) / max(float(np.prod(leg_hrs)), 1e-12),
        "be_top": be_top, "be_scale": be_scale,
        "hit_dist": {int(k): float(np.mean(hits == k)) for k in range(top + 1)},
        "hc_top": {f"{h:.2f}": float(np.mean(slip_roi(hits, pay, top_hc=h))) for h in (0.85, 0.75, 0.65, 0.55)},
        "hc_all": {f"{h:.2f}": float(np.mean(slip_roi(hits, pay, scale=h))) for h in (0.85, 0.75, 0.65, 0.55)},
    }
    if ctrl is not None and len(ctrl[0]):
        croi = slip_roi(ctrl[0], pay)
        dm, dlo, dhi = diff_boot(roi, cl_tourn, croi, ctrl[1], rng)
        out["diff_vs_ctrl"] = {"diff": dm, "ci_lo": dlo, "ci_hi": dhi, "ctrl_roi": float(np.mean(croi))}
    return out


# ----------------------------------------------------------------------------- causal features
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["event_start", "event_id", "rnd", "player_id"]).reset_index(drop=True)
    hist_tp = defaultdict(lambda: deque(maxlen=ROLL_N))
    hist_b = defaultdict(lambda: deque(maxlen=ROLL_N))
    n_prior = defaultdict(int)
    course_tp = defaultdict(list)   # course_key -> list of (event_end, mean to_par)
    course_b = defaultdict(list)
    g_tp_sum = 0.0; g_b_sum = 0.0; g_n = 0
    feats = {k: np.full(len(df), np.nan) for k in ("roll_tp", "roll_b", "n_prior", "course_tp", "course_b", "course_n_prior_editions", "glob_tp", "glob_b")}
    # process in chronological order of event start; events starting on the same day are updated together
    for start, day in df.groupby("event_start", sort=True):
        pending = []
        for eid, ev in day.groupby("event_id", sort=False):
            ck = ev.course_key.iloc[0]
            glob_tp = g_tp_sum / g_n if g_n else 0.0
            glob_b = g_b_sum / g_n if g_n else 4.0
            prior_ed = [x for x in course_tp[ck]]
            c_tp = float(np.mean([x[1] for x in prior_ed])) if prior_ed else glob_tp
            prior_b = course_b[ck]
            c_b = float(np.mean([x[1] for x in prior_b])) if prior_b else glob_b
            for i in ev.index:
                p = df.at[i, "player_id"]
                h = hist_tp[p]
                n = len(h)
                rt = float(np.mean(h)) if n else glob_tp
                # shrink short histories toward the causal global mean
                feats["roll_tp"][i] = (n * rt + SHRINK_K * glob_tp) / (n + SHRINK_K)
                hb = [x for x in hist_b[p] if not np.isnan(x)]
                rb = float(np.mean(hb)) if hb else glob_b
                feats["roll_b"][i] = (len(hb) * rb + SHRINK_K * glob_b) / (len(hb) + SHRINK_K)
                feats["n_prior"][i] = n_prior[p]
                feats["course_tp"][i] = c_tp
                feats["course_b"][i] = c_b
                feats["course_n_prior_editions"][i] = len(prior_ed)
                feats["glob_tp"][i] = glob_tp
                feats["glob_b"][i] = glob_b
            pending.append((eid, ev))
        for eid, ev in pending:
            ck = ev.course_key.iloc[0]
            for i in ev.index:
                p = df.at[i, "player_id"]
                hist_tp[p].append(float(df.at[i, "to_par"]))
                b = df.at[i, "birdies"]
                hist_b[p].append(float(b) if pd.notna(b) else np.nan)
                n_prior[p] += 1
            g_tp_sum += float(ev.to_par.sum()); g_n += len(ev)
            bb = ev.birdies.dropna()
            g_b_sum += float(bb.sum())
            course_tp[ck].append((start, float(ev.to_par.mean())))
            if len(bb):
                course_b[ck].append((start, float(bb.mean())))
    for k, v in feats.items():
        df[k] = v
    # birdie global count mismatch is irrelevant (only used for means); recompute glob_b properly not needed
    return df


def design(p, stat, use_course=True):
    cols = [np.ones(len(p))]
    if stat == "strokes":
        cols += [p.roll_tp.to_numpy(float), p.par.to_numpy(float)]
        if use_course:
            cols.append(p.course_tp.to_numpy(float))
    else:
        cols += [p.roll_b.to_numpy(float), p.par.to_numpy(float)]
        if use_course:
            cols.append(p.course_b.to_numpy(float))
    for r in (2, 3, 4):
        cols.append((p.rnd == r).to_numpy(float))
    cols.append(np.log1p(p.n_prior.to_numpy(float)))
    return np.column_stack(cols).astype(float)


def fit(p, stat, is_mask, use_course=True, y=None):
    y = p[stat].to_numpy(float) if y is None else y
    X = design(p, stat, use_course)
    beta, *_ = np.linalg.lstsq(X[is_mask], y[is_mask], rcond=None)
    pred = X @ beta
    return pred, beta


def r2(y, pr):
    return float(1 - np.sum((y - pr) ** 2) / np.sum((y - y.mean()) ** 2))


def disc_lines(y, pred, is_mask):
    best, err = 0.0, 9.0
    for dlt in np.linspace(-6, 6, 1201):
        hr = np.mean(y[is_mask] > np.floor(pred[is_mask] + dlt) + 0.5)
        if abs(hr - 0.5) < err:
            err, best = abs(hr - 0.5), float(dlt)
    return np.floor(pred + best) + 0.5, best


def make_legs(p, stat, resid_col, regime, rng):
    """Return dict with 'O' and 'U' boolean arrays. Exact regimes use pooled-OOS residual quantiles."""
    y = p[stat].to_numpy(float)
    if regime == "cal_disc_50":
        ln = p[f"{stat}_line_disc"].to_numpy(float).copy()
        # variant-adjusted discrete lines: shift each line by the variant's prediction adjustment
        # (oracle: realized tournament mean residual; priorcourse: prior-edition course re-centring)
        adj = p[f"{stat}_resid"].to_numpy(float) - p[resid_col].to_numpy(float)
        ln = ln + adj
        return {"O": y > ln, "U": y < ln}
    res = p[resid_col].to_numpy(float)
    O = np.zeros(len(p), bool); U = np.zeros(len(p), bool)
    if regime == "wy_exact_485":
        for _, g in p.groupby("year"):
            idx = g.index.to_numpy()
            rr = res[idx]
            hi = np.quantile(rr, 1 - 0.485); lo = np.quantile(rr, 0.485)
            jit = rr + rng.normal(0, 1e-6, len(idx))
            O[idx] = jit > hi; U[idx] = jit < lo
        return {"O": O, "U": U}
    q = {"oos_exact_50": 0.50, "oos_exact_485": 0.485, "oos_exact_470": 0.47}[regime]
    hi = np.quantile(res, 1 - q); lo = np.quantile(res, q)
    jit = res + rng.normal(0, 1e-6, len(p))
    return {"O": jit > hi, "U": jit < lo}


# ----------------------------------------------------------------------------- grouping
def groups_same_round(p, rounds, k, rng, n_rep=N_REP):
    """Yield list of (row positions array of shape (n_groups, k), round key) pooled over n_rep draws."""
    out = []
    for _ in range(n_rep):
        for rk, idx in rounds.items():
            if len(idx) < k:
                continue
            out.append(rng.choice(idx, size=k, replace=False))
    return np.array(out, dtype=int) if out else np.zeros((0, k), int)


def groups_cross(p, round_keys, k, rng, n_draws, by_year=True):
    """k golfers from k distinct tournaments (same calendar year when possible)."""
    rk_year = {rk: p.year.to_numpy()[idx[0]] for rk, idx in round_keys.items()}
    years = defaultdict(list)
    for rk in round_keys:
        years[rk_year[rk]].append(rk)
    allk = list(round_keys)
    out = []
    for _ in range(n_draws):
        y = rng.choice(list(years))
        pool = years[y] if len(years[y]) >= k else allk
        chosen = rng.choice(len(pool), size=k, replace=False)
        out.append([rng.choice(round_keys[pool[c]]) for c in chosen])
    return np.array(out, dtype=int)


def wave_groups(p, wave_rounds, rng, n_rep=N_REP, k_each=3):
    out = []
    for _ in range(n_rep):
        for rk, (am, pm) in wave_rounds.items():
            if len(am) < k_each or len(pm) < k_each:
                continue
            a = rng.choice(am, size=k_each, replace=False)
            b = rng.choice(pm, size=k_each, replace=False)
            out.append(np.concatenate([a, b]))
    return np.array(out, dtype=int) if out else np.zeros((0, 2 * k_each), int)


def same_wave_groups(p, wave_rounds, rng, n_rep=N_REP, k=6):
    out = []
    for _ in range(n_rep):
        for rk, (am, pm) in wave_rounds.items():
            for w in (am, pm):
                if len(w) >= k:
                    out.append(rng.choice(w, size=k, replace=False))
    return np.array(out, dtype=int) if out else np.zeros((0, k), int)


def hits_all(groups, legs, side):
    if len(groups) == 0:
        return np.zeros(0, int)
    return legs[side][groups].sum(1)


def hits_diff(groups, legs, n_am=3):
    # first n_am columns are AM golfers (LESS on strokes), rest PM golfers (MORE on strokes)
    return legs["U"][groups[:, :n_am]].sum(1) + legs["O"][groups[:, n_am:]].sum(1)


# ----------------------------------------------------------------------------- correlations
def pair_corr(p, resid_col, group_col, demean_col=None, max_pairs_per_group=4000, rng=None):
    x = p[resid_col].to_numpy(float).copy()
    if demean_col is not None:
        x = x - p.groupby(demean_col)[resid_col].transform("mean").to_numpy(float)
    A, B = [], []
    for _, idx in p.groupby(group_col).indices.items():
        if len(idx) < 2:
            continue
        ii, jj = np.triu_indices(len(idx), 1)
        if len(ii) > max_pairs_per_group:
            sel = rng.choice(len(ii), max_pairs_per_group, replace=False)
            ii, jj = ii[sel], jj[sel]
        A.append(x[idx[ii]]); B.append(x[idx[jj]])
    A = np.concatenate(A); B = np.concatenate(B)
    # symmetric
    a = np.concatenate([A, B]); b = np.concatenate([B, A])
    pear = float(np.corrcoef(a, b)[0, 1])
    spear = float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    return {"pearson": pear, "spearman": spear, "n_pairs": int(len(A))}


def binary_phi(p, legs, side, group_col, rng, max_pairs_per_group=4000):
    x = legs[side].astype(float)
    A, B = [], []
    for _, idx in p.groupby(group_col).indices.items():
        if len(idx) < 2:
            continue
        ii, jj = np.triu_indices(len(idx), 1)
        if len(ii) > max_pairs_per_group:
            sel = rng.choice(len(ii), max_pairs_per_group, replace=False)
            ii, jj = ii[sel], jj[sel]
        A.append(x[idx[ii]]); B.append(x[idx[jj]])
    A = np.concatenate(A); B = np.concatenate(B)
    a = np.concatenate([A, B]); b = np.concatenate([B, A])
    return float(np.corrcoef(a, b)[0, 1])


def variance_decomp(p, resid_col):
    r = p[resid_col]
    tm = p.groupby("event_id")[resid_col].transform("mean")
    rm = p.groupby("rk")[resid_col].transform("mean")
    tot = float(r.var())
    return {
        "total_var": tot,
        "between_tournament_share": float(tm.var() / tot),
        "between_round_within_tournament_share": float((rm - tm).var() / tot),
        "within_round_share": float((r - rm).var() / tot),
        "sd_round_mean_within_tourn": float((rm - tm).groupby(p.rk).first().std()),
        "sd_tourn_mean": float(tm.groupby(p.event_id).first().std()),
    }


# ----------------------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_parquet(PANEL)
    df["event_start"] = pd.to_datetime(df.event_start)
    S = {"data": {}}
    S["data"]["player_rounds"] = int(len(df))
    S["data"]["tournaments"] = int(df.event_id.nunique())
    S["data"]["tournament_rounds"] = int(df.groupby(["event_id", "rnd"]).ngroups)
    S["data"]["date_min"] = str(df.event_start.min().date())
    S["data"]["date_max"] = str(df.event_start.max().date())
    S["data"]["by_year"] = {int(y): {"rows": int(len(g)), "events": int(g.event_id.nunique())} for y, g in df.groupby("year")}
    S["data"]["birdies_missing"] = int(df.birdies.isna().sum())

    df = build_features(df)
    df["rk"] = df.event_id.astype(str) + "_R" + df.rnd.astype(str)

    # chronological split by tournament: ~40% of tournaments IS
    ev = df.groupby("event_id").event_start.min().sort_values()
    n_is_ev = int(round(0.40 * len(ev)))
    split_date = ev.iloc[n_is_ev]
    df["is_oos"] = df.event_start >= split_date
    S["split"] = {"split_date": str(split_date.date()), "is_tournaments": int((ev < split_date).sum()),
                  "oos_tournaments": int((ev >= split_date).sum())}

    prim = df.n_prior >= MIN_PRIOR
    S["split"]["primary_is_rows"] = int((prim & ~df.is_oos).sum())
    S["split"]["primary_oos_rows"] = int((prim & df.is_oos).sum())

    results = {}
    line_info = {}
    # ---------------- line models
    for stat in ("strokes", "birdies"):
        ok = df[stat].notna()
        is_fit = (~df.is_oos & prim & ok).to_numpy()
        pred, beta = fit(df, stat, is_fit, use_course=True)
        pred_nc, beta_nc = fit(df, stat, is_fit, use_course=False)
        df[f"{stat}_pred"] = pred
        df[f"{stat}_pred_nocourse"] = pred_nc
        y = df[stat].to_numpy(float)
        ln, shift = disc_lines(np.nan_to_num(y, nan=-999), pred, is_fit)
        df[f"{stat}_line_disc"] = ln
        oos_m = (df.is_oos & prim & ok).to_numpy()
        is_m = is_fit
        line_info[stat] = {
            "beta_course": [float(b) for b in beta], "beta_nocourse": [float(b) for b in beta_nc],
            "r2_is": r2(y[is_m], pred[is_m]), "r2_oos": r2(y[oos_m], pred[oos_m]),
            "mae_oos": float(np.mean(np.abs(y[oos_m] - pred[oos_m]))),
            "r2_is_nocourse": r2(y[is_m], pred_nc[is_m]), "r2_oos_nocourse": r2(y[oos_m], pred_nc[oos_m]),
            "mae_oos_nocourse": float(np.mean(np.abs(y[oos_m] - pred_nc[oos_m]))),
            "disc_shift": shift,
            "disc_oos_more_rate": float(np.mean(y[oos_m] > ln[oos_m])), "disc_oos_less_rate": float(np.mean(y[oos_m] < ln[oos_m])),
        }
        df[f"{stat}_resid"] = y - pred
        df[f"{stat}_resid_nocourse"] = y - pred_nc
        # oracle: remove realized tournament mean residual (tournament-level course/week difficulty)
        tm = df.groupby("event_id")[f"{stat}_resid"].transform("mean")
        df[f"{stat}_resid_oracle"] = df[f"{stat}_resid"] - tm
        # causal prior-edition: remove tournament-level error predicted by nothing; instead subtract
        # (prior-edition course mean - model's implied level) -> approximated by demeaning with prior course deviation
        # realized round-mean oracle (upper bound of what a sharp book could know pre-round: nothing about realized round mean)
    S["lines"] = line_info

    # prior-edition oracle-free stress: adjust residual by the difference between prior-edition course mean and
    # the average prediction for that tournament (removes course difficulty the book knows from history)
    for stat, ccol in (("strokes", "course_tp"), ("birdies", "course_b")):
        if stat == "strokes":
            base = df.par + df.course_tp  # prior-edition expected strokes
        else:
            base = df.course_b
        # tournament-level shift: prior expectation minus mean model prediction, applied to prediction
        tmean_base = base.groupby(df.event_id).transform("mean")
        tmean_pred = df.groupby("event_id")[f"{stat}_pred"].transform("mean")
        df[f"{stat}_resid_priorcourse"] = df[stat] - (df[f"{stat}_pred"] + (tmean_base - tmean_pred))

    # ---------------- evaluation universes
    oos = df[df.is_oos & prim].copy()
    variants = {
        "causal": "_resid",
        "nocourse": "_resid_nocourse",
        "priorcourse": "_resid_priorcourse",
        "oracle": "_resid_oracle",
    }

    def run_universe(p, stat, variant, regime, label, do_waves=True, full=True):
        p = p[p[stat].notna()].reset_index(drop=True)
        resid_col = f"{stat}{variants[variant]}"
        legs = make_legs(p, stat, resid_col, regime, rng)
        hr = {s: float(legs[s].mean()) for s in ("O", "U")}
        rounds = {rk: idx for rk, idx in p.groupby("rk").indices.items()}
        rk_of = p.rk.to_numpy(); ev_of = p.event_id.to_numpy()
        out = {"leg_hr": hr, "n_rows": int(len(p)), "n_rounds": len(rounds)}
        g6 = groups_same_round(p, rounds, 6, rng)
        g5 = groups_same_round(p, rounds, 5, rng)
        c6 = groups_cross(p, rounds, 6, rng, len(g6))
        c5 = groups_cross(p, rounds, 5, rng, len(g5))
        cl = lambda G: (rk_of[G[:, 0]], ev_of[G[:, 0]])
        res = {}
        for d in ("O", "U"):
            ctrl6 = (hits_all(c6, legs, d), ev_of[c6[:, 0]])
            ctrl5 = (hits_all(c5, legs, d), ev_of[c5[:, 0]])
            h = hits_all(g6, legs, d); cr, ct = cl(g6)
            res[f"PGA-RND-6{d}|PP6F"] = summarize(h, cr, ct, "PP6F", [hr[d]] * 6, rng, ctrl6)
            if full:
                res[f"PGA-RND-6{d}|PP6P"] = summarize(h, cr, ct, "PP6P", [hr[d]] * 6, rng, ctrl6)
                h5 = hits_all(g5, legs, d); cr5, ct5 = cl(g5)
                res[f"PGA-RND-5{d}|PP5F"] = summarize(h5, cr5, ct5, "PP5F", [hr[d]] * 5, rng, ctrl5)
                res[f"PGA-RND-5{d}|UD5I"] = summarize(h5, cr5, ct5, "UD5I", [hr[d]] * 5, rng, ctrl5)
                hc = hits_all(c6, legs, d)
                res[f"CTRL-6P-{d}|PP6F"] = summarize(hc, rk_of[c6[:, 0]], ev_of[c6[:, 0]], "PP6F", [hr[d]] * 6, rng)
                res[f"CTRL-6P-{d}|PP6P"] = summarize(hc, rk_of[c6[:, 0]], ev_of[c6[:, 0]], "PP6P", [hr[d]] * 6, rng)
                h5c = hits_all(c5, legs, d)
                res[f"CTRL-5P-{d}|PP5F"] = summarize(h5c, rk_of[c5[:, 0]], ev_of[c5[:, 0]], "PP5F", [hr[d]] * 5, rng)
        if do_waves and stat in ("strokes", "birdies"):
            wr = {}
            pw = p[p.wave_round]
            for rk, g in pw.groupby("rk"):
                am = g.index[g.wave == "AM"].to_numpy(); pm = g.index[g.wave == "PM"].to_numpy()
                wr[rk] = (am, pm)
            sw = same_wave_groups(p, wr, rng)
            dg = wave_groups(p, wr, rng)
            out["n_wave_rounds"] = len(wr)
            for d in ("O", "U"):
                if len(sw):
                    h = hits_all(sw, legs, d); cr, ct = cl(sw)
                    res[f"PGA-WAVE-6{d}|PP6F"] = summarize(h, cr, ct, "PP6F", [hr[d]] * 6, rng)
            if len(dg):
                # DIFF: 3 AM LESS + 3 PM MORE (strokes). Also reverse: 3 AM MORE + 3 PM LESS
                h = hits_diff(dg, legs); cr, ct = cl(dg)
                hrs = [hr["U"]] * 3 + [hr["O"]] * 3
                res["PGA-WAVE-DIFF|PP6F"] = summarize(h, cr, ct, "PP6F", hrs, rng)
                h2 = legs["O"][dg[:, :3]].sum(1) + legs["U"][dg[:, 3:]].sum(1)
                res["PGA-WAVE-DIFFREV|PP6F"] = summarize(h2, cr, ct, "PP6F", [hr["O"]] * 3 + [hr["U"]] * 3, rng)
        out["results"] = res
        # correlations
        corr = {}
        corr["within_round_raw"] = pair_corr(p, resid_col, "rk", None, rng=rng)
        corr["within_round_tourn_demeaned"] = pair_corr(p, resid_col, "rk", "event_id", rng=rng)
        corr["phi_more"] = binary_phi(p, legs, "O", "rk", rng)
        corr["phi_less"] = binary_phi(p, legs, "U", "rk", rng)
        pw = p[p.wave_round].copy()
        if len(pw):
            pw["wk"] = pw.rk + pw.wave
            pw = pw.reset_index(drop=True)
            corr["within_wave"] = pair_corr(pw, resid_col, "wk", None, rng=rng)
            # cross-wave pairs: corr between AM and PM golfers in same round
            A, B = [], []
            xv = pw[resid_col].to_numpy(float)
            for rk, g in pw.groupby("rk"):
                ia = g.index[g.wave == "AM"].to_numpy(); ib = g.index[g.wave == "PM"].to_numpy()
                if len(ia) and len(ib):
                    aa = rng.choice(ia, 60); bb = rng.choice(ib, 60)
                    A.append(xv[aa]); B.append(xv[bb])
            A = np.concatenate(A); B = np.concatenate(B)
            corr["cross_wave_pearson"] = float(np.corrcoef(A, B)[0, 1])
            corr["wave_mean_resid_AM"] = float(pw[pw.wave == "AM"][resid_col].mean())
            corr["wave_mean_resid_PM"] = float(pw[pw.wave == "PM"][resid_col].mean())
        corr["var_decomp"] = variance_decomp(p, resid_col)
        out["corr"] = corr
        results[label] = out
        print("done", label, {k: round(v["roi"], 4) for k, v in res.items() if k.startswith("PGA-RND-6") and k.endswith("PP6F")}, flush=True)

    for stat in ("strokes", "birdies"):
        for variant in ("causal", "nocourse", "priorcourse", "oracle"):
            for regime in REGIMES:
                run_universe(oos, stat, variant, regime, f"{stat}|{variant}|{regime}", full=(regime in ("oos_exact_485", "wy_exact_485", "cal_disc_50")))

    # year by year, primary regime, causal + oracle, strokes and birdies
    years = {}
    for stat in ("strokes", "birdies"):
        for variant in ("causal", "oracle"):
            for yr, g in oos.groupby("year"):
                lab = f"year|{stat}|{variant}|{yr}"
                run_universe(g, stat, variant, "oos_exact_485", lab, do_waves=False, full=False)
                years[lab] = results.pop(lab)
    S["years"] = years

    # R1/R2 only vs R3/R4 (cut effects) for strokes causal
    subs = {}
    for nm, mask in (("R1R2", oos.rnd.isin([1, 2])), ("R3R4", oos.rnd.isin([3, 4])), ("single_course", ~oos.multi_par_round)):
        lab = f"sub|{nm}|strokes|causal|oos_exact_485"
        run_universe(oos[mask], "strokes", "causal", "oos_exact_485", lab, do_waves=False, full=False)
        subs[lab] = results.pop(lab)
        lab = f"sub|{nm}|strokes|oracle|oos_exact_485"
        run_universe(oos[mask], "strokes", "oracle", "oos_exact_485", lab, do_waves=False, full=False)
        subs[lab] = results.pop(lab)
    S["subs"] = subs
    S["main"] = results
    S["oos_years"] = sorted(int(y) for y in oos.year.unique())
    S["oos_round_clusters"] = int(oos.rk.nunique())
    S["oos_tourn_clusters"] = int(oos.event_id.nunique())

    with gzip.open(SUMMARY, "wt") as f:
        json.dump(S, f, indent=1, default=float)
    print("saved", SUMMARY)


if __name__ == "__main__":
    main()
