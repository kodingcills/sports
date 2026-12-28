#!/usr/bin/env python3
"""
Multi-year causal OOS falsification of UFC / MMA Significant Strikes (and Total Strikes)
shared-fight-clock DFS pick'em correlation stacks, 2014-2026 (ufcstats.com via the
Greco1899/scrape_ufc_stats public GitHub mirror).

Both fighters in a bout share one fight clock: an early finish pushes BOTH fighters'
strike counts down, a full-distance fight pushes BOTH up. This tests whether
3 fights x (Fighter A + Fighter B) same-direction stacks clear DFS correlation haircuts.

Compact input: data/spl166/ufc_fights_all.parquet (1 row per fight, 1999-2026; pre-2014
fights are used only as causal fighter history). Raw CSVs are deleted after compaction.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/Users/tofuinparis/Projects/sports")
DATA_DIR = ROOT / "data" / "spl166"
PANEL_PATH = DATA_DIR / "ufc_fights_all.parquet"
SUMMARY_JSON = DATA_DIR / "results_summary.json.gz"
REPORT_PATH = ROOT / "research" / "UFC_SIGNIFICANT_STRIKES_DFS_FALSIFICATION.md"

N_BOOT = 2000
N_REP = 25  # independent random within-card partitions; slips pooled across partitions
SEED = 16601
SHRINK_K = 3.0
ROLL_N = 5
IS_START = pd.Timestamp("2014-01-01")
OOS_START = pd.Timestamp("2020-01-01")

PAYOUTS = {
    "PP6F": {6: 25.0, 5: 2.0, 4: 0.4},
    "PP6P": {6: 37.5},
    "PP5F": {5: 10.0, 4: 2.0, 3: 0.4},
    "UD5I": {5: 10.0, 4: 2.5},
    "PP4P": {4: 10.0},
    "PP4F": {4: 6.0, 3: 1.5},
}
REGIMES = ("oos_exact_50", "oos_exact_485", "oos_exact_470", "cal_disc_50")
WITHIN_YEAR_REGIMES = {"wy_exact_50": 0.50, "wy_exact_485": 0.485, "wy_exact_470": 0.47}
STATS = ("sig", "tot")
FINISH_HEAVY = {"Heavyweight", "Light Heavyweight", "Middleweight"}
DECISION_HEAVY = {"Flyweight", "Bantamweight", "W Strawweight", "W Flyweight", "W Bantamweight", "W Featherweight"}


# ----------------------------------------------------------------------------- payouts
def slip_roi(hits: np.ndarray, pay: dict, top_hc: float = 1.0, scale: float = 1.0) -> np.ndarray:
    top = max(pay)
    out = np.zeros(len(hits))
    for k, m in pay.items():
        out[hits == k] = m * scale * (top_hc if k == top else 1.0)
    return out - 1.0


def breakevens(hits: np.ndarray, pay: dict) -> Tuple[float, float]:
    top = max(pay)
    p_top = float(np.mean(hits == top))
    non_top = sum(float(np.mean(hits == k)) * m for k, m in pay.items() if k != top)
    tot = non_top + p_top * pay[top]
    be_top = (1.0 - non_top) / p_top if p_top > 0 else float("inf")
    be_scale = 1.0 / tot if tot > 0 else float("inf")
    return be_top, be_scale


def boot_ci(vals: np.ndarray, clusters: np.ndarray, rng, n_boot: int = N_BOOT) -> Tuple[float, float]:
    if len(vals) == 0:
        return float("nan"), float("nan")
    uc, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uc)
    if n_c < 2:
        m = float(np.mean(vals))
        return m, m
    sums = np.bincount(inv, weights=vals, minlength=n_c)
    cnts = np.bincount(inv, minlength=n_c).astype(float)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    bm = sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1.0)
    return float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


def diff_boot(v1, c1, v2, c2, rng, n_boot: int = N_BOOT):
    uc = np.unique(np.concatenate([c1, c2]))
    n_c = len(uc)
    cmap = {c: i for i, c in enumerate(uc)}
    i1 = np.array([cmap[c] for c in c1]); i2 = np.array([cmap[c] for c in c2])
    s1 = np.bincount(i1, weights=v1, minlength=n_c); n1 = np.bincount(i1, minlength=n_c).astype(float)
    s2 = np.bincount(i2, weights=v2, minlength=n_c); n2 = np.bincount(i2, minlength=n_c).astype(float)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    d = s1[idx].sum(1) / np.maximum(n1[idx].sum(1), 1) - s2[idx].sum(1) / np.maximum(n2[idx].sum(1), 1)
    return float(np.mean(v1) - np.mean(v2)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def summarize(hits, clusters, pay_name, leg_hrs, rng, ctrl=None) -> dict:
    pay = PAYOUTS[pay_name]
    top = max(pay)
    roi = slip_roi(hits, pay)
    lo, hi = boot_ci(roi, clusters, rng)
    be_top, be_scale = breakevens(hits, pay)
    dist = {int(k): float(np.mean(hits == k)) for k in range(top + 1)}
    out = {
        "payout": pay_name, "n_slips": int(len(hits)), "n_clusters": int(len(np.unique(clusters))),
        "mean_leg_hr": float(np.mean(leg_hrs)), "roi": float(np.mean(roi)), "ci_lo": lo, "ci_hi": hi,
        "p_top": float(np.mean(hits == top)), "lift": float(np.mean(hits == top)) / max(float(np.prod(leg_hrs)), 1e-12),
        "be_top": be_top, "be_scale": be_scale, "hit_dist": dist,
        "hc_top": {f"{h:.2f}": float(np.mean(slip_roi(hits, pay, top_hc=h))) for h in (0.85, 0.75, 0.65, 0.55)},
        "hc_all": {f"{h:.2f}": float(np.mean(slip_roi(hits, pay, scale=h))) for h in (0.85, 0.75, 0.65, 0.55)},
    }
    if ctrl is not None and len(ctrl[0]):
        croi = slip_roi(ctrl[0], pay)
        dm, dlo, dhi = diff_boot(roi, clusters, croi, ctrl[1], rng)
        out["diff_vs_ctrl"] = {"diff": dm, "ci_lo": dlo, "ci_hi": dhi, "ctrl_roi": float(np.mean(croi))}
    return out


# ----------------------------------------------------------------------------- causal panel
def build_causal_panel() -> Tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(PANEL_PATH).sort_values(["event_date", "event_name", "fight_url"]).reset_index(drop=True)
    # long fighter-fight history
    hist = defaultdict(lambda: deque(maxlen=ROLL_N))  # fighter -> recent fights dicts
    n_prior = defaultdict(int)
    wc_sum = defaultdict(float); wc_cnt = defaultdict(int)  # per wc_group, per stat, causal
    g_sum = defaultdict(float); g_cnt = 0
    dur_sum = 0.0; dur_cnt = 0
    fin_sum = 0.0
    recs = []

    def fighter_feats(f: str, wc: str) -> dict:
        h = list(hist[f])
        n = len(h)
        out = {"n_prior": n_prior[f]}
        for st in STATS:
            wc_mean_pm = (wc_sum[(wc, st, "pm")] / wc_cnt[(wc, st)]) if wc_cnt[(wc, st)] else (g_sum[(st, "pm")] / max(g_cnt, 1))
            wc_mean_l = (wc_sum[(wc, st, "l")] / wc_cnt[(wc, st)]) if wc_cnt[(wc, st)] else (g_sum[(st, "l")] / max(g_cnt, 1))
            wc_mean_ab = (wc_sum[(wc, st, "ab")] / wc_cnt[(wc, st)]) if wc_cnt[(wc, st)] else (g_sum[(st, "ab")] / max(g_cnt, 1))
            pm = np.mean([x[st + "_pm"] for x in h]) if n else wc_mean_pm
            ll = np.mean([x[st + "_l"] for x in h]) if n else wc_mean_l
            ab = np.mean([x[st + "_ab"] for x in h]) if n else wc_mean_ab
            out[st + "_pm"] = (n * pm + SHRINK_K * wc_mean_pm) / (n + SHRINK_K)
            out[st + "_l"] = (n * ll + SHRINK_K * wc_mean_l) / (n + SHRINK_K)
            out[st + "_ab"] = (n * ab + SHRINK_K * wc_mean_ab) / (n + SHRINK_K)
        gdur = dur_sum / dur_cnt if dur_cnt else 600.0
        gfin = fin_sum / dur_cnt if dur_cnt else 0.5
        d = np.mean([x["dur"] for x in h]) if n else gdur
        fr = np.mean([x["fin"] for x in h]) if n else gfin
        out["dur"] = (n * d + SHRINK_K * gdur) / (n + SHRINK_K)
        out["fin"] = (n * fr + SHRINK_K * gfin) / (n + SHRINK_K)
        return out

    for dt, day in df.groupby("event_date", sort=True):
        pending = []
        for i, x in day.iterrows():
            fa = fighter_feats(x.fighter_a, x.wc_group)
            fb = fighter_feats(x.fighter_b, x.wc_group)
            wc = x.wc_group
            rec = {"idx": i}
            for st in STATS:
                rec[f"wc_{st}_mean"] = (wc_sum[(wc, st, "l")] / wc_cnt[(wc, st)]) if wc_cnt[(wc, st)] else (g_sum[(st, "l")] / max(g_cnt, 1))
            for side, me, op in (("a", fa, fb), ("b", fb, fa)):
                rec[f"{side}_n_prior"] = me["n_prior"]
                rec[f"{side}_dur"] = me["dur"]; rec[f"{side}_fin"] = me["fin"]
                rec[f"o{side}_dur"] = op["dur"]; rec[f"o{side}_fin"] = op["fin"]
                for st in STATS:
                    rec[f"{side}_{st}_pm"] = me[st + "_pm"]
                    rec[f"{side}_{st}_roll"] = me[st + "_l"]
                    rec[f"o{side}_{st}_ab"] = op[st + "_ab"]
            recs.append(rec)
            pending.append(x)
        # update AFTER the whole event date completes
        for x in pending:
            mins = max(x.fight_sec, 1) / 60.0
            fin = 0.0 if x.went_distance else 1.0
            for side, other in (("a", "b"), ("b", "a")):
                f = x[f"fighter_{side}"]
                h = {"dur": x.fight_sec, "fin": fin}
                for st in STATS:
                    h[st + "_l"] = float(x[f"{side}_{st}_l"])
                    h[st + "_pm"] = float(x[f"{side}_{st}_l"]) / mins
                    h[st + "_ab"] = float(x[f"{other}_{st}_l"]) / mins
                hist[f].append(h)
                n_prior[f] += 1
                for st in STATS:
                    wc_sum[(x.wc_group, st, "pm")] += h[st + "_pm"]
                    wc_sum[(x.wc_group, st, "l")] += h[st + "_l"]
                    wc_sum[(x.wc_group, st, "ab")] += h[st + "_ab"]
                    wc_cnt[(x.wc_group, st)] += 1
                    g_sum[(st, "pm")] += h[st + "_pm"]; g_sum[(st, "l")] += h[st + "_l"]; g_sum[(st, "ab")] += h[st + "_ab"]
            g_cnt += 2
            dur_sum += x.fight_sec; dur_cnt += 1; fin_sum += fin
    feat = pd.DataFrame(recs).set_index("idx")
    panel = df.join(feat)
    panel["year"] = panel.event_date.dt.year
    panel["cluster"] = panel.event_date.dt.strftime("%Y-%m-%d")
    panel["min_prior"] = panel[["a_n_prior", "b_n_prior"]].min(axis=1)
    diag = {"n_all_fights_with_stats": int(len(panel)), "first_date": str(panel.event_date.min().date()),
            "last_date": str(panel.event_date.max().date())}
    return panel, diag


def design(p: pd.DataFrame, side: str, st: str) -> np.ndarray:
    o = "b" if side == "a" else "a"
    return np.column_stack([
        np.ones(len(p)),
        p[f"{side}_{st}_pm"], p[f"{side}_{st}_roll"], p[f"o{side}_{st}_ab"],
        p[f"{side}_dur"] / 60.0, p[f"o{side}_dur"] / 60.0, p[f"{side}_fin"], p[f"o{side}_fin"],
        p[f"wc_{st}_mean"], (p.scheduled_rounds == 5).astype(float),
        np.log1p(p[f"{side}_n_prior"]), np.log1p(p[f"{o}_n_prior"]),
    ]).astype(float)


FEATURES = ["intercept", "own_rate_pm", "own_landed_roll", "opp_absorbed_pm", "own_avg_dur_min", "opp_avg_dur_min",
            "own_finish_rate", "opp_finish_rate", "wc_mean_landed", "is_5_round", "log1p_own_prior", "log1p_opp_prior"]


def fit_lines(panel: pd.DataFrame, st: str, is_mask: np.ndarray) -> Tuple[pd.DataFrame, dict]:
    p = panel
    X_is = np.vstack([design(p[is_mask], s, st) for s in ("a", "b")])
    y_is = np.concatenate([p.loc[is_mask, f"{s}_{st}_l"].to_numpy(float) for s in ("a", "b")])
    beta, *_ = np.linalg.lstsq(X_is, y_is, rcond=None)
    pred_is = X_is @ beta
    r2_is = 1 - np.sum((y_is - pred_is) ** 2) / np.sum((y_is - y_is.mean()) ** 2)
    info = {"beta": dict(zip(FEATURES, [float(b) for b in beta])), "r2_is": float(r2_is),
            "mae_is": float(np.mean(np.abs(y_is - pred_is))), "n_is_rows": int(len(y_is))}
    for s in ("a", "b"):
        p[f"{s}_{st}_pred"] = design(p, s, st) @ beta
        p[f"{s}_{st}_resid"] = p[f"{s}_{st}_l"] - p[f"{s}_{st}_pred"]
    # IS-calibrated discrete .5 line: shift chosen on IS rows only to put IS MORE rate nearest 50%
    k_is = np.concatenate([p.loc[is_mask, f"{s}_{st}_l"].to_numpy(float) for s in ("a", "b")])
    best, err = 0.0, 9.0
    for dlt in np.linspace(-15, 15, 601):
        hr = np.mean(k_is > np.floor(pred_is + dlt) + 0.5)
        if abs(hr - 0.5) < err:
            err, best = abs(hr - 0.5), float(dlt)
    info["disc_shift"] = best
    info["disc_is_more_rate"] = float(np.mean(k_is > np.floor(pred_is + best) + 0.5))
    for s in ("a", "b"):
        p[f"{s}_{st}_line_disc"] = np.floor(p[f"{s}_{st}_pred"] + best) + 0.5
    return p, info


def r2_mae(p: pd.DataFrame, st: str) -> dict:
    y = np.concatenate([p[f"{s}_{st}_l"].to_numpy(float) for s in ("a", "b")])
    pr = np.concatenate([p[f"{s}_{st}_pred"].to_numpy(float) for s in ("a", "b")])
    return {"n_rows": int(len(y)), "r2": float(1 - np.sum((y - pr) ** 2) / np.sum((y - y.mean()) ** 2)),
            "mae": float(np.mean(np.abs(y - pr))), "mean_actual": float(np.mean(y))}


# ----------------------------------------------------------------------------- legs
CAUSAL_SEED: Dict[str, list] = {}
def make_legs(p: pd.DataFrame, st: str, regime: str, ref: pd.DataFrame, rng) -> dict:
    """ref = the OOS evaluation universe whose residual quantiles define the exact-hit-rate thresholds."""
    legs = {}
    if regime == "cal_disc_50":
        for s in ("a", "b"):
            k = p[f"{s}_{st}_l"].to_numpy(float); ln = p[f"{s}_{st}_line_disc"].to_numpy(float)
            legs[s + "O"] = k > ln; legs[s + "U"] = k < ln
        return legs
    if regime in WITHIN_YEAR_REGIMES:
        # Thresholds set within each calendar year of the evaluated universe, so slow drift in the
        # IS-fitted line level (books re-centre lines) does not tilt MORE vs LESS by year.
        q = WITHIN_YEAR_REGIMES[regime]
        for s in ("a", "b"):
            legs[s + "O"] = np.zeros(len(p), bool); legs[s + "U"] = np.zeros(len(p), bool)
        for _, g in p.groupby("year"):
            idx = g.index.to_numpy()
            rr = np.concatenate([p.loc[idx, f"{s}_{st}_resid"].to_numpy(float) for s in ("a", "b")])
            hi = float(np.quantile(rr, 1 - q)); lo = float(np.quantile(rr, q))
            for s in ("a", "b"):
                res = p.loc[idx, f"{s}_{st}_resid"].to_numpy(float) + rng.normal(0, 1e-6, len(idx))
                legs[s + "O"][idx] = res > hi; legs[s + "U"][idx] = res < lo
        return legs
    if regime == "causal_thr_485":
        # Fully causal thresholds: 48.5% MORE/LESS cutoffs from residuals on strictly earlier
        # dates (seeded with IS primary residuals).
        for s in ("a", "b"):
            legs[s + "O"] = np.zeros(len(p), bool); legs[s + "U"] = np.zeros(len(p), bool)
        hist = list(CAUSAL_SEED[st])
        for _, g in p.groupby("event_date", sort=True):
            h = np.asarray(hist)
            hi = float(np.quantile(h, 0.515)); lo = float(np.quantile(h, 0.485))
            for i in g.index:
                for s in ("a", "b"):
                    r_ = float(p.at[i, f"{s}_{st}_resid"])
                    legs[s + "O"][i] = r_ > hi; legs[s + "U"][i] = r_ < lo
            for i in g.index:
                hist.extend([float(p.at[i, f"a_{st}_resid"]), float(p.at[i, f"b_{st}_resid"])])
        return legs
    q = {"oos_exact_50": 0.50, "oos_exact_485": 0.485, "oos_exact_470": 0.47}[regime]
    ref_res = np.concatenate([ref[f"{s}_{st}_resid"].to_numpy(float) for s in ("a", "b")])
    hi = float(np.quantile(ref_res, 1 - q)); lo = float(np.quantile(ref_res, q))
    for s in ("a", "b"):
        res = p[f"{s}_{st}_resid"].to_numpy(float) + rng.normal(0, 1e-6, len(p))
        legs[s + "O"] = res > hi; legs[s + "U"] = res < lo
    return legs


# ----------------------------------------------------------------------------- slip builders
def card_groups(p: pd.DataFrame, k: int, rng, elig: np.ndarray | None = None, within_card: bool = True) -> List[List[int]]:
    """Disjoint groups of k fights; fighters distinct within a group.

    within_card=True: groups drawn within the same card (same-card stacks).
    within_card=False: groups drawn across cards within the same year (cross-card control).
    elig: optional boolean mask (positional) restricting which fights may enter a group.
    """
    groups = []
    keys = p["cluster"] if within_card else p["year"].astype(str)
    for _, g in p.groupby(keys, sort=True):
        idx = g.index.to_numpy().copy()
        if elig is not None:
            idx = idx[elig[idx]]
        rng.shuffle(idx)
        buf, used, buf_cards = [], set(), set()
        for i in idx:
            fs = {p.at[i, "fighter_a"], p.at[i, "fighter_b"]}
            if fs & used:
                continue
            if not within_card and p.at[i, "cluster"] in buf_cards:
                continue
            buf.append(int(i)); used |= fs; buf_cards.add(p.at[i, "cluster"])
            if len(buf) == k:
                groups.append(buf); buf, used, buf_cards = [], set(), set()
    return groups


def cross_card_sources(p: pd.DataFrame, rng) -> Dict[int, int]:
    """Map each fight to a source fight on a DIFFERENT card (same year) for shuffled controls."""
    src = {}
    for _, g in p.groupby("year", sort=True):
        idx = g.index.to_numpy().copy()
        if len(idx) < 2:
            continue
        perm = rng.permutation(idx)
        cards = p.loc[:, "cluster"]
        n = len(perm)
        for j in range(n):
            i = perm[j]
            for off in range(1, n):
                cand = perm[(j + off) % n]
                if cards[cand] != cards[i]:
                    src[int(i)] = int(cand); break
    return src


def evaluate(p: pd.DataFrame, st: str, regime: str, ref: pd.DataFrame, rng, full: bool = True,
             elig: np.ndarray | None = None, n_rep: int = N_REP) -> dict:
    """Build slips over n_rep independent random partitions and pool them.

    elig: optional positional boolean mask; a 3-fight group is kept only if >= 1 eligible fight
    (used for the 5-round split, since cards almost never hold three 5-round bouts).
    """
    p = p.reset_index(drop=True)
    ref = ref.reset_index(drop=True)
    legs = make_legs(p, st, regime, ref, rng)
    clusters = p["cluster"].to_numpy()
    tag = "SIG" if st == "sig" else "TOT"
    pool: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    pay_of: Dict[str, str] = {}
    hr_of: Dict[str, List[float]] = defaultdict(list)
    ctrl_of: Dict[str, str] = {}

    def hits_of(groups, spec, src):
        H, C = [], []
        for grp in groups:
            if elig is not None and not elig[grp].any():
                continue
            h = 0
            ok = True
            for pos, side, d, ctrl in spec:
                fi = grp[pos]
                if ctrl:
                    if fi not in src:
                        ok = False; break
                    fi = src[fi]
                h += int(legs[side + d][fi])
            if ok:
                H.append(h); C.append(clusters[grp[0]])
        return np.array(H, dtype=int), np.array(C)

    for _rep in range(n_rep):
        src = cross_card_sources(p, rng)
        g3 = card_groups(p, 3, rng)
        g2 = card_groups(p, 2, rng)
        x3 = card_groups(p, 3, rng, within_card=False)
        x2 = card_groups(p, 2, rng, within_card=False)
        for d in ("O", "U"):
            six = [(0, "a", d, False), (0, "b", d, False), (1, "a", d, False), (1, "b", d, False), (2, "a", d, False), (2, "b", d, False)]
            six_shuf = [(0, "a", d, False), (0, "b", d, True), (1, "a", d, False), (1, "b", d, True), (2, "a", d, False), (2, "b", d, True)]
            hrs = [float(legs[s + d].mean()) for s in ("a", "b")] * 3
            items = [
                (f"UFC-{tag}-3G-{d}-6F", "PP6F", hits_of(g3, six, src), f"CTRL-6P-{d}"),
                (f"CTRL-6P-{d}", "PP6F", hits_of(g3, six_shuf, src), None),
                (f"XCARD-6P-{d}", "PP6F", hits_of(x3, six, src), None),
            ]
            if full:
                five = [(0, "a", d, False), (0, "b", d, False), (1, "a", d, False), (1, "b", d, False), (2, "a", d, False)]
                five_shuf = [(0, "a", d, False), (0, "b", d, True), (1, "a", d, False), (1, "b", d, True), (2, "a", d, True)]
                hrs5 = [float(legs[s + d].mean()) for s in ("a", "b", "a", "b", "a")]
                four = [(0, "a", d, False), (0, "b", d, False), (1, "a", d, False), (1, "b", d, False)]
                four_shuf = [(0, "a", d, False), (0, "b", d, True), (1, "a", d, False), (1, "b", d, True)]
                hrs4 = [float(legs[s + d].mean()) for s in ("a", "b")] * 2
                items += [
                    (f"UFC-{tag}-3G-{d}-6P", "PP6P", hits_of(g3, six, src), f"CTRL-6P-{d}"),
                    (f"UFC-{tag}-5P-{d}-PP5F", "PP5F", hits_of(g3, five, src), f"CTRL-5P-{d}"),
                    (f"UFC-{tag}-5P-{d}-UD5I", "UD5I", hits_of(g3, five, src), f"CTRL-5P-{d}"),
                    (f"CTRL-5P-{d}", "PP5F", hits_of(g3, five_shuf, src), None),
                    (f"UFC-{tag}-2G-{d}-4P", "PP4P", hits_of(g2, four, src), f"CTRL-4P-{d}"),
                    (f"UFC-{tag}-2G-{d}-4F", "PP4F", hits_of(g2, four, src), f"CTRL-4P-{d}"),
                    (f"CTRL-4P-{d}", "PP4P", hits_of(g2, four_shuf, src), None),
                    (f"XCARD-4P-{d}", "PP4P", hits_of(x2, four, src), None),
                ]
            for name, pay, hc, ctrl in items:
                pool[name].append(hc); pay_of[name] = pay
                hr_of[name].append(hrs if ("3G" in name or "6P-" in name) else (hrs5 if ("5P" in name) else hrs4))
                if ctrl:
                    ctrl_of[name] = ctrl
    res = {}
    for name, parts in pool.items():
        parts = [x for x in parts if len(x[0])]
        if not parts:
            continue
        H = np.concatenate([x[0] for x in parts]); C = np.concatenate([x[1] for x in parts])
        ctrl = None
        if name in ctrl_of and ctrl_of[name] in pool:
            cp = [x for x in pool[ctrl_of[name]] if len(x[0])]
            ctrl = (np.concatenate([x[0] for x in cp]), np.concatenate([x[1] for x in cp]))
        hrs = list(np.mean(np.array(hr_of[name]), axis=0))
        res[name] = summarize(H, C, pay_of[name], hrs, rng, ctrl)
        res[name]["n_slips_per_partition"] = float(len(H) / max(len(parts), 1))
        res[name]["n_partitions"] = len(parts)
    return res


def correlations(p: pd.DataFrame, st: str, ref: pd.DataFrame, rng) -> dict:
    p = p.reset_index(drop=True)
    out = {}
    ra = p[f"a_{st}_resid"].to_numpy(float); rb = p[f"b_{st}_resid"].to_numpy(float)
    out["pearson_resid_a_b"] = float(np.corrcoef(ra, rb)[0, 1])
    out["spearman_resid_a_b"] = float(np.corrcoef(pd.Series(ra).rank(), pd.Series(rb).rank())[0, 1])
    fs = p.fight_sec.to_numpy(float)
    out["spearman_resid_fight_sec"] = float(np.mean([
        np.corrcoef(pd.Series(ra).rank(), pd.Series(fs).rank())[0, 1],
        np.corrcoef(pd.Series(rb).rank(), pd.Series(fs).rank())[0, 1]]))
    out["spearman_landed_fight_sec"] = float(np.mean([
        np.corrcoef(pd.Series(p[f"a_{st}_l"]).rank(), pd.Series(fs).rank())[0, 1],
        np.corrcoef(pd.Series(p[f"b_{st}_l"]).rank(), pd.Series(fs).rank())[0, 1]]))
    for regime in REGIMES:
        legs = make_legs(p, st, regime, ref.reset_index(drop=True), rng)
        rr = {}
        for d in ("O", "U"):
            x = legs["a" + d].astype(float); y = legs["b" + d].astype(float)
            px, py = x.mean(), y.mean()
            rr[f"phi_both_{'MORE' if d == 'O' else 'LESS'}"] = float(np.corrcoef(x, y)[0, 1])
            rr[f"p_both_{'MORE' if d == 'O' else 'LESS'}"] = float(np.mean((x == 1) & (y == 1)))
            rr[f"p_indep_{'MORE' if d == 'O' else 'LESS'}"] = float(px * py)
            rr[f"leg_hr_{'MORE' if d == 'O' else 'LESS'}"] = float((px + py) / 2)
        # cross-fight baseline phi on same card (different fights), for reference
        out[regime] = rr
    # cross-fight same-card phi (MORE, 48.5) between fighter A of fight i and fighter A of fight j
    legs = make_legs(p, st, "oos_exact_485", ref.reset_index(drop=True), rng)
    xs, ys = [], []
    for _, g in p.groupby("cluster"):
        ii = g.index.to_numpy()
        for u in range(len(ii)):
            for v in range(u + 1, len(ii)):
                xs.append(legs["aO"][ii[u]]); ys.append(legs["aO"][ii[v]])
                xs.append(legs["bO"][ii[u]]); ys.append(legs["bO"][ii[v]])
    out["cross_fight_same_card_phi_MORE_485"] = float(np.corrcoef(np.array(xs, float), np.array(ys, float))[0, 1])
    out["finish_rate"] = float(1 - p.went_distance.mean())
    out["fight_sec_cv"] = float(p.fight_sec.std(ddof=1) / p.fight_sec.mean())
    return out


def fmt(x: float) -> str:
    return f"{x * 100:+.1f}%"


def main() -> None:
    rng = np.random.default_rng(SEED)
    panel, diag = build_causal_panel()
    ev = panel[panel.event_date >= IS_START].copy()
    is_mask_all = (panel.event_date >= IS_START) & (panel.event_date < OOS_START)
    S: dict = {"diag": diag}
    for st in STATS:
        panel, info = fit_lines(panel, st, is_mask_all.to_numpy())
        S[f"ols_{st}"] = info
    ev = panel[panel.event_date >= IS_START].copy()
    ev_is = ev[ev.event_date < OOS_START]
    ev_oos = ev[ev.event_date >= OOS_START]
    S["counts"] = {
        "eval_fights_2014_2026": int(len(ev)), "is_fights": int(len(ev_is)), "oos_fights": int(len(ev_oos)),
        "is_cards": int(ev_is.cluster.nunique()), "oos_cards": int(ev_oos.cluster.nunique()),
        "by_year": {int(k): int(v) for k, v in ev.groupby("year").size().items()},
        "primary_is": int((ev_is.min_prior >= 2).sum()), "primary_oos": int((ev_oos.min_prior >= 2).sum()),
        "lowprior_oos": int((ev_oos.min_prior < 2).sum()),
        "oos_3r": int((ev_oos.scheduled_rounds == 3).sum()), "oos_5r": int((ev_oos.scheduled_rounds == 5).sum()),
    }
    prim_oos = ev_oos[ev_oos.min_prior >= 2]
    prim_is = ev_is[ev_is.min_prior >= 2]
    S["fit"] = {}
    for st in STATS:
        S["fit"][st] = {"is_primary": r2_mae(prim_is, st), "oos_primary": r2_mae(prim_oos, st),
                        "oos_all": r2_mae(ev_oos, st), "oos_lowprior": r2_mae(ev_oos[ev_oos.min_prior < 2], st),
                        "is_all": r2_mae(ev_is, st)}
    # naive baseline: causal weight-class mean
    for st in STATS:
        y = np.concatenate([prim_oos[f"{s}_{st}_l"] for s in ("a", "b")])
        b = np.concatenate([prim_oos[f"wc_{st}_mean"] for s in ("a", "b")])
        S["fit"][st]["oos_primary_wc_mean_baseline"] = {"r2": float(1 - np.sum((y - b) ** 2) / np.sum((y - y.mean()) ** 2)),
                                                        "mae": float(np.mean(np.abs(y - b)))}

    results = {}
    universes = {"primary": prim_oos, "all_shrunk": ev_oos, "lowprior": ev_oos[ev_oos.min_prior < 2]}
    for uname, U in universes.items():
        for st in STATS:
            for reg in REGIMES:
                key = f"{uname}|{st}|{reg}"
                results[key] = evaluate(U, st, reg, U, rng, full=True)
                r = results[key]
                print(key, " | ".join(f"{k}: {fmt(v['roi'])} [{fmt(v['ci_lo'])},{fmt(v['ci_hi'])}] beS={v['be_scale']:.3f} n={v['n_slips']}"
                                      for k, v in r.items() if "3G" in k or "CTRL" in k))
    # drift-robust line regimes on the primary universe
    for st in STATS:
        CAUSAL_SEED[st] = np.concatenate([prim_is[f"{s}_{st}_resid"].to_numpy(float) for s in ("a", "b")]).tolist()
    for st in STATS:
        for reg in list(WITHIN_YEAR_REGIMES) + ["causal_thr_485"]:
            key = f"primary|{st}|{reg}"
            results[key] = evaluate(prim_oos, st, reg, prim_oos, rng, full=True)
            r = results[key]
            print(key, " | ".join(f"{k}: {fmt(v['roi'])} [{fmt(v['ci_lo'])},{fmt(v['ci_hi'])}] beS={v['be_scale']:.3f} hr={v['mean_leg_hr']:.3f}"
                                  for k, v in r.items() if "3G" in k and "6F" in k))
    S["results"] = results

    # line-level drift diagnostics
    S["drift"] = {}
    for st in STATS:
        dd = {}
        for reg in ("oos_exact_485", "cal_disc_50", "wy_exact_485", "causal_thr_485"):
            legs = make_legs(prim_oos.reset_index(drop=True), st, reg, prim_oos.reset_index(drop=True), rng)
            yrs = prim_oos.year.to_numpy()
            dd[reg] = {int(y): {"more_hr": float(np.mean([legs[s + "O"][yrs == y].mean() for s in ("a", "b")])),
                                "less_hr": float(np.mean([legs[s + "U"][yrs == y].mean() for s in ("a", "b")]))}
                       for y in sorted(set(yrs))}
        dd["median_resid_by_year"] = {int(y): float(np.median(np.concatenate([g[f"{s}_{st}_resid"] for s in ("a", "b")])))
                                      for y, g in prim_oos.groupby("year")}
        S["drift"][st] = dd

    # structural splits (primary universe, thresholds from full primary OOS)
    splits = {
        "3R": prim_oos[prim_oos.scheduled_rounds == 3],
        "finish_heavy_wc": prim_oos[prim_oos.wc_group.isin(FINISH_HEAVY)],
        "decision_heavy_wc": prim_oos[prim_oos.wc_group.isin(DECISION_HEAVY)],
    }
    S["splits"] = {}
    for sname, U in splits.items():
        for st in STATS:
            for reg in ("oos_exact_485", "cal_disc_50"):
                key = f"{sname}|{st}|{reg}"
                S["splits"][key] = evaluate(U, st, reg, prim_oos, rng, full=True)
                S["splits"][key]["_n_fights"] = int(len(U))
                r = S["splits"][key]
                print(key, f"fights={len(U)}", " | ".join(f"{k}: {fmt(v['roi'])} [{fmt(v['ci_lo'])},{fmt(v['ci_hi'])}] beS={v['be_scale']:.3f} n={v['n_slips']}"
                                                        for k, v in r.items() if "3G" in k or "CTRL" in k))
    # 5-round split: cards almost never have three 5R bouts, so keep same-card 3-fight slips
    # that contain >= 1 five-round bout (and 2-fight slips containing >= 1 five-round bout).
    for st in STATS:
        for reg in ("oos_exact_485", "cal_disc_50"):
            key = f"5R_incl|{st}|{reg}"
            elig = (prim_oos.scheduled_rounds == 5).to_numpy()
            S["splits"][key] = evaluate(prim_oos, st, reg, prim_oos, rng, full=True, elig=elig)
            S["splits"][key]["_n_fights"] = int(elig.sum())
    for sname, U in {"5R_only": prim_oos[prim_oos.scheduled_rounds == 5]}.items():
        for st in STATS:
            key = f"{sname}|{st}|oos_exact_485"
            S["splits"][key] = evaluate(U, st, "oos_exact_485", prim_oos, rng, full=True)
            S["splits"][key]["_n_fights"] = int(len(U))

    # IS-only split selection check: same splits on IS primary, 48.5 regime
    S["splits_is"] = {}
    is_splits = {
        "3R": prim_is[prim_is.scheduled_rounds == 3], "5R": prim_is[prim_is.scheduled_rounds == 5],
        "finish_heavy_wc": prim_is[prim_is.wc_group.isin(FINISH_HEAVY)],
        "decision_heavy_wc": prim_is[prim_is.wc_group.isin(DECISION_HEAVY)],
    }
    for sname, U in is_splits.items():
        for st in STATS:
            S["splits_is"][f"{sname}|{st}"] = evaluate(U, st, "oos_exact_485", prim_is, rng, full=True)
    for st in STATS:
        S["splits_is"][f"5R_incl|{st}"] = evaluate(prim_is, st, "oos_exact_485", prim_is, rng, full=True,
                                                  elig=(prim_is.scheduled_rounds == 5).to_numpy())

    # year by year
    S["years"] = {}
    for yr in range(2020, 2027):
        U = prim_oos[prim_oos.year == yr]
        for st in STATS:
            S["years"][f"{yr}|{st}"] = evaluate(U, st, "oos_exact_485", prim_oos, rng, full=True)
    S["years_wy"] = {}
    for yr in range(2020, 2027):
        U = prim_oos[prim_oos.year == yr]
        for st in STATS:
            S["years_wy"][f"{yr}|{st}"] = evaluate(U, st, "wy_exact_485", prim_oos, rng, full=False)

    # correlations
    S["corr"] = {}
    for uname, U in {"primary": prim_oos, "all_shrunk": ev_oos}.items():
        for st in STATS:
            S["corr"][f"{uname}|{st}"] = correlations(U, st, U, rng)
    splits_corr = dict(splits)
    splits_corr["5R"] = prim_oos[prim_oos.scheduled_rounds == 5]
    for sname, U in splits_corr.items():
        for st in STATS:
            S["corr"][f"{sname}|{st}"] = correlations(U, st, prim_oos, rng)

    with gzip.open(SUMMARY_JSON, "wt") as fh:  # gzip keeps data/spl166 well under 2 MB
        json.dump(S, fh, default=float)
    print("saved", SUMMARY_JSON)


if __name__ == "__main__":
    main()
