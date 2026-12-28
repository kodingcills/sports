#!/usr/bin/env python3
"""
Strictly causal pre-match match-filtering falsification for the two leading
conditional DFS pick'em correlation stacks:

  Part 1: CS:GO MR15 CS-ROUND-O (1g 3A MORE + 3B MORE, PP 6-Flex), cached
          data/spl155/ panels, IS 2015-2017 (5,384) vs OOS 2018-2020 (8,852).
  Part 2: Soccer SOC-PASS-1 (1g 3 MORE + 3 LESS, PP 6-Flex) on the live-board
          DEF+MID+FWD mix (2,578 OOS) and TOP3 mix (2,822 OOS), cached
          data/spl153/ panel, IS 2021-22/2022-23 vs OOS 2023-24..2025-26.

Every filter feature is computed from information strictly prior to the match
date; every threshold is an IS tertile / median. Filter rules are selected on IS
only. OOS evaluation reports raw (global-threshold) and within-subset
re-calibrated 48.5% legs, date-clustered diff CIs vs the unfiltered baseline,
and BH-FDR across tested filters. Zero downloads, $0 capital.
"""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/tofuinparis/Projects/sports")
OUT_DIR = ROOT / "data" / "spl157"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_JSON = OUT_DIR / "results_summary.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cs = _load("cs155", ROOT / "research" / "cs2_dfs_correlation_stacks_falsification.py")
socx = _load("soc154", ROOT / "research" / "soccer_pass_stress_and_esports_board_audit.py")
soc = socx.soc

SEED = 15701
N_BOOT = 2000
PAY6 = {6: 25.0, 5: 2.0, 4: 0.4}
TARGET = 0.485


def roi6(hits: np.ndarray) -> np.ndarray:
    return cs.eval_slip_payouts(np.asarray(hits), PAY6)


def thr_for(res: np.ndarray, side: str, target: float = None) -> float:
    target = TARGET if target is None else target
    return float(np.quantile(res, 1.0 - target)) if side == "O" else float(np.quantile(res, target))


def hit_with(res: np.ndarray, thr: float, side: str) -> np.ndarray:
    return (res > thr) if side == "O" else (res < thr)


def boot_diffs(rois_f, dates_f, rois_u, dates_u, rng):
    """Paired date-cluster bootstrap of mean(filtered) - mean(unfiltered)."""
    all_dates = np.union1d(dates_f, dates_u)
    n_d = len(all_dates)
    ia = np.searchsorted(all_dates, dates_f)
    ib = np.searchsorted(all_dates, dates_u)
    sa = np.bincount(ia, weights=rois_f, minlength=n_d)
    ca = np.bincount(ia, minlength=n_d)
    sb = np.bincount(ib, weights=rois_u, minlength=n_d)
    cb = np.bincount(ib, minlength=n_d)
    draw = rng.integers(0, n_d, size=(N_BOOT, n_d))
    ma = sa[draw].sum(axis=1) / np.maximum(ca[draw].sum(axis=1), 1)
    mb = sb[draw].sum(axis=1) / np.maximum(cb[draw].sum(axis=1), 1)
    return ma - mb


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def slip_stats(hits, dates, legs, rng, base=None):
    hits = np.asarray(hits)
    rois = roi6(hits)
    lo, hi = cs.date_cluster_boot(rois, dates, rng)
    bt, bs = cs.solve_breakevens(hits, PAY6)
    hrs = [float(np.mean(l)) for l in legs]
    p_top = float(np.mean(hits == 6))
    out = {
        "n_slips": int(len(hits)),
        "n_dates": int(len(np.unique(dates))),
        "leg_hrs": [round(h, 4) for h in hrs],
        "mean_leg_hr": float(np.mean(hrs)),
        "roi": float(rois.mean()),
        "ci_lo": lo,
        "ci_hi": hi,
        "p_top": p_top,
        "lift": p_top / max(float(np.prod(hrs)), 1e-12),
        "be_top": bt,
        "be_scale": bs,
        "roi_at_scale_075": float(np.mean(cs.eval_slip_payouts(hits, PAY6, 1.0, 0.75))),
        "roi_at_scale_060": float(np.mean(cs.eval_slip_payouts(hits, PAY6, 1.0, 0.60))),
    }
    if base is not None:
        b_hits, b_dates = base
        b_rois = roi6(b_hits)
        d = boot_diffs(rois, dates, b_rois, b_dates, rng)
        out["diff"] = float(rois.mean() - b_rois.mean())
        out["diff_lo"] = float(np.percentile(d, 2.5))
        out["diff_hi"] = float(np.percentile(d, 97.5))
        p_le = (np.sum(d <= 0) + 1) / (N_BOOT + 1)
        p_ge = (np.sum(d >= 0) + 1) / (N_BOOT + 1)
        out["diff_p"] = float(min(1.0, 2 * min(p_le, p_ge)))
    return out


def tertile_masks(feat_is, feat_eval, cuts=None):
    if cuts is None:
        v = feat_is[np.isfinite(feat_is)]
        cuts = [float(np.quantile(v, 1 / 3)), float(np.quantile(v, 2 / 3))]
    f = feat_eval
    ok = np.isfinite(f)
    low = ok & (f <= cuts[0])
    mid = ok & (f > cuts[0]) & (f <= cuts[1])
    high = ok & (f > cuts[1])
    return cuts, {"low": low, "mid": mid, "high": high}, ok


def median_masks(feat_is, feat_eval, cut=None):
    if cut is None:
        v = feat_is[np.isfinite(feat_is)]
        cut = float(np.median(v))
    ok = np.isfinite(feat_eval)
    return cut, {"below_median": ok & (feat_eval <= cut), "above_median": ok & (feat_eval > cut)}, ok


# -----------------------------------------------------------------------------
# Part 1: CS:GO MR15
# -----------------------------------------------------------------------------
def cs_match_table():
    p = pd.read_parquet(ROOT / "data" / "spl155" / "csgo_bo3_m12_2015_2020.parquet")
    r = pd.read_parquet(ROOT / "data" / "spl155" / "csgo_bo3_map_rounds.parquet").rename(columns={"_map": "map_name"})
    rl = {(int(a), str(b)): (int(c), int(d)) for a, b, c, d in zip(r.match_id, r.map_name, r.total_rounds, r.round_diff)}
    rows = []
    for mid, g in p.groupby("match_id", sort=False):
        teams = sorted(g["team"].unique())
        if len(teams) != 2:
            continue
        rec = {"match_id": int(mid), "date": str(g["date"].iloc[0]), "map_1": str(g["map_1"].iloc[0]),
               "map_2": str(g["map_2"].iloc[0]), "teams": []}
        tk = {t: float(g[g["team"] == t]["m12_kills"].sum()) for t in teams}
        for t in teams:
            o = [x for x in teams if x != t][0]
            rec["teams"].append((t, tk[t], tk[o]))
        for k, mp in ((1, rec["map_1"]), (2, rec["map_2"])):
            v = rl.get((int(mid), mp))
            rec["r%d" % k] = v[0] if v else np.nan
            rec["rd%d" % k] = v[1] if v else np.nan
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["date", "match_id"]).reset_index(drop=True)


def cs_causal_features(mt: pd.DataFrame) -> pd.DataFrame:
    """Strictly-prior-date team features and expanding map features."""
    team_maps = defaultdict(lambda: deque(maxlen=20))
    team_close = defaultdict(lambda: deque(maxlen=20))
    team_ot = defaultdict(lambda: deque(maxlen=20))
    team_res = defaultdict(lambda: deque(maxlen=10))
    team_share = defaultdict(lambda: deque(maxlen=10))
    map_rounds = defaultdict(list)
    out = []

    def mean_or_nan(dq, nmin):
        return float(np.mean(dq)) if len(dq) >= nmin else np.nan

    for dt, day in mt.groupby("date", sort=True):
        for rec in day.itertuples(index=False):
            f = {"match_id": rec.match_id}
            (ta, ka, koa), (tb, kb, kob) = rec.teams[0], rec.teams[1]
            sa, sb = mean_or_nan(team_share[ta], 3), mean_or_nan(team_share[tb], 3)
            da, db = mean_or_nan(team_res[ta], 3), mean_or_nan(team_res[tb], 3)
            f["gap_share"] = abs(sa - sb)
            f["gap_diff"] = abs(da - db)
            stds, means, ots, closes, nmins = [], [], [], [], []
            for t in (ta, tb):
                dq = team_maps[t]
                nmins.append(len(dq))
                if len(dq) >= 5:
                    stds.append(float(np.std(dq, ddof=1)))
                    means.append(float(np.mean(dq)))
                    ots.append(float(np.mean(team_ot[t])))
                    closes.append(float(np.mean(team_close[t])))
            f["team_round_n_min"] = min(nmins)
            if len(stds) == 2:
                f["team_round_std"] = float(np.mean(stds))
                f["team_round_mean"] = float(np.mean(means))
                f["team_ot_rate"] = float(np.mean(ots))
                f["team_close_rate"] = float(np.mean(closes))
            else:
                for k in ("team_round_std", "team_round_mean", "team_ot_rate", "team_close_rate"):
                    f[k] = np.nan
            cvs, mots, ns = [], [], []
            for mp in (rec.map_1, rec.map_2):
                arr = map_rounds[mp]
                ns.append(len(arr))
                if len(arr) >= 20:
                    a = np.asarray(arr, dtype=float)
                    cvs.append(float(a.std(ddof=1) / a.mean()))
                    mots.append(float(np.mean(a > 30)))
            f["map_prior_n_min"] = min(ns)
            f["map_cv_exp"] = float(np.mean(cvs)) if len(cvs) == 2 else np.nan
            f["map_ot_exp"] = float(np.mean(mots)) if len(mots) == 2 else np.nan
            out.append(f)
        for rec in day.itertuples(index=False):
            for t, kf, ka in rec.teams:
                team_res[t].append(kf - ka)
                team_share[t].append(kf / max(kf + ka, 1.0))
            for k in (1, 2):
                rr = rec.r1 if k == 1 else rec.r2
                rd = rec.rd1 if k == 1 else rec.rd2
                mp = rec.map_1 if k == 1 else rec.map_2
                if np.isfinite(rr):
                    map_rounds[mp].append(float(rr))
                    for t, _, _ in rec.teams:
                        team_maps[t].append(float(rr))
                        team_ot[t].append(1.0 if rr > 30 else 0.0)
                        team_close[t].append(1.0 if rd <= 6 else 0.0)
    return pd.DataFrame(out)


def cs_is_only_map_stats(mt: pd.DataFrame):
    is_m = mt[mt["date"].str[:4].isin(["2015", "2016", "2017"])]
    recs = [pd.DataFrame({"map": is_m["map_%d" % k], "r": is_m["r%d" % k]}) for k in (1, 2)]
    a = pd.concat(recs).dropna()
    stats = {}
    for mp, g in a.groupby("map"):
        stats[mp] = {"n": int(len(g)), "cv": float(g["r"].std(ddof=1) / g["r"].mean()),
                     "ot": float((g["r"] > 30).mean()), "mean": float(g["r"].mean())}
    return stats


def run_part1():
    print("=== PART 1: CS:GO MR15 CS-ROUND-O causal match filters ===", flush=True)
    rng = np.random.default_rng(SEED)
    mdf, diag = cs.build_causal_csgo_panel(min_prior=3, window=10)
    is_df = mdf[mdf["year"].isin([2015, 2016, 2017])].reset_index(drop=True)
    oos_df = mdf[mdf["year"].isin([2018, 2019, 2020])].reset_index(drop=True)
    feats = ["a_for", "b_for", "a_agn", "b_agn", "map1_avg", "map2_avg", "lg_avg"]
    for side in ("A", "B"):
        for k in range(1, 4):
            col = "%s_p%d" % (side, k)
            X_is = np.column_stack([np.ones(len(is_df)), is_df[col + "_mean"].to_numpy()] + [is_df[f].to_numpy() for f in feats])
            beta, *_ = np.linalg.lstsq(X_is, is_df[col + "_act"].to_numpy(), rcond=None)
            for d in (is_df, oos_df):
                X = np.column_stack([np.ones(len(d)), d[col + "_mean"].to_numpy()] + [d[f].to_numpy() for f in feats])
                d[col + "_pred"] = X @ beta
                d[col + "_resid"] = d[col + "_act"] - d[col + "_pred"]

    mt = cs_match_table()
    cf = cs_causal_features(mt)
    is_maps = cs_is_only_map_stats(mt)
    merged = []
    for d in (is_df, oos_df):
        m = d.merge(cf, on="match_id", how="left")
        assert len(m) == len(d)
        m["gap_kills"] = (m["a_for"] - m["b_for"]).abs()
        m["gap_net"] = ((m["a_for"] - m["a_agn"]) - (m["b_for"] - m["b_agn"])).abs()
        cvs, ots = [], []
        for a, b in zip(m["map_1"], m["map_2"]):
            va = [is_maps[x] for x in (a, b) if x in is_maps]
            cvs.append(float(np.mean([v["cv"] for v in va])) if len(va) == 2 else np.nan)
            ots.append(float(np.mean([v["ot"] for v in va])) if len(va) == 2 else np.nan)
        m["map_cv_is"] = cvs
        m["map_ot_is"] = ots
        merged.append(m)
    is_df, oos_df = merged

    slots = ["A_p1", "A_p2", "A_p3", "B_p1", "B_p2", "B_p3"]
    oos_thr = {s: thr_for(oos_df[s + "_resid"].to_numpy(), "O") for s in slots}
    is_thr = {s: thr_for(is_df[s + "_resid"].to_numpy(), "O") for s in slots}
    L_oos = [hit_with(oos_df[s + "_resid"].to_numpy(), oos_thr[s], "O").astype(int) for s in slots]
    L_is = [hit_with(is_df[s + "_resid"].to_numpy(), is_thr[s], "O").astype(int) for s in slots]
    h_oos, h_is = sum(L_oos), sum(L_is)
    d_oos = oos_df["date_str"].to_numpy()
    d_is = is_df["date_str"].to_numpy()

    base_oos = slip_stats(h_oos, d_oos, L_oos, rng)
    base_is = slip_stats(h_is, d_is, L_is, rng)
    print("  baseline OOS n=%d ROI=%+.2f%% beScale=%.3f | IS n=%d ROI=%+.2f%%" % (
        base_oos["n_slips"], base_oos["roi"] * 100, base_oos["be_scale"], base_is["n_slips"], base_is["roi"] * 100), flush=True)

    coverage = {}
    for nm, d in (("IS", is_df), ("OOS", oos_df)):
        coverage[nm] = {c: float(np.isfinite(d[c].to_numpy(dtype=float)).mean()) for c in
                        ("gap_share", "gap_diff", "team_round_std", "map_cv_exp", "map_cv_is")}
        coverage[nm]["m12_rounds_present"] = float(d["m12_rounds"].notna().mean())
    print("  feature coverage:", json.dumps(coverage), flush=True)

    spec = [
        ("parity_kills", "gap_kills", [("closest", "low"), ("mid", "mid"), ("lopsided", "high")]),
        ("parity_net", "gap_net", [("closest", "low"), ("mid", "mid"), ("lopsided", "high")]),
        ("parity_share", "gap_share", [("closest", "low"), ("mid", "mid"), ("lopsided", "high")]),
        ("team_round_std", "team_round_std", [("low", "low"), ("mid", "mid"), ("high", "high")]),
        ("team_ot_rate", "team_ot_rate", [("low", "low"), ("mid", "mid"), ("high", "high")]),
        ("team_close_rate", "team_close_rate", [("low", "low"), ("mid", "mid"), ("high", "high")]),
        ("team_round_mean", "team_round_mean", [("low", "low"), ("mid", "mid"), ("high", "high")]),
        ("map_cv_is", "map_cv_is", [("low", "low"), ("mid", "mid"), ("high", "high")]),
        ("map_ot_is", "map_ot_is", [("low", "low"), ("mid", "mid"), ("high", "high")]),
        ("map_cv_exp", "map_cv_exp", [("low", "low"), ("mid", "mid"), ("high", "high")]),
    ]
    rules, feat_info = {}, {}
    for fam, feat, buckets in spec:
        fis = is_df[feat].to_numpy(dtype=float)
        cuts, mis, ok_is = tertile_masks(fis, fis)
        _, moos, ok_oos = tertile_masks(fis, oos_df[feat].to_numpy(dtype=float), cuts)
        rv = oos_df["m12_rounds"].to_numpy(dtype=float)
        fo = oos_df[feat].to_numpy(dtype=float)
        mm = np.isfinite(rv) & np.isfinite(fo)
        feat_info[feat] = {"is_tertile_cuts": cuts, "is_defined": float(ok_is.mean()), "oos_defined": float(ok_oos.mean()),
                           "spearman_with_m12_rounds_oos": cs.spearman_corr(fo[mm], rv[mm]) if mm.sum() > 10 else None}
        for suf, b in buckets:
            rules[fam + ":" + suf] = {"feature": feat, "is_mask": mis[b], "oos_mask": moos[b], "cuts": cuts}
    for feat in ("team_round_std", "map_cv_is"):
        fis = is_df[feat].to_numpy(dtype=float)
        cut, mis, _ = median_masks(fis, fis)
        _, moos, _ = median_masks(fis, oos_df[feat].to_numpy(dtype=float), cut)
        rules[feat + ":low_half"] = {"feature": feat, "is_mask": mis["below_median"], "oos_mask": moos["below_median"], "cuts": [cut]}
        rules[feat + ":high_half"] = {"feature": feat, "is_mask": mis["above_median"], "oos_mask": moos["above_median"], "cuts": [cut]}

    def recal_legs(d, mask):
        legs = []
        for s in slots:
            res = d[s + "_resid"].to_numpy()
            legs.append(hit_with(res[mask], thr_for(res[mask], "O"), "O").astype(int))
        return legs

    results = {}
    for name, ru in rules.items():
        mi, mo = ru["is_mask"], ru["oos_mask"]
        r_is = slip_stats(h_is[mi], d_is[mi], [l[mi] for l in L_is], rng, base=(h_is, d_is))
        il = recal_legs(is_df, mi)
        r_is_rc = slip_stats(sum(il), d_is[mi], il, rng)
        raw = slip_stats(h_oos[mo], d_oos[mo], [l[mo] for l in L_oos], rng, base=(h_oos, d_oos))
        rl_ = recal_legs(oos_df, mo)
        rc = slip_stats(sum(rl_), d_oos[mo], rl_, rng, base=(h_oos, d_oos))
        raw["kept_share"] = rc["kept_share"] = float(mo.mean())
        by_year = {}
        for y in (2018, 2019, 2020):
            ym = oos_df["year"].to_numpy() == y
            sel = mo & ym
            by_year[str(y)] = {"n": int(sel.sum()),
                               "roi_raw": float(roi6(h_oos[sel]).mean()) if sel.sum() else None,
                               "roi_unfiltered": float(roi6(h_oos[ym]).mean())}
        results[name] = {"feature": ru["feature"], "cuts": ru["cuts"], "is_kept_share": float(mi.mean()),
                         "is_raw": r_is, "is_recal": r_is_rc, "oos_raw": raw, "oos_recal": rc, "oos_by_year": by_year}

    names = list(results.keys())
    q_raw = bh_fdr([results[n]["oos_raw"]["diff_p"] for n in names])
    q_rc = bh_fdr([results[n]["oos_recal"]["diff_p"] for n in names])
    for n, a, b in zip(names, q_raw, q_rc):
        results[n]["oos_raw"]["bh_q"] = float(a)
        results[n]["oos_recal"]["bh_q"] = float(b)

    best_is = max(names, key=lambda n: (results[n]["is_raw"]["roi"], results[n]["is_recal"]["roi"]))
    best_is_rc = max(names, key=lambda n: results[n]["is_recal"]["roi"])
    top5 = sorted(names, key=lambda n: results[n]["is_raw"]["roi"], reverse=True)[:5]
    combos = {}
    for i in range(len(top5)):
        for j in range(i + 1, len(top5)):
            a, b = top5[i], top5[j]
            if rules[a]["feature"] == rules[b]["feature"]:
                continue
            mi = rules[a]["is_mask"] & rules[b]["is_mask"]
            if mi.mean() < 0.10:
                continue
            combos[a + " & " + b] = {"is_roi": slip_stats(h_is[mi], d_is[mi], [l[mi] for l in L_is], rng)["roi"],
                                     "is_kept": float(mi.mean()), "a": a, "b": b}
    best_combo = max(combos, key=lambda k: combos[k]["is_roi"]) if combos else None
    combo_oos = None
    if best_combo:
        a, b = combos[best_combo]["a"], combos[best_combo]["b"]
        mo = rules[a]["oos_mask"] & rules[b]["oos_mask"]
        raw = slip_stats(h_oos[mo], d_oos[mo], [l[mo] for l in L_oos], rng, base=(h_oos, d_oos))
        rl_ = recal_legs(oos_df, mo)
        rc = slip_stats(sum(rl_), d_oos[mo], rl_, rng, base=(h_oos, d_oos))
        raw["kept_share"] = rc["kept_share"] = float(mo.mean())
        combo_oos = {"rule": best_combo, "is": combos[best_combo], "oos_raw": raw, "oos_recal": rc}

    for n in names:
        rr, rc = results[n]["oos_raw"], results[n]["oos_recal"]
        print("  %-32s IS=%+7.1f%% | OOS raw n=%5d (%4.1f%%) HR=%.3f ROI=%+7.1f%% diff=%+6.1f [%+6.1f,%+6.1f] q=%.3f beS=%.3f | recal HR=%.3f ROI=%+7.1f%% diff=%+6.1f [%+6.1f,%+6.1f] q=%.3f lift=%.2f beS=%.3f" % (
            n, results[n]["is_raw"]["roi"] * 100, rr["n_slips"], rr["kept_share"] * 100, rr["mean_leg_hr"], rr["roi"] * 100,
            rr["diff"] * 100, rr["diff_lo"] * 100, rr["diff_hi"] * 100, rr["bh_q"], rr["be_scale"],
            rc["mean_leg_hr"], rc["roi"] * 100, rc["diff"] * 100, rc["diff_lo"] * 100, rc["diff_hi"] * 100, rc["bh_q"], rc["lift"], rc["be_scale"]), flush=True)
    print("  IS-selected (raw): %s; IS-selected (recal): %s; IS-selected combo: %s" % (best_is, best_is_rc, best_combo), flush=True)
    if combo_oos:
        rr, rc = combo_oos["oos_raw"], combo_oos["oos_recal"]
        print("  combo OOS raw ROI=%+.1f%% diff=%+.1f [%+.1f,%+.1f] | recal ROI=%+.1f%% diff=%+.1f [%+.1f,%+.1f] kept=%.1f%%" % (
            rr["roi"] * 100, rr["diff"] * 100, rr["diff_lo"] * 100, rr["diff_hi"] * 100,
            rc["roi"] * 100, rc["diff"] * 100, rc["diff_lo"] * 100, rc["diff_hi"] * 100, rr["kept_share"] * 100), flush=True)

    return {
        "diag": diag, "n_is": int(len(is_df)), "n_oos": int(len(oos_df)),
        "baseline_oos": base_oos, "baseline_is": base_is, "coverage": coverage,
        "is_only_map_stats": is_maps, "feature_info": feat_info, "filters": results,
        "is_selected_raw": best_is, "is_selected_recal": best_is_rc,
        "is_combo_candidates": combos, "is_selected_combo": combo_oos,
    }


# -----------------------------------------------------------------------------
# Part 2: Soccer
# -----------------------------------------------------------------------------
def soccer_team_vol(pass_df: pd.DataFrame) -> pd.DataFrame:
    """Causal std of each team's total passes over its prior <=10 matches (strictly prior dates)."""
    df = pass_df.sort_values(["match_date", "match_id", "is_home", "player"]).reset_index(drop=True)
    tm = df.groupby(["match_date", "match_id", "league", "team", "is_home"], as_index=False).agg(
        tot=("pass_att", "sum"), n=("player", "size"))
    # keep only complete 11v11 matches with plausible totals, matching the panel builder
    ok_ids = set()
    for (dt, mid), g in df.groupby(["match_date", "match_id"], sort=False):
        if len(g["team"].unique()) != 2:
            continue
        h = g[g["is_home"] == 1]
        a = g[g["is_home"] == 0]
        if len(h) != 11 or len(a) != 11 or h["pass_att"].sum() <= 50 or a["pass_att"].sum() <= 50:
            continue
        ok_ids.add((str(dt), int(mid)))
    tm = tm[[(str(d), int(m)) in ok_ids for d, m in zip(tm["match_date"], tm["match_id"])]]
    recs = []
    hist = defaultdict(lambda: deque(maxlen=10))

    def sd(k):
        dq = hist[k]
        return float(np.std(dq, ddof=1)) if len(dq) >= 5 else np.nan

    for dt, day in tm.groupby("match_date", sort=True):
        for mid, g in day.groupby("match_id"):
            if len(g) != 2:
                continue
            h = g[g.is_home == 1]
            a = g[g.is_home == 0]
            if len(h) != 1 or len(a) != 1:
                continue
            lg = h.league.iloc[0]
            sh, sa = sd((lg, h.team.iloc[0])), sd((lg, a.team.iloc[0]))
            both = np.isfinite(sh) and np.isfinite(sa)
            recs.append({"match_id": int(mid), "date_str": str(dt),
                         "vol_mean": float(np.mean([sh, sa])) if both else np.nan,
                         "vol_max": float(max(sh, sa)) if both else np.nan})
        for mid, g in day.groupby("match_id"):
            if len(g) != 2:
                continue
            for r in g.itertuples(index=False):
                hist[(r.league, r.team)].append(float(r.tot))
    return pd.DataFrame(recs)


def run_soccer_mix(name, is_df, oos_df, rng):
    slots = ["%s_p%d" % (s, i) for s in ("H", "A") for i in (1, 2, 3)]
    sides = {"H_p1": "O", "H_p2": "O", "H_p3": "O", "A_p1": "U", "A_p2": "U", "A_p3": "U"}

    def resid(d, s):
        return d[s + "_act"].to_numpy() - d[s + "_pred"].to_numpy()

    oos_thr = {s: thr_for(resid(oos_df, s), sides[s]) for s in slots}
    is_thr = {s: thr_for(resid(is_df, s), sides[s]) for s in slots}
    L_oos = [hit_with(resid(oos_df, s), oos_thr[s], sides[s]).astype(int) for s in slots]
    L_is = [hit_with(resid(is_df, s), is_thr[s], sides[s]).astype(int) for s in slots]
    h_oos, h_is = sum(L_oos), sum(L_is)
    d_oos, d_is = oos_df["date_str"].to_numpy(), is_df["date_str"].to_numpy()
    base_oos = slip_stats(h_oos, d_oos, L_oos, rng)
    base_is = slip_stats(h_is, d_is, L_is, rng)
    print("  [%s] baseline OOS n=%d ROI=%+.2f%% beScale=%.3f | IS n=%d ROI=%+.2f%%" % (
        name, base_oos["n_slips"], base_oos["roi"] * 100, base_oos["be_scale"], base_is["n_slips"], base_is["roi"] * 100), flush=True)

    for d in (is_df, oos_df):
        d["parity_gap"] = (d["h_for"] - d["a_for"]).abs()
        d["pace"] = d["h_for"] + d["a_for"]

    spec = [
        ("poss_parity", "parity_gap", [("closest", "low"), ("mid", "mid"), ("lopsided", "high")]),
        ("pass_vol", "vol_mean", [("low", "low"), ("mid", "mid"), ("high", "high")]),
        ("pass_vol_max", "vol_max", [("low", "low"), ("mid", "mid"), ("high", "high")]),
        ("pass_pace", "pace", [("low", "low"), ("mid", "mid"), ("high", "high")]),
    ]
    rules, feat_info = {}, {}
    for fam, feat, buckets in spec:
        fis = is_df[feat].to_numpy(dtype=float)
        cuts, mis, ok_is = tertile_masks(fis, fis)
        _, moos, ok_oos = tertile_masks(fis, oos_df[feat].to_numpy(dtype=float), cuts)
        feat_info[feat] = {"is_tertile_cuts": cuts, "is_defined": float(ok_is.mean()), "oos_defined": float(ok_oos.mean())}
        for suf, b in buckets:
            rules[fam + ":" + suf] = {"feature": feat, "is_mask": mis[b], "oos_mask": moos[b], "cuts": cuts}
    for feat in ("vol_mean", "pace", "parity_gap"):
        fis = is_df[feat].to_numpy(dtype=float)
        cut, mis, _ = median_masks(fis, fis)
        _, moos, _ = median_masks(fis, oos_df[feat].to_numpy(dtype=float), cut)
        rules[feat + ":below_median"] = {"feature": feat, "is_mask": mis["below_median"], "oos_mask": moos["below_median"], "cuts": [cut]}
        rules[feat + ":above_median"] = {"feature": feat, "is_mask": mis["above_median"], "oos_mask": moos["above_median"], "cuts": [cut]}

    def recal_legs(d, mask):
        legs = []
        for s in slots:
            res = resid(d, s)
            legs.append(hit_with(res[mask], thr_for(res[mask], sides[s]), sides[s]).astype(int))
        return legs

    results = {}
    for rn, ru in rules.items():
        mi, mo = ru["is_mask"], ru["oos_mask"]
        r_is = slip_stats(h_is[mi], d_is[mi], [l[mi] for l in L_is], rng, base=(h_is, d_is))
        il = recal_legs(is_df, mi)
        r_is_rc = slip_stats(sum(il), d_is[mi], il, rng)
        raw = slip_stats(h_oos[mo], d_oos[mo], [l[mo] for l in L_oos], rng, base=(h_oos, d_oos))
        rl_ = recal_legs(oos_df, mo)
        rc = slip_stats(sum(rl_), d_oos[mo], rl_, rng, base=(h_oos, d_oos))
        raw["kept_share"] = rc["kept_share"] = float(mo.mean())
        by_season = {}
        for sy in sorted(oos_df["season"].unique()):
            ym = oos_df["season"].to_numpy() == sy
            sel = mo & ym
            by_season[str(int(sy))] = {"n": int(sel.sum()), "roi_raw": float(roi6(h_oos[sel]).mean()) if sel.sum() else None,
                                       "roi_unfiltered": float(roi6(h_oos[ym]).mean())}
        results[rn] = {"feature": ru["feature"], "cuts": ru["cuts"], "is_kept_share": float(mi.mean()),
                       "is_raw": r_is, "is_recal": r_is_rc, "oos_raw": raw, "oos_recal": rc, "oos_by_season": by_season}
    names = list(results)
    q_raw = bh_fdr([results[n]["oos_raw"]["diff_p"] for n in names])
    q_rc = bh_fdr([results[n]["oos_recal"]["diff_p"] for n in names])
    for n, a, b in zip(names, q_raw, q_rc):
        results[n]["oos_raw"]["bh_q"] = float(a)
        results[n]["oos_recal"]["bh_q"] = float(b)
    best_is = max(names, key=lambda n: (results[n]["is_raw"]["roi"], results[n]["is_recal"]["roi"]))
    best_is_rc = max(names, key=lambda n: results[n]["is_recal"]["roi"])
    for n in names:
        rr, rc = results[n]["oos_raw"], results[n]["oos_recal"]
        print("  [%s] %-28s IS=%+7.1f%% | OOS raw n=%5d (%4.1f%%) HR=%.3f ROI=%+7.1f%% diff=%+6.1f [%+6.1f,%+6.1f] q=%.3f beS=%.3f | recal HR=%.3f ROI=%+7.1f%% diff=%+6.1f [%+6.1f,%+6.1f] q=%.3f lift=%.2f beS=%.3f" % (
            name, n, results[n]["is_raw"]["roi"] * 100, rr["n_slips"], rr["kept_share"] * 100, rr["mean_leg_hr"], rr["roi"] * 100,
            rr["diff"] * 100, rr["diff_lo"] * 100, rr["diff_hi"] * 100, rr["bh_q"], rr["be_scale"],
            rc["mean_leg_hr"], rc["roi"] * 100, rc["diff"] * 100, rc["diff_lo"] * 100, rc["diff_hi"] * 100, rc["bh_q"], rc["lift"], rc["be_scale"]), flush=True)
    print("  [%s] IS-selected (raw): %s; IS-selected (recal): %s" % (name, best_is, best_is_rc), flush=True)
    return {"n_is": int(len(is_df)), "n_oos": int(len(oos_df)), "baseline_oos": base_oos, "baseline_is": base_is,
            "feature_info": feat_info, "filters": results, "is_selected_raw": best_is, "is_selected_recal": best_is_rc}


def run_part2():
    print("=== PART 2: Soccer SOC-PASS-1 causal match filters ===", flush=True)
    rng = np.random.default_rng(SEED + 1)
    pass_df = pd.read_parquet(ROOT / "data" / "spl153" / "top5_passing_2022_2026.parquet")
    matches = socx.build_panel(pass_df)
    vol = soccer_team_vol(pass_df)
    out = {}
    for name, sel in (("DMF", socx.sel_dmf), ("TOP3", socx.sel_top3)):
        mdf = socx.apply_selection(matches, sel)
        mdf = mdf.merge(vol, on=["match_id", "date_str"], how="left")
        is_df, oos_df = socx.fit_predict(mdf)
        out[name] = run_soccer_mix(name, is_df, oos_df, rng)
    return out



def compact_ref(p):
    keep = ("n_slips", "kept_share", "mean_leg_hr", "roi", "ci_lo", "ci_hi", "diff", "diff_lo", "diff_hi", "diff_p", "bh_q", "lift", "be_top", "be_scale")
    out = {"baseline_oos": {k: p["baseline_oos"][k] for k in keep if k in p["baseline_oos"]}, "filters": {}}
    for n, v in p["filters"].items():
        out["filters"][n] = {"is_raw_roi": v["is_raw"]["roi"],
                             "oos_raw": {k: v["oos_raw"][k] for k in keep if k in v["oos_raw"]},
                             "oos_recal": {k: v["oos_recal"][k] for k in keep if k in v["oos_recal"]}}
    out["is_selected_raw"] = p["is_selected_raw"]
    return out


def main():
    global TARGET
    p1 = run_part1()
    p2 = run_part2()
    TARGET = 0.50
    print("=== REFERENCE: oos_exact_50 ===", flush=True)
    r1 = run_part1()
    r2 = run_part2()
    ref = {"target": 0.50, "part1_csgo": compact_ref(r1),
           "part2_soccer": {m: compact_ref(r2[m]) for m in r2}}
    def _round(o):
        if isinstance(o, float):
            return float("%.5g" % o)
        if isinstance(o, dict):
            return {k: _round(v) for k, v in o.items() if k not in ("leg_hrs", "n_dates", "roi_at_scale_075", "roi_at_scale_060")}
        if isinstance(o, list):
            return [_round(v) for v in o]
        return o

    # reference_50 is printed to stdout only, keeping data/spl157 under 100 KB
    SUMMARY_JSON.write_text(json.dumps(_round({"part1_csgo": p1, "part2_soccer": p2}), separators=(",", ":"), default=float))
    print("Saved %s (%.1f KB)" % (SUMMARY_JSON, SUMMARY_JSON.stat().st_size / 1024), flush=True)


if __name__ == "__main__":
    main()
