#!/usr/bin/env python3
"""
SPL-154: Two-part $0 cached-panel stress test & live-board audit.

Part 1: Critical self-check stress tests on Soccer SOC-PASS-1 (Passes Attempted
        possession-conservation 3 MORE + 3 LESS), reusing data/spl153/ parquets
        with ZERO historical downloads. Tests live-board-matched position mixes
        (1 DEF + 1 MID + 1 FWD, no-defender 2 MID + 1 FWD, random 3 outfield
        starters), early-exit / possession-mismatch exclusions, 2-game topologies
        on the DMF mix, and single-leg line-vig stress down to 45.5%.
Part 2: One polite live snapshot of PrizePicks + Underdog Esports boards to check
        whether CS2 Maps 1-2 Kills round-count stacks are standard 1.0x buildable.
"""

from __future__ import annotations

import importlib.util
import json
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/Users/tofuinparis/Projects/sports")
SRC_DIR = ROOT / "data" / "spl153"
OUT_DIR = ROOT / "data" / "spl154"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_JSON = OUT_DIR / "results_summary.json"

spec = importlib.util.spec_from_file_location(
    "soc153", ROOT / "research" / "soccer_dfs_correlation_stacks_falsification.py")
soc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(soc)

SEED = 15401
PAY6 = soc.PAYOUT_PP_6FLEX
PAY5 = soc.PAYOUT_PP_5FLEX

DEF_POS = {"CB", "RB", "LB", "WB"}
MID_POS = {"CM", "DM", "AM", "LM", "RM"}
FWD_POS = {"FW", "LW", "RW"}


def pos_group(p: str) -> str:
    if p in DEF_POS:
        return "DEF"
    if p in MID_POS:
        return "MID"
    if p in FWD_POS:
        return "FWD"
    return "GK" if p == "GK" else "OTH"


def build_panel(pass_df: pd.DataFrame, min_prior_starts: int = 3, window: int = 10):
    """Same match filtering and causal history logic as spl153, but keeps every
    starting outfield player with a causal prior-10 mean so alternative position
    mixes can be selected without leakage."""
    df = pass_df.sort_values(["match_date", "match_id", "is_home", "player"]).reset_index(drop=True)
    match_groups = {}
    for (dt, mid), grp in df.groupby(["match_date", "match_id"], sort=True):
        if len(grp["team"].unique()) != 2:
            continue
        h = grp[grp["is_home"] == 1]
        a = grp[grp["is_home"] == 0]
        if len(h) != 11 or len(a) != 11:
            continue
        if h["pass_att"].sum() <= 50 or a["pass_att"].sum() <= 50:
            continue
        match_groups[(dt, int(mid))] = (str(grp["league"].iloc[0]), int(grp["season"].iloc[0]), h, a)

    hist = defaultdict(lambda: deque(maxlen=window))
    t_for = defaultdict(lambda: deque(maxlen=window))
    t_agn = defaultdict(lambda: deque(maxlen=window))
    lg_tot = defaultdict(lambda: deque(maxlen=200))
    by_date = defaultdict(list)
    for (dt, mid), val in match_groups.items():
        by_date[dt].append((mid, val))

    matches = []
    for dt in sorted(by_date.keys()):
        day = by_date[dt]
        for mid, (lg, sy, h_df, a_df) in day:
            ht = str(h_df["team"].iloc[0])
            at = str(a_df["team"].iloc[0])
            lg_avg = (sum(lg_tot[lg]) / len(lg_tot[lg])) if len(lg_tot[lg]) >= 20 else 440.0

            def roll(d, k, default):
                return (sum(d[k]) / len(d[k])) if len(d[k]) >= 3 else default

            rec = {
                "league": lg, "season": sy, "date_str": dt, "match_id": mid,
                "h_team": ht, "a_team": at,
                "h_for": roll(t_for, (lg, ht), lg_avg), "a_for": roll(t_for, (lg, at), lg_avg),
                "h_agn": roll(t_agn, (lg, ht), lg_avg), "a_agn": roll(t_agn, (lg, at), lg_avg),
                "lg_avg": lg_avg,
            }
            for side, t_df, team in (("H", h_df, ht), ("A", a_df, at)):
                cands = []
                mins_all = []
                for r in t_df.itertuples(index=False):
                    mins_all.append(int(r.mins))
                    if r.pos == "GK":
                        continue
                    dq = hist.get((lg, team, r.player))
                    if dq and len(dq) >= min_prior_starts:
                        cands.append({"player": r.player, "pos": r.pos, "grp": pos_group(r.pos),
                                      "mean": sum(dq) / len(dq), "n": len(dq),
                                      "act": float(r.pass_att), "mins": int(r.mins)})
                rec[side + "_cands"] = cands
                rec[side + "_mins"] = mins_all
            matches.append(rec)

        for mid, (lg, sy, h_df, a_df) in day:
            ht = str(h_df["team"].iloc[0])
            at = str(a_df["team"].iloc[0])
            hs = float(h_df["pass_att"].sum())
            as_ = float(a_df["pass_att"].sum())
            t_for[(lg, ht)].append(hs)
            t_agn[(lg, ht)].append(as_)
            t_for[(lg, at)].append(as_)
            t_agn[(lg, at)].append(hs)
            lg_tot[lg].append(hs)
            lg_tot[lg].append(as_)
            for t_df, team in ((h_df, ht), (a_df, at)):
                for r in t_df.itertuples(index=False):
                    hist[(lg, team, r.player)].append(float(r.pass_att))
    return matches


def srt(cands):
    return sorted(cands, key=lambda c: (c["mean"], c["n"]), reverse=True)


def sel_top3(cands):
    s = srt(cands)
    return s[:3] if len(s) >= 3 else None


def sel_dmf(cands):
    out = []
    for g in ("DEF", "MID", "FWD"):
        s = srt([c for c in cands if c["grp"] == g])
        if not s:
            return None
        out.append(s[0])
    return out


def sel_nodef(cands):
    m = srt([c for c in cands if c["grp"] == "MID"])
    f = srt([c for c in cands if c["grp"] == "FWD"])
    if len(m) < 2 or len(f) < 1:
        return None
    return [m[0], m[1], f[0]]


def make_rand(seed):
    rng = np.random.default_rng(seed)

    def sel(cands):
        if len(cands) < 3:
            return None
        idx = rng.choice(len(cands), size=3, replace=False)
        return srt([cands[i] for i in idx])
    return sel


META = ("league", "season", "date_str", "match_id", "h_team", "a_team",
        "h_for", "a_for", "h_agn", "a_agn", "lg_avg")


def apply_selection(matches, selector) -> pd.DataFrame:
    rows = []
    for m in matches:
        h = selector(m["H_cands"])
        a = selector(m["A_cands"])
        if h is None or a is None:
            continue
        row = {k: m[k] for k in META}
        for side, sel in (("H", h), ("A", a)):
            for i, c in enumerate(sel, start=1):
                row[f"{side}_p{i}_act"] = c["act"]
                row[f"{side}_p{i}_mean"] = c["mean"]
                row[f"{side}_p{i}_grp"] = c["grp"]
                row[f"{side}_p{i}_mins"] = c["mins"]
        row["early_exit"] = any(x <= 30 for x in m["H_mins"] + m["A_mins"])
        row["early_exit_45"] = any(x <= 45 for x in m["H_mins"] + m["A_mins"])
        rows.append(row)
    return pd.DataFrame(rows)


FEATS = ["h_for", "a_for", "h_agn", "a_agn", "lg_avg"]


def fit_predict(mdf: pd.DataFrame):
    is_df = mdf[mdf["season"].isin([2022, 2023])].reset_index(drop=True)
    oos_df = mdf[mdf["season"].isin([2024, 2025, 2026])].reset_index(drop=True)
    for col in ("H_p1", "H_p2", "H_p3", "A_p1", "A_p2", "A_p3"):
        X_is = np.column_stack([np.ones(len(is_df)), is_df[f"{col}_mean"].to_numpy()] + [is_df[f].to_numpy() for f in FEATS])
        X_oos = np.column_stack([np.ones(len(oos_df)), oos_df[f"{col}_mean"].to_numpy()] + [oos_df[f].to_numpy() for f in FEATS])
        beta, *_ = np.linalg.lstsq(X_is, is_df[f"{col}_act"].to_numpy(), rcond=None)
        is_df[f"{col}_pred"] = X_is @ beta
        oos_df[f"{col}_pred"] = X_oos @ beta
    return is_df, oos_df


def calib(is_df, oos_df, col, regime, direction, target=None) -> np.ndarray:
    if regime != "target":
        return soc.calibrate_leg(is_df[f"{col}_act"].to_numpy(), is_df[f"{col}_pred"].to_numpy(),
                                 oos_df[f"{col}_act"].to_numpy(), oos_df[f"{col}_pred"].to_numpy(),
                                 regime, direction)
    res = (oos_df[f"{col}_act"] - oos_df[f"{col}_pred"]).to_numpy()
    if direction == "O":
        return res > float(np.quantile(res, 1.0 - target))
    return res < float(np.quantile(res, target))


def legs_for(is_df, oos_df, regime, target=None):
    L = {}
    for side in ("H", "A"):
        for i in (1, 2, 3):
            for d in ("O", "U"):
                L[f"{side}{i}{d}"] = calib(is_df, oos_df, f"{side}_p{i}", regime, d, target).astype(int)
    return L


def slip_1g(L, orient="HomeO"):
    keys = ["H1O", "H2O", "H3O", "A1U", "A2U", "A3U"] if orient == "HomeO" else ["A1O", "A2O", "A3O", "H1U", "H2U", "H3U"]
    return sum(L[k] for k in keys), [float(L[k].mean()) for k in keys]


def summarize(name, hits, dates, pay, hrs, rng, ctrl=None):
    ch, cd = (ctrl if ctrl is not None else (None, None))
    return soc.summarize_slip(name, np.asarray(hits), np.asarray(dates), pay, hrs, rng, ch, cd)


def subset_summary(name, hits, dates, pay, mask, rng):
    hits = np.asarray(hits)[mask]
    dates = np.asarray(dates)[mask]
    if len(hits) == 0:
        return {"name": name, "n_slips": 0}
    rois = soc.eval_slip_payouts(hits, pay)
    lo, hi = soc.date_cluster_boot(rois, dates, rng)
    bt, bs = soc.solve_breakevens(hits, pay)
    return {"name": name, "n_slips": int(len(hits)), "roi": float(rois.mean()), "ci_lo": lo, "ci_hi": hi,
            "be_top": bt, "be_scale": bs, "p_top": float(np.mean(hits == max(pay)))}


def eval_mix(is_df, oos_df, regime, target, rng, label):
    L = legs_for(is_df, oos_df, regime, target)
    d1 = oos_df["date_str"].to_numpy()
    res = {}
    ctrl6 = soc.build_cross_game_ctrl([L["H1O"], L["H2O"], L["H3O"], L["A1U"], L["A2U"], L["A3U"]], d1, rng)
    h, hrs = slip_1g(L, "HomeO")
    res["1g_3O3U_HomeO"] = summarize(f"{label} 1g 3O+3U HomeO", h, d1, PAY6, hrs, rng, ctrl6)
    hs, hrss = slip_1g(L, "AwayO")
    res["1g_3O3U_AwayO"] = summarize(f"{label} 1g 3O+3U AwayO", hs, d1, PAY6, hrss, rng, ctrl6)
    h5 = L["H1O"] + L["H2O"] + L["H3O"] + L["A1U"] + L["A2U"]
    res["5P_PP"] = summarize(f"{label} PP 5-Flex", h5, d1, PAY5,
                             [float(L[k].mean()) for k in ("H1O", "H2O", "H3O", "A1U", "A2U")], rng)
    res["CTRL6"] = summarize(f"{label} cross-game ctrl", ctrl6[0], ctrl6[1], PAY6, hrs, rng)
    res["corr"] = {
        "same_team_p1_p2_phi": soc.phi_corr(L["H1O"], L["H2O"]),
        "same_team_p1_p3_phi": soc.phi_corr(L["H1O"], L["H3O"]),
        "same_team_p2_p3_phi": soc.phi_corr(L["H2O"], L["H3O"]),
        "opp_H1_A1_same_dir_phi": soc.phi_corr(L["H1O"], L["A1O"]),
        "oriented_H1O_A1U_phi": soc.phi_corr(L["H1O"], L["A1U"]),
    }
    return res, L, h, hs


REGIMES = [("oos_exact_50", None), ("oos_exact_485", None)]


def run_part1() -> dict:
    print("=== PART 1: Soccer SOC-PASS stress tests (cached spl153 parquets) ===", flush=True)
    pass_df = pd.read_parquet(SRC_DIR / "top5_passing_2022_2026.parquet")
    matches = build_panel(pass_df)
    rng = np.random.default_rng(SEED)
    out: dict = {"mixes": {}, "composition": {}, "exclusions": {}, "vig": {}, "rand_seeds": {}, "two_game": {}, "stability": {}}

    panels = {}
    for name, sel in {"TOP3": sel_top3, "DMF": sel_dmf, "NO-DEF": sel_nodef}.items():
        mdf = apply_selection(matches, sel)
        panels[name] = fit_predict(mdf)
        is_df, oos_df = panels[name]
        comp = {}
        for side in ("H", "A"):
            for i in (1, 2, 3):
                comp[f"{side}_p{i}"] = oos_df[f"{side}_p{i}_grp"].value_counts(normalize=True).round(3).to_dict()
                comp[f"{side}_p{i}_median_passes"] = float(oos_df[f"{side}_p{i}_act"].median())
        out["composition"][name] = comp
        out["mixes"][name] = {"n_is": int(len(is_df)), "n_oos": int(len(oos_df))}
        print(f"  [{name}] IS={len(is_df)} OOS={len(oos_df)}", flush=True)

    rand_panels = [fit_predict(apply_selection(matches, make_rand(sd))) for sd in [15411, 15412, 15413, 15414, 15415]]

    stored = {}
    for name in ("TOP3", "DMF", "NO-DEF"):
        is_df, oos_df = panels[name]
        for reg, tgt in REGIMES:
            res, L, h, hs = eval_mix(is_df, oos_df, reg, tgt, rng, name)
            out["mixes"][name][reg] = res
            stored[(name, reg)] = (L, h, hs)
            r = res["1g_3O3U_HomeO"]
            print(f"  [{name} {reg}] 1g ROI={r['roi']*100:+.2f}% [{r['ci_lo']*100:+.2f},{r['ci_hi']*100:+.2f}] beTop={r['be_top']:.2f}x", flush=True)

    out["mixes"]["RAND3"] = {}
    for reg, tgt in REGIMES:
        per_seed, per_match = [], []
        for k, (is_df, oos_df) in enumerate(rand_panels):
            res, L, h, hs = eval_mix(is_df, oos_df, reg, tgt, rng, f"RAND3-s{k+1}")
            r = res["1g_3O3U_HomeO"]
            per_seed.append({"seed": k + 1, "n_oos": int(len(oos_df)), "roi": r["roi"], "ci_lo": r["ci_lo"],
                             "ci_hi": r["ci_hi"], "be_top": r["be_top"], "be_scale": r["be_scale"],
                             "roi_awayO": res["1g_3O3U_AwayO"]["roi"], "roi_5p": res["5P_PP"]["roi"],
                             "leg_hr": r["mean_leg_hr"],
                             "grp_share": pd.concat([oos_df[f"H_p{i}_grp"] for i in (1, 2, 3)]).value_counts(normalize=True).round(3).to_dict()})
            per_match.append(pd.DataFrame({"match_id": oos_df["match_id"].to_numpy(), "date_str": oos_df["date_str"].to_numpy(),
                                           "roi": soc.eval_slip_payouts(np.asarray(h), PAY6),
                                           "roi_sym": soc.eval_slip_payouts(np.asarray(hs), PAY6),
                                           "top": (np.asarray(h) == 6).astype(float)}))
        out["rand_seeds"][reg] = per_seed
        merged = per_match[0][["match_id", "date_str"]].copy()
        for k, t in enumerate(per_match):
            merged = merged.merge(t[["match_id", "roi", "roi_sym", "top"]].rename(
                columns={"roi": f"r{k}", "roi_sym": f"s{k}", "top": f"t{k}"}), on="match_id", how="inner")
        avg = merged[[f"r{k}" for k in range(5)]].mean(axis=1).to_numpy()
        avgs = merged[[f"s{k}" for k in range(5)]].mean(axis=1).to_numpy()
        dts = merged["date_str"].to_numpy()
        lo, hi = soc.date_cluster_boot(avg, dts, rng)
        los, his = soc.date_cluster_boot(avgs, dts, rng)
        out["mixes"]["RAND3"][reg] = {
            "n_common_oos": int(len(merged)), "roi": float(avg.mean()), "ci_lo": lo, "ci_hi": hi,
            "roi_awayO": float(avgs.mean()), "ci_lo_awayO": los, "ci_hi_awayO": his,
            "p_top_avg": float(merged[[f"t{k}" for k in range(5)]].to_numpy().mean()),
            "seed_roi_min": min(s["roi"] for s in per_seed), "seed_roi_max": max(s["roi"] for s in per_seed),
            "be_top_seed_mean": float(np.mean([s["be_top"] for s in per_seed])),
            "be_scale_seed_mean": float(np.mean([s["be_scale"] for s in per_seed])),
        }
        rr = out["mixes"]["RAND3"][reg]
        print(f"  [RAND3 {reg}] avg ROI={rr['roi']*100:+.2f}% [{lo*100:+.2f},{hi*100:+.2f}] seeds {rr['seed_roi_min']*100:+.1f}..{rr['seed_roi_max']*100:+.1f}", flush=True)

    # Stress 4a: exclusions
    for name in ("TOP3", "DMF"):
        is_df, oos_df = panels[name]
        out["exclusions"][name] = {}
        mism_is = (is_df["h_for"] - is_df["a_for"]).abs().to_numpy()
        q1, q2 = np.quantile(mism_is, [1 / 3, 2 / 3])
        mism = (oos_df["h_for"] - oos_df["a_for"]).abs().to_numpy()
        for reg, tgt in REGIMES:
            L, h, hs = stored[(name, reg)]
            dts = oos_df["date_str"].to_numpy()
            ee = oos_df["early_exit"].to_numpy().astype(bool)
            ee45 = oos_df["early_exit_45"].to_numpy().astype(bool)
            ones = np.ones(len(oos_df), bool)
            ex = {
                "all": subset_summary("all", h, dts, PAY6, ones, rng),
                "no_early_exit_30": subset_summary("no starter <=30 min", h, dts, PAY6, ~ee, rng),
                "early_exit_30_only": subset_summary("some starter <=30 min", h, dts, PAY6, ee, rng),
                "no_early_exit_45": subset_summary("no starter <=45 min", h, dts, PAY6, ~ee45, rng),
                "early_exit_45_only": subset_summary("some starter <=45 min", h, dts, PAY6, ee45, rng),
                "mismatch_low": subset_summary("balanced possession tercile", h, dts, PAY6, mism <= q1, rng),
                "mismatch_mid": subset_summary("mid tercile", h, dts, PAY6, (mism > q1) & (mism <= q2), rng),
                "mismatch_high": subset_summary("big possession-mismatch tercile", h, dts, PAY6, mism > q2, rng),
                "excl_mismatch_high": subset_summary("excluding big mismatch", h, dts, PAY6, mism <= q2, rng),
            }
            strong_home = (oos_df["h_for"] >= oos_df["a_for"]).to_numpy()
            ex["more_on_stronger"] = subset_summary("MORE on possession-stronger team", np.where(strong_home, h, hs), dts, PAY6, ones, rng)
            ex["more_on_weaker"] = subset_summary("MORE on possession-weaker team", np.where(strong_home, hs, h), dts, PAY6, ones, rng)
            ex["share_early_exit_30"] = float(ee.mean())
            ex["share_early_exit_45"] = float(ee45.mean())
            ex["mismatch_cuts_is"] = [float(q1), float(q2)]
            out["exclusions"][name][reg] = ex

    # Stress 4b: 2-game topologies
    for name in ("TOP3", "DMF", "NO-DEF"):
        is_df, oos_df = panels[name]
        pairs = soc.build_two_game_pairs(oos_df, np.random.default_rng(SEED + 7))
        i1 = np.array([p[0] for p in pairs], dtype=np.int32)
        i2 = np.array([p[1] for p in pairs], dtype=np.int32)
        d2 = np.array([p[2] for p in pairs])
        out["two_game"][name] = {"n_pairs": int(len(pairs))}
        for reg, tgt in REGIMES:
            L = legs_for(is_df, oos_df, reg, tgt)
            trio = ("H1O", "H2O", "H3O")
            h2g = sum(L[k][i1] for k in trio) + sum(L[k][i2] for k in trio)
            hrs2 = [float(L[k][i1].mean()) for k in trio] + [float(L[k][i2].mean()) for k in trio]
            h42 = L["H1O"][i1] + L["H2O"][i1] + L["A1U"][i1] + L["A2U"][i1] + L["H1O"][i2] + L["A1U"][i2]
            hrs42 = [float(L[k][i1].mean()) for k in ("H1O", "H2O", "A1U", "A2U")] + [float(L["H1O"][i2].mean()), float(L["A1U"][i2].mean())]
            out["two_game"][name][reg] = {
                "2g_3+3_TeamO": summarize(f"{name} 2g 3+3 TeamO", h2g, d2, PAY6, hrs2, rng),
                "2g_4+2_Hybrid": summarize(f"{name} 2g 4+2 Hybrid", h42, d2, PAY6, hrs42, rng),
            }

    # Stress 5: line-vig stress
    targets = [0.50, 0.485, 0.47, 0.455, 0.44, 0.42, 0.40]
    for name in ("TOP3", "DMF", "NO-DEF"):
        is_df, oos_df = panels[name]
        dts = oos_df["date_str"].to_numpy()
        out["vig"][name] = {}
        for t in targets:
            L = legs_for(is_df, oos_df, "target", t)
            h, hrs = slip_1g(L, "HomeO")
            hs, hrss = slip_1g(L, "AwayO")
            s = summarize(f"{name} @{t}", h, dts, PAY6, hrs, rng)
            ss = summarize(f"{name} sym @{t}", hs, dts, PAY6, hrss, rng)
            h5 = L["H1O"] + L["H2O"] + L["H3O"] + L["A1U"] + L["A2U"]
            s5 = summarize(f"{name} 5p @{t}", h5, dts, PAY5, hrs[:5], rng)
            out["vig"][name][f"{t:.3f}"] = {
                "leg_hr": s["mean_leg_hr"], "roi": s["roi"], "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"],
                "be_top": s["be_top"], "be_scale": s["be_scale"],
                "roi_awayO": ss["roi"], "ci_lo_awayO": ss["ci_lo"],
                "roi_5p": s5["roi"], "ci_lo_5p": s5["ci_lo"],
                "top_0.75": s["haircuts_top"]["0.75"], "top_0.55": s["haircuts_top"]["0.55"],
                "prop_0.75": s["haircuts_prop"]["0.75"], "prop_0.55": s["haircuts_prop"]["0.55"],
            }
            print(f"  [VIG {name} {t:.3f}] legHR={s['mean_leg_hr']*100:.2f}% ROI={s['roi']*100:+.2f}% beTop={s['be_top']:.2f}x", flush=True)
        curve = []
        for t in np.round(np.arange(0.50, 0.299, -0.005), 3):
            L = legs_for(is_df, oos_df, "target", float(t))
            h, hrs = slip_1g(L, "HomeO")
            rois = soc.eval_slip_payouts(np.asarray(h), PAY6)
            lo, hi = soc.date_cluster_boot(rois, dts, rng)
            curve.append({"target": float(t), "leg_hr": float(np.mean(hrs)), "roi": float(rois.mean()), "ci_lo": lo})
        out["vig"][name]["breakeven_leg_hr_roi0"] = next((c["leg_hr"] for c in curve if c["roi"] <= 0), None)
        out["vig"][name]["breakeven_leg_hr_ci_lo0"] = next((c["leg_hr"] for c in curve if c["ci_lo"] <= 0), None)
        out["vig"][name]["curve"] = curve
        print(f"  [VIG {name}] breakeven leg HR: ROI=0 at {out['vig'][name]['breakeven_leg_hr_roi0']}, CI_lo=0 at {out['vig'][name]['breakeven_leg_hr_ci_lo0']}", flush=True)

    for name in ("TOP3", "DMF"):
        is_df, oos_df = panels[name]
        out["stability"][name] = {}
        for reg, tgt in REGIMES:
            L, h, hs = stored[(name, reg)]
            rois = soc.eval_slip_payouts(np.asarray(h), PAY6)
            out["stability"][name][reg] = {}
            for sy in sorted(oos_df["season"].unique()):
                m = oos_df["season"].to_numpy() == sy
                bt, bs = soc.solve_breakevens(np.asarray(h)[m], PAY6)
                out["stability"][name][reg][str(int(sy))] = {"n": int(m.sum()), "roi": float(rois[m].mean()), "be_top": bt}
            for lg in sorted(oos_df["league"].unique()):
                m = oos_df["league"].to_numpy() == lg
                bt, bs = soc.solve_breakevens(np.asarray(h)[m], PAY6)
                out["stability"][name][reg]["lg_" + lg] = {"n": int(m.sum()), "roi": float(rois[m].mean()), "be_top": bt}
    return out


# -----------------------------------------------------------------------------
# Part 2: live esports board audit
# -----------------------------------------------------------------------------
CTX = ssl.create_default_context()
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json",
}
ESPORT_PP = {265: "CS2", 121: "LoL", 159: "VAL", 174: "Dota2", 145: "COD", 274: "R6", 161: "RL", 268: "APEX"}
ESPORT_UD = {"CS", "CS2", "CSGO", "LOL", "VAL", "VALORANT", "DOTA", "DOTA2", "COD", "R6", "RL", "APEX", "ESPORTS"}


def fetch_json(url: str, tries: int = 4, wait: float = 20.0):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30, context=CTX) as r:
                return json.loads(r.read().decode("utf-8")), r.status
        except urllib.error.HTTPError as e:
            last = e.code
            if e.code == 429:
                time.sleep(wait * (i + 1))
                continue
            return None, e.code
        except Exception as e:  # noqa
            last = str(e)
            time.sleep(5)
    return None, last


def run_part2() -> dict:
    print("=== PART 2: Live Esports DFS board eligibility audit ===", flush=True)
    res: dict = {"snapshot_time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "pp_leagues": {}, "pp": {}, "ud": {}}
    lg, st = fetch_json("https://partner-api.prizepicks.com/leagues")
    res["pp_leagues_status"] = st
    active = {}
    if lg:
        for x in lg.get("data", []):
            lid = int(x["id"])
            if lid in ESPORT_PP:
                a = x["attributes"]
                active[lid] = {"name": a.get("name"), "projections_count": a.get("projections_count")}
    res["pp_leagues"] = {str(k): v for k, v in active.items()}
    print("  PP esports leagues:", res["pp_leagues"], flush=True)
    time.sleep(4)

    for lid, meta in active.items():
        name = ESPORT_PP[lid]
        if not meta.get("projections_count"):
            res["pp"][name] = {"league_id": lid, "status": "listed_zero_projections", "total_lines": 0}
            continue
        d, st = fetch_json(f"https://partner-api.prizepicks.com/projections?league_id={lid}&per_page=2500&single_stat=true")
        time.sleep(6)
        if d is None:
            res["pp"][name] = {"league_id": lid, "status": f"fetch_failed_{st}", "total_lines": 0}
            print(f"  PP {name}: fetch failed {st}", flush=True)
            continue
        inc = {(x["type"], x["id"]): x for x in d.get("included", [])}
        by_stat = defaultdict(Counter)
        lines = []
        for p in d.get("data", []):
            a = p.get("attributes", {})
            if a.get("is_promo"):
                continue
            pid = ((p.get("relationships") or {}).get("new_player") or {}).get("data", {}).get("id")
            pl = inc.get(("new_player", pid), {}).get("attributes", {})
            stt = a.get("stat_type", "")
            odds = a.get("odds_type", "standard")
            by_stat[stt][odds] += 1
            lines.append({"stat": stt, "odds": odds, "line": a.get("line_score"), "player": pl.get("display_name"),
                          "team": pl.get("team"), "game": a.get("game_id"), "desc": a.get("description"),
                          "start": a.get("start_time"), "status": a.get("status")})
        res["pp"][name] = {
            "league_id": lid, "status": "ok", "total_lines": len(lines),
            "stat_table": {s: {"total": int(sum(c.values())), "standard": int(c["standard"]),
                               "goblin": int(c["goblin"]), "demon": int(c["demon"])} for s, c in by_stat.items()},
            "lines": lines,
        }
        print(f"  PP {name}: {len(lines)} lines", flush=True)

    ud, st = fetch_json("https://api.underdogfantasy.com/v1/over_under_lines")
    res["ud_status"] = st
    if ud:
        games = {g["id"]: g for g in ud.get("games", [])}
        apps = {a["id"]: a for a in ud.get("appearances", [])}
        players = {p["id"]: p for p in ud.get("players", [])}
        res["ud_sport_game_counts"] = dict(Counter(g.get("sport_id") for g in games.values()))
        rows = []
        for l in ud.get("over_under_lines", []):
            ou = l.get("over_under") or {}
            ap = ou.get("appearance_stat") or {}
            app = apps.get(ap.get("appearance_id")) or {}
            p = players.get(app.get("player_id")) or {}
            g = games.get(app.get("match_id")) or {}
            sp = p.get("sport_id") or g.get("sport_id")
            if sp not in ESPORT_UD:
                continue
            opts = l.get("options") or []
            mults = [float(o.get("payout_multiplier") or 0) for o in opts if o.get("payout_multiplier") is not None]
            choices = sorted(o.get("choice") for o in opts)
            std = len(opts) == 2 and choices == ["higher", "lower"] and all(abs(m - 1.0) < 1e-6 for m in mults)
            tid = app.get("team_id") or p.get("team_id")
            side = "home" if tid == g.get("home_team_id") else ("away" if tid == g.get("away_team_id") else "?")
            rows.append({"sport": sp, "stat": ap.get("display_stat") or ap.get("stat"), "line": l.get("stat_value"),
                         "player": ((p.get("first_name") or "") + " " + (p.get("last_name") or "")).strip(),
                         "team_side": side, "match": g.get("abbreviated_title"), "match_id": app.get("match_id"),
                         "standard": std, "options": [(o.get("choice"), o.get("payout_multiplier")) for o in opts],
                         "status": l.get("status")})
        by_stat = defaultdict(Counter)
        for r in rows:
            by_stat[(r["sport"], r["stat"])]["standard" if r["standard"] else "variable_mult"] += 1
        res["ud"] = {"total_lines": len(rows), "rows": rows,
                     "stat_table": {f"{k[0]} | {k[1]}": dict(v) for k, v in by_stat.items()}}
        print(f"  UD esports lines: {len(rows)}", flush=True)
    return res


def main():
    prev = json.loads(SUMMARY_JSON.read_text()) if SUMMARY_JSON.exists() else {}
    p1 = prev["part1"] if ("--reuse-part1" in sys.argv and prev.get("part1")) else run_part1()
    p2 = prev["part2"] if ("--reuse-part2" in sys.argv and prev.get("part2")) else run_part2()
    SUMMARY_JSON.write_text(json.dumps({"part1": p1, "part2": p2}, indent=1, default=str))
    print("=== DONE ===", flush=True)


if __name__ == "__main__":
    main()
