#!/usr/bin/env python3
"""
Zero-download CS2/CS:GO DFS extensions (Power Plays, 2-/3-game cross-team hybrids,
Headshots and mixed Kills+Headshots stacks) on cached data/spl155/ panels, plus a
one-pass afternoon live Tennis + Soccer board eligibility snapshot.

Part 1A: Multi-year HLTV CS:GO MR15 causal OOS (same IS 2015-17 / OOS 2018-20 setup as e91c264).
Part 1B: Real Dec 2026 CS2 MR12 pre-match prop lines (kills_maps_1_2, headshots_maps_1_2).
Part 2: Live PrizePicks + Underdog Tennis and PrizePicks Soccer/EPL board snapshot.
"""

from __future__ import annotations

import importlib.util
import json
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/tofuinparis/Projects/sports")
DATA_DIR = ROOT / "data" / "spl155"
OUT_DIR = ROOT / "data" / "spl156"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_JSON = OUT_DIR / "results_summary.json"

spec = importlib.util.spec_from_file_location("cs155", ROOT / "research" / "cs2_dfs_correlation_stacks_falsification.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

SEED = 15601
PP6 = {6: 25.0, 5: 2.0, 4: 0.4}
PP4P = {4: 10.0}
PP3P = {3: 5.0}
UD3 = {3: 6.0}
PP2P = {2: 3.0}
REGIMES = ["oos_exact_50", "oos_exact_485", "oos_exact_470"]


def summ(name, hits, dates, pay, hrs, rng):
    hits = np.asarray(hits, dtype=np.int32)
    r = cs.summarize_slip(name, hits, np.asarray(dates), pay, [float(h) for h in hrs], rng)
    top = max(pay.keys())
    r["top_mult"] = pay[top]
    r["be_mult"] = r["be_top"]
    r["be_scale_vs_top"] = r["be_top"] / pay[top]
    r["hit_dist"] = {str(k): round(float(np.mean(hits == k)), 4) for k in range(top + 1)}
    # independence baseline ROI
    from math import comb
    p = float(np.mean(hrs))
    ev = 0.0
    n = len(hrs)
    for k, m in pay.items():
        ev += comb(n, k) * p**k * (1 - p) ** (n - k) * m
    r["indep_roi"] = ev - 1.0
    return r


def fmt(r):
    return (f"{r['name'][:44]:44s} n={r['n_slips']:5d} HR={r['mean_leg_hr']*100:4.1f}% "
            f"ROI={r['roi']*100:+7.2f}% [{r['ci_lo']*100:+7.2f}%,{r['ci_hi']*100:+7.2f}%] "
            f"indep={r['indep_roi']*100:+6.1f}% lift={r['lift']:5.2f}x beMult={r['be_mult']:6.2f}x "
            f"beScale={r['be_scale_vs_top']:.3f}")


def groups_by_date(df, k, rng, date_col="date_str"):
    out = []
    for dt, grp in df.groupby(date_col, sort=True):
        idxs = grp.index.to_numpy().copy()
        if len(idxs) < k:
            continue
        rng.shuffle(idxs)
        for i in range(0, len(idxs) - k + 1, k):
            out.append((tuple(int(x) for x in idxs[i:i + k]), str(dt)))
    return out


# ---------------------------------------------------------------- Part 1A
def run_part1a():
    print("=== PART 1A: CS:GO MR15 multi-year OOS Power Plays & cross-team hybrids ===", flush=True)
    rng = np.random.default_rng(SEED)
    mdf, diag = cs.build_causal_csgo_panel(min_prior=3, window=10)
    is_df = mdf[mdf["year"].isin([2015, 2016, 2017])].reset_index(drop=True)
    oos_df = mdf[mdf["year"].isin([2018, 2019, 2020])].reset_index(drop=True)
    feats = ["a_for", "b_for", "a_agn", "b_agn", "map1_avg", "map2_avg", "lg_avg"]
    for side in ("A", "B"):
        for k in range(1, 4):
            col = f"{side}_p{k}"
            X_is = np.column_stack([np.ones(len(is_df)), is_df[f"{col}_mean"].to_numpy()] + [is_df[f].to_numpy() for f in feats])
            beta, *_ = np.linalg.lstsq(X_is, is_df[f"{col}_act"].to_numpy(), rcond=None)
            for d in (is_df, oos_df):
                X = np.column_stack([np.ones(len(d)), d[f"{col}_mean"].to_numpy()] + [d[f].to_numpy() for f in feats])
                d[f"{col}_pred"] = X @ beta
    print(f"  IS={len(is_df)} OOS={len(oos_df)}", flush=True)

    pairs = groups_by_date(oos_df, 2, rng)
    triples = groups_by_date(oos_df, 3, rng)
    d_1g = oos_df["date_str"].to_numpy()
    res = {"n_is": int(len(is_df)), "n_oos": int(len(oos_df)), "n_pairs": len(pairs), "n_triples": len(triples), "regimes": {}}

    for reg in REGIMES:
        L = {}
        for col in ("A_p1", "A_p2", "A_p3", "B_p1", "B_p2", "B_p3"):
            L[col] = cs.calibrate_leg(is_df[f"{col}_act"].to_numpy(), is_df[f"{col}_pred"].to_numpy(),
                                      oos_df[f"{col}_act"].to_numpy(), oos_df[f"{col}_pred"].to_numpy(), reg, "O").astype(int)
        A1, A2, A3, B1, B2, B3 = (L[c] for c in ("A_p1", "A_p2", "A_p3", "B_p1", "B_p2", "B_p3"))
        hr = {c: float(L[c].mean()) for c in L}
        R = {}
        # 6-flex reference
        R["CS-ROUND-O"] = summ("CS-ROUND-O 1g 3A+3B (6Flex)", A1 + A2 + A3 + B1 + B2 + B3, d_1g, PP6,
                               [hr[c] for c in L], rng)
        # 4-pick power
        R["CS-4P-PWR-O"] = summ("CS-4P-PWR-O 1g 2A+2B (4P 10x)", A1 + A2 + B1 + B2, d_1g, PP4P,
                                [hr[c] for c in ("A_p1", "A_p2", "B_p1", "B_p2")], rng)
        h31 = A1 + A2 + A3 + B1
        h13 = B1 + B2 + B3 + A1
        hrs31 = [hr[c] for c in ("A_p1", "A_p2", "A_p3", "B_p1")]
        R["CS-4P-PWR-31O"] = summ("CS-4P-PWR-31O 1g 3A+1B (4P 10x)", h31, d_1g, PP4P, hrs31, rng)
        R["CS-4P-PWR-31O_mirror"] = summ("CS-4P-PWR-13O 1g 1A+3B (4P 10x)", h13, d_1g, PP4P, hrs31, rng)
        R["CS-4P-PWR-31O_pooled"] = summ("CS-4P-PWR-31O pooled both orientations", np.concatenate([h31, h13]),
                                         np.concatenate([d_1g, d_1g]), PP4P, hrs31, rng)
        # 3-pick
        h21 = A1 + A2 + B1
        h12 = B1 + B2 + A1
        hrs21 = [hr[c] for c in ("A_p1", "A_p2", "B_p1")]
        for tag, pay in (("PP5x", PP3P), ("UD6x", UD3)):
            R[f"CS-3P-PWR-O_{tag}"] = summ(f"CS-3P-PWR-O 1g 2A+1B ({tag})", h21, d_1g, pay, hrs21, rng)
            R[f"CS-3P-PWR-O_{tag}_pooled"] = summ(f"CS-3P-PWR-O pooled orientations ({tag})", np.concatenate([h21, h12]),
                                                  np.concatenate([d_1g, d_1g]), pay, hrs21, rng)
            R[f"CS-3P-PWR-SAME_{tag}"] = summ(f"CS-3P-PWR-SAME 1g 3A ({tag})", A1 + A2 + A3, d_1g, pay,
                                              [hr[c] for c in ("A_p1", "A_p2", "A_p3")], rng)
        # 2-pick
        R["CS-2P-PWR-OPP"] = summ("CS-2P-PWR-OPP 1g 1A+1B (2P 3x)", A1 + B1, d_1g, PP2P, [hr["A_p1"], hr["B_p1"]], rng)
        R["CS-2P-PWR-SAME"] = summ("CS-2P-PWR-SAME 1g 2A (2P 3x)", A1 + A2, d_1g, PP2P, [hr["A_p1"], hr["A_p2"]], rng)
        R["CS-2P-PWR-SAME_B"] = summ("CS-2P-PWR-SAME 1g 2B (2P 3x)", B1 + B2, d_1g, PP2P, [hr["B_p1"], hr["B_p2"]], rng)

        # hybrids
        i1 = np.array([g[0][0] for g in pairs]); i2 = np.array([g[0][1] for g in pairs]); dp = np.array([g[1] for g in pairs])
        hrs6 = [hr[c] for c in L]
        h42 = (A1[i1] + A2[i1] + B1[i1] + B2[i1]) + (A1[i2] + B1[i2])
        h42s = (A1[i2] + A2[i2] + B1[i2] + B2[i2]) + (A1[i1] + B1[i1])
        R["CS-2G-42-O"] = summ("CS-2G-42-O 2g (2A+2B)+(1A+1B) (6Flex)", h42, dp, PP6, hrs6, rng)
        R["CS-2G-42-O_swapped"] = summ("CS-2G-42-O swapped roles (6Flex)", h42s, dp, PP6, hrs6, rng)
        h33 = (A1[i1] + A2[i1] + B1[i1]) + (A1[i2] + A2[i2] + B1[i2])
        R["CS-2G-33-CROSS"] = summ("CS-2G-33-CROSS 2g (2A+1B)+(2A+1B) (6Flex)", h33, dp, PP6, hrs6, rng)
        h33b = (B1[i1] + B2[i1] + A1[i1]) + (B1[i2] + B2[i2] + A1[i2])
        R["CS-2G-33-CROSS_mirror"] = summ("CS-2G-33-CROSS mirror (1A+2B)x2 (6Flex)", h33b, dp, PP6, hrs6, rng)
        # previous 2g same-team reference
        R["CS-2G-O_ref"] = summ("CS-2G-O ref 2g 3A+3A (6Flex)", A1[i1] + A2[i1] + A3[i1] + A1[i2] + A2[i2] + A3[i2], dp, PP6, hrs6, rng)
        t1 = np.array([g[0][0] for g in triples]); t2 = np.array([g[0][1] for g in triples]); t3 = np.array([g[0][2] for g in triples])
        dt3 = np.array([g[1] for g in triples])
        h222 = (A1[t1] + B1[t1]) + (A1[t2] + B1[t2]) + (A1[t3] + B1[t3])
        R["CS-3G-222-O"] = summ("CS-3G-222-O 3g (1A+1B)x3 (6Flex)", h222, dt3, PP6, hrs6, rng)
        h222s = (A1[t1] + A2[t1]) + (A1[t2] + A2[t2]) + (A1[t3] + A2[t3])
        R["CS-3G-222-SAME_ref"] = summ("CS-3G-222-SAME 3g (2A)x3 (6Flex)", h222s, dt3, PP6, hrs6, rng)
        # 2g 4+2 as 4-pick? no. Also 5-pick? skip.
        res["regimes"][reg] = R
        print(f"  --- regime {reg} ---", flush=True)
        for k, r in R.items():
            print("   " + k.ljust(26) + fmt(r), flush=True)

    # yearly stability at 48.5
    yearly = {}
    reg = "oos_exact_485"
    L = {}
    for col in ("A_p1", "A_p2", "A_p3", "B_p1", "B_p2", "B_p3"):
        L[col] = cs.calibrate_leg(is_df[f"{col}_act"].to_numpy(), is_df[f"{col}_pred"].to_numpy(),
                                  oos_df[f"{col}_act"].to_numpy(), oos_df[f"{col}_pred"].to_numpy(), reg, "O").astype(int)
    A1, A2, A3, B1, B2, B3 = (L[c] for c in ("A_p1", "A_p2", "A_p3", "B_p1", "B_p2", "B_p3"))
    yrs = oos_df["year"].to_numpy()
    i1 = np.array([g[0][0] for g in pairs]); i2 = np.array([g[0][1] for g in pairs])
    t1 = np.array([g[0][0] for g in triples]); t2 = np.array([g[0][1] for g in triples]); t3 = np.array([g[0][2] for g in triples])
    topo = {
        "CS-4P-PWR-O": (A1 + A2 + B1 + B2, yrs, PP4P),
        "CS-4P-PWR-31O_pooled": (np.concatenate([A1 + A2 + A3 + B1, B1 + B2 + B3 + A1]), np.concatenate([yrs, yrs]), PP4P),
        "CS-3P-PWR-O_pooled_PP": (np.concatenate([A1 + A2 + B1, B1 + B2 + A1]), np.concatenate([yrs, yrs]), PP3P),
        "CS-2P-PWR-OPP": (A1 + B1, yrs, PP2P),
        "CS-2P-PWR-SAME": (A1 + A2, yrs, PP2P),
        "CS-2G-42-O": ((A1[i1] + A2[i1] + B1[i1] + B2[i1]) + (A1[i2] + B1[i2]), yrs[i1], PP6),
        "CS-2G-33-CROSS": ((A1[i1] + A2[i1] + B1[i1]) + (A1[i2] + A2[i2] + B1[i2]), yrs[i1], PP6),
        "CS-3G-222-O": ((A1[t1] + B1[t1]) + (A1[t2] + B1[t2]) + (A1[t3] + B1[t3]), yrs[t1], PP6),
    }
    for y in sorted(set(yrs.tolist())):
        yearly[str(y)] = {}
        for k, (h, yy, pay) in topo.items():
            m = yy == y
            yearly[str(y)][k] = {"n": int(m.sum()), "roi": round(float(np.mean(cs.eval_slip_payouts(h[m], pay))), 4)}
    res["yearly_485"] = yearly
    print("  yearly 48.5:", json.dumps(yearly), flush=True)

    # pairwise phi at 48.5 for context
    res["phi_485"] = {
        "same_A1A2": round(cs.phi_corr(A1, A2), 4), "same_B1B2": round(cs.phi_corr(B1, B2), 4),
        "opp_A1B1": round(cs.phi_corr(A1, B1), 4),
        "opp_mean": round(float(np.mean([cs.phi_corr(L[f"A_p{i}"], L[f"B_p{j}"]) for i in (1, 2, 3) for j in (1, 2, 3)])), 4),
        "same_mean": round(float(np.mean([cs.phi_corr(L[f"{s}_p{i}"], L[f"{s}_p{j}"]) for s in "AB" for i, j in ((1, 2), (1, 3), (2, 3))])), 4),
    }
    print("  phi:", res["phi_485"], flush=True)
    return res


# ---------------------------------------------------------------- Part 1B
def dedupe(sub):
    order = {"standard": 0, "normal": 1, "balanced": 2}
    d = sub.copy()
    d["prio"] = d["line_type"].map(order).fillna(9)
    d = d.sort_values("prio").drop_duplicates(["match_id", "player_id"]).copy()
    d["date_str"] = d["starts_at_utc"].astype(str).str[:10]
    return d


def match_tables(pp):
    k = dedupe(pp[(pp["market"] == "kills_maps_1_2") & (pp["line_type"] != "demon")])
    h = dedupe(pp[(pp["market"] == "headshots_maps_1_2") & (pp["line_type"] != "demon")])
    kk = k[["match_id", "player_id", "player_name", "team_name", "date_str", "line_value", "prop_result"]].rename(
        columns={"line_value": "k_line", "prop_result": "k_res"})
    hh = h[["match_id", "player_id", "player_name", "team_name", "date_str", "line_value", "prop_result"]].rename(
        columns={"line_value": "h_line", "prop_result": "h_res"})
    return kk, hh


def build_real_panel(df, stat_cols, rank_col):
    """stat_cols: list of (prefix) with <prefix>_res columns. Returns per-match wide frame with top-3 per team."""
    rows = []
    for mid, grp in df.groupby("match_id", sort=True):
        teams = sorted(grp["team_name"].unique().tolist())
        if len(teams) != 2:
            continue
        rec = {"match_id": mid, "date_str": str(grp["date_str"].iloc[0])}
        ok = True
        for side, t in zip(("A", "B"), teams):
            g = grp[grp["team_name"] == t].sort_values([rank_col, "player_name"], ascending=[False, True])
            if len(g) < 3:
                ok = False
                break
            for j in range(3):
                r = g.iloc[j]
                rec[f"{side}_p{j+1}_name"] = r["player_name"]
                for p in stat_cols:
                    rec[f"{side}_p{j+1}_{p}O"] = int(r[f"{p}_res"] == "over")
                    rec[f"{side}_p{j+1}_{p}U"] = int(r[f"{p}_res"] == "under")
        if ok:
            rows.append(rec)
    return pd.DataFrame(rows)


def real_topologies_kills(mdf, rng, label):
    dates = mdf["date_str"].to_numpy()
    g = lambda c: mdf[c].to_numpy().astype(int)
    A1, A2, A3, B1, B2, B3 = (g(f"{s}_p{k}_kO") for s in "AB" for k in (1, 2, 3))
    hr = lambda *xs: [float(x.mean()) for x in xs]
    R = {}
    R["CS-ROUND-O"] = summ("CS-ROUND-O 3A+3B 6Flex", A1 + A2 + A3 + B1 + B2 + B3, dates, PP6, hr(A1, A2, A3, B1, B2, B3), rng)
    R["CS-4P-PWR-O"] = summ("CS-4P-PWR-O 2A+2B 4P", A1 + A2 + B1 + B2, dates, PP4P, hr(A1, A2, B1, B2), rng)
    R["CS-4P-PWR-31O_pooled"] = summ("CS-4P-PWR-31O pooled 4P", np.concatenate([A1 + A2 + A3 + B1, B1 + B2 + B3 + A1]),
                                     np.concatenate([dates, dates]), PP4P, hr(A1, A2, A3, B1), rng)
    for tag, pay in (("PP5x", PP3P), ("UD6x", UD3)):
        R[f"CS-3P-PWR-O_{tag}_pooled"] = summ(f"CS-3P-PWR-O pooled {tag}", np.concatenate([A1 + A2 + B1, B1 + B2 + A1]),
                                              np.concatenate([dates, dates]), pay, hr(A1, A2, B1), rng)
    R["CS-2P-PWR-OPP"] = summ("CS-2P-PWR-OPP 1A+1B 2P", A1 + B1, dates, PP2P, hr(A1, B1), rng)
    R["CS-2P-PWR-SAME"] = summ("CS-2P-PWR-SAME pooled 2A/2B 2P", np.concatenate([A1 + A2, B1 + B2]),
                               np.concatenate([dates, dates]), PP2P, hr(A1, A2), rng)
    pairs = groups_by_date(mdf, 2, rng)
    if pairs:
        i1 = np.array([p[0][0] for p in pairs]); i2 = np.array([p[0][1] for p in pairs]); dp = np.array([p[1] for p in pairs])
        h6 = hr(A1, A2, A3, B1, B2, B3)
        R["CS-2G-42-O"] = summ("CS-2G-42-O (2A+2B)+(1A+1B)", (A1[i1] + A2[i1] + B1[i1] + B2[i1]) + (A1[i2] + B1[i2]), dp, PP6, h6, rng)
        R["CS-2G-33-CROSS"] = summ("CS-2G-33-CROSS (2A+1B)x2", (A1[i1] + A2[i1] + B1[i1]) + (A1[i2] + A2[i2] + B1[i2]), dp, PP6, h6, rng)
        R["n_pairs"] = len(pairs)
    tri = groups_by_date(mdf, 3, rng)
    if tri:
        t1 = np.array([p[0][0] for p in tri]); t2 = np.array([p[0][1] for p in tri]); t3 = np.array([p[0][2] for p in tri])
        d3 = np.array([p[1] for p in tri])
        R["CS-3G-222-O"] = summ("CS-3G-222-O (1A+1B)x3", (A1[t1] + B1[t1]) + (A1[t2] + B1[t2]) + (A1[t3] + B1[t3]), d3, PP6, hr(A1, A2, A3, B1, B2, B3), rng)
        R["n_triples"] = len(tri)
    print(f"  [{label}] n={len(mdf)} matches, dates={len(set(dates))}", flush=True)
    for k, r in R.items():
        if isinstance(r, dict):
            print("   " + k.ljust(26) + fmt(r), flush=True)
    return R


def run_part1b():
    print("\n=== PART 1B: Real Dec 2026 CS2 MR12 lines: Headshots, mixed K+HS, Power/hybrids ===", flush=True)
    rng = np.random.default_rng(SEED + 100)
    pp = pd.read_parquet(DATA_DIR / "cs2_player_props_30d.parquet")
    kk, hh = match_tables(pp)
    out = {}

    # Headshots
    hs = build_real_panel(hh, ["h"], "h_line")
    dates = hs["date_str"].to_numpy()
    g = lambda c: hs[c].to_numpy().astype(int)
    A = [g(f"A_p{k}_hO") for k in (1, 2, 3)]; B = [g(f"B_p{k}_hO") for k in (1, 2, 3)]
    AU = [g(f"A_p{k}_hU") for k in (1, 2, 3)]; BU = [g(f"B_p{k}_hU") for k in (1, 2, 3)]
    same_phi = float(np.mean([cs.phi_corr(X[i], X[j]) for X in (A, B) for i, j in ((0, 1), (0, 2), (1, 2))]))
    opp_phi = float(np.mean([cs.phi_corr(A[i], B[j]) for i in range(3) for j in range(3)]))
    H = {
        "n_matches": int(len(hs)), "n_dates": int(len(set(dates))),
        "over_hr": round(float(np.mean([x.mean() for x in A + B])), 4),
        "under_hr": round(float(np.mean([x.mean() for x in AU + BU])), 4),
        "same_phi": round(same_phi, 4), "opp_phi": round(opp_phi, 4),
        "CS-HS-ROUND-O": summ("CS-HS-ROUND-O HS 3A+3B 6Flex", sum(A) + sum(B), dates, PP6, [x.mean() for x in A + B], rng),
        "CS-HS-ROUND-U": summ("CS-HS-ROUND-U HS 3A_U+3B_U 6Flex", sum(AU) + sum(BU), dates, PP6, [x.mean() for x in AU + BU], rng),
        "CS-HS-4P-PWR-O": summ("CS-HS-4P-PWR-O HS 2A+2B 4P", A[0] + A[1] + B[0] + B[1], dates, PP4P, [x.mean() for x in (A[0], A[1], B[0], B[1])], rng),
        "CS-HS-3P-PP_pooled": summ("CS-HS-3P HS 2+1 pooled PP 5x", np.concatenate([A[0] + A[1] + B[0], B[0] + B[1] + A[0]]),
                                   np.concatenate([dates, dates]), PP3P, [A[0].mean(), A[1].mean(), B[0].mean()], rng),
        "CS-HS-2P-OPP": summ("CS-HS-2P-OPP HS 1A+1B 2P", A[0] + B[0], dates, PP2P, [A[0].mean(), B[0].mean()], rng),
    }
    out["headshots"] = H
    print(f"  [Headshots] n={H['n_matches']} dates={H['n_dates']} O_HR={H['over_hr']} U_HR={H['under_hr']} same_phi={H['same_phi']} opp_phi={H['opp_phi']}", flush=True)
    for k, r in H.items():
        if isinstance(r, dict):
            print("   " + k.ljust(26) + fmt(r), flush=True)

    # Mixed kills + headshots on players having BOTH markets
    both = kk.merge(hh[["match_id", "player_id", "h_line", "h_res"]], on=["match_id", "player_id"], how="inner")
    mx = build_real_panel(both, ["k", "h"], "k_line")
    dates = mx["date_str"].to_numpy()
    g = lambda c: mx[c].to_numpy().astype(int)
    AK = [g(f"A_p{k}_kO") for k in (1, 2, 3)]; BK = [g(f"B_p{k}_kO") for k in (1, 2, 3)]
    AH = [g(f"A_p{k}_hO") for k in (1, 2, 3)]; BH = [g(f"B_p{k}_hO") for k in (1, 2, 3)]
    # cross-stat correlations across distinct players
    same_kh = float(np.mean([cs.phi_corr(XK[i], XH[j]) for XK, XH in ((AK, AH), (BK, BH)) for i in range(3) for j in range(3) if i != j]))
    opp_kh = float(np.mean([cs.phi_corr(AK[i], BH[j]) for i in range(3) for j in range(3)] + [cs.phi_corr(BK[i], AH[j]) for i in range(3) for j in range(3)]))
    same_player_kh = float(np.mean([cs.phi_corr(XK[i], XH[i]) for XK, XH in ((AK, AH), (BK, BH)) for i in range(3)]))
    M = {
        "n_matches": int(len(mx)), "n_dates": int(len(set(dates))),
        "kills_over_hr": round(float(np.mean([x.mean() for x in AK + BK])), 4),
        "hs_over_hr": round(float(np.mean([x.mean() for x in AH + BH])), 4),
        "same_team_kills_vs_hs_distinct_phi": round(same_kh, 4),
        "opp_team_kills_vs_hs_phi": round(opp_kh, 4),
        "same_player_kills_vs_hs_phi": round(same_player_kh, 4),
        "same_team_hs_phi": round(float(np.mean([cs.phi_corr(X[i], X[j]) for X in (AH, BH) for i, j in ((0, 1), (0, 2), (1, 2))])), 4),
        "same_team_kills_phi": round(float(np.mean([cs.phi_corr(X[i], X[j]) for X in (AK, BK) for i, j in ((0, 1), (0, 2), (1, 2))])), 4),
    }
    # reference: pure kills on the same both-market subset
    M["REF_KILLS_ROUND_O"] = summ("REF kills 3A+3B (both-market subset)", sum(AK) + sum(BK), dates, PP6, [x.mean() for x in AK + BK], rng)
    M["REF_HS_ROUND_O"] = summ("REF HS 3A+3B (both-market subset)", sum(AH) + sum(BH), dates, PP6, [x.mean() for x in AH + BH], rng)
    # variant 1: per team p1,p2 kills + p3 HS
    legs1 = [AK[0], AK[1], AH[2], BK[0], BK[1], BH[2]]
    M["CS-MIX-KH-O_2K1H"] = summ("CS-MIX-KH-O per team 2 Kills + 1 HS", sum(legs1), dates, PP6, [x.mean() for x in legs1], rng)
    # variant 1b: per team p1 kills + p2,p3 HS (HS-heavy)
    legs1b = [AK[0], AH[1], AH[2], BK[0], BH[1], BH[2]]
    M["CS-MIX-KH-O_1K2H"] = summ("CS-MIX-KH-O per team 1 Kills + 2 HS", sum(legs1b), dates, PP6, [x.mean() for x in legs1b], rng)
    # variant 2: team A 3 kills, team B 3 HS (pooled with swap)
    l2 = sum(AK) + sum(BH); l2b = sum(BK) + sum(AH)
    M["CS-MIX-KH-O_TEAMSPLIT"] = summ("CS-MIX-KH-O A 3 Kills + B 3 HS pooled", np.concatenate([l2, l2b]), np.concatenate([dates, dates]), PP6,
                                      [x.mean() for x in AK + BH], rng)
    # 4-pick power mixed: per team 1 kills + 1 HS (p1 kills, p2 HS)
    l4 = [AK[0], AH[1], BK[0], BH[1]]
    M["CS-MIX-KH-4P"] = summ("CS-MIX-KH 4P per team 1 Kills + 1 HS", sum(l4), dates, PP4P, [x.mean() for x in l4], rng)
    out["mixed"] = M
    print(f"  [Mixed] n={M['n_matches']} dates={M['n_dates']} K_HR={M['kills_over_hr']} H_HR={M['hs_over_hr']} same_KH_phi={M['same_team_kills_vs_hs_distinct_phi']} opp_KH_phi={M['opp_team_kills_vs_hs_phi']} sameplayer_KH={M['same_player_kills_vs_hs_phi']}", flush=True)
    for k, r in M.items():
        if isinstance(r, dict):
            print("   " + k.ljust(26) + fmt(r), flush=True)

    # Kills power / hybrids on real lines
    kp = build_real_panel(kk, ["k"], "k_line")
    out["kills_real"] = real_topologies_kills(kp, rng, "Kills all non-demon")
    out["kills_real"]["n_matches"] = int(len(kp))
    ks = pp[(pp["market"] == "kills_maps_1_2") & (pp["line_type"] == "standard")]
    ks = ks.drop_duplicates(["match_id", "player_id"]).copy()
    ks["date_str"] = ks["starts_at_utc"].astype(str).str[:10]
    ks = ks.rename(columns={"line_value": "k_line", "prop_result": "k_res"})
    ksp = build_real_panel(ks, ["k"], "k_line")
    out["kills_real_standard"] = real_topologies_kills(ksp, rng, "Kills standard only")
    out["kills_real_standard"]["n_matches"] = int(len(ksp))
    return out


# ---------------------------------------------------------------- Part 2
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json",
}
CTX = ssl.create_default_context()


def fetch_json(url, tries=4, wait=20.0):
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


def parse_pp(d):
    inc = {(x["type"], x["id"]): x for x in d.get("included", [])}
    rows = []
    for p in d.get("data", []):
        a = p.get("attributes", {})
        if a.get("is_promo"):
            continue
        pid = ((p.get("relationships") or {}).get("new_player") or {}).get("data", {}).get("id")
        pl = inc.get(("new_player", pid), {}).get("attributes", {})
        rows.append({"stat": a.get("stat_type", ""), "odds": a.get("odds_type", "standard"), "line": a.get("line_score"),
                     "player": pl.get("display_name"), "team": pl.get("team"), "pos": pl.get("position"),
                     "league": pl.get("league"), "game": a.get("game_id") or a.get("description"),
                     "desc": a.get("description"), "start": a.get("start_time"), "status": a.get("status")})
    table = defaultdict(Counter)
    for r in rows:
        table[r["stat"]][r["odds"]] += 1
    return rows, {s: dict(c) for s, c in sorted(table.items(), key=lambda x: -sum(x[1].values()))}


def run_part2():
    print("\n=== PART 2: Live Tennis + Soccer board snapshot ===", flush=True)
    res = {"snapshot_time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    lg, st = fetch_json("https://partner-api.prizepicks.com/leagues")
    res["pp_leagues_status"] = st
    leagues = {}
    if lg:
        for x in lg.get("data", []):
            a = x["attributes"]
            leagues[int(x["id"])] = {"name": a.get("name"), "n": a.get("projections_count")}
    tenn = {k: v for k, v in leagues.items() if "tenn" in str(v["name"]).lower() or "atp" in str(v["name"]).lower() or "wta" in str(v["name"]).lower()}
    socc = {k: v for k, v in leagues.items() if k in (82, 14)}
    res["pp_tennis_leagues"] = {str(k): v for k, v in tenn.items()}
    res["pp_soccer_leagues"] = {str(k): v for k, v in socc.items()}
    print("  PP tennis leagues:", res["pp_tennis_leagues"], " soccer:", res["pp_soccer_leagues"], flush=True)
    time.sleep(4)
    res["pp"] = {}
    for lid in list(tenn.keys()) + [82, 14]:
        d, st = fetch_json(f"https://partner-api.prizepicks.com/projections?league_id={lid}&per_page=2500&single_stat=true")
        time.sleep(6)
        name = leagues.get(lid, {}).get("name", str(lid))
        if d is None:
            res["pp"][str(lid)] = {"name": name, "status": f"fetch_failed_{st}"}
            print(f"  PP {lid} {name}: failed {st}", flush=True)
            continue
        rows, table = parse_pp(d)
        res["pp"][str(lid)] = {"name": name, "status": "ok", "total": len(rows), "stat_table": table, "rows": rows}
        print(f"  PP {lid} {name}: {len(rows)} lines; {table}", flush=True)

    ud, st = fetch_json("https://api.underdogfantasy.com/v1/over_under_lines")
    res["ud_status"] = st
    if ud:
        games = {g["id"]: g for g in ud.get("games", [])}
        apps = {a["id"]: a for a in ud.get("appearances", [])}
        players = {p["id"]: p for p in ud.get("players", [])}
        res["ud_sport_counts"] = dict(Counter(str(g.get("sport_id")) for g in games.values()))
        rows = []
        for l in ud.get("over_under_lines", []):
            ou = l.get("over_under") or {}
            ap = ou.get("appearance_stat") or {}
            app = apps.get(ap.get("appearance_id")) or {}
            p = players.get(app.get("player_id")) or {}
            g = games.get(app.get("match_id")) or {}
            sp = str(p.get("sport_id") or g.get("sport_id"))
            if "TENN" not in sp.upper() and sp.upper() not in ("ATP", "WTA"):
                continue
            opts = l.get("options") or []
            mults = [float(o.get("payout_multiplier") or 0) for o in opts if o.get("payout_multiplier") is not None]
            choices = sorted(o.get("choice") for o in opts)
            std = len(opts) == 2 and choices == ["higher", "lower"] and all(abs(m - 1.0) < 1e-6 for m in mults)
            rows.append({"sport": sp, "stat": ap.get("display_stat") or ap.get("stat"), "line": l.get("stat_value"),
                         "player": ((p.get("first_name") or "") + " " + (p.get("last_name") or "")).strip(),
                         "match": g.get("abbreviated_title") or g.get("title"), "match_id": app.get("match_id"),
                         "standard": std, "options": [(o.get("choice"), o.get("payout_multiplier")) for o in opts]})
        table = defaultdict(Counter)
        for r in rows:
            table[f"{r['sport']} | {r['stat']}"]["standard" if r["standard"] else "variable_mult"] += 1
        res["ud_tennis"] = {"total": len(rows), "stat_table": {k: dict(v) for k, v in table.items()}, "rows": rows}
        print(f"  UD tennis lines: {len(rows)}; {dict(table)}", flush=True)
        print("  UD sports:", res["ud_sport_counts"], flush=True)
    return res


def main():
    prev = json.loads(SUMMARY_JSON.read_text()) if SUMMARY_JSON.exists() else {}
    out = dict(prev)
    if "--skip-hist" not in sys.argv:
        out["part1a"] = run_part1a()
        out["part1b"] = run_part1b()
    if "--skip-live" not in sys.argv:
        out["part2"] = run_part2()
    # Keep the on-disk summary tiny: drop per-line live rows, keep stat tables and compact key-stat rows.
    p2 = out.get("part2")
    if p2:
        for lid, v in (p2.get("pp") or {}).items():
            rows = v.pop("rows", None)
            if rows is not None:
                keep = [r for r in rows if r["stat"] in ("Passes Attempted", "Total Games Won", "Fantasy Score", "Aces",
                                                        "Break Points Won", "Double Faults", "Total Games", "Total Sets")]
                v["key_rows"] = keep
                v["games"] = sorted({f"{r['team']} vs {r['desc']} @ {r['start']}" for r in rows})
        if isinstance(p2.get("ud_tennis"), dict):
            p2["ud_tennis"].pop("rows", None)
    SUMMARY_JSON.write_text(json.dumps(out, indent=1, default=str))
    print("saved", SUMMARY_JSON, flush=True)


if __name__ == "__main__":
    main()

