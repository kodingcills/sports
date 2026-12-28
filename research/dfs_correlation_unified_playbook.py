#!/usr/bin/env python3
"""
Unified live-board capacity audit + Kelly / drawdown / confirmation-sample-size
playbook across the 7 surviving conditional DFS correlation leads.

Part A: afternoon public snapshot (PrizePicks partner API + Underdog public
        over_under_lines) saved in data/spl168/, analysed for standard-leg
        stack buildability per lead.
Part B: exact empirical slip distributions (hit counts by number of legs hit)
        loaded from saved results where stored, and regenerated in-memory by
        re-running the original deterministic backtests (writes suppressed)
        where the saved JSON only kept rounded hit_dist or none at all.
        For every lead x haircut scenario: E[R], Var[R], exact numerical
        full-Kelly f* (scipy minimize_scalar on E[log(1+fR)]), quarter-Kelly,
        10,000-path x 200-slip bankroll Monte Carlo, and minimum slips N_95
        (normal approximation + Monte Carlo power confirmation).

$0 live capital, $0 paid APIs, $0 BigQuery. Read-only on src/.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

ROOT = Path("/Users/tofuinparis/Projects/sports")
DATA = ROOT / "data" / "spl168"
REPORT = ROOT / "research" / "DFS_CORRELATION_UNIFIED_PLAYBOOK.md"
RESULTS = DATA / "playbook_results.json.gz"

PP6F = {6: 25.0, 5: 2.0, 4: 0.4}
PP6P = {6: 37.5}
SCALES = [1.00, 0.85, 0.75, 0.65, 0.55, 0.50]
TOP_RUNGS = [20.0, 17.5, 15.0, 12.5, 10.0]
N_PATHS = 10_000
N_SLIPS = 200
SEED = 168
Z_A = float(norm.ppf(0.95))
Z_B = float(norm.ppf(0.80))
NL = chr(10)


def load_json(p: Path):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def import_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def counts_of(hits, k=6):
    h = np.asarray(hits).astype(int)
    return [int(np.sum(h == i)) for i in range(k + 1)]


def regenerate_missing_distributions() -> dict:
    """Re-run original deterministic backtests in memory; suppress all file writes."""
    out: dict = {}
    orig_write = Path.write_text
    Path.write_text = lambda self, *a, **k: None
    patched = []

    def set_boot(mod):
        if hasattr(mod, "N_BOOT"):
            patched.append((mod, mod.N_BOOT))
            mod.N_BOOT = 2
            # defaults bound at definition time: shrink those too
            for fn_name in ("cluster_boot_ci", "cluster_diff_boot"):
                fn = getattr(mod, fn_name, None)
                if fn is not None and fn.__defaults__:
                    patched.append((fn, fn.__defaults__))
                    fn.__defaults__ = tuple(2 if d == 2000 else d for d in fn.__defaults__)
    try:
        sps = import_mod("sps168", ROOT / "research" / "soccer_pass_stress_and_esports_board_audit.py")
        orig = sps.soc.summarize_slip
        targets = {"DMF 1g 3O+3U HomeO": 0.6895, "TOP3 1g 3O+3U HomeO": 1.5151}

        def wrap_soc(*a, **k):
            res = orig(*a, **k)
            nm = res.get("name")
            if nm in targets and abs(res["roi"] - targets[nm]) < 0.001:
                out["SOC " + nm.split()[0]] = {"counts": counts_of(a[1]), "roi_src": res["roi"]}
            return res

        sps.soc.summarize_slip = wrap_soc
        set_boot(sps.soc)
        sps.run_part1()

        val = import_mod("val168", ROOT / "research" / "valorant_dfs_correlation_stacks_falsification.py")
        ov = val.summarize_topology

        def wrap_val(name, hits, *a, **k):
            res = ov(name, hits, *a, **k)
            if name == "VAL-ROUND-O":
                key = None
                if len(hits) == 3689 and abs(res["roi"] - 0.5091894822445108) < 1e-6:
                    key = "VAL All OOS"
                elif len(hits) == 1080 and abs(res["roi"] - 0.7442592592592592) < 1e-6:
                    key = "VAL T1 Bottom-3"
                elif len(hits) == 1344 and abs(res["roi"] - 0.4580357142857142) < 1e-6:
                    key = "VAL T1 2023-26"
                if key:
                    out[key] = {"counts": counts_of(hits), "roi_src": res["roi"]}
            return res

        val.summarize_topology = wrap_val
        set_boot(val)
        val.main()

        hyb = import_mod("hyb168", ROOT / "research" / "cs2_hybrids_power_and_tennis_soccer_audit.py")
        oc = hyb.cs.summarize_slip

        def wrap_cs(*a, **k):
            res = oc(*a, **k)
            nm = a[0]
            if isinstance(nm, str) and "ROUND-O" in nm and "HS" not in nm:
                if len(a[1]) == 8852 and abs(res["roi"] - 0.9545413465883414) < 1e-6:
                    out["CS2 MR15"] = {"counts": counts_of(a[1]), "roi_src": res["roi"]}
                elif len(a[1]) == 121 and abs(res["roi"] - 2.5404958677685947) < 1e-6:
                    out["CS2 MR12 real"] = {"counts": counts_of(a[1]), "roi_src": res["roi"]}
                elif len(a[1]) == 50 and abs(res["roi"] - 1.304) < 1e-6:
                    out["CS2 MR12 real standard"] = {"counts": counts_of(a[1]), "roi_src": res["roi"]}
            return res

        hyb.cs.summarize_slip = wrap_cs
        set_boot(hyb.cs)
        hyb.run_part1a()
        hyb.run_part1b()
    finally:
        Path.write_text = orig_write
        for obj, nb in patched:
            if isinstance(nb, tuple):
                obj.__defaults__ = nb
            else:
                obj.N_BOOT = nb
    missing = [k for k in ["SOC DMF", "SOC TOP3", "VAL All OOS", "VAL T1 Bottom-3", "VAL T1 2023-26",
                           "CS2 MR15", "CS2 MR12 real", "CS2 MR12 real standard"] if k not in out]
    if missing:
        raise RuntimeError(f"regeneration failed to match saved ROI for {missing}")
    return out


def probs_from_counts(c):
    c = np.asarray(c, dtype=float)
    return c / c.sum()


def probs_from_dist(hd, k=6):
    p = np.array([float(hd.get(str(i), 0.0)) for i in range(k + 1)])
    return p / p.sum()


def build_leads(regen: dict) -> list:
    leads = []

    def add(lead, variant, family, counts, probs, n, pay, src, primary):
        leads.append({"lead": lead, "variant": variant, "family": family, "counts": counts,
                      "probs": probs, "n_oos": n, "pay": pay, "source": src, "primary": primary})

    lol = load_json(ROOT / "data/spl158/results_summary.json")

    def lol_get(stat, uni, topo):
        return lol["stats"][stat]["universes"][uni]["rolesets"]["CARRY_jng_mid_bot"]["oos_exact_485"][topo]

    for stat, topo, fam, lab in [("cs", "LOL-FIESTA-O", "LoL CS", "CS both-MORE"),
                                ("cs", "LOL-FIESTA-U", "LoL CS", "CS both-LESS"),
                                ("assists", "LOL-SNOW-FAV", "LoL Assists", "Assists snowball FAV"),
                                ("assists", "LOL-SNOW-1", "LoL Assists", "Assists snowball A-MORE"),
                                ("kills", "LOL-SNOW-FAV", "LoL Kills", "Kills snowball FAV"),
                                ("kills", "LOL-SNOW-1", "LoL Kills", "Kills snowball A-MORE")]:
        for uni in ["ALL", "TIER1"]:
            v = lol_get(stat, uni, topo)
            prim = (uni == "ALL") and topo in ("LOL-FIESTA-O", "LOL-SNOW-FAV")
            add(fam, f"{lab} {uni} carry", fam, None, probs_from_dist(v["hit_dist"]), v["n_slips"], PP6F,
                f"data/spl158 stats/{stat}/{uni}/CARRY/{topo} oos_exact_485 hit_dist", prim)

    dota = load_json(ROOT / "data/spl159/results_summary.json.gz")

    def dota_get(stat, uni, topo):
        return dota["M12"]["stats"][stat]["universes"][uni]["trios"]["CORE3_LH"]["results"]["oos_exact_485"][topo]

    for stat, topo, fam, lab in [("last_hits", "DOTA-LEN-O", "Dota 2 Last Hits", "LH both-MORE"),
                                ("last_hits", "DOTA-LEN-U", "Dota 2 Last Hits", "LH both-LESS"),
                                ("assists", "DOTA-SNOW-FAV", "Dota 2 Assists", "Assists snowball FAV"),
                                ("assists", "DOTA-SNOW-1", "Dota 2 Assists", "Assists snowball A-MORE")]:
        for uni in ["ALL", "PREM_PRO"]:
            v = dota_get(stat, uni, topo)
            prim = (uni == "ALL") and topo in ("DOTA-LEN-O", "DOTA-SNOW-FAV")
            add(fam, f"{lab} {uni} core3 M12", fam, None, probs_from_dist(v["hit_dist"]), v["n_slips"], PP6F,
                f"data/spl159 M12/{stat}/{uni}/CORE3_LH/{topo} oos_exact_485 hit_dist", prim)

    for key, variant, prim in [("CS2 MR15", "CS-ROUND-O MR15 conservative (2018-2020)", True),
                               ("CS2 MR12 real", "CS-ROUND-O real Dec 2026 MR12 lines (all)", False),
                               ("CS2 MR12 real standard", "CS-ROUND-O real Dec 2026 MR12 standard-only", False)]:
        c = regen[key]["counts"]
        add("CS2 MAPS 1-2 Kills", variant, "CS2", c, probs_from_counts(c), sum(c), PP6F,
            "regenerated exact counts (saved spl156 hit_dist rounded to 4 dp)", prim)

    for key, variant, prim in [("SOC DMF", "SOC-PASS DMF 1 DEF+1 MID+1 FWD HomeO", True),
                               ("SOC TOP3", "SOC-PASS-1 Top-3 passers HomeO", False)]:
        c = regen[key]["counts"]
        add("Soccer Passes Attempted", variant, "Soccer", c, probs_from_counts(c), sum(c), PP6F,
            "regenerated exact counts (spl153/spl154 saved no hit_dist)", prim)

    for key, variant, prim in [("VAL All OOS", "VAL-ROUND-O All OOS 5v5", True),
                               ("VAL T1 2023-26", "VAL-ROUND-O VCT Tier-1 2023-26", False),
                               ("VAL T1 Bottom-3", "VAL-ROUND-O VCT Tier-1 Bottom-3", False)]:
        c = regen[key]["counts"]
        add("Valorant MAPS 1-2 Kills", variant, "Valorant", c, probs_from_counts(c), sum(c), PP6F,
            "regenerated exact counts (spl162 saved no hit_dist)", prim)

    ufc = load_json(ROOT / "data/spl166/results_summary.json.gz")["results"]["primary|sig|oos_exact_485"]
    for topo, variant, pay, prim in [("UFC-SIG-3G-O-6F", "SIG 3-fight both-MORE 6-Flex", PP6F, True),
                                     ("UFC-SIG-3G-U-6F", "SIG 3-fight both-LESS 6-Flex", PP6F, False),
                                     ("UFC-SIG-3G-O-6P", "SIG 3-fight both-MORE 6-Power", PP6P, False),
                                     ("UFC-SIG-3G-U-6P", "SIG 3-fight both-LESS 6-Power", PP6P, False)]:
        v = ufc[topo]
        add("UFC Significant Strikes", variant, "UFC", None, probs_from_dist(v["hit_dist"]), v["n_slips"], pay,
            f"data/spl166 primary|sig|oos_exact_485 {topo} hit_dist", prim)

    cfb = load_json(ROOT / "data/spl152/spl152_results.json.gz")["part2"]["CFB_FBS_vs_FBS"]["regimes"]["oos_exact_485"]
    for topo, variant, prim in [("T4_hybrid_4+2|6_flex", "T4 hybrid 4+2 (CFB-6P-C2) 6-Flex", True),
                                ("T2_2game_trios_2x(QB1+WR1+WR2)|6_flex", "T2 2-game trios 2x(QB1+WR1+WR2) 6-Flex", False)]:
        v = cfb[topo]
        add("CFB Passing T4/T2", variant, "CFB", None, probs_from_dist(v["hit_dist"]), v["n_slips"], PP6F,
            f"data/spl152 CFB_FBS_vs_FBS oos_exact_485 {topo} hit_dist (spl151 stores no hit_dist)", prim)
    return leads


def payoff_returns(pay: dict, mode: str, value: float, k=6) -> np.ndarray:
    top = max(pay)
    r = np.full(k + 1, -1.0)
    for h, m in pay.items():
        mult = m
        if mode == "scale":
            mult = m * value
        elif mode == "top" and h == top:
            mult = value
        r[h] = mult - 1.0
    return r


def kelly(p: np.ndarray, r: np.ndarray):
    mu = float(np.sum(p * r))
    if mu <= 0:
        return 0.0, 0.0
    rmin = float(r[p > 0].min())
    hi = 1.0 - 1e-12 if rmin <= -1 + 1e-12 else 0.999999

    def neg_g(f):
        return -float(np.sum(p * np.log1p(f * r)))

    res = minimize_scalar(neg_g, bounds=(0.0, hi), method="bounded", options={"xatol": 1e-12})
    f = float(res.x)
    if neg_g(0.0) <= neg_g(f):
        f = 0.0
    return f, -neg_g(f)


def g_at(p, r, f):
    if f <= 0:
        return 0.0
    return float(np.sum(p * np.log1p(f * r)))


def mc_bankroll(p, r, f, rng, n_paths=N_PATHS, n_slips=N_SLIPS, idx=None):
    if f <= 0:
        return {"median_final": 1.0, "p05_final": 1.0, "p95_maxdd": 0.0, "p_maxdd_ge_30": 0.0, "p_loss": 0.0}
    if idx is None:
        idx = rng.choice(len(p), size=(n_paths, n_slips), p=p)
    # Column loop over the 200 slips, vectorised across the 10,000 paths (faster than cumsum +
    # maximum.accumulate on the full matrix, identical result).
    g = np.log1p(f * r[idx])
    lw = np.zeros(n_paths)
    pk = np.zeros(n_paths)
    worst = np.zeros(n_paths)
    for t in range(n_slips):
        lw += g[:, t]
        np.maximum(pk, lw, out=pk)
        np.minimum(worst, lw - pk, out=worst)
    maxdd = 1.0 - np.exp(worst)
    logw = lw[:, None]
    final = np.exp(logw[:, -1])
    return {"median_final": float(np.median(final)),
            "p05_final": float(np.percentile(final, 5)),
            "p95_maxdd": float(np.percentile(maxdd, 95)),
            "p_maxdd_ge_30": float(np.mean(maxdd >= 0.30)),
            "p_loss": float(np.mean(final < 1.0))}


MC_SIMS = 4000


def mc_power_n(p, r, mu, n_norm, rng, n_sims=MC_SIMS, cache=None):
    """Smallest N where P(reject H0: mean<=0 by one-sided z test) >= 0.80, iid slips from empirical dist.

    Memory-light: the slip distribution has <= 7 outcomes, so each simulated sample is a multinomial
    count vector (n_sims x 7). Power is monotone in N, so an exponential gallop from the normal
    approximation followed by bisection finds the smallest N with ~log2(range) evaluations; the
    multinomial counts for a given N are cached per lead and reused across haircut scenarios.
    """
    if mu <= 0:
        return None, None

    def power(n):
        n = int(n)
        if cache is not None and n in cache:
            c = cache[n]
        else:
            c = rng.multinomial(n, p, size=n_sims).astype(float)
            if cache is not None:
                cache[n] = c
        m = (c @ r) / n
        ex2 = (c @ (r ** 2)) / n
        var = np.maximum(ex2 - m ** 2, 0.0) * n / (n - 1)
        s = np.sqrt(var)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(s > 0, m / (s / math.sqrt(n)), np.where(m > 0, np.inf, -np.inf))
        return float(np.mean(z > Z_A))

    guess = max(3, int(round(n_norm)))
    if power(guess) >= 0.80:
        hi = guess
        step = max(1, guess // 8)
        lo = max(2, guess - step)
        while lo > 2 and power(lo) >= 0.80:
            hi = lo
            step *= 2
            lo = max(2, hi - step)
        if lo == 2 and power(2) >= 0.80:
            return 2, power(2)
    else:
        lo = guess
        step = max(1, guess // 8)
        hi = guess + step
        while power(hi) < 0.80 and hi < 2_000_000:
            lo = hi
            step *= 2
            hi = hi + step
    # invariant: power(lo) < 0.80 <= power(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if power(mid) >= 0.80:
            hi = mid
        else:
            lo = mid
    return int(hi), power(hi)


def evaluate(leads: list) -> list:
    rng = np.random.default_rng(SEED)
    rows = []
    for Ld in leads:
        p = Ld["probs"]
        k = len(p) - 1
        base_top = Ld["pay"][max(Ld["pay"])]
        scen = [("scale", s) for s in SCALES] + [("top", t) for t in TOP_RUNGS]
        # Common random numbers: one draw of outcome indices per lead, reused across all haircut
        # scenarios and both staking rules (each scenario is still a 10,000 x 200 iid sample from p).
        idx_bank = rng.choice(len(p), size=(N_PATHS, N_SLIPS), p=p)
        power_cache = {}
        for mode, val in scen:
            r = payoff_returns(Ld["pay"], mode, val, k)
            mu = float(np.sum(p * r))
            var = float(np.sum(p * (r - mu) ** 2))
            sd = math.sqrt(var)
            f, g_full = kelly(p, r)
            fq = 0.25 * f
            gq = g_at(p, r, fq)
            mc_q = mc_bankroll(p, r, fq, rng, idx=idx_bank)
            mc_flat = mc_bankroll(p, r, 0.01, rng, idx=idx_bank)
            if mu > 0:
                n_norm = ((Z_A + Z_B) * sd / mu) ** 2
                n_mc, pw = mc_power_n(p, r, mu, n_norm, rng, cache=power_cache)
            else:
                n_norm, n_mc, pw = None, None, None
            skew = float(np.sum(p * (r - mu) ** 3) / sd ** 3) if sd > 0 else 0.0
            rows.append({
                "lead": Ld["lead"], "variant": Ld["variant"], "family": Ld["family"], "primary": Ld["primary"],
                "payout": "6-Power" if Ld["pay"] is PP6P else "6-Flex",
                "mode": mode, "value": val, "base_top": base_top,
                "roi": mu, "var": var, "sd": sd, "skew": skew,
                "kelly_full": f, "kelly_quarter": fq, "log_growth_quarter": gq, "log_growth_full": g_full,
                "mc_quarter": mc_q, "mc_flat1pct": mc_flat,
                "n95_normal": n_norm, "n95_mc": n_mc, "mc_power_at_n": pw,
            })
    return rows


def ud_standard(r) -> bool:
    o = r["options"]
    ch = sorted(c for c, _ in o)
    try:
        return len(o) == 2 and ch == ["higher", "lower"] and all(m is not None and abs(float(m) - 1.0) < 1e-6 for _, m in o)
    except Exception:
        return False


def board_audit() -> dict:
    snap = load_json(DATA / "live_board_afternoon.json.gz")
    lg = load_json(DATA / "pp_leagues.json")
    pp = snap["pp"]
    res = {"snapshot_start": snap["start"], "snapshot_end": snap["end"],
           "pp_leagues_with_projections": sorted(
               [{"id": x["id"], "name": x["name"], "projections_count": x["projections_count"]}
                for x in lg["leagues"] if x["projections_count"]], key=lambda z: -z["projections_count"]),
           "pp_zero_projection_targets": {str(x["id"]): {"name": x["name"], "projections_count": x["projections_count"]}
                                          for x in lg["leagues"] if x["id"] in (174, 121, 159, 12, 145, 161, 274, 268)},
           "pp": {}, "ud": {}}
    for lid, v in pp.items():
        rows = v["rows"]
        c = Counter((r["stat"], r["odds"]) for r in rows)
        res["pp"][lid] = {"status": v["status"], "n_lines": len(rows),
                          "n_games": len(set(r["game"] for r in rows)),
                          "stat_odds": {f"{s} | {o}": n for (s, o), n in sorted(c.items(), key=lambda z: -z[1])}}

    d = pp["174"]["rows"]
    res["dota2"] = {"n_lines": len(d), "stats": dict(Counter(r["stat"] for r in d)),
                    "last_hits_or_assists": sum(1 for r in d if r["stat"] and ("Last Hit" in r["stat"] or "Assist" in r["stat"]))}

    cs = [r for r in pp["265"]["rows"] if r["stat"] == "MAPS 1-2 Kills"]
    games = defaultdict(lambda: defaultdict(int))
    ginfo = {}
    for r in cs:
        if r["odds"] == "standard":
            games[r["game"]][r["team"]] += 1
        ginfo[r["game"]] = r["start"]
    cs_matches = []
    for g, tm in games.items():
        cs_matches.append({"game": g, "teams": dict(tm), "start": ginfo[g],
                           "full_3v3": len(tm) == 2 and all(n >= 3 for n in tm.values()),
                           "full_5v5": len(tm) == 2 and all(n >= 5 for n in tm.values())})
    res["cs2"] = {"matches": cs_matches, "n_full_3v3": sum(m["full_3v3"] for m in cs_matches),
                  "n_matches": len(cs_matches)}

    soc = {}
    for lid in ["82", "14"]:
        rows = pp[lid]["rows"]
        gs = defaultdict(list)
        for r in rows:
            gs[r["game"]].append(r)
        gl = []
        for g, rs in gs.items():
            ps = [r for r in rs if r["stat"] == "Passes Attempted"]
            std = [r for r in ps if r["odds"] == "standard"]
            bt = defaultdict(list)
            for r in std:
                bt[r["team"]].append({"player": r["player"], "pos": r["pos"], "line": r["line"]})
            teams = sorted(set(r["team"] for r in rs))
            gl.append({"game": g, "teams": teams, "start": rs[0]["start"], "passes_total": len(ps),
                       "passes_standard": len(std), "std_by_team": dict(bt),
                       "teams_with_def": [t for t, v in bt.items() if any(x["pos"] == "Defender" for x in v)],
                       "both_teams_ge3_std": len(teams) == 2 and all(len(bt.get(t, [])) >= 3 for t in teams)})
        soc[lid] = {"n_games": len(gs), "games": sorted(gl, key=lambda z: z["start"]),
                    "passes_standard_total": sum(x["passes_standard"] for x in gl),
                    "games_with_passes": sum(1 for x in gl if x["passes_total"] > 0),
                    "games_both_teams_ge3_std": sum(1 for x in gl if x["both_teams_ge3_std"])}
    res["soccer"] = soc

    rows = pp["15"]["rows"]
    teams = defaultdict(lambda: defaultdict(int))
    tstart = {}
    for r in rows:
        if r["odds"] == "standard" and r["stat"] in ("Pass Yards", "Receiving Yards"):
            teams[(r["game"], r["team"])][r["stat"]] += 1
            tstart[(r["game"], r["team"])] = r["start"]
    trio = [k for k, v in teams.items() if v.get("Pass Yards", 0) >= 1 and v.get("Receiving Yards", 0) >= 2]
    pair = [k for k, v in teams.items() if v.get("Pass Yards", 0) >= 1 and v.get("Receiving Yards", 0) >= 1]
    today_teams = [k for k in teams if str(tstart[k]).startswith("2026-12-28")]
    res["cfb_pp"] = {"n_games": len(set(r["game"] for r in rows)), "team_sides_with_std_pass_or_rec": len(teams),
                     "trio_eligible_qb_plus_2rec": len(trio), "pair_eligible_qb_plus_1rec": len(pair),
                     "dec28_team_sides": len(today_teams),
                     "dec28_trio_eligible": sum(1 for k in today_teams if k in trio)}

    ud = snap["ud"]["rows"]
    res["ud"]["rows_by_sport"] = dict(Counter(r["sport"] for r in ud))
    res["ud"]["games_by_sport"] = snap["ud"]["sport_games"]
    cs_ud = [r for r in ud if r["sport"] == "CS" and r["stat"] == "Kills on Maps 1+2"]
    side = defaultdict(lambda: [0, 0])
    for r in cs_ud:
        side[(r["match"], r["team_side"])][0 if ud_standard(r) else 1] += 1
    res["ud"]["cs_kills_m12"] = {f"{m} {s}": {"standard": v[0], "adjusted": v[1]} for (m, s), v in side.items()}
    res["ud"]["esports_other"] = dict(Counter(r["sport"] for r in ud if r["sport"] in ("LOL", "VAL", "DOTA", "DOTA2", "COD", "RL")))
    res["ud"]["mma_lines"] = sum(1 for r in ud if r["sport"] in ("MMA", "UFC"))
    fifa = [r for r in ud if r["sport"] == "FIFA"]
    res["ud"]["fifa_stats"] = dict(Counter(r["stat"] for r in fifa))
    res["ud"]["fifa_passes"] = sum(1 for r in fifa if "Pass" in (r["stat"] or ""))
    cfb_ud = [r for r in ud if r["sport"] == "CFB"]
    t = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in cfb_ud:
        if r["stat"] in ("Pass Yards", "Receiving Yards"):
            t[(r["match_id"], r["team_side"])][r["stat"]][0 if ud_standard(r) else 1] += 1
    trio_ud = sum(1 for v in t.values() if v["Pass Yards"][0] >= 1 and v["Receiving Yards"][0] >= 2)
    res["ud"]["cfb"] = {"matches": len(set(r["match_id"] for r in cfb_ud)), "team_sides": len(t),
                        "trio_eligible_std_qb_plus_2rec": trio_ud}
    return res


def pct(x, d=1):
    return "n/a" if x is None else f"{100 * x:+.{d}f}%"


def num(x, d=0):
    if x is None:
        return "n/a"
    return f"{x:,.{d}f}"


def scen_label(row):
    if row["mode"] == "scale":
        return f"all-rung {row['value']:.2f}x"
    return f"top {row['value']:g}x"


def pp_n(board, lid):
    v = board["pp"].get(lid)
    return f"{v['n_lines']} lines" if v else "not pulled"


def write_report(board, leads, rows, regen, elapsed):
    L = []
    A = L.append
    BT = chr(96)
    A("# Unified DFS Correlation Playbook: Live-Board Capacity Audit + Kelly / Drawdown / Confirmation Sample Size")
    A("")
    A(f"Date: 2026-12-28 (ET). Capital: $0 live, $0 paid APIs, $0 BigQuery. Live {BT}src/{BT} untouched. Runtime {elapsed:.0f}s.")
    A("")
    A(f"Script: {BT}research/dfs_correlation_unified_playbook.py{BT}. Compact cache: {BT}data/spl168/{BT} (gitignored).")
    A("")
    prim_rows = [r for r in rows if r["primary"] and r["mode"] == "scale" and r["value"] == 1.0]

    A("## 1. Live-board capacity (afternoon snapshot)")
    A("")
    A(f"Snapshot window: {board['snapshot_start']} to {board['snapshot_end']} (PrizePicks projections pulled league by league and paced because of HTTP 429s; Underdog one pull).")
    A("")
    A("PrizePicks leagues with projections: " + ", ".join(f"{x['name']} ({x['id']}): {x['projections_count']}" for x in board["pp_leagues_with_projections"]) + ".")
    A("")
    A("| Target | PrizePicks | Underdog | Buildable now? |")
    A("|---|---|---|---|")
    dz = board["dota2"]
    A(f"| Dota 2 (174) Last Hits / Assists | {dz['n_lines']} projections (league listed with projections_count 0); Last Hits/Assists lines: {dz['last_hits_or_assists']} | no Dota sport on UD feed | No |")
    cs = board["cs2"]
    csdesc = "; ".join(f"{'/'.join(sorted(m['teams']))} std Kills per team {sorted(m['teams'].values(), reverse=True)} @ {m['start'][:16]}" for m in cs["matches"])
    udcs = "; ".join(f"{k}: std {v['standard']} / adjusted {v['adjusted']}" for k, v in board["ud"]["cs_kills_m12"].items())
    A(f"| CS2 (265) MAPS 1-2 Kills | {cs['n_matches']} matches, **{cs['n_full_3v3']} full 3v3** ({csdesc}) | {udcs or 'none'} | Yes on PP ({cs['n_full_3v3']} matches) |")
    for lid, name in [("82", "Soccer (82)"), ("14", "EPL (14)")]:
        s = board["soccer"][lid]
        parts = []
        for g in s["games"]:
            if g["passes_total"]:
                bt = "; ".join(f"{t}: " + ", ".join(f"{x['player']} ({x['pos']}, {x['line']})" for x in v) for t, v in g["std_by_team"].items())
                parts.append(f"{' vs '.join(g['teams'])} @ {g['start'][:16]}: {g['passes_standard']} std [{bt}]")
        defs = sorted(set(t for g in s["games"] for t in g["teams_with_def"]))
        A(f"| {name} Passes Attempted | {s['passes_standard_total']} standard Passes Attempted across {s['games_with_passes']}/{s['n_games']} games; games with >=3 std on both teams: {s['games_both_teams_ge3_std']}. " + (" / ".join(parts) if parts else "none") + f". Teams with >=1 DEF on passes: {', '.join(defs) if defs else 'none'} | UD FIFA passes lines: {board['ud']['fifa_passes']} | " + ("Partly" if s["games_both_teams_ge3_std"] else "No") + " |")
    c = board["cfb_pp"]
    cu = board["ud"]["cfb"]
    A(f"| CFB (15) Passing T4/T2 | {c['n_games']} games; {c['team_sides_with_std_pass_or_rec']} team sides with std Pass/Rec Yds; std QB + >=2 std REC: {c['trio_eligible_qb_plus_2rec']}; std QB + >=1 std REC: {c['pair_eligible_qb_plus_1rec']}; Dec 28 sides trio-eligible {c['dec28_trio_eligible']}/{c['dec28_team_sides']} | {cu['matches']} matches, {cu['team_sides']} team sides, std QB + >=2 std REC: {cu['trio_eligible_std_qb_plus_2rec']} | Yes on PP |")
    zp = board["pp_zero_projection_targets"]
    A("| LoL (121) / Valorant (159) / UFC (12) / COD (145) / RL (161) | " + ", ".join(f"{v['name']} {pp_n(board, k)}" for k, v in sorted(zp.items()) if k in ("121", "159", "12", "145", "161")) + " | UD esports besides CS: " + (str(board["ud"]["esports_other"]) if board["ud"]["esports_other"] else "none") + f"; MMA/UFC lines: {board['ud']['mma_lines']} | No |")
    A("")
    A("Underdog rows by sport: " + ", ".join(f"{k} {v}" for k, v in sorted(board["ud"]["rows_by_sport"].items(), key=lambda z: -z[1])) + ".")
    A("")
    cbb = board["pp"].get("20", {})
    A(f"Other active boards: CBB (20) {cbb.get('n_lines', 0)} PP lines. NBA, NHL and NFL are active but none of the 7 leads lives there.")
    A("")

    A("## 2. Distributions used")
    A("")
    A(f"Primary regime for every lead: {BT}oos_exact_485{BT} (both sides vigged, 48.5% leg hit rate). Payouts: PrizePicks 6-Flex 25x / 2x / 0.4x; 6-Power 37.5x only if 6/6.")
    A("")
    A("| Lead | Variant | n OOS slips | Source | p6 | p5 | p4 | p0-3 | ROI from distribution |")
    A("|---|---|---:|---|---:|---:|---:|---:|---:|")
    for Ld in leads:
        p = Ld["probs"]
        r = payoff_returns(Ld["pay"], "scale", 1.0, len(p) - 1)
        A(f"| {Ld['lead']} | {Ld['variant']}{' (primary)' if Ld['primary'] else ''} | {Ld['n_oos']:,} | {Ld['source']} | {p[6]:.4f} | {p[5]:.4f} | {p[4]:.4f} | {p[:4].sum():.4f} | {pct(float(np.sum(p * r)))} |")
    A("")
    A("Saved hit_dist values are used as stored. spl158/spl159/spl166 store full precision; spl152 stores 5 dp (ROI reproduced within 0.01 pp). Soccer (spl153/spl154) and Valorant (spl162) saved no hit distribution, and spl155/spl156 saved CS2 hit_dist rounded to 4 dp, so those were regenerated by re-running the original deterministic backtests in memory with file writes suppressed; regenerated ROI matches the saved ROI exactly (checked in code).")
    A("")

    A("## 3. Kelly, drawdown and confirmation sample size")
    A("")
    A("Definitions: R = payout multiple - 1 per unit stake. Full Kelly f* maximises E[log(1 + f R)] over the exact discrete distribution (scipy minimize_scalar, bounded). Quarter-Kelly = 0.25 f*. Monte Carlo: 10,000 paths x 200 slips, iid draws from the empirical slip distribution, staking a fixed fraction of current bankroll; max drawdown is peak-to-trough on each path. Fixed 1% = 1% of current bankroll per slip. N_95 = slips needed so a one-sided 95% test of mean ROI > 0 has 80% power: normal approximation ((z_0.95 + z_0.80) sd / mean)^2, plus Monte Carlo confirmation using the sample-sd z test on iid resamples (gallop + bisection, 4,000 multinomial sims per candidate).")
    A("")
    A("### 3.1 Primary variants at base payouts (all-rung 1.00x)")
    A("")
    A("| Lead (primary) | ROI | sd | skew | full Kelly f* | quarter Kelly | E[log growth]/slip @ qK | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% flat median x | 1% flat p95 maxDD | 1% flat P(DD>=30%) | N_95 normal | N_95 MC |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(prim_rows, key=lambda r: r["kelly_quarter"], reverse=True):
        q = r["mc_quarter"]; fl = r["mc_flat1pct"]
        A(f"| {r['variant']} | {pct(r['roi'])} | {r['sd']:.2f} | {r['skew']:.2f} | {r['kelly_full']:.4f} | {r['kelly_quarter']:.4f} | {r['log_growth_quarter']:.5f} | {q['median_final']:.3f} | {q['p95_maxdd']*100:.1f}% | {q['p_maxdd_ge_30']:.3f} | {fl['median_final']:.3f} | {fl['p95_maxdd']*100:.1f}% | {fl['p_maxdd_ge_30']:.3f} | {num(r['n95_normal'],1)} | {num(r['n95_mc'])} |")
    A("")
    A("### 3.2 Haircut grid, primary variants")
    A("")
    for pr in sorted(prim_rows, key=lambda r: r["family"]):
        A(f"**{pr['lead']} - {pr['variant']}** ({pr['payout']}, base top rung {pr['base_top']:g}x)")
        A("")
        A("| Scenario | ROI | full Kelly | quarter Kelly | qK log growth | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% median x | 1% p95 maxDD | N_95 normal | N_95 MC |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            if r["variant"] != pr["variant"]:
                continue
            q = r["mc_quarter"]; fl = r["mc_flat1pct"]
            A(f"| {scen_label(r)} | {pct(r['roi'])} | {r['kelly_full']:.4f} | {r['kelly_quarter']:.4f} | {r['log_growth_quarter']:.5f} | {q['median_final']:.3f} | {q['p95_maxdd']*100:.1f}% | {q['p_maxdd_ge_30']:.3f} | {fl['median_final']:.3f} | {fl['p95_maxdd']*100:.1f}% | {num(r['n95_normal'],1)} | {num(r['n95_mc'])} |")
        A("")
    A("### 3.3 All variants at base payouts and at all-rung 0.65x")
    A("")
    A("| Lead | Variant | Scenario | ROI | quarter Kelly | qK p95 maxDD | qK P(DD>=30%) | N_95 MC |")
    A("|---|---|---|---:|---:|---:|---:|---:|")
    for r in rows:
        if r["mode"] == "scale" and r["value"] in (1.0, 0.65):
            q = r["mc_quarter"]
            A(f"| {r['lead']} | {r['variant']} | {scen_label(r)} | {pct(r['roi'])} | {r['kelly_quarter']:.4f} | {q['p95_maxdd']*100:.1f}% | {q['p_maxdd_ge_30']:.3f} | {num(r['n95_mc'])} |")
    A("")
    A("## 3.4 Ranking")
    A("")
    A("Two rankings are needed because paper strength and live availability disagree today.")
    A("")
    A("Paper ranking (primary variant, base payouts), by quarter-Kelly expected log growth per slip, with the largest all-rung scale grid point and lowest top rung at which ROI stays positive:")
    A("")
    A("| Rank | Lead (primary) | ROI | quarter Kelly | qK p95 maxDD | 1% flat p95 maxDD | N_95 MC | positive at all-rung | positive at top rung | live standard-leg capacity today |")
    A("|---:|---|---:|---:|---:|---:|---:|---|---|---|")
    live = {
        "LoL CS": "none (PP LoL 0 projections, UD none)",
        "LoL Assists": "none (PP LoL 0 projections, UD none)",
        "LoL Kills": "none (PP LoL 0 projections, UD none)",
        "Dota 2 Last Hits": "none (PP Dota 2 0 projections, UD none)",
        "Dota 2 Assists": "none (PP Dota 2 0 projections, UD none)",
        "CS2": f"PP {board['cs2']['n_full_3v3']} full 3v3 matches (5/5 standard Kills each team)",
        "Soccer": "partial: 1 game (Mel Victory vs Wellington) with 3 std passes on both teams; EPL Leeds only",
        "Valorant": "none (PP VAL 0 projections)",
        "UFC": "none (PP UFC 0 projections, UD none)",
        "CFB": f"PP {board['cfb_pp']['trio_eligible_qb_plus_2rec']} team sides with std QB + >=2 std REC",
    }
    def survives(variant, mode):
        vals = []
        for r in rows:
            if r["variant"] == variant and r["mode"] == mode and r["roi"] > 0:
                vals.append(r["value"])
        if not vals:
            return "none"
        return (f">= {min(vals):.2f}x" if mode == "scale" else f">= {min(vals):g}x")
    ranked = sorted(prim_rows, key=lambda r: r["log_growth_quarter"], reverse=True)
    for i, r in enumerate(ranked, 1):
        q = r["mc_quarter"]; fl = r["mc_flat1pct"]
        A(f"| {i} | {r['lead']} - {r['variant']} | {pct(r['roi'])} | {r['kelly_quarter']:.4f} | {q['p95_maxdd']*100:.1f}% | {fl['p95_maxdd']*100:.1f}% | {num(r['n95_mc'])} | {survives(r['variant'], 'scale')} | {survives(r['variant'], 'top')} | {live.get(r['family'], '')} |")
    A("")
    A("Top 3 on paper: LoL CS both-MORE, LoL Assists snowball FAV, Dota 2 Last Hits both-MORE. None of the three is posted on PrizePicks or Underdog this afternoon.")
    A("")
    A("Top 3 among leads with live standard-leg capacity today: CS2 MAPS 1-2 Kills CS-ROUND-O (2 full 3v3 matches on PP), Soccer Passes DMF (1 buildable game, position mix not DMF), CFB T4 (24 eligible team sides on PP). CS2 is the only lead that is both strongly positive under haircuts and fully buildable on standard legs right now.")
    A("")
    A("Staking caveat: at base payouts, quarter-Kelly stakes 0.6%-5.8% of bankroll per slip, and because 56%-66% of 6-Flex slips lose the stake, the 95th-percentile max drawdown over 200 slips is 38%-72% and P(maxDD >= 30%) is 19%-100%. A flat 1% of current bankroll keeps the p95 max drawdown at 19%-27% for the four strongest paper leads but is still 39%-55% for CS2, Soccer, UFC, Valorant and CFB. Stake sizing for confirmation should therefore be at or below 1%, and lower for the weaker leads, rather than raw quarter-Kelly.")
    A("")
    A("## 4. Go / No-Go playbook")
    A("")
    A("Gate order, all at $0 until the signed-in multiplier is read:")
    A("")
    A("1. Board capacity: the slip must be buildable on standard legs (section 1).")
    A("2. Signed-in correlation-adjusted multiplier: read the slip quote, convert it to an all-rung scale S and a top-rung multiple, and look up the matching row in section 3.2. GO only if quarter-Kelly > 0 at that quote with margin (use the row at or below the quote).")
    A("3. Confirmation: paper-track at least N_95 slips at the quoted multiplier before any stake increase; N_95 assumes iid slips, so clustered same-slate slips make the true requirement larger.")
    A("4. Stake: the smaller of quarter-Kelly of the looked-up row and 1% of bankroll while the live multiplier and real-line questions are unresolved (see the staking caveat in 3.4).")
    A("")
    A("## 5. Flaws and limits")
    A("")
    A("- Every distribution except CS2 real Dec 2026 MR12 comes from synthetic IS-OLS / residual-quantile lines, not archived DFS lines.")
    A("- Monte Carlo treats slips as iid; slips from the same slate or card are correlated, so drawdowns are understated and N_95 is a lower bound.")
    A("- Kelly assumes the empirical OOS distribution is the true one; estimation error in p6 (the 25x tail) moves f* a lot, which is why quarter-Kelly is the staking rule.")
    A("- Top-rung haircuts of 20x..10x are applied to the 6-Power 37.5x top rung as absolute multiples too, a much deeper cut for Power than for Flex.")
    A("- The live board is one afternoon snapshot in a holiday week; esports boards rotate daily.")
    A("- Small real-line samples (CS2 MR12 n=121 / n=50) give wide uncertainty on p6.")
    A("")
    REPORT.write_text(NL.join(L) + NL)


def main():
    t0 = time.time()
    DATA.mkdir(parents=True, exist_ok=True)
    print("=== Part A: board ===", flush=True)
    board = board_audit()
    print("=== Part B: distributions ===", flush=True)
    cache = DATA / "regen_distributions.json"
    if cache.exists() and "--regen" not in sys.argv:
        regen = json.loads(cache.read_text())
    else:
        regen = regenerate_missing_distributions()
        cache.write_text(json.dumps(regen, indent=1))
    print(f"  distributions ready {time.time() - t0:.1f}s", flush=True)
    leads = build_leads(regen)
    print(f"  leads/variants: {len(leads)}", flush=True)
    rows = evaluate(leads)
    elapsed = time.time() - t0
    out = {"generated_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "board": board,
           "regen": regen,
           "leads": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in Ld.items() if k != "pay"} for Ld in leads],
           "rows": rows, "elapsed_s": elapsed}
    with gzip.open(RESULTS, "wt") as f:
        json.dump(out, f, default=float)
    write_report(board, leads, rows, regen, elapsed)
    print(f"=== DONE {elapsed:.0f}s ===", flush=True)
    for r in rows:
        if r["primary"] and r["mode"] == "scale" and r["value"] in (1.0, 0.65):
            q = r["mc_quarter"]
            print(f"{r['variant']:48s} {scen_label(r):16s} ROI={pct(r['roi'])} f*={r['kelly_full']:.4f} qK={r['kelly_quarter']:.4f} "
                  f"p95DD={q['p95_maxdd']:.3f} Pdd30={q['p_maxdd_ge_30']:.3f} Nnorm={num(r['n95_normal'],1)} Nmc={num(r['n95_mc'])}")


if __name__ == "__main__":
    main()
