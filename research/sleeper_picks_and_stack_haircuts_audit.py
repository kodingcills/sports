#!/usr/bin/env python3
"""
Sleeper Picks public multiplier audit + football DFS stack topology / correlation-haircut frontier.

Part 1: read-only public Sleeper Picks endpoints (lines, alt lines, payout tables, GraphQL schema
        introspection), compared with cached Pinnacle/FanDuel (data/spl147) and PrizePicks/Underdog
        (data/spl151) boards for NFL MNF NYG @ DET and the Dec 28 CFB bowls.
Part 2: exact OOS joint hit distributions and haircut frontiers for five stack topologies on the
        cached CFB panel (data/spl151/cfb_boxscores_2022_2026.parquet) and cached NFL weekly stats
        (data/spl95/stats_player_week_*.parquet), reusing the role/line logic of b6e2c96 / 9104ade.

$0 live capital, $0 paid APIs, $0 BigQuery. No logins, no slips built, no entries. src/ untouched.
"""

import gzip
import json
import math
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))

import nfl_board_and_cfb_dfs_correlation_falsification as CFB  # noqa: E402
import dfs_pickem_correlation_falsification as NFL  # noqa: E402

OUT_DIR = REPO / "data" / "spl152"
REPORT = REPO / "research" / "SLEEPER_PICKS_AND_STACK_HAIRCUTS_AUDIT.md"
N_BOOT = 2000
SEED = 20261228
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"

PAY = {
    "6_flex": {6: 25.0, 5: 2.0, 4: 0.4},
    "5_flex": {5: 10.0, 4: 2.0, 3: 0.4},
    "4_flex": {4: 6.0, 3: 1.5},
    "4_power": {4: 10.0},
    "3_flex": {3: 3.0, 2: 1.0},
    "3_power": {3: 6.0},
}
TOP_RUNGS_6 = [25.0, 20.0, 18.0, 15.0, 12.0]
PROP_SCALES = [1.0, 0.90, 0.80, 0.70, 0.60, 0.50]
PAIR_H = [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70]


# ----------------------------------------------------------------------------- helpers
def get(url, data=None, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Content-Type": "application/json"},
                                 data=None if data is None else json.dumps(data).encode())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return r.status, body
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:  # network failure
        return None, str(e).encode()


def get_json(url, data=None):
    st, body = get(url, data)
    try:
        return st, json.loads(body.decode("utf-8"))
    except Exception:
        return st, None


def key_name(s):
    """Match key: normalized name with spaces removed (PrizePicks stores 'j j mccarthy')."""
    return CFB.norm_name(s).replace(" ", "")


def implied_two_way(mo, mu):
    if not mo or not mu:
        return None, None
    a, b = 1.0 / mo, 1.0 / mu
    return a / (a + b), a + b - 1.0


def payout_vec(hits, pay):
    out = np.zeros(len(hits))
    for k, m in pay.items():
        out[hits == k] = m
    return out


def roi_top(hits, pay, top):
    k = max(pay)
    p = payout_vec(hits, pay)
    p[hits == k] = top
    return p - 1.0


def cluster_ci(x, cl, rng, n_boot=N_BOOT):
    u, inv = np.unique(cl, return_inverse=True)
    if len(u) < 2:
        return [float(np.mean(x)), float(np.mean(x))]
    s = np.bincount(inv, weights=x, minlength=len(u))
    c = np.bincount(inv, minlength=len(u))
    idx = rng.integers(0, len(u), size=(n_boot, len(u)))
    m = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# ----------------------------------------------------------------------------- Part 1
def sleeper_rows(lines, players, sport):
    rows = []
    for l in lines:
        if l.get("sport") != sport or l.get("line_type") != "normal":
            continue
        if l.get("wager_type") not in ("passing_yards", "receiving_yards", "receptions"):
            continue
        p = players.get(str(l["subject_id"])) or {}
        name = ((p.get("first_name") or "") + " " + (p.get("last_name") or "")).strip()
        o = {x["outcome"]: x for x in l["options"]}
        if "over" not in o:
            continue
        mo = float(o["over"]["payout_multiplier"]) if o["over"].get("payout_multiplier") else None
        mu = float(o["under"]["payout_multiplier"]) if "under" in o and o["under"].get("payout_multiplier") else None
        p_over, hold = implied_two_way(mo, mu)
        rows.append({
            "sport": sport, "game_id": l["game_id"], "team": o["over"].get("subject_team"),
            "player": name, "player_norm": key_name(name), "pos_rank": o["over"].get("subject_pos_rank"),
            "stat": {"passing_yards": "pass_yds", "receiving_yards": "rec_yds", "receptions": "receptions"}[l["wager_type"]],
            "line": float(o["over"]["outcome_value"]), "mult_over": mo, "mult_under": mu,
            "p_over_devig": None if p_over is None else round(p_over, 4),
            "two_way_hold": None if hold is None else round(hold, 4),
            "status": l.get("status"), "game_status": l.get("game_status"),
        })
    return rows


def part1():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    probes = {}
    st, lines = get_json("https://api.sleeper.app/lines/available")
    probes["api.sleeper.app/lines/available"] = st
    st, alt = get_json("https://api.sleeper.app/lines/available_alt")
    probes["api.sleeper.app/lines/available_alt"] = st
    st, pay = get_json("https://api.sleeper.app/payouts")
    probes["api.sleeper.app/payouts"] = st
    st, flex = get_json("https://api.sleeper.app/payouts/flex")
    probes["api.sleeper.app/payouts/flex"] = st
    st, pnfl = get_json("https://api.sleeper.app/players/nfl")
    probes["api.sleeper.app/players/nfl"] = st
    st, pcfb = get_json("https://api.sleeper.app/players/cfb")
    probes["api.sleeper.app/players/cfb"] = st
    st, sched = get_json("https://api.sleeper.app/schedule/nfl/regular/2026")
    probes["api.sleeper.app/schedule/nfl/regular/2026"] = st
    # GraphQL schema introspection (read-only metadata query)
    q = "{ __schema { query_type { fields { name } } mutation_type { fields { name args { name } } } } }"
    st, gql = get_json("https://api.sleeper.app/graphql", {"query": q})
    probes["api.sleeper.app/graphql (introspection)"] = st
    gql_info = {}
    if gql and gql.get("data"):
        sch = gql["data"]["__schema"]
        qf = [f["name"] for f in sch["query_type"]["fields"]]
        mf = sch["mutation_type"]["fields"]
        gql_info = {
            "n_queries": len(qf), "n_mutations": len(mf),
            "quote_like_queries": [n for n in qf if any(k in n.lower() for k in ("quote", "correl", "multiplier", "payout", "preview"))],
            "parlay_mutations": {m["name"]: [a["name"] for a in m["args"]] for m in mf if "parlay" in m["name"]},
        }
    st, init = get_json("https://api.sleeper.app/graphql", {"query": "{ my_picks_init }"})
    gql_info["my_picks_init_unauthenticated"] = init
    for label, url in [
        ("api.prizepicks.com/projections", "https://api.prizepicks.com/projections"),
        ("partner-api.prizepicks.com/projections", "https://partner-api.prizepicks.com/projections?league_id=9&per_page=5"),
        ("api.underdogfantasy.com/v1/over_under_lines", "https://api.underdogfantasy.com/v1/over_under_lines"),
        ("parlayplay.io", "https://parlayplay.io/"),
        ("api.betr.app", "https://api.betr.app/"),
        ("api.dabble.com", "https://api.dabble.com/"),
        ("api.chalkboard.io", "https://api.chalkboard.io/"),
    ]:
        st, _ = get(url, timeout=20)
        probes[label] = st

    lines = lines or []
    alt = alt or []
    pnfl = pnfl or {}
    pcfb = pcfb or {}
    mnf_ids = {g["game_id"] for g in (sched or []) if g.get("date") == "2026-12-28" and {g.get("home"), g.get("away")} == {"NYG", "DET"}}
    nfl_rows = [r for r in sleeper_rows(lines, pnfl, "nfl") if r["game_id"] in mnf_ids]
    cfb_all = sleeper_rows(lines, pcfb, "cfb")
    # Dec 28 CFB bowls: ARMY @ VT and DUKE @ ARIZ (PrizePicks/Underdog start times 2026-12-28)
    dec28_pairs = [{"VT", "ARMY"}, {"DUKE", "ARIZ"}]
    teams_by_game = defaultdict(set)
    for r in cfb_all:
        if r["team"]:
            teams_by_game[r["game_id"]].add(r["team"])
    dec28_ids = {g for g, t in teams_by_game.items() if any(p <= t for p in dec28_pairs)}
    cfb_rows = [r for r in cfb_all if r["game_id"] in dec28_ids]

    # cached comparison boards
    snap = json.load(gzip.open(REPO / "data" / "spl147" / "snapshot_2.json.gz", "rt"))
    books = [b for b in snap["book_props"] if b["sport"] == "NFL" and not b.get("is_alt")]
    board = json.load(gzip.open(REPO / "data" / "spl151" / "live_midday_board.json.gz", "rt"))

    def book_lookup(book, player_norm, stat):
        for b in books:
            if b["book"] == book and key_name(b["player"]) == player_norm and b["stat"] == stat:
                dv = CFB.devig_two_way(float(b["over_odds"]), float(b["under_odds"]))
                return {"line": b["line"], "over_odds": b["over_odds"], "under_odds": b["under_odds"],
                        "p_over_shin": round(dv["p_shin"], 4), "hold": round(dv["hold"], 4)}
        return None

    def dfs_lookup(rows, player_norm, stat, standard_only=True):
        out = []
        for r in rows:
            if key_name(r["player"]) == player_norm and r["stat"] == stat:
                if standard_only and r["tier"] not in ("standard",):
                    continue
                out.append({"line": r["line"], "tier": r["tier"], "over_mult": r.get("over_mult"), "under_mult": r.get("under_mult")})
        return out

    pp_cfb_dec28 = [r for r in board["pp_cfb"] if r["start_time"][:10] == "2026-12-28"]
    ud_cfb_dec28 = [r for r in board["ud_cfb"] if r["start_time"][:10] == "2026-12-28"]

    def compare(rows, sport):
        res = []
        for r in rows:
            if r["stat"] == "receptions":
                continue
            pn = r["player_norm"]
            rec = dict(r)
            if sport == "nfl":
                rec["pinnacle"] = book_lookup("pinnacle", pn, r["stat"])
                rec["fanduel"] = book_lookup("fanduel", pn, r["stat"])
                rec["prizepicks_std"] = dfs_lookup(board["pp_nfl"], pn, r["stat"])
                rec["underdog_std"] = dfs_lookup(board["ud_nfl"], pn, r["stat"])
            else:
                rec["prizepicks_std"] = dfs_lookup(pp_cfb_dec28, pn, r["stat"])
                rec["underdog_std"] = dfs_lookup(ud_cfb_dec28, pn, r["stat"])
            res.append(rec)
        return res

    nfl_cmp = compare(nfl_rows, "nfl")
    cfb_cmp = compare(cfb_rows, "cfb")

    # Sleeper per-leg multiplier summary (yardage legs, over side)
    def mult_summary(rows):
        yard = [r for r in rows if r["stat"] in ("pass_yds", "rec_yds")]
        ov = [r["mult_over"] for r in yard if r["mult_over"]]
        un = [r["mult_under"] for r in yard if r["mult_under"]]
        holds = [r["two_way_hold"] for r in yard if r["two_way_hold"] is not None]
        pov = [r["p_over_devig"] for r in yard if r["p_over_devig"] is not None]
        prod6 = float(np.prod(sorted(ov)[:6])) if len(ov) >= 6 else None
        return {
            "n_yardage_lines": len(yard),
            "over_mult_min_median_max": [min(ov), float(np.median(ov)), max(ov)] if ov else None,
            "under_mult_min_median_max": [min(un), float(np.median(un)), max(un)] if un else None,
            "median_two_way_hold_pct": round(100 * float(np.median(holds)), 2) if holds else None,
            "median_p_over_devig": round(float(np.median(pov)), 4) if pov else None,
            "six_lowest_over_mults_product": None if prod6 is None else round(prod6, 2),
            "median_over_mult_pow6": round(float(np.median(ov)) ** 6, 2) if ov else None,
        }

    compact = {
        "ts_utc": ts, "probes": probes, "graphql": gql_info,
        "sleeper_payouts": pay, "sleeper_payouts_flex": flex,
        "sleeper_counts": dict(Counter(f"{l.get('sport')}|{l.get('line_type')}" for l in lines)),
        "sleeper_alt_counts": dict(Counter(f"{l.get('sport')}|{l.get('line_type')}" for l in alt)),
        "mnf_game_ids": sorted(mnf_ids), "cfb_dec28_game_ids": sorted(dec28_ids),
        "nfl_mnf": nfl_cmp, "cfb_dec28": cfb_cmp,
        "nfl_mnf_mult_summary": mult_summary(nfl_rows),
        "cfb_dec28_mult_summary": mult_summary(cfb_rows),
        "cfb_all_mult_summary": mult_summary(cfb_all),
        "spl147_snapshot_ts": snap["ts_utc"], "spl151_board_ts": board["ts_utc"],
    }
    with gzip.open(OUT_DIR / "sleeper_live_compact.json.gz", "wt") as f:
        json.dump(compact, f, indent=1)
    return compact


# ----------------------------------------------------------------------------- Part 2 panels
def cfb_panel():
    box = pd.read_parquet(REPO / "data" / "spl151" / "cfb_boxscores_2022_2026.parquet")
    g, diag = CFB.build_causal_cfb_game_roles(box, fbs_vs_fbs_only=True, min_prior_games=2)
    oos = g[g["season"].isin([2024, 2025, 2026])].reset_index(drop=True)
    out = {"diag": diag, "n_games_all": int(len(g)), "n_games_oos": int(len(oos)),
           "oos_by_season": {str(k): int(v) for k, v in oos["season"].value_counts().sort_index().items()},
           "n_oos_dates": int(oos["date_str"].nunique())}
    regimes = {}
    for rname, q in (("oos_exact_50", 0.50), ("oos_exact_485", 0.515)):
        taus = {role: float(np.quantile(np.concatenate([oos[f"A_{role}_resid"].values, oos[f"B_{role}_resid"].values]), q))
                for role in ("qb", "r1", "r2")}
        H = {}
        for side in ("A", "B"):
            for role in ("qb", "r1", "r2"):
                H[f"{side}_{role}"] = (oos[f"{side}_{role}_act"].values > oos[f"{side}_{role}_pred"].values + taus[role]).astype(np.int8)
        regimes[rname] = {"taus": taus, "H": H, "cluster": oos["date_str"].values, "season": oos["season"].values}
    out["regimes"] = regimes
    return out


def nfl_panel():
    tg = NFL.build_nfl_legs()
    # one row per game: side A = lexicographically smaller team code
    a = tg[tg["team"] < tg["opp"]].copy()
    ren = {}
    for c in a.columns:
        if c.startswith("o_"):
            ren[c] = "B_" + c[2:]
        elif c.startswith(("qb_", "wr1_", "wr2_", "rb1_")):
            ren[c] = "A_" + c
    a = a.rename(columns=ren)
    a = a.reset_index(drop=True)
    oos = a[a["season"] >= 2024].reset_index(drop=True)
    roles = {"qb": ("qb_pass_yds", "qb_pass_yds_line"), "r1": ("wr1_rec_yds", "wr1_rec_yds_line"), "r2": ("wr2_rec_yds", "wr2_rec_yds_line")}
    M = {}
    for side in ("A", "B"):
        for role, (v, l) in roles.items():
            val = pd.to_numeric(oos[f"{side}_{v}"], errors="coerce").astype(float)
            lin = pd.to_numeric(oos[f"{side}_{l}"], errors="coerce").astype(float)
            M[f"{side}_{role}"] = np.where(val.notna() & lin.notna(), val - lin, np.nan)
    out = {"n_games_all": int(len(a)), "n_games_oos": int(len(oos)),
           "oos_by_season": {str(k): int(v) for k, v in oos["season"].value_counts().sort_index().items()},
           "n_oos_clusters": int(oos["cluster"].nunique())}
    regimes = {}
    for rname, p in (("oos_exact_50", 0.50), ("oos_exact_485", 0.485)):
        taus, H = {}, {}
        for role in roles:
            m = np.concatenate([M[f"A_{role}"], M[f"B_{role}"]])
            taus[role] = float(NFL.tau_for_rate(m, p))
        for key, m in M.items():
            H[key] = np.where(np.isfinite(m), (m > taus[role_of(key)]).astype(float), np.nan)
        regimes[rname] = {"taus": taus, "H": H, "cluster": oos["cluster"].values, "season": oos["season"].values}
    out["regimes"] = regimes
    return out


def role_of(key):
    return key.split("_", 1)[1]


# ----------------------------------------------------------------------------- topologies
# Each topology returns list of (hit_count, cluster, season). Legs reference (game_pos, side, role).
TOPOLOGIES = {
    "T1_3game_pairs_3x(QB1+WR1)": {
        "n_games": 3, "k_pairs": 3, "pay": ["6_flex"],
        "variants": [[(0, "A", "qb"), (0, "A", "r1"), (1, "A", "qb"), (1, "A", "r1"), (2, "A", "qb"), (2, "A", "r1")],
                     [(0, "B", "qb"), (0, "B", "r1"), (1, "B", "qb"), (1, "B", "r1"), (2, "B", "qb"), (2, "B", "r1")]],
    },
    "T2_2game_trios_2x(QB1+WR1+WR2)": {
        "n_games": 2, "k_pairs": 4, "pay": ["6_flex"],
        "variants": [[(0, "A", "qb"), (0, "A", "r1"), (0, "A", "r2"), (1, "A", "qb"), (1, "A", "r1"), (1, "A", "r2")],
                     [(0, "B", "qb"), (0, "B", "r1"), (0, "B", "r2"), (1, "B", "qb"), (1, "B", "r1"), (1, "B", "r2")]],
    },
    "T3_1game_shootout_3+3": {
        "n_games": 1, "k_pairs": 4, "pay": ["6_flex"],
        "variants": [[(0, "A", "qb"), (0, "A", "r1"), (0, "A", "r2"), (0, "B", "qb"), (0, "B", "r1"), (0, "B", "r2")]],
    },
    "T4_hybrid_4+2": {
        "n_games": 2, "k_pairs": 3, "pay": ["6_flex"],
        "variants": [[(0, "A", "qb"), (0, "A", "r1"), (0, "B", "qb"), (0, "B", "r1"), (1, "A", "qb"), (1, "A", "r1")],
                     [(0, "A", "qb"), (0, "A", "r1"), (0, "B", "qb"), (0, "B", "r1"), (1, "B", "qb"), (1, "B", "r1")]],
    },
    "T5a_3pick_trio(QB1+WR1+WR2)": {
        "n_games": 1, "k_pairs": 2, "pay": ["3_power", "3_flex"],
        "variants": [[(0, "A", "qb"), (0, "A", "r1"), (0, "A", "r2")],
                     [(0, "B", "qb"), (0, "B", "r1"), (0, "B", "r2")]],
    },
    "T5b_4pick_shootout(QB1+WR1+oQB1+oWR1)": {
        "n_games": 1, "k_pairs": 2, "pay": ["4_power", "4_flex"],
        "variants": [[(0, "A", "qb"), (0, "A", "r1"), (0, "B", "qb"), (0, "B", "r1")]],
    },
    "T5c_4pick_2game_pairs_2x(QB1+WR1)": {
        "n_games": 2, "k_pairs": 2, "pay": ["4_power", "4_flex"],
        "variants": [[(0, "A", "qb"), (0, "A", "r1"), (1, "A", "qb"), (1, "A", "r1")],
                     [(0, "B", "qb"), (0, "B", "r1"), (1, "B", "qb"), (1, "B", "r1")]],
    },
    "CTRL_6_independent": {
        "n_games": 6, "k_pairs": 0, "pay": ["6_flex"],
        "variants": [[(0, "A", "qb"), (1, "A", "r1"), (2, "A", "r2"), (3, "B", "qb"), (4, "B", "r1"), (5, "B", "r2")],
                     [(0, "B", "qb"), (1, "B", "r1"), (2, "B", "r2"), (3, "A", "qb"), (4, "A", "r1"), (5, "A", "r2")]],
    },
}


def build_topology(H, cluster, season, spec):
    n_games = spec["n_games"]
    by_cl = defaultdict(list)
    for i, c in enumerate(cluster):
        by_cl[c].append(i)
    hits, cls, seas = [], [], []
    for c, idxs in sorted(by_cl.items(), key=lambda kv: str(kv[0])):
        n = len(idxs)
        if n < n_games:
            continue
        for pos in range(n):
            games = [idxs[(pos + j) % n] for j in range(n_games)]
            for var in spec["variants"]:
                vals = [H[f"{side}_{role}"][games[gp]] for gp, side, role in var]
                if not all(np.isfinite(v) for v in vals):
                    continue
                hits.append(int(sum(vals)))
                cls.append(c)
                seas.append(season[games[0]])
    return np.array(hits, dtype=int), np.array(cls), np.array(seas)


def evaluate(hits, cls, seas, pay_name, k_pairs, rng):
    pay = PAY[pay_name]
    n_legs = max(pay)
    top_k = n_legs
    dist = {str(k): round(float(np.mean(hits == k)), 5) for k in range(n_legs + 1)}
    base_pay = payout_vec(hits, pay)
    base_roi = base_pay - 1.0
    mean_pay = float(np.mean(base_pay))
    p_top = float(np.mean(hits == top_k))
    non_top = mean_pay - p_top * pay[top_k]
    be_top = (1.0 - non_top) / p_top if p_top > 0 else float("inf")
    be_scale = 1.0 / mean_pay if mean_pay > 0 else float("inf")
    be_h = be_scale ** (1.0 / k_pairs) if k_pairs > 0 and be_scale > 0 else None
    res = {
        "pay": pay_name, "n_slips": int(len(hits)), "n_clusters": int(len(np.unique(cls))),
        "leg_hit_pct": round(100 * float(np.mean(hits)) / n_legs, 2),
        "hit_dist": dist,
        "all_hit_lift_vs_indep": round(p_top / max((float(np.mean(hits)) / n_legs) ** n_legs, 1e-12), 3),
        "base_mean_payout": round(mean_pay, 4),
        "base_roi_pct": round(100 * float(np.mean(base_roi)), 2),
        "base_ci95_pct": [round(100 * v, 2) for v in cluster_ci(base_roi, cls, rng)],
        "by_season_roi_pct": {str(s): round(100 * float(np.mean(base_roi[seas == s])), 2) for s in sorted(set(seas.tolist()))},
        "breakeven_top_rung": round(be_top, 2),
        "breakeven_proportional_scale": round(be_scale, 4),
        "k_pairs": k_pairs,
        "breakeven_per_pair_h": None if be_h is None else round(be_h, 4),
    }
    if pay_name == "6_flex":
        res["top_rung_only"] = {}
        for t in TOP_RUNGS_6:
            r = roi_top(hits, pay, t)
            res["top_rung_only"][f"{t:.0f}x"] = {"roi_pct": round(100 * float(np.mean(r)), 2),
                                                 "ci95_pct": [round(100 * v, 2) for v in cluster_ci(r, cls, rng)]}
    res["proportional"] = {}
    for s in PROP_SCALES:
        r = s * base_pay - 1.0
        res["proportional"][f"{s:.2f}x"] = {"roi_pct": round(100 * float(np.mean(r)), 2),
                                            "ci95_pct": [round(100 * v, 2) for v in cluster_ci(r, cls, rng)]}
    if k_pairs > 0:
        res["per_pair"] = {}
        for h in PAIR_H:
            s = h ** k_pairs
            r = s * base_pay - 1.0
            res["per_pair"][f"h={h:.2f}"] = {"scale": round(s, 4), "roi_pct": round(100 * float(np.mean(r)), 2),
                                             "ci95_pct": [round(100 * v, 2) for v in cluster_ci(r, cls, rng)]}
    return res


def part2():
    rng = np.random.default_rng(SEED)
    panels = {"CFB_FBS_vs_FBS": cfb_panel(), "NFL": nfl_panel()}
    out = {}
    for pname, panel in panels.items():
        out[pname] = {k: v for k, v in panel.items() if k != "regimes"}
        out[pname]["regimes"] = {}
        for rname, reg in panel["regimes"].items():
            rr = {"taus": {k: round(v, 3) for k, v in reg["taus"].items()}}
            # marginal OOS leg hit rates
            rr["marginal_hit_pct"] = {k: round(100 * float(np.nanmean(v)), 2) for k, v in reg["H"].items()}
            for tname, spec in TOPOLOGIES.items():
                hits, cls, seas = build_topology(reg["H"], reg["cluster"], reg["season"], spec)
                for pay_name in spec["pay"]:
                    rr[f"{tname}|{pay_name}"] = evaluate(hits, cls, seas, pay_name, spec["k_pairs"], rng)
            out[pname]["regimes"][rname] = rr
    return out


def main():
    t0 = time.time()
    p1 = part1()
    print("part1 probes:", p1["probes"], flush=True)
    p2 = part2()
    summary = {"generated_utc": datetime.now(timezone.utc).isoformat(), "elapsed_s": round(time.time() - t0, 1),
               "part1": p1, "part2": p2}
    with gzip.open(OUT_DIR / "spl152_results.json.gz", "wt") as f:
        json.dump(summary, f, indent=1, default=str)
    print(f"saved results in {time.time() - t0:.1f}s")
    for pname in p2:
        for rname, rr in p2[pname]["regimes"].items():
            print(f"\n=== {pname} {rname} taus={rr['taus']}")
            for key, m in rr.items():
                if not isinstance(m, dict) or "n_slips" not in m:
                    continue
                print(f"{key:55s} n={m['n_slips']:5d} hit={m['leg_hit_pct']:5.2f} roi={m['base_roi_pct']:+7.2f} {m['base_ci95_pct']} "
                      f"beTop={m['breakeven_top_rung']:6.2f} beScale={m['breakeven_proportional_scale']:.3f} beH={m['breakeven_per_pair_h']} "
                      f"dist={list(m['hit_dist'].values())}")


if __name__ == "__main__":
    main()
