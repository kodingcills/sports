#!/usr/bin/env python3
"""
Two-part $0 offline/live-board falsification:
  Part 1: Live NHL-B3 Board Eligibility Audit (Dec 28, 2026 7-game NHL slate)
          using data/spl147/ snapshots + optional fresh PrizePicks/Underdog fetch
          + official NHL API schedule & club-stats roster/PPG reconciliation.
  Part 2: Multi-Season MLB Batting-Order DFS Pick'em Correlation Stacks Falsification
          (5 full regular seasons 2022-2026 via official free MLB Stats API;
          IS 2022-2023, OOS 2024-2026; exact 4-regime calibration matching a99d2bc).

$0 live capital, $0 paid APIs, $0 BigQuery. Writes compact cache (<5 MB) to data/spl150/.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy import stats

DATA_DIR = Path("data/spl150")
SPL147_DIR = Path("data/spl147")
SEED = 20261228
N_BOOT = 2000

PAYOUTS = {
    "PP_6_Flex": {6: 25.0, 5: 2.0, 4: 0.4},
    "PP_5_Flex": {5: 10.0, 4: 2.0, 3: 0.4},
    "UD_5_Ins":  {5: 10.0, 4: 2.5},
}


# ---------------------------------------------------------------------------
# Name normalization & devigging helpers (matching 41b3655)
# ---------------------------------------------------------------------------
def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def american_to_prob(odds: float) -> float:
    if odds < 0:
        return (-odds) / (-odds + 100.0)
    return 100.0 / (odds + 100.0)


def devig_two_way(over_odds: float, under_odds: float) -> Dict[str, float]:
    p1 = american_to_prob(over_odds)
    p2 = american_to_prob(under_odds)
    s = p1 + p2
    # Multiplicative
    p_mult = p1 / s
    # Power: p1^k + p2^k = 1
    lo, hi = 0.01, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (p1 ** mid) + (p2 ** mid) > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    p_pow = p1 ** k
    # Shin (exact two-way closed form)
    # z solves sqrt(z^2 + 4*(1-z)*p1^2/s) + sqrt(z^2 + 4*(1-z)*p2^2/s) = 2
    zlo, zhi = 0.0, 0.999
    for _ in range(60):
        zm = 0.5 * (zlo + zhi)
        v1 = (math.sqrt(zm * zm + 4.0 * (1.0 - zm) * p1 * p1 / s) - zm) / (2.0 * (1.0 - zm))
        v2 = (math.sqrt(zm * zm + 4.0 * (1.0 - zm) * p2 * p2 / s) - zm) / (2.0 * (1.0 - zm))
        if v1 + v2 > 1.0:
            zlo = zm
        else:
            zhi = zm
    z = 0.5 * (zlo + zhi)
    p_shin = (math.sqrt(z * z + 4.0 * (1.0 - z) * p1 * p1 / s) - z) / (2.0 * (1.0 - z))
    return {
        "hold": round(s - 1.0, 4),
        "p_mult": round(p_mult, 4),
        "p_pow": round(p_pow, 4),
        "p_shin": round(p_shin, 4),
        "p_min": round(min(p_mult, p_pow, p_shin), 4),
    }


# ---------------------------------------------------------------------------
# PART 1: Live NHL-B3 Board Eligibility Audit
# ---------------------------------------------------------------------------
def fetch_nhl_slate_rosters(slate_date: str = "2026-12-28") -> Tuple[List[Tuple[str, str]], Dict[str, dict], Dict[str, List[dict]]]:
    """Fetch official NHL schedule and club-stats for all teams on slate_date."""
    r = requests.get(f"https://api-web.nhle.com/v1/schedule/{slate_date}", timeout=15)
    r.raise_for_status()
    gw = r.json().get("gameWeek", [])
    day = [d for d in gw if d.get("date") == slate_date]
    games = day[0]["games"] if day else []
    matchups: List[Tuple[str, str]] = []
    teams: List[str] = []
    for g in games:
        a = g["awayTeam"]["abbrev"]
        h = g["homeTeam"]["abbrev"]
        matchups.append((a, h))
        teams.extend([a, h])

    player_map: Dict[str, dict] = {}
    team_skaters: Dict[str, List[dict]] = {}
    for tm in teams:
        rc = requests.get(f"https://api-web.nhle.com/v1/club-stats/{tm}/now", timeout=15)
        rc.raise_for_status()
        sks = rc.json().get("skaters", [])
        rows = []
        for s in sks:
            fn = s.get("firstName", {}).get("default", "")
            ln = s.get("lastName", {}).get("default", "")
            full = f"{fn} {ln}".strip()
            gp = int(s.get("gamesPlayed", 0) or 0)
            pts = int(s.get("points", 0) or 0)
            pos_raw = str(s.get("positionCode", ""))
            pos_grp = "C" if pos_raw == "C" else ("D" if pos_raw == "D" else "W")
            info = {
                "name": full,
                "norm": norm_name(full),
                "team": tm,
                "pos_raw": pos_raw,
                "pos_grp": pos_grp,
                "gp": gp,
                "pts": pts,
                "ppg": round(pts / gp, 3) if gp > 0 else 0.0,
                "goals": int(s.get("goals", 0) or 0),
                "assists": int(s.get("assists", 0) or 0),
                "shots": int(s.get("shots", 0) or 0),
            }
            rows.append(info)
            player_map[info["norm"]] = info
        rows.sort(key=lambda x: (x["ppg"], x["pts"]), reverse=True)
        team_skaters[tm] = rows
    return matchups, player_map, team_skaters


def try_fresh_dfs_fetch() -> Dict[str, Any]:
    """One polite fresh public check of Underdog & PrizePicks NHL boards."""
    out: Dict[str, Any] = {"ts_utc": datetime.now(timezone.utc).isoformat()}
    # Underdog
    try:
        ru = requests.get(
            "https://api.underdogfantasy.com/beta/v5/over_under_lines",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        out["underdog_status"] = ru.status_code
        if ru.ok:
            ud = ru.json()
            apps = {a["id"]: a for a in ud.get("appearances", [])}
            pls = {p["id"]: p for p in ud.get("players", [])}
            nhl_lines = []
            for ln in ud.get("over_under_lines", []):
                ou = ln.get("over_under", {})
                as_obj = ou.get("appearance_stat", {})
                app = apps.get(as_obj.get("appearance_id"), {})
                pl = pls.get(app.get("player_id"), {})
                if pl.get("sport_id") != "NHL":
                    continue
                stat = str(as_obj.get("stat", "")).lower()
                opts = ln.get("options", [])
                mults = {o.get("choice"): float(o.get("payout_multiplier", 1.0) or 1.0) for o in opts}
                om = mults.get("higher", 1.0)
                um = mults.get("lower", 1.0)
                tier = "standard" if (abs(om - 1.0) < 1e-6 and abs(um - 1.0) < 1e-6 and len(opts) >= 2) else "variable_mult"
                nhl_lines.append({
                    "player": norm_name(f"{pl.get('first_name','')} {pl.get('last_name','')}"),
                    "player_raw": f"{pl.get('first_name','')} {pl.get('last_name','')}".strip(),
                    "stat": stat,
                    "line": float(ln.get("stat_value", 0) or 0),
                    "tier": tier,
                    "over_mult": om,
                    "under_mult": um,
                })
            out["underdog_nhl_total"] = len(nhl_lines)
            out["underdog_nhl_pts_by_tier"] = dict(Counter(
                (x["line"], x["tier"]) for x in nhl_lines if x["stat"] == "points"
            ))
            out["underdog_nhl_pts_standard"] = [
                x for x in nhl_lines if x["stat"] == "points" and x["tier"] == "standard"
            ]
    except Exception as e:
        out["underdog_error"] = str(e)

    # PrizePicks (single polite request)
    try:
        rp = requests.get(
            "https://partner-api.prizepicks.com/projections",
            params={"league_id": 8, "per_page": 1000, "single_stat": "true"},
            headers={
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
                "Accept": "application/json",
            },
            timeout=15,
        )
        out["prizepicks_status"] = rp.status_code
        if rp.ok:
            pp = rp.json()
            inc_players = {x["id"]: x["attributes"] for x in pp.get("included", []) if x.get("type") == "new_player"}
            nhl_pp = []
            for item in pp.get("data", []):
                attr = item.get("attributes", {})
                pid = item.get("relationships", {}).get("new_player", {}).get("data", {}).get("id")
                pl = inc_players.get(pid, {})
                st = str(attr.get("stat_type", "")).lower()
                tier = str(attr.get("odds_type", "standard") or "standard").lower()
                nhl_pp.append({
                    "player": norm_name(pl.get("display_name", "")),
                    "player_raw": pl.get("display_name", ""),
                    "team": pl.get("team", ""),
                    "stat": st,
                    "line": float(attr.get("line_score", 0) or 0),
                    "tier": tier,
                })
            out["prizepicks_nhl_total"] = len(nhl_pp)
            out["prizepicks_nhl_pts_by_tier"] = {
                f"{k[0]}_{k[1]}": v for k, v in Counter(
                    (x["line"], x["tier"]) for x in nhl_pp if x["stat"] == "points"
                ).items()
            }
            out["prizepicks_nhl_pts_standard"] = [
                x for x in nhl_pp if x["stat"] == "points" and x["tier"] == "standard"
            ]
    except Exception as e:
        out["prizepicks_error"] = str(e)
    return out


def run_part1_nhl_board_audit() -> dict:
    print("\n=== PART 1: Live NHL-B3 Board Eligibility Audit ===", flush=True)
    matchups, player_map, team_skaters = fetch_nhl_slate_rosters("2026-12-28")
    slate_teams = [t for pair in matchups for t in pair]
    print(f"NHL 2026-12-28 slate: {len(matchups)} games, {len(slate_teams)} teams: {matchups}", flush=True)

    # Load all 3 snapshots from data/spl147/ (use T2 as primary, check stability across T0/T1/T2)
    snaps = []
    for idx in (0, 1, 2):
        p = SPL147_DIR / f"snapshot_{idx}.json.gz"
        with gzip.open(p, "rt") as f:
            snaps.append(json.load(f))

    snap_stability = []
    for s in snaps:
        nd = [x for x in s["dfs_props"] if x["sport"] == "NHL"]
        pp_std = sum(1 for x in nd if x["venue"] == "prizepicks" and x["stat"] == "points" and x["tier"] == "standard")
        ud_std = sum(1 for x in nd if x["venue"] == "underdog" and x["stat"] == "points" and x["tier"] == "standard")
        snap_stability.append({
            "snap_idx": s["snap_idx"],
            "ts_utc": s["ts_utc"],
            "pp_pts_total": sum(1 for x in nd if x["venue"] == "prizepicks" and x["stat"] == "points"),
            "pp_pts_std": pp_std,
            "ud_pts_total": sum(1 for x in nd if x["venue"] == "underdog" and x["stat"] == "points"),
            "ud_pts_std": ud_std,
        })

    # Primary audit on T2 (10:12 AM ET)
    t2 = snaps[2]
    nhl_dfs = [x for x in t2["dfs_props"] if x["sport"] == "NHL"]
    nhl_bk = [x for x in t2["book_props"] if x["sport"] == "NHL"]

    # Build sportsbook devigged lookup: (player_norm, stat, line) -> {book: devig_dict}
    bk_lookup: Dict[Tuple[str, str, float], Dict[str, dict]] = defaultdict(dict)
    for b in nhl_bk:
        key = (norm_name(b["player_raw"]), b["stat"], float(b["line"]))
        dv = devig_two_way(float(b["over_odds"]), float(b["under_odds"]))
        bk_lookup[key][b["book"]] = {
            "over_odds": b["over_odds"],
            "under_odds": b["under_odds"],
            **dv,
        }

    # 1. Global counts by (venue, stat, tier) and (venue, stat, line, tier)
    stat_tier_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    pts_line_tier: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for x in nhl_dfs:
        k = f"{x['venue']}__{x['stat']}"
        stat_tier_counts[k][x["tier"]] += 1
        if x["stat"] == "points":
            pts_line_tier[x["venue"]][f"{x['line']}__{x['tier']}"] += 1

    # Helper to match player to team
    def lookup_player(p_norm: str) -> Optional[dict]:
        if p_norm in player_map:
            return player_map[p_norm]
        # Fallback: last-name + first-initial match within slate teams
        parts = p_norm.split()
        if len(parts) >= 2:
            ln = parts[-1]
            fi = parts[0][0]
            cands = [v for k, v in player_map.items() if k.endswith(" " + ln) and k[0] == fi]
            if len(cands) == 1:
                return cands[0]
        return None

    # Index all NHL DFS Points props by (venue, player_norm)
    dfs_pts_by_vp: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for x in nhl_dfs:
        if x["stat"] == "points":
            dfs_pts_by_vp[(x["venue"], norm_name(x["player_raw"]))].append(x)

    # 2. Per-team audit across all 14 teams
    per_team_rows = []
    all_std_legs = []
    unmatched_std = []

    for tm in slate_teams:
        sks = team_skaters[tm]
        # Identify true NHL-B3 C1, W1, D1 (highest season PPG with GP >= 5, fallback any GP)
        def top_role(grp: str) -> Optional[dict]:
            cands = [s for s in sks if s["pos_grp"] == grp and s["gp"] >= 5]
            if not cands:
                cands = [s for s in sks if s["pos_grp"] == grp]
            return cands[0] if cands else None

        c1, w1, d1 = top_role("C"), top_role("W"), top_role("D")
        trio_audit = {}
        for role_lbl, pl in [("C1", c1), ("W1", w1), ("D1", d1)]:
            if pl is None:
                trio_audit[role_lbl] = None
                continue
            pp_props = dfs_pts_by_vp.get(("prizepicks", pl["norm"]), [])
            ud_props = dfs_pts_by_vp.get(("underdog", pl["norm"]), [])
            pin_05 = bk_lookup.get((pl["norm"], "points", 0.5), {}).get("pinnacle")
            pin_15 = bk_lookup.get((pl["norm"], "points", 1.5), {}).get("pinnacle")
            trio_audit[role_lbl] = {
                "name": pl["name"],
                "pos": pl["pos_raw"],
                "ppg": pl["ppg"],
                "pp_tiers": [(p["line"], p["tier"]) for p in sorted(pp_props, key=lambda z: z["line"])],
                "ud_tiers": [(p["line"], p["tier"], p["over_mult"], p["under_mult"]) for p in sorted(ud_props, key=lambda z: z["line"])],
                "pin_05_p_shin": pin_05["p_shin"] if pin_05 else None,
                "pin_15_p_shin": pin_15["p_shin"] if pin_15 else None,
            }

        # Collect ALL standard 1.0x Points legs on this team for PrizePicks & Underdog
        tm_norms = {s["norm"]: s for s in sks}
        pp_std_tm = []
        ud_std_tm = []
        for x in nhl_dfs:
            if x["stat"] != "points" or x["tier"] != "standard":
                continue
            pn = norm_name(x["player_raw"])
            info = tm_norms.get(pn)
            if info is None:
                # check fuzzy
                m = lookup_player(pn)
                if m is not None and m["team"] == tm:
                    info = m
            if info is None:
                continue
            pin = bk_lookup.get((pn, "points", float(x["line"])), {}).get("pinnacle")
            rec = {
                "venue": x["venue"],
                "team": tm,
                "player": x["player_raw"],
                "pos_raw": info["pos_raw"],
                "pos_grp": info["pos_grp"],
                "ppg": info["ppg"],
                "line": float(x["line"]),
                "pin_over": pin["over_odds"] if pin else None,
                "pin_under": pin["under_odds"] if pin else None,
                "pin_p_mult": pin["p_mult"] if pin else None,
                "pin_p_pow": pin["p_pow"] if pin else None,
                "pin_p_shin": pin["p_shin"] if pin else None,
            }
            if x["venue"] == "prizepicks":
                pp_std_tm.append(rec)
            else:
                ud_std_tm.append(rec)
            all_std_legs.append(rec)

        pp_pos = Counter(r["pos_grp"] for r in pp_std_tm)
        ud_pos = Counter(r["pos_grp"] for r in ud_std_tm)
        per_team_rows.append({
            "team": tm,
            "trio": trio_audit,
            "pp_std_pts_n": len(pp_std_tm),
            "pp_std_pos": dict(pp_pos),
            "pp_has_3_any": len(pp_std_tm) >= 3,
            "pp_has_CWD": (pp_pos["C"] >= 1 and pp_pos["W"] >= 1 and pp_pos["D"] >= 1),
            "pp_std_players": pp_std_tm,
            "ud_std_pts_n": len(ud_std_tm),
            "ud_std_pos": dict(ud_pos),
            "ud_has_3_any": len(ud_std_tm) >= 3,
            "ud_has_CWD": (ud_pos["C"] >= 1 and ud_pos["W"] >= 1 and ud_pos["D"] >= 1),
            "ud_std_players": ud_std_tm,
        })

    # Check if any standard points leg didn't match a slate team (e.g. callup/junior/injured)
    matched_keys = {(r["venue"], norm_name(r["player"])) for r in all_std_legs}
    for x in nhl_dfs:
        if x["stat"] == "points" and x["tier"] == "standard":
            if (x["venue"], norm_name(x["player_raw"])) not in matched_keys:
                unmatched_std.append({"venue": x["venue"], "player": x["player_raw"], "line": x["line"]})

    # Also check one polite fresh pull
    fresh = try_fresh_dfs_fetch()

    # Summary stats
    pp_teams_3any = sum(1 for r in per_team_rows if r["pp_has_3_any"])
    pp_teams_cwd = sum(1 for r in per_team_rows if r["pp_has_CWD"])
    ud_teams_3any = sum(1 for r in per_team_rows if r["ud_has_3_any"])
    ud_teams_cwd = sum(1 for r in per_team_rows if r["ud_has_CWD"])

    # Count how many of the 42 true C1/W1/D1 stars (14 teams x 3 roles) are standard 1.0x vs goblin/demon/variable
    star_tier_pp = Counter()
    star_tier_ud = Counter()
    for r in per_team_rows:
        for role in ("C1", "W1", "D1"):
            tr = r["trio"].get(role)
            if not tr:
                continue
            pp_t = tr["pp_tiers"]
            if any(t == "standard" for _, t in pp_t):
                star_tier_pp["standard_0.5"] += 1
            elif any(l == 0.5 and t == "goblin" for l, t in pp_t):
                star_tier_pp["goblin_0.5 (1.5=demon)"] += 1
            elif any(t == "demon" for _, t in pp_t):
                star_tier_pp["demon_only"] += 1
            else:
                star_tier_pp["not_listed"] += 1

            ud_t = tr["ud_tiers"]
            if any(t == "standard" for _, t, _, _ in ud_t):
                star_tier_ud["standard_1.0x"] += 1
            elif ud_t:
                star_tier_ud["variable_mult_only"] += 1
            else:
                star_tier_ud["not_listed"] += 1

    print(f"PrizePicks teams with >=3 std Points legs: {pp_teams_3any}/14 (C+W+D: {pp_teams_cwd}/14)", flush=True)
    print(f"Underdog   teams with >=3 std Points legs: {ud_teams_3any}/14 (C+W+D: {ud_teams_cwd}/14)", flush=True)
    print(f"True C1/W1/D1 (42 stars) PP status: {dict(star_tier_pp)}", flush=True)
    print(f"True C1/W1/D1 (42 stars) UD status: {dict(star_tier_ud)}", flush=True)
    print(f"Unmatched standard points legs: {len(unmatched_std)} -> {unmatched_std}", flush=True)
    print(f"Fresh fetch status: PP={fresh.get('prizepicks_status')}, UD={fresh.get('underdog_status')} (UD std pts={len(fresh.get('underdog_nhl_pts_standard', []))})", flush=True)

    return {
        "slate_date": "2026-12-28",
        "matchups": [f"{a}@{h}" for a, h in matchups],
        "snap_stability": snap_stability,
        "stat_tier_counts": {k: dict(v) for k, v in sorted(stat_tier_counts.items())},
        "pts_line_tier": {k: dict(v) for k, v in sorted(pts_line_tier.items())},
        "star_trio_42_pp": dict(star_tier_pp),
        "star_trio_42_ud": dict(star_tier_ud),
        "pp_teams_3any": pp_teams_3any,
        "pp_teams_cwd": pp_teams_cwd,
        "ud_teams_3any": ud_teams_3any,
        "ud_teams_cwd": ud_teams_cwd,
        "unmatched_std": unmatched_std,
        "per_team": per_team_rows,
        "fresh_check": fresh,
    }


# ---------------------------------------------------------------------------
# PART 2: Multi-Season MLB Batting-Order DFS Correlation Stacks Falsification
# ---------------------------------------------------------------------------
MLB_BOX_PATH = DATA_DIR / "mlb_box.parquet"
MLB_FIELDS = (
    "teams,home,away,team,id,abbreviation,battingOrder,players,person,fullName,"
    "stats,batting,hits,runs,rbi,totalBases,strikeOuts,plateAppearances,atBats,homeRuns,baseOnBalls"
)


def pull_mlb_boxscores(seasons: List[int] = [2022, 2023, 2024, 2025, 2026]) -> pd.DataFrame:
    if MLB_BOX_PATH.exists():
        df = pd.read_parquet(MLB_BOX_PATH)
        print(f"Loaded cached {MLB_BOX_PATH}: {len(df)} rows, {df['game_pk'].nunique()} games", flush=True)
        return df

    print(f"\n=== Pulling MLB 2022-2026 regular-season box scores ===", flush=True)
    game_meta: List[Tuple[int, int, str]] = []  # (game_pk, season, official_date)
    for yr in seasons:
        r = requests.get(
            "https://statsapi.mlb.com/api/v1/schedule",
            params={
                "sportId": 1,
                "season": yr,
                "gameType": "R",
                "fields": "dates,date,games,gamePk,status,codedGameState",
            },
            timeout=30,
        )
        r.raise_for_status()
        seen = set()
        for dt in r.json().get("dates", []):
            gd = dt["date"]
            for g in dt.get("games", []):
                if g.get("status", {}).get("codedGameState") == "F":
                    pk = int(g["gamePk"])
                    if pk not in seen:
                        seen.add(pk)
                        game_meta.append((pk, yr, gd))
        print(f"  Season {yr}: {len(seen)} final games queued", flush=True)

    sess = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
    sess.mount("https://", adapter)

    def fetch_one(item: Tuple[int, int, str]) -> List[dict]:
        pk, yr, gd = item
        for attempt in range(3):
            try:
                resp = sess.get(
                    f"https://statsapi.mlb.com/api/v1/game/{pk}/boxscore",
                    params={"fields": MLB_FIELDS},
                    timeout=15,
                )
                if resp.status_code != 200:
                    time.sleep(0.2 * (attempt + 1))
                    continue
                bx = resp.json()
                teams = bx.get("teams", {})
                hm = teams.get("home", {})
                aw = teams.get("away", {})
                hm_ab = str(hm.get("team", {}).get("abbreviation", ""))
                aw_ab = str(aw.get("team", {}).get("abbreviation", ""))
                out_rows = []
                for side_lbl, side_obj, opp_ab, is_home in [
                    ("home", hm, aw_ab, 1),
                    ("away", aw, hm_ab, 0),
                ]:
                    tm_ab = str(side_obj.get("team", {}).get("abbreviation", ""))
                    players = side_obj.get("players", {})
                    # Extract true pre-game starting lineup slots 1..9 directly from players
                    # (battingOrder == "100", "200", ..., "900"), avoiding end-of-game pinch-hitter bias
                    starters = {}
                    for p in players.values():
                        bo_str = str(p.get("battingOrder", ""))
                        if len(bo_str) == 3 and bo_str.endswith("00") and bo_str[0] in "123456789":
                            starters[int(bo_str[0])] = p
                    if len(starters) < 9:
                        continue
                    for slot_idx in range(1, 10):
                        p = starters[slot_idx]
                        pid = p.get("person", {}).get("id")
                        if pid is None:
                            continue
                        st = p.get("stats", {}).get("batting", {})
                        pa = int(st.get("plateAppearances", 0) or 0)
                        if pa <= 0:
                            continue
                        h = int(st.get("hits", 0) or 0)
                        runs = int(st.get("runs", 0) or 0)
                        rbi = int(st.get("rbi", 0) or 0)
                        tb = int(st.get("totalBases", 0) or 0)
                        so = int(st.get("strikeOuts", 0) or 0)
                        ab = int(st.get("atBats", 0) or 0)
                        hr = int(st.get("homeRuns", 0) or 0)
                        bb = int(st.get("baseOnBalls", 0) or 0)
                        out_rows.append({
                            "game_pk": pk,
                            "season": yr,
                            "gd": gd,
                            "team": tm_ab,
                            "opp": opp_ab,
                            "is_home": is_home,
                            "slot": slot_idx,
                            "player_id": int(pid),
                            "H": h,
                            "R": runs,
                            "RBI": rbi,
                            "TB": tb,
                            "HRR": h + runs + rbi,
                            "SO": so,
                            "PA": pa,
                            "AB": ab,
                            "HR": hr,
                            "BB": bb,
                        })
                return out_rows
            except Exception:
                time.sleep(0.3 * (attempt + 1))
        return []

    t0 = time.time()
    all_rows: List[dict] = []
    batch_size = 500
    with ThreadPoolExecutor(max_workers=20) as ex:
        for i in range(0, len(game_meta), batch_size):
            chunk = game_meta[i : i + batch_size]
            res = list(ex.map(fetch_one, chunk))
            for rlist in res:
                all_rows.extend(rlist)
            done = min(i + batch_size, len(game_meta))
            if done % 2000 == 0 or done == len(game_meta):
                elapsed = time.time() - t0
                print(f"  Fetched {done}/{len(game_meta)} games ({done/elapsed:.1f} g/s, rows={len(all_rows)})", flush=True)

    df = pd.DataFrame(all_rows)
    # Compact dtypes to keep parquet tiny (< 3 MB)
    for c in ("game_pk", "player_id"):
        df[c] = df[c].astype(np.int32)
    df["season"] = df["season"].astype(np.int16)
    for c in ("is_home", "slot", "H", "R", "RBI", "TB", "HRR", "SO", "PA", "AB", "HR", "BB"):
        df[c] = df[c].astype(np.int8)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(MLB_BOX_PATH, index=False, compression="zstd")
    sz_mb = MLB_BOX_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved {MLB_BOX_PATH}: {len(df)} rows, {df['game_pk'].nunique()} games, {sz_mb:.2f} MB", flush=True)
    return df


# ---------------------------------------------------------------------------
# Payout, bootstrap & 4-regime calibration (EXACT match to a99d2bc)
# ---------------------------------------------------------------------------
def eval_payout(hits: np.ndarray, table: Dict[int, float]) -> np.ndarray:
    out = np.zeros(len(hits), dtype=np.float64)
    for k, mult in table.items():
        out[hits == k] = mult
    return out


def eval_payout_top_haircut(hits: np.ndarray, table: Dict[int, float], factor: float) -> np.ndarray:
    top_k = max(table.keys())
    adj = {k: (v * factor if k == top_k else v) for k, v in table.items()}
    return eval_payout(hits, adj)


def indep_roi(p: float, n_legs: int, table: Dict[int, float]) -> float:
    ev = 0.0
    for k, mult in table.items():
        ev += math.comb(n_legs, k) * (p ** k) * ((1.0 - p) ** (n_legs - k)) * mult
    return ev - 1.0


def breakeven_metrics(hits: np.ndarray, table: Dict[int, float]) -> Tuple[float, float]:
    top_k = max(table.keys())
    p_top = float(np.mean(hits == top_k))
    lower_ev = sum(float(np.mean(hits == k)) * v for k, v in table.items() if k != top_k)
    full_ev = float(np.mean(eval_payout(hits, table)))
    be_top = (1.0 - lower_ev) / p_top if p_top > 0 else float("inf")
    be_scale = (1.0 / full_ev) if full_ev > 0 else float("inf")
    return be_top, be_scale


def date_cluster_boot_ci(dates: np.ndarray, vals: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> Tuple[float, float, float]:
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    uniq, inv = np.unique(dates, return_inverse=True)
    n_cl = len(uniq)
    sums = np.bincount(inv, weights=vals, minlength=n_cl)
    cnts = np.bincount(inv, minlength=n_cl).astype(np.float64)
    mean = float(sums.sum() / cnts.sum())
    if n_cl < 2:
        return mean, float("nan"), float("nan")
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boot_means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def date_cluster_diff_ci(
    dates_a: np.ndarray, vals_a: np.ndarray,
    dates_b: np.ndarray, vals_b: np.ndarray,
    rng: np.random.Generator, n_boot: int = N_BOOT,
) -> Tuple[float, float, float]:
    all_dates = np.union1d(dates_a, dates_b)
    n_cl = len(all_dates)
    if n_cl < 2:
        return float("nan"), float("nan"), float("nan")
    idx_a = np.searchsorted(all_dates, dates_a)
    idx_b = np.searchsorted(all_dates, dates_b)
    sum_a = np.bincount(idx_a, weights=vals_a, minlength=n_cl)
    cnt_a = np.bincount(idx_a, minlength=n_cl).astype(np.float64)
    sum_b = np.bincount(idx_b, weights=vals_b, minlength=n_cl)
    cnt_b = np.bincount(idx_b, minlength=n_cl).astype(np.float64)
    diff_pt = float(sum_a.sum() / cnt_a.sum() - sum_b.sum() / cnt_b.sum())
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    ma = sum_a[idx].sum(axis=1) / np.maximum(cnt_a[idx].sum(axis=1), 1.0)
    mb = sum_b[idx].sum(axis=1) / np.maximum(cnt_b[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(ma - mb, [2.5, 97.5])
    return diff_pt, float(lo), float(hi)


def add_causal_rolling(df: pd.DataFrame, stat_cols: List[str], window: int = 15, min_prior: int = 5) -> pd.DataFrame:
    df = df.sort_values(["player_id", "gd", "game_pk"]).reset_index(drop=True)
    g = df.groupby("player_id", sort=False)
    df["prior_n"] = g.cumcount()
    for c in stat_cols:
        s = g[c].shift(1)
        df[f"{c}_rmean"] = s.groupby(df["player_id"], sort=False).rolling(window, min_periods=min_prior).mean().reset_index(level=0, drop=True)
        df[f"{c}_rmed"] = s.groupby(df["player_id"], sort=False).rolling(window, min_periods=min_prior).median().reset_index(level=0, drop=True)
    return df


def calibrate_leg_regimes(
    df: pd.DataFrame,
    is_mask: np.ndarray,
    oos_mask: np.ndarray,
    actual_col: str,
    rmean_col: str,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """
    4-regime calibration matching a99d2bc:
      - exact_50: IS-calibrated exact 50.0% marginal quantile + boundary tie-breaker
      - exact_485: IS-calibrated exact 48.5% marginal quantile + boundary tie-breaker
      - cal_disc_50: IS-calibrated discrete .5 line (IS hit rate <= 50.0%)
      - oos_exact_50: zero-drift exact-OOS 50.0% sensitivity (isolates pure correlation)
    """
    act = df[actual_col].to_numpy(dtype=np.float64)
    rm = df[rmean_col].to_numpy(dtype=np.float64)
    valid = np.isfinite(act) & np.isfinite(rm)
    is_v = is_mask & valid
    oos_v = oos_mask & valid

    # Discrete .5 line calibrated on IS only
    best_delta = 0.0
    best_hr = -1.0
    for delta in np.linspace(-2.5, 2.5, 201):
        lc = np.maximum(np.floor(rm + delta) + 0.5, 0.5)
        hr = float(np.mean(act[is_v] > lc[is_v]))
        if hr <= 0.5005 and hr > best_hr:
            best_hr = hr
            best_delta = float(delta)
    if best_hr < 0:
        hrs = []
        for delta in np.linspace(-3.0, 3.0, 241):
            lc = np.maximum(np.floor(rm + delta) + 0.5, 0.5)
            hrs.append((float(np.mean(act[is_v] > lc[is_v])), float(delta)))
        best_delta = min(hrs, key=lambda x: x[0])[1]
    cal_line = np.maximum(np.floor(rm + best_delta) + 0.5, 0.5)
    hit_disc = np.where(valid, (act > cal_line).astype(np.float64), np.nan)

    resid = act - rm
    u_tie = rng.random(len(df))

    def exact_target(fit_mask: np.ndarray, target_p: float) -> np.ndarray:
        r_fit = resid[fit_mask]
        q = float(np.quantile(r_fit, 1.0 - target_p))
        gt = float(np.mean(r_fit > q))
        eq = float(np.mean(r_fit == q))
        p_tie = float(np.clip((target_p - gt) / eq if eq > 1e-12 else 0.0, 0.0, 1.0))
        h = (resid > q) | ((resid == q) & (u_tie < p_tie))
        return np.where(valid, h.astype(np.float64), np.nan)

    return {
        "exact_50": exact_target(is_v, 0.500),
        "exact_485": exact_target(is_v, 0.485),
        "cal_disc_50": hit_disc,
        "oos_exact_50": exact_target(oos_v, 0.500),
    }


def build_mlb_panel(box: pd.DataFrame) -> pd.DataFrame:
    stat_cols = ["HRR", "TB", "R", "H"]
    df = add_causal_rolling(box.copy(), stat_cols, window=15, min_prior=5)
    # Keep slots 1..4 with >= 5 prior starts
    top4 = df[(df["slot"].isin([1, 2, 3, 4])) & (df["prior_n"] >= 5)].copy()
    # Pivot slots 1..4 per (game_pk, team)
    # Fast vectorized pivot
    piv_cols = ["player_id", "HRR", "TB", "R", "H", "HRR_rmean", "TB_rmean", "R_rmean", "H_rmean"]
    meta = top4.drop_duplicates(["game_pk", "team"])[["game_pk", "season", "gd", "team", "opp", "is_home"]].copy()

    merged = meta
    for s in (1, 2, 3, 4):
        sub = top4[top4["slot"] == s][["game_pk", "team"] + piv_cols].drop_duplicates(["game_pk", "team"])
        sub = sub.rename(columns={c: f"B{s}_{c}" for c in piv_cols})
        merged = merged.merge(sub, on=["game_pk", "team"], how="inner")

    # Verify all 4 slots are distinct players
    distinct = (
        (merged["B1_player_id"] != merged["B2_player_id"]) &
        (merged["B1_player_id"] != merged["B3_player_id"]) &
        (merged["B1_player_id"] != merged["B4_player_id"]) &
        (merged["B2_player_id"] != merged["B3_player_id"]) &
        (merged["B2_player_id"] != merged["B4_player_id"]) &
        (merged["B3_player_id"] != merged["B4_player_id"])
    )
    merged = merged[distinct].copy()

    # Merge opponent slots 1..4 for same-game stacks
    opp_cols = [c for c in merged.columns if c.startswith(("B1_", "B2_", "B3_", "B4_"))]
    opp_df = merged[["game_pk", "team"] + opp_cols].rename(
        columns={"team": "opp", **{c: f"o{c}" for c in opp_cols}}
    )
    tg = merged.merge(opp_df, on=["game_pk", "opp"], how="inner")
    tg = tg.rename(columns={"game_pk": "gid"}).sort_values(["gd", "gid", "is_home"]).reset_index(drop=True)
    return tg


def build_same_game_slips(df: pd.DataFrame, legs: List[str], regime: str, one_per_game: bool = False):
    sub = df[df["is_home"] == 1] if one_per_game else df
    cols = [f"{lg}__{regime}" for lg in legs]
    mat = sub[cols].to_numpy(dtype=np.float64)
    valid = np.all(np.isfinite(mat), axis=1)
    mat = mat[valid]
    dates = sub.loc[valid, "gd"].to_numpy()
    hits = mat.sum(axis=1).astype(np.int16)
    avg_p = float(mat.mean())
    p_all = float(np.mean(hits == len(legs)))
    p_prod = float(np.prod(mat.mean(axis=0)))
    lift = p_all / p_prod if p_prod > 0 else float("nan")
    return dates, hits, avg_p, lift


def build_two_game_slips(df: pd.DataFrame, legs_g1: List[str], legs_g2: List[str], regime: str):
    cols1 = [f"{lg}__{regime}" for lg in legs_g1]
    cols2 = [f"{lg}__{regime}" for lg in legs_g2]
    all_dates, all_mats = [], []
    for gd, grp in df.groupby("gd", sort=True):
        g_h = grp[grp["is_home"] == 1].sort_values("gid")
        g_a = grp[grp["is_home"] == 0].sort_values("gid")
        common = np.intersect1d(g_h["gid"].to_numpy(), g_a["gid"].to_numpy())
        if len(common) < 2:
            continue
        g_h = g_h[g_h["gid"].isin(common)].sort_values("gid")
        g_a = g_a[g_a["gid"].isin(common)].sort_values("gid")
        h1 = g_h[cols1].to_numpy(dtype=np.float64)
        h2 = g_h[cols2].to_numpy(dtype=np.float64)
        a1 = g_a[cols1].to_numpy(dtype=np.float64)
        a2 = g_a[cols2].to_numpy(dtype=np.float64)
        v = np.all(np.isfinite(h1), axis=1) & np.all(np.isfinite(h2), axis=1) & np.all(np.isfinite(a1), axis=1) & np.all(np.isfinite(a2), axis=1)
        h1, h2, a1, a2 = h1[v], h2[v], a1[v], a2[v]
        k = len(h1)
        if k < 2:
            continue
        for i in range(k):
            j = (i + 1) % k
            all_mats.append(np.concatenate([h1[i], a2[j]]))
            all_dates.append(gd)
            all_mats.append(np.concatenate([a1[i], h2[j]]))
            all_dates.append(gd)
    mat = np.array(all_mats, dtype=np.float64)
    dates = np.array(all_dates)
    hits = mat.sum(axis=1).astype(np.int16)
    avg_p = float(mat.mean())
    p_all = float(np.mean(hits == mat.shape[1]))
    p_prod = float(np.prod(mat.mean(axis=0)))
    lift = p_all / p_prod if p_prod > 0 else float("nan")
    return dates, hits, avg_p, lift


def build_cross_game_control(df: pd.DataFrame, legs: List[str], regime: str):
    cols = [f"{lg}__{regime}" for lg in legs]
    n_legs = len(legs)
    all_dates, all_mats = [], []
    for gd, grp in df.groupby("gd", sort=True):
        g_uniq = grp[grp["is_home"] == 1].sort_values("gid")
        mat = g_uniq[cols].to_numpy(dtype=np.float64)
        v = np.all(np.isfinite(mat), axis=1)
        mat = mat[v]
        G = len(mat)
        if G < n_legs:
            continue
        for i in range(G):
            all_mats.append(np.array([mat[(i + m) % G, m] for m in range(n_legs)], dtype=np.float64))
            all_dates.append(gd)
    mat = np.array(all_mats, dtype=np.float64)
    dates = np.array(all_dates)
    hits = mat.sum(axis=1).astype(np.int16)
    avg_p = float(mat.mean())
    p_all = float(np.mean(hits == n_legs))
    p_prod = float(np.prod(mat.mean(axis=0)))
    lift = p_all / p_prod if p_prod > 0 else float("nan")
    return dates, hits, avg_p, lift


def evaluate_template(
    name: str,
    dates: np.ndarray,
    hits: np.ndarray,
    n_legs: int,
    avg_p: float,
    lift: float,
    payout_key: str,
    rng: np.random.Generator,
    ctrl_dates: Optional[np.ndarray] = None,
    ctrl_hits: Optional[np.ndarray] = None,
) -> dict:
    table = PAYOUTS[payout_key]
    ret = eval_payout(hits, table) - 1.0
    roi, lo, hi = date_cluster_boot_ci(dates, ret, rng)
    ind = indep_roi(avg_p, n_legs, table)
    be_top, be_scale = breakeven_metrics(hits, table)
    haircuts = {
        f"top_{int(f*100)}pct": round(float(np.mean(eval_payout_top_haircut(hits, table, f) - 1.0)), 4)
        for f in (0.85, 0.75, 0.65, 0.55)
    }
    res = {
        "template": name,
        "payout": payout_key,
        "n_slips": int(len(hits)),
        "n_dates": int(len(np.unique(dates))),
        "avg_leg_hit": round(avg_p, 4),
        "p_all_hit": round(float(np.mean(hits == n_legs)), 5),
        "all_hit_lift": round(lift, 3),
        "roi": round(roi, 4),
        "roi_ci": [round(lo, 4), round(hi, 4)],
        "indep_roi": round(ind, 4),
        "be_top_rung": round(be_top, 2),
        "be_all_scale": round(be_scale, 3),
        "haircuts": haircuts,
    }
    if ctrl_dates is not None and ctrl_hits is not None:
        ctrl_ret = eval_payout(ctrl_hits, table) - 1.0
        c_roi, c_lo, c_hi = date_cluster_boot_ci(ctrl_dates, ctrl_ret, rng)
        d_pt, d_lo, d_hi = date_cluster_diff_ci(dates, ret, ctrl_dates, ctrl_ret, rng)
        res["ctrl_roi"] = round(c_roi, 4)
        res["ctrl_ci"] = [round(c_lo, 4), round(c_hi, 4)]
        res["diff_vs_ctrl"] = round(d_pt, 4)
        res["diff_ci"] = [round(d_lo, 4), round(d_hi, 4)]
    return res


def compute_pair_stats(df: pd.DataFrame, pairs: List[Tuple[str, str, str, str, str]], regime: str, rng: np.random.Generator) -> List[dict]:
    out = []
    for label, la, lb, ra_col, rb_col in pairs:
        a = df[f"{la}__{regime}"].to_numpy(dtype=np.float64)
        b = df[f"{lb}__{regime}"].to_numpy(dtype=np.float64)
        ra = df[ra_col].to_numpy(dtype=np.float64)
        rb = df[rb_col].to_numpy(dtype=np.float64)
        m = np.isfinite(a) & np.isfinite(b) & np.isfinite(ra) & np.isfinite(rb)
        a, b, ra, rb = a[m], b[m], ra[m], rb[m]
        dates = df.loc[m, "gd"].to_numpy()
        n = int(len(a))
        phi = float(np.corrcoef(a, b)[0, 1]) if n > 10 else float("nan")
        rho, _ = stats.spearmanr(ra, rb) if n > 10 else (float("nan"), float("nan"))
        # Date-clustered bootstrap CI for phi
        uniq, inv = np.unique(dates, return_inverse=True)
        n_cl = len(uniq)
        sa = np.bincount(inv, weights=a, minlength=n_cl)
        sb = np.bincount(inv, weights=b, minlength=n_cl)
        sab = np.bincount(inv, weights=a * b, minlength=n_cl)
        cn = np.bincount(inv, minlength=n_cl).astype(np.float64)
        idx = rng.integers(0, n_cl, size=(1000, n_cl))
        N_b = cn[idx].sum(axis=1)
        pa_b = sa[idx].sum(axis=1) / N_b
        pb_b = sb[idx].sum(axis=1) / N_b
        pab_b = sab[idx].sum(axis=1) / N_b
        den = np.sqrt(np.maximum(pa_b * (1 - pa_b) * pb_b * (1 - pb_b), 1e-12))
        phi_b = (pab_b - pa_b * pb_b) / den
        lo, hi = np.percentile(phi_b, [2.5, 97.5])
        out.append({
            "pair": label,
            "n": n,
            "phi": round(phi, 4),
            "phi_ci": [round(float(lo), 4), round(float(hi), 4)],
            "rho": round(float(rho), 4),
        })
    return out


def run_part2_mlb_falsification() -> dict:
    rng = np.random.default_rng(SEED)
    box = pull_mlb_boxscores([2022, 2023, 2024, 2025, 2026])
    tg = build_mlb_panel(box)

    is_mask = tg["season"].isin([2022, 2023]).to_numpy()
    oos_mask = tg["season"].isin([2024, 2025, 2026]).to_numpy()
    print(f"\nMLB panel: total team-games={len(tg)} (IS={is_mask.sum()}, OOS={oos_mask.sum()}), games={tg['gid'].nunique()}", flush=True)

    # Calibrate all legs (B1..B4 and oB1..oB3 across HRR, TB, R, H)
    new_cols = {}
    for prefix in ("B1", "B2", "B3", "B4", "oB1", "oB2", "oB3"):
        for st in ("HRR", "TB", "R", "H"):
            lname = f"{prefix}_{st}_O"
            act = f"{prefix}_{st}"
            rm = f"{prefix}_{st}_rmean"
            new_cols[f"{lname}_resid"] = tg[act] - tg[rm]
            regs = calibrate_leg_regimes(tg, is_mask, oos_mask, act, rm, rng)
            for rk, arr in regs.items():
                new_cols[f"{lname}__{rk}"] = arr
    tg = pd.concat([tg, pd.DataFrame(new_cols, index=tg.index)], axis=1)

    tg_is = tg[is_mask].reset_index(drop=True)
    tg_oos = tg[oos_mask].reset_index(drop=True)

    # Pairwise correlations (IS and OOS)
    pair_specs = []
    for st in ("HRR", "TB", "R", "H"):
        pair_specs.extend([
            (f"{st}: B1+B2", f"B1_{st}_O", f"B2_{st}_O", f"B1_{st}_O_resid", f"B2_{st}_O_resid"),
            (f"{st}: B1+B3", f"B1_{st}_O", f"B3_{st}_O", f"B1_{st}_O_resid", f"B3_{st}_O_resid"),
            (f"{st}: B2+B3", f"B2_{st}_O", f"B3_{st}_O", f"B2_{st}_O_resid", f"B3_{st}_O_resid"),
            (f"{st}: B3+B4", f"B3_{st}_O", f"B4_{st}_O", f"B3_{st}_O_resid", f"B4_{st}_O_resid"),
            (f"{st}: B1+B4", f"B1_{st}_O", f"B4_{st}_O", f"B1_{st}_O_resid", f"B4_{st}_O_resid"),
            (f"{st}: B1+oB1 (opp)", f"B1_{st}_O", f"oB1_{st}_O", f"B1_{st}_O_resid", f"oB1_{st}_O_resid"),
            (f"{st}: B2+oB2 (opp)", f"B2_{st}_O", f"oB2_{st}_O", f"B2_{st}_O_resid", f"oB2_{st}_O_resid"),
        ])

    pairs_is = compute_pair_stats(tg_is, pair_specs, "exact_50", rng)
    pairs_oos = compute_pair_stats(tg_oos, pair_specs, "exact_50", rng)

    # Evaluate templates across all 4 regimes on OOS (plus IS summary for exact_50)
    regimes = ["exact_50", "exact_485", "cal_disc_50", "oos_exact_50"]
    oos_results: Dict[str, List[dict]] = {}

    for reg in regimes:
        rows = []
        # Cross-game controls for each stat & leg count
        ctrls = {}
        for st in ("HRR", "TB", "R", "H"):
            ctrls[(st, 6)] = build_cross_game_control(
                tg_oos, [f"B1_{st}_O", f"B2_{st}_O", f"B3_{st}_O", f"B1_{st}_O", f"B2_{st}_O", f"B3_{st}_O"], reg
            )
            ctrls[(st, 5)] = build_cross_game_control(
                tg_oos, [f"B1_{st}_O", f"B2_{st}_O", f"B3_{st}_O", f"B1_{st}_O", f"B2_{st}_O"], reg
            )

        # MLB-A1..A4: 2-game 3+3 6-pick Flex
        for code, st in [("MLB-A1_HRR_6p", "HRR"), ("MLB-A2_TB_6p", "TB"), ("MLB-A3_R_6p", "R"), ("MLB-A4_H_6p", "H")]:
            legs3 = [f"B1_{st}_O", f"B2_{st}_O", f"B3_{st}_O"]
            d, h, ap, lf = build_two_game_slips(tg_oos, legs3, legs3, reg)
            cd, ch, _, _ = ctrls[(st, 6)]
            rows.append(evaluate_template(code, d, h, 6, ap, lf, "PP_6_Flex", rng, cd, ch))

        # MLB-A5: 2-game 3+2 5-pick Flex (PP & UD)
        d, h, ap, lf = build_two_game_slips(tg_oos, ["B1_HRR_O", "B2_HRR_O", "B3_HRR_O"], ["B1_HRR_O", "B2_HRR_O"], reg)
        cd, ch, _, _ = ctrls[("HRR", 5)]
        rows.append(evaluate_template("MLB-A5_HRR_5p_PP", d, h, 5, ap, lf, "PP_5_Flex", rng, cd, ch))
        rows.append(evaluate_template("MLB-A5_HRR_5p_UD", d, h, 5, ap, lf, "UD_5_Ins", rng, cd, ch))

        # MLB-A6/A7: 1-game 4+2 6-pick Flex (HRR & TB)
        for code, st in [("MLB-A6_4plus2_HRR_6p", "HRR"), ("MLB-A7_4plus2_TB_6p", "TB")]:
            legs = [f"B1_{st}_O", f"B2_{st}_O", f"B3_{st}_O", f"B4_{st}_O", f"oB1_{st}_O", f"oB2_{st}_O"]
            d, h, ap, lf = build_same_game_slips(tg_oos, legs, reg, one_per_game=False)
            cd, ch, _, _ = ctrls[(st, 6)]
            rows.append(evaluate_template(code, d, h, 6, ap, lf, "PP_6_Flex", rng, cd, ch))

        # MLB-A8: 1-game 4+1 5-pick Flex (HRR)
        legs = ["B1_HRR_O", "B2_HRR_O", "B3_HRR_O", "B4_HRR_O", "oB1_HRR_O"]
        d, h, ap, lf = build_same_game_slips(tg_oos, legs, reg, one_per_game=False)
        cd, ch, _, _ = ctrls[("HRR", 5)]
        rows.append(evaluate_template("MLB-A8_4plus1_HRR_5p", d, h, 5, ap, lf, "PP_5_Flex", rng, cd, ch))

        # MLB-A9: Coors Field (COL home games) 1-game 4+2 HRR slice
        coors_oos = tg_oos[((tg_oos["team"] == "COL") & (tg_oos["is_home"] == 1)) | ((tg_oos["opp"] == "COL") & (tg_oos["is_home"] == 0))]
        legs_42 = ["B1_HRR_O", "B2_HRR_O", "B3_HRR_O", "B4_HRR_O", "oB1_HRR_O", "oB2_HRR_O"]
        d, h, ap, lf = build_same_game_slips(coors_oos, legs_42, reg, one_per_game=False)
        rows.append(evaluate_template("MLB-A9_Coors_4plus2_HRR_6p", d, h, 6, ap, lf, "PP_6_Flex", rng))

        # MLB-B1..B3: 1-game 3+3 Shootout (Home B1-3 + Away B1-3)
        for code, st in [("MLB-B1_3plus3_HRR_6p", "HRR"), ("MLB-B2_3plus3_TB_6p", "TB"), ("MLB-B3_3plus3_R_6p", "R")]:
            legs = [f"B1_{st}_O", f"B2_{st}_O", f"B3_{st}_O", f"oB1_{st}_O", f"oB2_{st}_O", f"oB3_{st}_O"]
            d, h, ap, lf = build_same_game_slips(tg_oos, legs, reg, one_per_game=True)
            cd, ch, _, _ = ctrls[(st, 6)]
            rows.append(evaluate_template(code, d, h, 6, ap, lf, "PP_6_Flex", rng, cd, ch))

        # Explicit MLB-C cross-game control row (HRR 6p)
        cd, ch, cap, clf = ctrls[("HRR", 6)]
        rows.append(evaluate_template("MLB-C_Ctrl_HRR_6p", cd, ch, 6, cap, clf, "PP_6_Flex", rng))

        oos_results[reg] = rows

    # Per-season OOS stability for top templates (exact_50 and oos_exact_50)
    season_stability = {}
    for code, builder in [
        ("MLB-A1_HRR_6p", lambda sub, r: build_two_game_slips(sub, ["B1_HRR_O","B2_HRR_O","B3_HRR_O"], ["B1_HRR_O","B2_HRR_O","B3_HRR_O"], r)),
        ("MLB-A3_R_6p",   lambda sub, r: build_two_game_slips(sub, ["B1_R_O","B2_R_O","B3_R_O"], ["B1_R_O","B2_R_O","B3_R_O"], r)),
        ("MLB-A6_4plus2_HRR_6p", lambda sub, r: build_same_game_slips(sub, ["B1_HRR_O","B2_HRR_O","B3_HRR_O","B4_HRR_O","oB1_HRR_O","oB2_HRR_O"], r, False)),
        ("MLB-B1_3plus3_HRR_6p", lambda sub, r: build_same_game_slips(sub, ["B1_HRR_O","B2_HRR_O","B3_HRR_O","oB1_HRR_O","oB2_HRR_O","oB3_HRR_O"], r, True)),
    ]:
        season_stability[code] = {}
        for yr in (2022, 2023, 2024, 2025, 2026):
            sub = tg[tg["season"] == yr].reset_index(drop=True)
            d, h, ap, lf = builder(sub, "exact_50")
            ev = evaluate_template(f"{code}_{yr}", d, h, 6, ap, lf, "PP_6_Flex", rng)
            season_stability[code][str(yr)] = {
                "n_slips": ev["n_slips"],
                "avg_p": ev["avg_leg_hit"],
                "lift": ev["all_hit_lift"],
                "roi": ev["roi"],
                "roi_ci": ev["roi_ci"],
                "be_top": ev["be_top_rung"],
            }

    return {
        "panel_summary": {
            "total_box_rows": int(len(box)),
            "total_games_raw": int(box["game_pk"].nunique()),
            "panel_team_games": int(len(tg)),
            "panel_games": int(tg["gid"].nunique()),
            "is_team_games": int(is_mask.sum()),
            "is_games": int(tg_is["gid"].nunique()),
            "oos_team_games": int(oos_mask.sum()),
            "oos_games": int(tg_oos["gid"].nunique()),
            "is_date_range": [str(tg_is["gd"].min()), str(tg_is["gd"].max())],
            "oos_date_range": [str(tg_oos["gd"].min()), str(tg_oos["gd"].max())],
            "parquet_mb": round(MLB_BOX_PATH.stat().st_size / (1024 * 1024), 2),
        },
        "pairs_is": pairs_is,
        "pairs_oos": pairs_oos,
        "oos_results": oos_results,
        "season_stability": season_stability,
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    p1 = run_part1_nhl_board_audit()
    p2 = run_part2_mlb_falsification()
    out = {"part1_nhl_board": p1, "part2_mlb_stacks": p2}
    res_path = DATA_DIR / "results.json"
    with open(res_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {res_path} ({res_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # Concise stdout summary for Part 2
    print("\n=== PART 2 OOS SUMMARY (exact_50 / exact_485 / cal_disc_50 / oos_exact_50) ===", flush=True)
    for reg in ("exact_50", "exact_485", "cal_disc_50", "oos_exact_50"):
        print(f"\n--- Regime: {reg} ---")
        for r in p2["oos_results"][reg]:
            ci = r["roi_ci"]
            diff = f" | diff={r['diff_vs_ctrl']:+.1%} [{r['diff_ci'][0]:+.1%},{r['diff_ci'][1]:+.1%}]" if "diff_vs_ctrl" in r else ""
            print(
                f"  {r['template']:27s} n={r['n_slips']:5d} p={r['avg_leg_hit']:.3f} "
                f"lift={r['all_hit_lift']:.2f}x ROI={r['roi']:+6.1%} [{ci[0]:+6.1%},{ci[1]:+6.1%}] "
                f"beTop={r['be_top_rung']:5.2f}x hc85={r['haircuts']['top_85pct']:+6.1%} "
                f"hc75={r['haircuts']['top_75pct']:+6.1%}{diff}"
            )


if __name__ == "__main__":
    main()
