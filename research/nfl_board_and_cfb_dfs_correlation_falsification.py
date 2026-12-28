#!/usr/bin/env python3
"""
Part 1: Live NFL MNF (NYG @ DET) & Active CFB Bowl Standard 1.0x DFS Board Eligibility Audit
Part 2: Multi-Season (2022-2026) CFB Passing-Game DFS Pick'em Correlation Stacks Falsification

Zero live capital, zero paid APIs, zero BigQuery.
"""

import concurrent.futures
import gzip
import io
import json
import math
import os
import re
import sys
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path("/Users/tofuinparis/Projects/sports")
DATA_DIR = REPO_ROOT / "data" / "spl151"
SPL147_DIR = REPO_ROOT / "data" / "spl147"
REPORT_PATH = REPO_ROOT / "research" / "NFL_BOARD_AND_CFB_DFS_CORRELATION_FALSIFICATION.md"

N_BOOT = 2000
RNG_SEED = 20261228

PAYOUTS = {
    "PP_6_Flex": {6: 25.0, 5: 2.0, 4: 0.4},
    "PP_5_Flex": {5: 10.0, 4: 2.0, 3: 0.4},
    "UD_5_Ins":  {5: 10.0, 4: 2.5},
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
}


# ---------------------------------------------------------------------------
# Shared Helpers (matching 41b3655 / a99d2bc / ec806c8)
# ---------------------------------------------------------------------------
def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")
    s = s.lower().strip()
    s = s.replace(".", "")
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
    hold = s - 1.0
    # Multiplicative
    p_mult = p1 / s
    # Power: p1^k + p2^k = 1
    lo, hi = 0.01, 50.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (p1 ** mid) + (p2 ** mid) > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    p_pow = p1 ** k
    # Shin exact two-way closed form
    z = (s - 1.0) / max(s, 1e-12)
    z = max(0.0, min(z, 0.999999))
    disc = z * z + 4.0 * (1.0 - z) * (p1 * p1) / max(s, 1e-12)
    p_shin = (math.sqrt(max(disc, 0.0)) - z) / (2.0 * (1.0 - z))
    return {
        "hold": hold,
        "p_mult": p_mult,
        "p_pow": p_pow,
        "p_shin": p_shin,
        "p_min": min(p_mult, p_pow, p_shin),
        "p_under_shin": 1.0 - p_shin,
    }


def fetch_json(url: str, timeout: int = 25, retries: int = 3) -> Any:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed GET {url}: {last_err}")


def norm_stat_pp(st: str) -> Optional[str]:
    m = {
        "Pass Yards": "pass_yds",
        "Passing Yards": "pass_yds",
        "Receiving Yards": "rec_yds",
        "Receptions": "receptions",
        "Rush Yards": "rush_yds",
        "Rushing Yards": "rush_yds",
        "Pass TDs": "pass_tds",
        "Rush+Rec Yds": "rush_rec_yds",
        "Pass+Rush Yds": "pass_rush_yds",
    }
    return m.get(st)


def norm_stat_ud(st: str) -> Optional[str]:
    s = str(st).lower().strip()
    m = {
        "passing_yds": "pass_yds",
        "passing yards": "pass_yds",
        "pass_yds": "pass_yds",
        "receiving_yds": "rec_yds",
        "receiving yards": "rec_yds",
        "rec_yds": "rec_yds",
        "receptions": "receptions",
        "rushing_yds": "rush_yds",
        "rushing yards": "rush_yds",
        "rush_yds": "rush_yds",
    }
    return m.get(s)


# ===========================================================================
# PART 1: LIVE NFL MNF (NYG @ DET) & CFB BOWL BOARD ELIGIBILITY AUDIT
# ===========================================================================
def parse_prizepicks(payload: dict, sport_label: str) -> List[dict]:
    included = payload.get("included", [])
    players_by_id = {}
    games_by_id = {}
    for inc in included:
        t = inc.get("type")
        if t == "new_player":
            players_by_id[inc["id"]] = inc.get("attributes", {})
        elif t == "game":
            games_by_id[inc["id"]] = inc.get("attributes", {})

    rows = []
    for item in payload.get("data", []):
        attrs = item.get("attributes", {})
        rels = item.get("relationships", {})
        pid = rels.get("new_player", {}).get("data", {}).get("id")
        gid = rels.get("game", {}).get("data", {}).get("id")
        pattr = players_by_id.get(pid, {})
        gattr = games_by_id.get(gid, {})
        stat_raw = attrs.get("stat_type", "")
        stat = norm_stat_pp(stat_raw)
        if stat not in ("pass_yds", "rec_yds", "receptions", "rush_yds"):
            continue
        # Skip combo players (e.g. "Player A + Player B")
        pname = pattr.get("display_name") or pattr.get("name") or ""
        if "+" in pname or attrs.get("is_promo"):
            continue
        team = (pattr.get("team") or "").upper()
        pos = (pattr.get("position") or "").upper()
        opp = (attrs.get("description") or "").upper()
        start_time = attrs.get("start_time") or gattr.get("start_time") or ""
        odds_type = (attrs.get("odds_type") or "standard").lower()
        line_score = attrs.get("line_score")
        if line_score is None:
            continue
        rows.append({
            "venue": "prizepicks",
            "sport": sport_label,
            "player_raw": pname,
            "player": norm_name(pname),
            "team": team,
            "opp": opp,
            "pos": pos,
            "start_time": str(start_time),
            "stat": stat,
            "line": float(line_score),
            "tier": odds_type,
            "over_mult": 1.0 if odds_type == "standard" else None,
            "under_mult": 1.0 if odds_type == "standard" else None,
            "flash_sale": attrs.get("flash_sale_line_score") is not None,
        })
    return rows


def parse_underdog(payload: dict) -> Tuple[List[dict], List[dict]]:
    apps = {a["id"]: a for a in payload.get("appearances", [])}
    players = {p["id"]: p for p in payload.get("players", [])}
    games = {g["id"]: g for g in payload.get("games", [])}
    teams = {t["id"]: t for t in payload.get("teams", [])}

    nfl_rows, cfb_rows = [], []
    for ln in payload.get("over_under_lines", []):
        if ln.get("status") != "active":
            continue
        ou = ln.get("over_under", {})
        astat = ou.get("appearance_stat", {})
        app = apps.get(astat.get("appearance_id"), {})
        p = players.get(app.get("player_id"), {})
        sp = (p.get("sport_id") or "").upper()
        if sp not in ("NFL", "CFB"):
            continue
        stat_raw = astat.get("stat") or astat.get("display_stat") or ""
        stat = norm_stat_ud(stat_raw)
        if stat not in ("pass_yds", "rec_yds", "receptions", "rush_yds"):
            continue
        pname = f"{p.get('first_name', '')} {p.get('last_name', '')}".strip()
        if not pname or "+" in pname:
            continue
        g = games.get(app.get("match_id"), {})
        t_info = teams.get(app.get("team_id"), {})
        team_abbr = (t_info.get("abbr") or t_info.get("name") or str(app.get("team_id") or "")).upper()
        start_time = str(g.get("scheduled_at") or "")
        match_title = str(g.get("abbreviated_title") or g.get("title") or "")
        line_val = ln.get("stat_value")
        if line_val is None:
            continue
        opts = ln.get("options", [])
        over_mult = under_mult = None
        for o in opts:
            ch = (o.get("choice") or "").lower()
            mult = o.get("payout_multiplier")
            mult_f = float(mult) if mult is not None else None
            if ch == "higher":
                over_mult = mult_f
            elif ch == "lower":
                under_mult = mult_f
        is_std = (
            over_mult is not None
            and under_mult is not None
            and abs(over_mult - 1.0) < 1e-6
            and abs(under_mult - 1.0) < 1e-6
        )
        row = {
            "venue": "underdog",
            "sport": sp,
            "player_raw": pname,
            "player": norm_name(pname),
            "team": team_abbr,
            "match_title": match_title,
            "pos": (p.get("position_id") or "").upper(),
            "start_time": start_time,
            "stat": stat,
            "line": float(line_val),
            "tier": "standard" if is_std else "variable_mult",
            "over_mult": over_mult,
            "under_mult": under_mult,
        }
        if sp == "NFL":
            nfl_rows.append(row)
        else:
            cfb_rows.append(row)
    return nfl_rows, cfb_rows


def run_part1_live_audit(force_live: bool = False) -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / "live_midday_board.json.gz"

    if cache_path.exists() and not force_live:
        with gzip.open(cache_path, "rt") as f:
            live = json.load(f)
    else:
        ts_utc = datetime.now(timezone.utc).isoformat()
        pp_nfl_raw = fetch_json("https://partner-api.prizepicks.com/projections?league_id=9&per_page=1000")
        time.sleep(0.5)
        pp_cfb_raw = fetch_json("https://partner-api.prizepicks.com/projections?league_id=15&per_page=1000")
        time.sleep(0.5)
        ud_raw = fetch_json("https://api.underdogfantasy.com/v1/over_under_lines")
        pp_nfl = parse_prizepicks(pp_nfl_raw, "NFL")
        pp_cfb = parse_prizepicks(pp_cfb_raw, "CFB")
        ud_nfl, ud_cfb = parse_underdog(ud_raw)
        live = {
            "ts_utc": ts_utc,
            "pp_nfl": pp_nfl,
            "pp_cfb": pp_cfb,
            "ud_nfl": ud_nfl,
            "ud_cfb": ud_cfb,
        }
        with gzip.open(cache_path, "wt") as f:
            json.dump(live, f)

    # Load spl147 snapshots (morning 10:02-10:12 AM ET) for book odds & morning DFS comparison
    spl147_snaps = []
    for idx in (0, 1, 2):
        p = SPL147_DIR / f"snapshot_{idx}.json.gz"
        with gzip.open(p, "rt") as f:
            spl147_snaps.append(json.load(f))

    snap2 = spl147_snaps[2]
    # Build book lookup from snap2 (Pinnacle, FanDuel, BetRivers, Bovada) for NFL
    book_lookup: Dict[Tuple[str, str, float], Dict[str, dict]] = defaultdict(dict)
    book_main: Dict[Tuple[str, str], Dict[str, dict]] = defaultdict(dict)
    for r in snap2["book_props"]:
        if r.get("sport") != "NFL":
            continue
        st = r.get("stat")
        if st not in ("pass_yds", "rec_yds", "receptions", "rush_yds"):
            continue
        if r.get("over_odds") is None or r.get("under_odds") is None:
            continue
        key = (r["player"], st, float(r["line"]))
        dv = devig_two_way(float(r["over_odds"]), float(r["under_odds"]))
        dv["over_odds"] = r["over_odds"]
        dv["under_odds"] = r["under_odds"]
        dv["is_alt"] = bool(r.get("is_alt", False))
        # Prefer main over alt if duplicate
        dv["line"] = float(r["line"])
        p_norm = norm_name(r["player"])
        key = (p_norm, st, float(r["line"]))
        if r["book"] not in book_lookup[key] or (book_lookup[key][r["book"]]["is_alt"] and not dv["is_alt"]):
            book_lookup[key][r["book"]] = dv
        if not dv["is_alt"]:
            book_main[(p_norm, st)][r["book"]] = dv

    # Filter NYG @ DET tonight (Dec 28, 2026) in midday pull
    def is_mnf_nyg_det(row: dict) -> bool:
        t = (row.get("team") or "").upper()
        st = row.get("start_time", "")
        mt = (row.get("match_title") or "").upper()
        # Tonight's MNF is 2026-12-28 (or early UTC 2026-12-29T01:15Z)
        date_ok = ("2026-12-28" in st) or ("2026-12-29" in st) or (st == "")
        team_ok = (t in ("NYG", "DET")) or ("NYG" in mt and "DET" in mt)
        return date_ok and team_ok

    pp_mnf = [r for r in live["pp_nfl"] if is_mnf_nyg_det(r)]
    ud_mnf = [r for r in live["ud_nfl"] if is_mnf_nyg_det(r)]

    # Also summarize morning spl147 NFL snapshots (snap0, snap1, snap2)
    morning_nfl = {}
    for idx, sn in enumerate(spl147_snaps):
        rows = [r for r in sn["dfs_props"] if r.get("sport") == "NFL" and r.get("stat") in ("pass_yds", "rec_yds", "receptions", "rush_yds")]
        morning_nfl[f"snap_{idx}"] = {
            "ts_utc": sn["ts_utc"],
            "counts": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in Counter((r["venue"], r["stat"], r["tier"]) for r in rows).items()},
            "n_rows": len(rows),
        }

    # Build per-player-stat summary for MNF NYG @ DET on PrizePicks & Underdog
    def summarize_mnf(rows: List[dict]) -> List[dict]:
        grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
        for r in rows:
            grouped[(r["player"], r["stat"])].append(r)
        out = []
        for (pl, st), items in sorted(grouped.items(), key=lambda kv: (kv[1][0].get("team",""), kv[0][1], kv[0][0])):
            std_items = [x for x in items if x["tier"] == "standard"]
            non_std = [x for x in items if x["tier"] != "standard"]
            std_line = std_items[0]["line"] if std_items else None
            # Attach Shin devigged book probs at exact line (if std_line exists)
            books = {}
            if std_line is not None:
                bdict = book_lookup.get((norm_name(pl), st, std_line), {})
                for bk in ("pinnacle", "fanduel", "betrivers", "bovada"):
                    if bk in bdict:
                        books[bk] = {
                            "over_odds": bdict[bk]["over_odds"],
                            "under_odds": bdict[bk]["under_odds"],
                            "p_shin": round(bdict[bk]["p_shin"], 4),
                            "hold": round(bdict[bk]["hold"], 4),
                        }
            main_books = {}
            for bk, v in book_main.get((norm_name(pl), st), {}).items():
                main_books[bk] = {"line": v["line"], "over_odds": v["over_odds"], "under_odds": v["under_odds"], "p_shin": round(v["p_shin"], 4)}
            out.append({
                "player_raw": items[0]["player_raw"],
                "player": pl,
                "team": items[0].get("team", ""),
                "pos": items[0].get("pos", ""),
                "stat": st,
                "has_standard": len(std_items) > 0,
                "std_line": std_line,
                "n_standard": len(std_items),
                "n_goblin": sum(1 for x in items if x["tier"] == "goblin"),
                "n_demon": sum(1 for x in items if x["tier"] == "demon"),
                "n_var_mult": sum(1 for x in items if x["tier"] == "variable_mult"),
                "non_std_lines": sorted([(x["tier"], x["line"], x.get("over_mult"), x.get("under_mult")) for x in non_std]),
                "books": books,
                "main_books": main_books,
            })
        return out

    pp_mnf_summary = summarize_mnf(pp_mnf)
    ud_mnf_summary = summarize_mnf(ud_mnf)

    # CFB bowl board eligibility audit (today Dec 28, 2026 AND full active bowl slate)
    def audit_cfb_board(rows: List[dict], venue: str) -> dict:
        # Group by (team, start_time[:10])
        by_game_team: Dict[Tuple[str, str], Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
        today_rows = [r for r in rows if ("2026-12-28" in r["start_time"] or "2026-12-29T0" in r["start_time"])]
        for r in rows:
            dt = r["start_time"][:10] if r["start_time"] else "unknown"
            by_game_team[(r.get("team", ""), dt)][r["stat"]].append(r)

        def stats_for(subrows: List[dict]) -> dict:
            by_stat = {}
            for st in ("pass_yds", "rec_yds", "receptions", "rush_yds"):
                s = [r for r in subrows if r["stat"] == st]
                players_all = set(r["player"] for r in s)
                players_std = set(r["player"] for r in s if r["tier"] == "standard")
                by_stat[st] = {
                    "n_lines": len(s),
                    "n_std_lines": sum(1 for r in s if r["tier"] == "standard"),
                    "n_goblin": sum(1 for r in s if r["tier"] == "goblin"),
                    "n_demon": sum(1 for r in s if r["tier"] == "demon"),
                    "n_var_mult": sum(1 for r in s if r["tier"] == "variable_mult"),
                    "n_players_total": len(players_all),
                    "n_players_with_std": len(players_std),
                    "pct_players_with_std": round(100.0 * len(players_std) / max(len(players_all), 1), 1),
                }
            # Team-level eligibility: does team have >=1 std QB pass_yds AND >=2 std rec_yds?
            teams = defaultdict(lambda: {"qb_std": set(), "rec_std": set(), "qb_any": set(), "rec_any": set()})
            for r in subrows:
                t = r.get("team") or "UNK"
                if r["stat"] == "pass_yds":
                    teams[t]["qb_any"].add(r["player"])
                    if r["tier"] == "standard":
                        teams[t]["qb_std"].add(r["player"])
                elif r["stat"] == "rec_yds":
                    teams[t]["rec_any"].add(r["player"])
                    if r["tier"] == "standard":
                        teams[t]["rec_std"].add(r["player"])
            n_teams = len(teams)
            n_qb_rec1_std = sum(1 for v in teams.values() if len(v["qb_std"]) >= 1 and len(v["rec_std"]) >= 1)
            n_qb_rec2_std = sum(1 for v in teams.values() if len(v["qb_std"]) >= 1 and len(v["rec_std"]) >= 2)
            return {
                "by_stat": by_stat,
                "n_teams": n_teams,
                "teams_with_std_qb_and_1rec": n_qb_rec1_std,
                "teams_with_std_qb_and_2rec": n_qb_rec2_std,
                "pct_teams_std_qb_1rec": round(100.0 * n_qb_rec1_std / max(n_teams, 1), 1),
                "pct_teams_std_qb_2rec": round(100.0 * n_qb_rec2_std / max(n_teams, 1), 1),
            }

        return {
            "venue": venue,
            "all_active_bowl_slate": stats_for(rows),
            "dec28_today_slate": stats_for(today_rows),
            "n_today_rows": len(today_rows),
            "n_all_rows": len(rows),
        }

    cfb_audit = {
        "prizepicks": audit_cfb_board(live["pp_cfb"], "prizepicks"),
        "underdog": audit_cfb_board(live["ud_cfb"], "underdog"),
    }

    return {
        "ts_utc": live["ts_utc"],
        "morning_spl147_nfl": morning_nfl,
        "pp_nfl_total_rows": len(live["pp_nfl"]),
        "ud_nfl_total_rows": len(live["ud_nfl"]),
        "pp_mnf_rows": len(pp_mnf),
        "ud_mnf_rows": len(ud_mnf),
        "pp_mnf_summary": pp_mnf_summary,
        "ud_mnf_summary": ud_mnf_summary,
        "cfb_audit": cfb_audit,
    }


# ===========================================================================
# PART 2: MULTI-SEASON CFB PASSING-GAME DFS CORRELATION STACKS FALSIFICATION
# ===========================================================================
def fetch_cfb_schedules(seasons: List[int]) -> pd.DataFrame:
    frames = []
    for yr in seasons:
        url = f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_cfb_schedules/cfb_schedule_{yr}.parquet"
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=30) as r:
            df = pd.read_parquet(io.BytesIO(r.read()))
        # Filter to completed regular season games (season_type == 2)
        df = df[df["season_type"] == 2].copy()
        df = df[df["home_score"].notna() & df["away_score"].notna()].copy()
        # Identify FBS teams structurally: teams appearing >= 8 times in that season's FBS schedule
        tc = Counter(df["home_id"].tolist() + df["away_id"].tolist())
        fbs_ids = {tid for tid, cnt in tc.items() if cnt >= 8}
        df["home_is_fbs"] = df["home_id"].isin(fbs_ids)
        df["away_is_fbs"] = df["away_id"].isin(fbs_ids)
        df["is_fbs_vs_fbs"] = df["home_is_fbs"] & df["away_is_fbs"]
        df["n_fbs_teams_season"] = len(fbs_ids)
        frames.append(df[["game_id", "season", "week", "game_date", "home_id", "away_id", "home_score", "away_score", "home_is_fbs", "away_is_fbs", "is_fbs_vs_fbs", "n_fbs_teams_season"]])
    out = pd.concat(frames, ignore_index=True)
    out["game_id"] = out["game_id"].astype(str)
    out["date_str"] = pd.to_datetime(out["game_date"]).dt.strftime("%Y-%m-%d")
    return out


def fetch_one_cfb_boxscore(game_meta: dict) -> List[dict]:
    gid = game_meta["game_id"]
    url = f"https://site.api.espn.com/apis/site/v2/sports/football/college-football/summary?event={gid}"
    try:
        sm = fetch_json(url, timeout=15, retries=3)
    except Exception:
        return []
    bs_teams = sm.get("boxscore", {}).get("players", [])
    if len(bs_teams) != 2:
        return []

    home_id = str(game_meta["home_id"])
    away_id = str(game_meta["away_id"])

    # Aggregate per (team_id, player_id)
    player_stats: Dict[Tuple[str, str], dict] = {}
    for tb in bs_teams:
        tid = str(tb.get("team", {}).get("id", ""))
        if not tid:
            continue
        is_home = (tid == home_id)
        opp_id = away_id if is_home else home_id
        for cat in tb.get("statistics", []):
            cname = cat.get("name", "")
            if cname not in ("passing", "receiving", "rushing"):
                continue
            keys = cat.get("keys", [])
            key_idx = {k: i for i, k in enumerate(keys)}
            for ath_entry in cat.get("athletes", []):
                ath = ath_entry.get("athlete", {})
                pid = str(ath.get("id", ""))
                if not pid:
                    continue
                pname = ath.get("displayName") or ath.get("shortName") or ""
                vals = ath_entry.get("stats", [])
                rec_key = (tid, pid)
                if rec_key not in player_stats:
                    player_stats[rec_key] = {
                        "season": int(game_meta["season"]),
                        "week": int(game_meta["week"]),
                        "date_str": game_meta["date_str"],
                        "game_id": gid,
                        "team_id": tid,
                        "opp_id": opp_id,
                        "is_home": is_home,
                        "is_fbs_vs_fbs": bool(game_meta["is_fbs_vs_fbs"]),
                        "player_id": pid,
                        "player_name": pname,
                        "pass_att": 0,
                        "pass_yds": 0.0,
                        "rec": 0,
                        "rec_yds": 0.0,
                        "rush_att": 0,
                        "rush_yds": 0.0,
                    }
                row = player_stats[rec_key]

                def get_float(k: str) -> float:
                    idx = key_idx.get(k)
                    if idx is None or idx >= len(vals):
                        return 0.0
                    try:
                        return float(vals[idx])
                    except Exception:
                        return 0.0

                if cname == "passing":
                    ca_idx = key_idx.get("completions/passingAttempts")
                    if ca_idx is not None and ca_idx < len(vals) and "/" in str(vals[ca_idx]):
                        try:
                            row["pass_att"] = int(str(vals[ca_idx]).split("/")[1])
                        except Exception:
                            pass
                    row["pass_yds"] = get_float("passingYards")
                elif cname == "receiving":
                    row["rec"] = int(round(get_float("receptions")))
                    row["rec_yds"] = get_float("receivingYards")
                elif cname == "rushing":
                    row["rush_att"] = int(round(get_float("rushingAttempts")))
                    row["rush_yds"] = get_float("rushingYards")

    return list(player_stats.values())


def load_or_fetch_cfb_boxscores(seasons: List[int] = [2022, 2023, 2024, 2025, 2026]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sched_path = DATA_DIR / "cfb_schedules_2022_2026.parquet"
    box_path = DATA_DIR / "cfb_boxscores_2022_2026.parquet"

    if sched_path.exists() and box_path.exists():
        sched = pd.read_parquet(sched_path)
        box = pd.read_parquet(box_path)
        return sched, box

    t0 = time.time()
    sched = fetch_cfb_schedules(seasons)
    sched.to_parquet(sched_path, index=False, compression="zstd")
    print(f"[CFB] Schedules fetched: {len(sched)} regular-season games across {seasons} in {time.time()-t0:.1f}s", flush=True)

    metas = sched.to_dict("records")
    all_rows: List[dict] = []
    ok_games = 0
    t1 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        for i, rows in enumerate(ex.map(fetch_one_cfb_boxscore, metas), 1):
            if rows:
                ok_games += 1
                all_rows.extend(rows)
            if i % 500 == 0 or i == len(metas):
                print(f"[CFB] Fetched {i}/{len(metas)} games ({ok_games} ok, {len(all_rows)} player-game rows) in {time.time()-t1:.1f}s", flush=True)

    box = pd.DataFrame(all_rows)
    # Compact dtypes to keep parquet < 3 MB
    box["season"] = box["season"].astype("int16")
    box["week"] = box["week"].astype("int8")
    box["pass_att"] = box["pass_att"].astype("int16")
    box["rec"] = box["rec"].astype("int16")
    box["rush_att"] = box["rush_att"].astype("int16")
    box["pass_yds"] = box["pass_yds"].astype("float32")
    box["rec_yds"] = box["rec_yds"].astype("float32")
    box["rush_yds"] = box["rush_yds"].astype("float32")
    box.to_parquet(box_path, index=False, compression="zstd")
    print(f"[CFB] Saved {box_path} ({box_path.stat().st_size/1e6:.2f} MB)", flush=True)
    return sched, box


def build_causal_cfb_game_roles(box: pd.DataFrame, fbs_vs_fbs_only: bool = True, min_prior_games: int = 2) -> Tuple[pd.DataFrame, dict]:
    """
    Strictly causal prior-game role assignment per (season, team_id, game_id).
    Zero lookahead: roles and causal expected yardage are computed strictly from
    games on earlier dates in the same season.
    """
    df = box.copy()
    if fbs_vs_fbs_only:
        df = df[df["is_fbs_vs_fbs"]].copy()

    # Sort strictly chronologically
    df = df.sort_values(["season", "date_str", "game_id", "team_id", "player_id"]).reset_index(drop=True)

    # Group by (season, game_id, team_id)
    game_team_groups = {}
    game_meta = {}
    for (s, dt, gid, tid), grp in df.groupby(["season", "date_str", "game_id", "team_id"], sort=True):
        game_team_groups[(s, gid, tid)] = grp
        if (s, gid) not in game_meta:
            game_meta[(s, gid)] = {"season": int(s), "date_str": dt, "game_id": gid, "teams": set()}
        game_meta[(s, gid)]["teams"].add(tid)

    # Process chronologically by (season, date_str, game_id)
    ordered_games = sorted(game_meta.values(), key=lambda x: (x["season"], x["date_str"], x["game_id"]))

    # State per (season, team_id):
    # team_games_played[(s, tid)] = int
    # player_hist[(s, tid, pid)] = {games, pass_att, pass_yds, rec_yds, rec}
    team_gp = Counter()
    player_hist: Dict[Tuple[int, str, str], dict] = defaultdict(lambda: {"gp": 0, "pass_att": 0, "pass_yds": 0.0, "rec_yds": 0.0, "rec": 0})

    # Shrinkage priors (standard CFB positional means)
    PRIOR_QB_YDS, K_QB = 220.0, 2.0
    PRIOR_REC1_YDS, K_R1 = 65.0, 2.0
    PRIOR_REC2_YDS, K_R2 = 42.0, 2.0

    # Track active vs missing (DNP/0-stat) diagnostics
    diag = {"total_team_games_eligible": 0, "qb_missing_box": 0, "rec1_missing_box": 0, "rec2_missing_box": 0, "both_teams_complete": 0}

    # First collect per-team-game causal role records
    team_game_records: Dict[Tuple[int, str, str], dict] = {}
    # Buffer updates per date so games on the same date never leak into each other
    by_date = defaultdict(list)
    for gm in ordered_games:
        by_date[(gm["season"], gm["date_str"])].append(gm)

    for (s, dt) in sorted(by_date.keys()):
        day_games = by_date[(s, dt)]
        # 1. Evaluate all games on this date using STRICTLY PRIOR state
        for gm in day_games:
            gid = gm["game_id"]
            tids = sorted(gm["teams"])
            if len(tids) != 2:
                continue
            for tid in tids:
                if team_gp[(s, tid)] < min_prior_games:
                    continue
                # Find eligible players on this team from prior games
                cands = []
                for (ps, ptid, pid), st in player_hist.items():
                    if ps == s and ptid == tid and st["gp"] >= min_prior_games:
                        cands.append((pid, st))
                if not cands:
                    continue
                # Assign QB1: highest prior pass_att, requiring avg >= 10 pass_att/game
                qb_cands = [c for c in cands if (c[1]["pass_att"] / c[1]["gp"]) >= 10.0]
                if not qb_cands:
                    continue
                qb_cands.sort(key=lambda c: (c[1]["pass_att"], c[1]["pass_yds"]), reverse=True)
                qb_pid, qb_st = qb_cands[0]

                # Assign REC1, REC2: distinct non-QB1 players by prior rec_yds
                rec_cands = [c for c in cands if c[0] != qb_pid and (c[1]["rec_yds"] / c[1]["gp"]) >= 10.0]
                rec_cands.sort(key=lambda c: (c[1]["rec_yds"], c[1]["rec"]), reverse=True)
                if len(rec_cands) < 2:
                    continue
                r1_pid, r1_st = rec_cands[0]
                r2_pid, r2_st = rec_cands[1]

                diag["total_team_games_eligible"] += 1
                grp = game_team_groups[(s, gid, tid)]
                pmap = grp.set_index("player_id")

                qb_in = qb_pid in pmap.index
                r1_in = r1_pid in pmap.index
                r2_in = r2_pid in pmap.index
                if not qb_in:
                    diag["qb_missing_box"] += 1
                if not r1_in:
                    diag["rec1_missing_box"] += 1
                if not r2_in:
                    diag["rec2_missing_box"] += 1

                # Require active starter in boxscore (DFS posts lines for active starters; DNP = void)
                if not (qb_in and r1_in and r2_in):
                    continue

                qb_pred = (qb_st["pass_yds"] + K_QB * PRIOR_QB_YDS) / (qb_st["gp"] + K_QB)
                r1_pred = (r1_st["rec_yds"] + K_R1 * PRIOR_REC1_YDS) / (r1_st["gp"] + K_R1)
                r2_pred = (r2_st["rec_yds"] + K_R2 * PRIOR_REC2_YDS) / (r2_st["gp"] + K_R2)

                team_game_records[(s, gid, tid)] = {
                    "season": s,
                    "date_str": dt,
                    "game_id": gid,
                    "team_id": tid,
                    "qb_pid": qb_pid,
                    "r1_pid": r1_pid,
                    "r2_pid": r2_pid,
                    "qb_pred": qb_pred,
                    "r1_pred": r1_pred,
                    "r2_pred": r2_pred,
                    "qb_act": float(pmap.loc[qb_pid, "pass_yds"]),
                    "r1_act": float(pmap.loc[r1_pid, "rec_yds"]),
                    "r2_act": float(pmap.loc[r2_pid, "rec_yds"]),
                    "qb_resid": float(pmap.loc[qb_pid, "pass_yds"]) - qb_pred,
                    "r1_resid": float(pmap.loc[r1_pid, "rec_yds"]) - r1_pred,
                    "r2_resid": float(pmap.loc[r2_pid, "rec_yds"]) - r2_pred,
                }

        # 2. Update state AFTER evaluating all games on this date
        for gm in day_games:
            gid = gm["game_id"]
            for tid in gm["teams"]:
                team_gp[(s, tid)] += 1
                grp = game_team_groups[(s, gid, tid)]
                for row in grp.itertuples(index=False):
                    st = player_hist[(s, tid, row.player_id)]
                    st["gp"] += 1
                    st["pass_att"] += int(row.pass_att)
                    st["pass_yds"] += float(row.pass_yds)
                    st["rec_yds"] += float(row.rec_yds)
                    st["rec"] += int(row.rec)

    # Assemble paired game-level records (home vs away, or team A vs team B)
    game_rows = []
    for gm in ordered_games:
        s, gid, dt = gm["season"], gm["game_id"], gm["date_str"]
        tids = sorted(gm["teams"])
        if len(tids) != 2:
            continue
        tA, tB = tids[0], tids[1]
        recA = team_game_records.get((s, gid, tA))
        recB = team_game_records.get((s, gid, tB))
        if recA and recB:
            diag["both_teams_complete"] += 1
            game_rows.append({
                "season": s, "date_str": dt, "game_id": gid,
                "tA": tA, "tB": tB,
                "A_qb_act": recA["qb_act"], "A_qb_pred": recA["qb_pred"], "A_qb_resid": recA["qb_resid"],
                "A_r1_act": recA["r1_act"], "A_r1_pred": recA["r1_pred"], "A_r1_resid": recA["r1_resid"],
                "A_r2_act": recA["r2_act"], "A_r2_pred": recA["r2_pred"], "A_r2_resid": recA["r2_resid"],
                "B_qb_act": recB["qb_act"], "B_qb_pred": recB["qb_pred"], "B_qb_resid": recB["qb_resid"],
                "B_r1_act": recB["r1_act"], "B_r1_pred": recB["r1_pred"], "B_r1_resid": recB["r1_resid"],
                "B_r2_act": recB["r2_act"], "B_r2_pred": recB["r2_pred"], "B_r2_resid": recB["r2_resid"],
            })

    return pd.DataFrame(game_rows), diag


def eval_slip_payouts(hits: np.ndarray, pay_map: dict, top_haircut: float = 1.0) -> np.ndarray:
    top_k = max(pay_map.keys())
    out = np.zeros(len(hits), dtype=np.float64)
    for k, mult in pay_map.items():
        eff_mult = mult * top_haircut if k == top_k else mult
        out[hits == k] = eff_mult
    return out - 1.0


def solve_breakeven_top(hits: np.ndarray, pay_map: dict) -> Tuple[float, float]:
    top_k = max(pay_map.keys())
    p_top = float(np.mean(hits == top_k))
    non_top_ev = sum(float(np.mean(hits == k)) * mult for k, mult in pay_map.items() if k != top_k)
    be_top = (1.0 - non_top_ev) / max(p_top, 1e-12)
    base_ev = non_top_ev + p_top * pay_map[top_k]
    be_scale = 1.0 / max(base_ev, 1e-12)
    return be_top, be_scale


def date_cluster_bootstrap(rois: np.ndarray, dates: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> Tuple[float, float]:
    uniq_dates, inv = np.unique(dates, return_inverse=True)
    n_d = len(uniq_dates)
    if n_d < 2:
        m = float(np.mean(rois))
        return m, m
    # Sum and count per date cluster
    sums = np.bincount(inv, weights=rois, minlength=n_d)
    cnts = np.bincount(inv, minlength=n_d)
    idx = rng.integers(0, n_d, size=(n_boot, n_d))
    boot_means = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1)
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def date_cluster_diff_bootstrap(
    rois_a: np.ndarray, dates_a: np.ndarray,
    rois_b: np.ndarray, dates_b: np.ndarray,
    rng: np.random.Generator, n_boot: int = N_BOOT
) -> Tuple[float, float, float]:
    all_dates = np.union1d(np.unique(dates_a), np.unique(dates_b))
    n_d = len(all_dates)
    if n_d < 2:
        d = float(np.mean(rois_a) - np.mean(rois_b))
        return d, d, d
    d2i = {d: i for i, d in enumerate(all_dates)}
    inv_a = np.array([d2i[d] for d in dates_a])
    inv_b = np.array([d2i[d] for d in dates_b])
    sa = np.bincount(inv_a, weights=rois_a, minlength=n_d)
    ca = np.bincount(inv_a, minlength=n_d)
    sb = np.bincount(inv_b, weights=rois_b, minlength=n_d)
    cb = np.bincount(inv_b, minlength=n_d)
    idx = rng.integers(0, n_d, size=(n_boot, n_d))
    ma = sa[idx].sum(axis=1) / np.maximum(ca[idx].sum(axis=1), 1)
    mb = sb[idx].sum(axis=1) / np.maximum(cb[idx].sum(axis=1), 1)
    diff = ma - mb
    return float(np.mean(rois_a) - np.mean(rois_b)), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def evaluate_cfb_stacks(games_df: pd.DataFrame, label: str) -> dict:
    """
    IS = 2022-2023, OOS = 2024-2026.
    Evaluate 4 calibration regimes x 5 templates + uncorrelated controls.
    """
    rng = np.random.default_rng(RNG_SEED)
    is_df = games_df[games_df["season"].isin([2022, 2023])].copy()
    oos_df = games_df[games_df["season"].isin([2024, 2025, 2026])].copy().reset_index(drop=True)

    # Pool A and B sides symmetrically for role calibration (no home/away bias)
    def get_role_resids(df: pd.DataFrame) -> Dict[str, np.ndarray]:
        return {
            "qb": np.concatenate([df["A_qb_resid"].values, df["B_qb_resid"].values]),
            "r1": np.concatenate([df["A_r1_resid"].values, df["B_r1_resid"].values]),
            "r2": np.concatenate([df["A_r2_resid"].values, df["B_r2_resid"].values]),
        }

    is_res = get_role_resids(is_df)
    oos_res = get_role_resids(oos_df)

    # Compute calibration offsets per regime
    # For hit = (actual > pred + tau) or discrete: actual > floor(pred + tau) + 0.5
    regimes = {}
    for rname, q_target, src_res, discrete in [
        ("exact_50", 0.50, is_res, False),
        ("exact_485", 0.515, is_res, False),
        ("cal_disc_50", 0.50, is_res, True),
        ("oos_exact_50", 0.50, oos_res, False),
        ("oos_exact_485", 0.515, oos_res, False),
    ]:
        taus = {role: float(np.quantile(src_res[role], q_target)) for role in ("qb", "r1", "r2")}
        regimes[rname] = {"taus": taus, "discrete": discrete}

    # Pairwise correlation diagnostics on OOS (under oos_exact_50 binary hits + Spearman on residuals)
    oos_taus = regimes["oos_exact_50"]["taus"]
    h_Aqb = (oos_df["A_qb_resid"].values > oos_taus["qb"]).astype(float)
    h_Ar1 = (oos_df["A_r1_resid"].values > oos_taus["r1"]).astype(float)
    h_Ar2 = (oos_df["A_r2_resid"].values > oos_taus["r2"]).astype(float)
    h_Bqb = (oos_df["B_qb_resid"].values > oos_taus["qb"]).astype(float)
    h_Br1 = (oos_df["B_r1_resid"].values > oos_taus["r1"]).astype(float)
    h_Br2 = (oos_df["B_r2_resid"].values > oos_taus["r2"]).astype(float)

    def corr_pair(x, y):
        return float(np.corrcoef(x, y)[0, 1])

    from scipy.stats import spearmanr
    pair_corrs = {
        "QB1_REC1_phi": round(corr_pair(np.concatenate([h_Aqb, h_Bqb]), np.concatenate([h_Ar1, h_Br1])), 4),
        "QB1_REC1_rho": round(float(spearmanr(np.concatenate([oos_df["A_qb_resid"], oos_df["B_qb_resid"]]), np.concatenate([oos_df["A_r1_resid"], oos_df["B_r1_resid"]])).statistic), 4),
        "QB1_REC2_phi": round(corr_pair(np.concatenate([h_Aqb, h_Bqb]), np.concatenate([h_Ar2, h_Br2])), 4),
        "QB1_REC2_rho": round(float(spearmanr(np.concatenate([oos_df["A_qb_resid"], oos_df["B_qb_resid"]]), np.concatenate([oos_df["A_r2_resid"], oos_df["B_r2_resid"]])).statistic), 4),
        "REC1_REC2_phi": round(corr_pair(np.concatenate([h_Ar1, h_Br1]), np.concatenate([h_Ar2, h_Br2])), 4),
        "REC1_REC2_rho": round(float(spearmanr(np.concatenate([oos_df["A_r1_resid"], oos_df["B_r1_resid"]]), np.concatenate([oos_df["A_r2_resid"], oos_df["B_r2_resid"]])).statistic), 4),
        "QB1_oQB1_phi": round(corr_pair(h_Aqb, h_Bqb), 4),
        "QB1_oQB1_rho": round(float(spearmanr(oos_df["A_qb_resid"], oos_df["B_qb_resid"]).statistic), 4),
        "REC1_oREC1_phi": round(corr_pair(h_Ar1, h_Br1), 4),
    }

    # Build slips per regime on OOS
    results_by_regime = {}
    for rname, rcfg in regimes.items():
        taus = rcfg["taus"]
        disc = rcfg["discrete"]

        def leg_hit(act: np.ndarray, pred: np.ndarray, tau: float) -> np.ndarray:
            if disc:
                line = np.floor(pred + tau) + 0.5
                return (act > line).astype(np.int8)
            return (act > (pred + tau)).astype(np.int8)

        Aqb = leg_hit(oos_df["A_qb_act"].values, oos_df["A_qb_pred"].values, taus["qb"])
        Ar1 = leg_hit(oos_df["A_r1_act"].values, oos_df["A_r1_pred"].values, taus["r1"])
        Ar2 = leg_hit(oos_df["A_r2_act"].values, oos_df["A_r2_pred"].values, taus["r2"])
        Bqb = leg_hit(oos_df["B_qb_act"].values, oos_df["B_qb_pred"].values, taus["qb"])
        Br1 = leg_hit(oos_df["B_r1_act"].values, oos_df["B_r1_pred"].values, taus["r1"])
        Br2 = leg_hit(oos_df["B_r2_act"].values, oos_df["B_r2_pred"].values, taus["r2"])
        dates = oos_df["date_str"].values
        seasons = oos_df["season"].values

        # Group game indices by date
        date_to_idx = defaultdict(list)
        for i, d in enumerate(dates):
            date_to_idx[d].append(i)

        # Build templates:
        # 1. CFB-5P-A: same-game shootout (both orientations: A3+B2 and B3+A2)
        h_5pa = np.concatenate([Aqb + Ar1 + Ar2 + Bqb + Br1, Bqb + Br1 + Br2 + Aqb + Ar1])
        d_5pa = np.concatenate([dates, dates])
        s_5pa = np.concatenate([seasons, seasons])
        p_5pa = float(np.mean(h_5pa) / 5.0)

        # 2. CFB-6P-A: same-game 3+3 shootout
        h_6pa = Aqb + Ar1 + Ar2 + Bqb + Br1 + Br2
        d_6pa = dates.copy()
        s_6pa = seasons.copy()
        p_6pa = float(np.mean(h_6pa) / 6.0)

        # 3. CFB-6P-B: 2-game 3+3 stacks on same date: 2x(QB1+REC1+REC2)
        # 4. CFB-6P-C1: 3-game ex-WR-pair: 3x(QB1+REC1)
        # 5. CFB-6P-C2: 2-game ex-WR-pair shootout+stack: (g1: A_qb+A_r1+B_qb+B_r1) + (g2: A_qb+A_r1)
        # 6. CFB-CTRL-5P & CFB-CTRL-6P: cross-game uncorrelated controls on same date
        h_6pb, d_6pb, s_6pb = [], [], []
        h_6pc1, d_6pc1, s_6pc1 = [], [], []
        h_6pc2, d_6pc2, s_6pc2 = [], [], []
        h_c5, d_c5, s_c5 = [], [], []
        h_c6, d_c6, s_c6 = [], [], []

        for d, idxs in sorted(date_to_idx.items()):
            n = len(idxs)
            se = seasons[idxs[0]]
            # Team-sides list for this date: (game_idx, side 0/1)
            # 2-game pairs (distinct games, capped deterministically via cyclic pairing so every game has equal weight)
            if n >= 2:
                for pos in range(n):
                    g1 = idxs[pos]
                    g2 = idxs[(pos + 1) % n]
                    # 6P-B: two orientations (A+A, B+B)
                    h_6pb.append(Aqb[g1] + Ar1[g1] + Ar2[g1] + Aqb[g2] + Ar1[g2] + Ar2[g2])
                    d_6pb.append(d); s_6pb.append(se)
                    h_6pb.append(Bqb[g1] + Br1[g1] + Br2[g1] + Bqb[g2] + Br1[g2] + Br2[g2])
                    d_6pb.append(d); s_6pb.append(se)
                    # 6P-C2: g1 shootout (4 legs, no WR pair) + g2 QB+REC1 (2 legs)
                    h_6pc2.append(Aqb[g1] + Ar1[g1] + Bqb[g1] + Br1[g1] + Aqb[g2] + Ar1[g2])
                    d_6pc2.append(d); s_6pc2.append(se)
                    h_6pc2.append(Aqb[g1] + Ar1[g1] + Bqb[g1] + Br1[g1] + Bqb[g2] + Br1[g2])
                    d_6pc2.append(d); s_6pc2.append(se)
            if n >= 3:
                for pos in range(n):
                    g1 = idxs[pos]
                    g2 = idxs[(pos + 1) % n]
                    g3 = idxs[(pos + 2) % n]
                    # 6P-C1: 3x(QB1+REC1) across 3 distinct games
                    h_6pc1.append(Aqb[g1] + Ar1[g1] + Aqb[g2] + Ar1[g2] + Aqb[g3] + Ar1[g3])
                    d_6pc1.append(d); s_6pc1.append(se)
                    h_6pc1.append(Bqb[g1] + Br1[g1] + Bqb[g2] + Br1[g2] + Bqb[g3] + Br1[g3])
                    d_6pc1.append(d); s_6pc1.append(se)
            if n >= 5:
                for pos in range(n):
                    g = [idxs[(pos + j) % n] for j in range(5)]
                    # 5-leg uncorrelated control with exact same role mix as 5P-A (2 QB, 2 R1, 1 R2)
                    h_c5.append(Aqb[g[0]] + Ar1[g[1]] + Ar2[g[2]] + Bqb[g[3]] + Br1[g[4]])
                    d_c5.append(d); s_c5.append(se)
                    h_c5.append(Bqb[g[0]] + Br1[g[1]] + Br2[g[2]] + Aqb[g[3]] + Ar1[g[4]])
                    d_c5.append(d); s_c5.append(se)
            if n >= 6:
                for pos in range(n):
                    g = [idxs[(pos + j) % n] for j in range(6)]
                    # 6-leg uncorrelated control with exact same role mix as 6P-A (2 QB, 2 R1, 2 R2)
                    h_c6.append(Aqb[g[0]] + Ar1[g[1]] + Ar2[g[2]] + Bqb[g[3]] + Br1[g[4]] + Br2[g[5]])
                    d_c6.append(d); s_c6.append(se)
                    h_c6.append(Bqb[g[0]] + Br1[g[1]] + Br2[g[2]] + Aqb[g[3]] + Ar1[g[4]] + Ar2[g[5]])
                    d_c6.append(d); s_c6.append(se)

        h_6pb, d_6pb, s_6pb = np.array(h_6pb), np.array(d_6pb), np.array(s_6pb)
        h_6pc1, d_6pc1, s_6pc1 = np.array(h_6pc1), np.array(d_6pc1), np.array(s_6pc1)
        h_6pc2, d_6pc2, s_6pc2 = np.array(h_6pc2), np.array(d_6pc2), np.array(s_6pc2)
        h_c5, d_c5, s_c5 = np.array(h_c5), np.array(d_c5), np.array(s_c5)
        h_c6, d_c6, s_c6 = np.array(h_c6), np.array(d_c6), np.array(s_c6)

        # Evaluate helper
        ctrl_rois_5_pp = eval_slip_payouts(h_c5, PAYOUTS["PP_5_Flex"])
        ctrl_rois_5_ud = eval_slip_payouts(h_c5, PAYOUTS["UD_5_Ins"])
        ctrl_rois_6_pp = eval_slip_payouts(h_c6, PAYOUTS["PP_6_Flex"])

        def eval_one(name: str, hits: np.ndarray, dts: np.ndarray, seas: np.ndarray, pay_name: str, ctrl_rois: np.ndarray, ctrl_dts: np.ndarray) -> dict:
            pay_map = PAYOUTS[pay_name]
            k = max(pay_map.keys())
            p_leg = float(np.mean(hits) / k)
            p_all = float(np.mean(hits == k))
            lift = p_all / max(p_leg ** k, 1e-12)
            rois = eval_slip_payouts(hits, pay_map, 1.0)
            ci_lo, ci_hi = date_cluster_bootstrap(rois, dts, rng)
            diff_m, diff_lo, diff_hi = date_cluster_diff_bootstrap(rois, dts, ctrl_rois, ctrl_dts, rng)
            be_top, be_scale = solve_breakeven_top(hits, pay_map)
            haircuts = {}
            for hc in (0.85, 0.75, 0.65, 0.55):
                haircuts[f"{hc:.2f}x"] = round(float(np.mean(eval_slip_payouts(hits, pay_map, hc))) * 100.0, 2)
            by_season = {}
            for sy in (2024, 2025, 2026):
                m = (seas == sy)
                if np.any(m):
                    by_season[str(sy)] = round(float(np.mean(rois[m])) * 100.0, 2)
            return {
                "template": name,
                "payout": pay_name,
                "n_slips": int(len(hits)),
                "p_leg_pct": round(p_leg * 100.0, 2),
                "p_all_pct": round(p_all * 100.0, 3),
                "all_hit_lift": round(lift, 3),
                "roi_pct": round(float(np.mean(rois)) * 100.0, 2),
                "ci95_pct": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
                "diff_vs_ctrl_pct": round(diff_m * 100.0, 2),
                "diff_ci95_pct": [round(diff_lo * 100.0, 2), round(diff_hi * 100.0, 2)],
                "be_top": round(be_top, 2),
                "be_scale": round(be_scale, 3),
                "haircuts_roi_pct": haircuts,
                "by_season_roi_pct": by_season,
            }

        reg_out = {
            "taus": {k: round(v, 2) for k, v in taus.items()},
            "CFB-5P-A_PP": eval_one("CFB-5P-A", h_5pa, d_5pa, s_5pa, "PP_5_Flex", ctrl_rois_5_pp, d_c5),
            "CFB-5P-A_UD": eval_one("CFB-5P-A", h_5pa, d_5pa, s_5pa, "UD_5_Ins", ctrl_rois_5_ud, d_c5),
            "CFB-6P-A": eval_one("CFB-6P-A", h_6pa, d_6pa, s_6pa, "PP_6_Flex", ctrl_rois_6_pp, d_c6),
            "CFB-6P-B": eval_one("CFB-6P-B", h_6pb, d_6pb, s_6pb, "PP_6_Flex", ctrl_rois_6_pp, d_c6),
            "CFB-6P-C1": eval_one("CFB-6P-C1 (3x QB+R1)", h_6pc1, d_6pc1, s_6pc1, "PP_6_Flex", ctrl_rois_6_pp, d_c6),
            "CFB-6P-C2": eval_one("CFB-6P-C2 (4-shootout+2)", h_6pc2, d_6pc2, s_6pc2, "PP_6_Flex", ctrl_rois_6_pp, d_c6),
            "CFB-CTRL-5P_PP": eval_one("CFB-CTRL-5P", h_c5, d_c5, s_c5, "PP_5_Flex", ctrl_rois_5_pp, d_c5),
            "CFB-CTRL-6P_PP": eval_one("CFB-CTRL-6P", h_c6, d_c6, s_c6, "PP_6_Flex", ctrl_rois_6_pp, d_c6),
        }
        results_by_regime[rname] = reg_out

    return {
        "label": label,
        "n_is_games": int(len(is_df)),
        "n_oos_games": int(len(oos_df)),
        "n_oos_dates": int(oos_df["date_str"].nunique()),
        "oos_seasons": {str(k): int(v) for k, v in oos_df["season"].value_counts().sort_index().items()},
        "pair_corrs": pair_corrs,
        "regimes": results_by_regime,
    }


def main():
    t0 = time.time()
    print("=== Running Part 1: Live NFL MNF (NYG @ DET) & CFB Bowl Board Audit ===", flush=True)
    part1 = run_part1_live_audit(force_live=("--force-live" in sys.argv))

    print(f"PP MNF NYG@DET rows: {part1['pp_mnf_rows']}, UD MNF NYG@DET rows: {part1['ud_mnf_rows']}", flush=True)
    print("\n--- PrizePicks MNF (NYG @ DET) ---")
    for r in part1["pp_mnf_summary"]:
        bstr = ", ".join(f"{bk}:{v['p_shin']:.3f}" for bk, v in r["books"].items())
        print(f"  {r['team']:3s} {r['stat']:10s} {r['player_raw']:22s} std={str(r['std_line']):>6s} (std:{r['n_standard']} gob:{r['n_goblin']} dem:{r['n_demon']}) [{bstr}]")

    print("\n--- Underdog MNF (NYG @ DET) ---")
    for r in part1["ud_mnf_summary"]:
        bstr = ", ".join(f"{bk}:{v['p_shin']:.3f}" for bk, v in r["books"].items())
        print(f"  {r['team']:3s} {r['stat']:10s} {r['player_raw']:22s} std={str(r['std_line']):>6s} (std:{r['n_standard']} var:{r['n_var_mult']}) [{bstr}]")

    print("\n--- CFB Live Bowl Board Summary ---")
    for v in ("prizepicks", "underdog"):
        ca = part1["cfb_audit"][v]
        print(f"  {v.upper()} ALL bowls ({ca['n_all_rows']} rows): teams={ca['all_active_bowl_slate']['n_teams']}, std QB+1REC={ca['all_active_bowl_slate']['teams_with_std_qb_and_1rec']} ({ca['all_active_bowl_slate']['pct_teams_std_qb_1rec']}%), std QB+2REC={ca['all_active_bowl_slate']['teams_with_std_qb_and_2rec']} ({ca['all_active_bowl_slate']['pct_teams_std_qb_2rec']}%)")
        print(f"  {v.upper()} Dec 28 ({ca['n_today_rows']} rows): teams={ca['dec28_today_slate']['n_teams']}, std QB+1REC={ca['dec28_today_slate']['teams_with_std_qb_and_1rec']} ({ca['dec28_today_slate']['pct_teams_std_qb_1rec']}%), std QB+2REC={ca['dec28_today_slate']['teams_with_std_qb_and_2rec']} ({ca['dec28_today_slate']['pct_teams_std_qb_2rec']}%)")

    print("\n=== Running Part 2: 5-Season CFB Passing-Game Correlation Stacks ===", flush=True)
    sched, box = load_or_fetch_cfb_boxscores([2022, 2023, 2024, 2025, 2026])
    games_fbs, diag_fbs = build_causal_cfb_game_roles(box, fbs_vs_fbs_only=True, min_prior_games=2)
    games_all, diag_all = build_causal_cfb_game_roles(box, fbs_vs_fbs_only=False, min_prior_games=2)
    print(f"FBS-vs-FBS paired games: {len(games_fbs)} (diag={diag_fbs})", flush=True)
    print(f"All-FBS paired games:    {len(games_all)} (diag={diag_all})", flush=True)

    res_fbs = evaluate_cfb_stacks(games_fbs, "FBS_vs_FBS")
    res_all = evaluate_cfb_stacks(games_all, "All_FBS")

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "part1": part1,
        "part2": {
            "n_sched_games": int(len(sched)),
            "n_box_rows": int(len(box)),
            "diag_fbs": diag_fbs,
            "diag_all": diag_all,
            "fbs_vs_fbs": res_fbs,
            "all_fbs": res_all,
        },
    }
    out_json = DATA_DIR / "spl151_results.json.gz"
    with gzip.open(out_json, "wt") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full results to {out_json} ({out_json.stat().st_size/1e3:.1f} KB) in {time.time()-t0:.1f}s")

    # Print concise Part 2 table for FBS-vs-FBS
    print("\n=== PART 2 SUMMARY (FBS-vs-FBS, OOS 2024-2026) ===")
    print("Pairwise OOS correlations:", res_fbs["pair_corrs"])
    for rname in ("exact_50", "exact_485", "cal_disc_50", "oos_exact_50", "oos_exact_485"):
        print(f"\nRegime: {rname} (taus={res_fbs['regimes'][rname]['taus']})")
        for k in ("CFB-5P-A_PP", "CFB-5P-A_UD", "CFB-6P-A", "CFB-6P-B", "CFB-6P-C1", "CFB-6P-C2", "CFB-CTRL-5P_PP", "CFB-CTRL-6P_PP"):
            m = res_fbs["regimes"][rname][k]
            print(f"  {k:15s} n={m['n_slips']:5d} p={m['p_leg_pct']:5.2f}% lift={m['all_hit_lift']:.2f}x ROI={m['roi_pct']:+6.2f}% {m['ci95_pct']} diff={m['diff_vs_ctrl_pct']:+6.2f}% {m['diff_ci95_pct']} beTop={m['be_top']:5.2f}x hc85={m['haircuts_roi_pct']['0.85x']:+6.2f}% seas={m['by_season_roi_pct']}")


if __name__ == "__main__":
    main()
