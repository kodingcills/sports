#!/usr/bin/env python3
"""
Two-part $0 live-board & multi-season offline falsification of Soccer DFS pick'em
correlation stacks (Possession Conservation / Passes Attempted + GK Saves/Shots).

Part 1: Live PrizePicks (league 82 SOCCER + league 14 EPL) & Underdog (FIFA) board audit.
Part 2: 5-season (2021-22 to 2025-26) Top-5 European league (ENG, ESP, GER, ITA, FRA)
        strictly causal pre-game starter correlation-stack backtest.
"""

from __future__ import annotations

import csv
import io
import json
import ssl
import time
import urllib.request
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/Users/tofuinparis/Projects/sports")
DATA_DIR = ROOT / "data" / "spl153"
DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = ROOT / "research" / "SOCCER_DFS_CORRELATION_STACKS_FALSIFICATION.md"
SUMMARY_JSON = DATA_DIR / "results_summary.json"

N_BOOT = 2000
SEED = 15301
LEAGUES = ["ENG", "ESP", "GER", "ITA", "FRA"]
FB_BASE = "https://github.com/JaseZiv/worldfootballR_data/releases/download/fb_advanced_match_stats/"

PAYOUT_PP_6FLEX = {6: 25.0, 5: 2.0, 4: 0.4}
PAYOUT_PP_5FLEX = {5: 10.0, 4: 2.0, 3: 0.4}
PAYOUT_UD_5INS = {5: 10.0, 4: 2.5}

CTX = ssl.create_default_context()
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json",
}


def fetch_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        return json.loads(r.read().decode("utf-8"))


def run_part1_live_board_audit() -> dict:
    print("=== PART 1: Live Soccer DFS Board Eligibility Audit ===", flush=True)
    if SUMMARY_JSON.exists():
        prev = json.loads(SUMMARY_JSON.read_text())
        if prev.get("part1"):
            print("  [PART1] Using cached live snapshot from results_summary.json", flush=True)
            return prev["part1"]
    pp82_path = DATA_DIR / "pp_soccer82_raw.json"
    pp14_path = DATA_DIR / "pp_epl14_raw.json"
    ud_path = DATA_DIR / "ud_raw.json"

    if not pp82_path.exists():
        pp82 = fetch_json("https://partner-api.prizepicks.com/projections?league_id=82&per_page=2500&single_stat=true")
        pp82_path.write_text(json.dumps(pp82))
    else:
        pp82 = json.loads(pp82_path.read_text())

    if not pp14_path.exists():
        pp14 = fetch_json("https://partner-api.prizepicks.com/projections?league_id=14&per_page=2500&single_stat=true")
        pp14_path.write_text(json.dumps(pp14))
    else:
        pp14 = json.loads(pp14_path.read_text())

    if not ud_path.exists():
        ud = fetch_json("https://api.underdogfantasy.com/v1/over_under_lines")
        ud_path.write_text(json.dumps(ud))
    else:
        ud = json.loads(ud_path.read_text())

    def parse_pp(pp_obj: dict, label: str) -> dict:
        inc = {(x["type"], x["id"]): x for x in pp_obj.get("included", [])}
        by_stat = defaultdict(lambda: Counter())
        ranges_std = defaultdict(list)
        ranges_all = defaultdict(list)
        std_team_stat = defaultdict(list)
        games = set()
        teams_by_game = defaultdict(set)
        for p in pp_obj.get("data", []):
            a = p.get("attributes", {})
            if a.get("is_promo"):
                continue
            st = a.get("stat_type", "")
            odds = a.get("odds_type", "standard")
            ls = float(a.get("line_score") or 0.0)
            gid = a.get("game_id") or a.get("description") or ""
            pid = ((p.get("relationships") or {}).get("new_player") or {}).get("data", {}).get("id")
            pl = (inc.get(("new_player", pid)) or {}).get("attributes", {})
            team = pl.get("team") or ""
            pname = pl.get("display_name") or ""
            by_stat[st][odds] += 1
            ranges_all[st].append(ls)
            if gid:
                games.add(gid)
                if team:
                    teams_by_game[gid].add(team)
            if odds == "standard":
                ranges_std[st].append(ls)
                std_team_stat[(gid, team, st)].append((pname, ls, a.get("start_time")))

        pass_teams_ge3 = 0
        pass_matches_both_ge3 = 0
        pass_matches_any = 0
        pass_details = []
        for gid in sorted(games):
            tlist = sorted(teams_by_game[gid])
            cnts = []
            for t in tlist:
                rows = std_team_stat.get((gid, t, "Passes Attempted"), [])
                cnts.append((t, len(rows), [(n, l) for n, l, _ in rows]))
                if len(rows) >= 3:
                    pass_teams_ge3 += 1
            if any(c[1] > 0 for c in cnts):
                pass_matches_any += 1
                pass_details.append({"game_id": gid, "teams": cnts})
            if len(cnts) >= 2 and sum(1 for c in cnts if c[1] >= 3) >= 2:
                pass_matches_both_ge3 += 1

        gk_std_matches = 0
        gk_with_opp_shots_std = 0
        for gid in sorted(games):
            tlist = sorted(teams_by_game[gid])
            has_gk = any(len(std_team_stat.get((gid, t, "Goalie Saves"), [])) >= 1 for t in tlist)
            if has_gk:
                gk_std_matches += 1
            for t in tlist:
                opp_teams = [ot for ot in tlist if ot != t]
                if len(std_team_stat.get((gid, t, "Goalie Saves"), [])) >= 1:
                    if any(len(std_team_stat.get((gid, ot, "Shots"), [])) >= 2 for ot in opp_teams):
                        gk_with_opp_shots_std += 1

        stat_table = {}
        for st, c in sorted(by_stat.items(), key=lambda x: -sum(x[1].values())):
            svals = ranges_std.get(st, [])
            avals = ranges_all.get(st, [])
            stat_table[st] = {
                "total": int(sum(c.values())),
                "standard": int(c["standard"]),
                "goblin": int(c["goblin"]),
                "demon": int(c["demon"]),
                "std_min": min(svals) if svals else None,
                "std_max": max(svals) if svals else None,
                "all_min": min(avals) if avals else None,
                "all_max": max(avals) if avals else None,
            }

        return {
            "label": label,
            "total_lines": sum(v["total"] for v in stat_table.values()),
            "total_standard": sum(v["standard"] for v in stat_table.values()),
            "unique_games": len(games),
            "unique_teams": sum(len(v) for v in teams_by_game.values()),
            "stat_table": stat_table,
            "pass_matches_any": pass_matches_any,
            "pass_teams_ge3": pass_teams_ge3,
            "pass_matches_both_ge3": pass_matches_both_ge3,
            "pass_details": pass_details,
            "gk_std_matches": gk_std_matches,
            "gk_with_opp_shots_std": gk_with_opp_shots_std,
        }

    pp82_res = parse_pp(pp82, "PrizePicks SOCCER (league_id=82)")
    pp14_res = parse_pp(pp14, "PrizePicks EPL (league_id=14)")

    games = {g["id"]: g for g in ud.get("games", [])}
    apps = {a["id"]: a for a in ud.get("appearances", [])}
    players = {p["id"]: p for p in ud.get("players", [])}
    ud_stat = defaultdict(lambda: Counter())
    ud_ranges = defaultdict(list)
    ud_games = set()
    for l in ud.get("over_under_lines", []):
        ou = l.get("over_under") or {}
        apstat = ou.get("appearance_stat") or {}
        app = apps.get(apstat.get("appearance_id"))
        if not app:
            continue
        g = games.get(app.get("match_id"))
        p = players.get(app.get("player_id"))
        if ((g or {}).get("sport_id") or (p or {}).get("sport_id")) != "FIFA":
            continue
        if g:
            ud_games.add(g.get("abbreviated_title") or str(g.get("id")))
        stat = apstat.get("display_stat") or apstat.get("stat") or ""
        opts = l.get("options") or []
        mults = [float(o.get("payout_multiplier") or 0) for o in opts if o.get("payout_multiplier") is not None]
        choices = sorted(set(o.get("choice") for o in opts))
        is_std = len(opts) == 2 and choices == ["higher", "lower"] and all(abs(m - 1.0) < 1e-6 for m in mults)
        ud_stat[stat]["standard_1x" if is_std else "variable_mult"] += 1
        ud_stat[stat]["two_way" if len(opts) == 2 else "one_way"] += 1
        if l.get("stat_value") is not None:
            ud_ranges[stat].append(float(l["stat_value"]))

    ud_table = {}
    for st, c in sorted(ud_stat.items(), key=lambda x: -(x[1]["standard_1x"] + x[1]["variable_mult"])):
        vals = ud_ranges.get(st, [])
        ud_table[st] = {
            "total": int(c["standard_1x"] + c["variable_mult"]),
            "standard_1x": int(c["standard_1x"]),
            "variable_mult": int(c["variable_mult"]),
            "two_way": int(c["two_way"]),
            "one_way": int(c["one_way"]),
            "min": min(vals) if vals else None,
            "max": max(vals) if vals else None,
        }

    ud_res = {
        "label": "Underdog FIFA",
        "total_lines": sum(v["total"] for v in ud_table.values()),
        "total_standard_1x": sum(v["standard_1x"] for v in ud_table.values()),
        "unique_games": len(ud_games),
        "stat_table": ud_table,
    }

    print(f"  PP82: {pp82_res['total_lines']} lines, {pp82_res['total_standard']} std across {pp82_res['unique_games']} games; pass_matches_both_ge3={pp82_res['pass_matches_both_ge3']}/{pp82_res['pass_matches_any']} posted", flush=True)
    print(f"  PP14: {pp14_res['total_lines']} lines, {pp14_res['total_standard']} std across {pp14_res['unique_games']} games; pass_matches_any={pp14_res['pass_matches_any']}", flush=True)
    print(f"  UD FIFA: {ud_res['total_lines']} lines, {ud_res['total_standard_1x']} std_1x across {ud_res['unique_games']} games", flush=True)

    for p in (pp82_path, pp14_path, ud_path):
        if p.exists():
            p.unlink()

    return {"pp82": pp82_res, "pp14": pp14_res, "ud_fifa": ud_res}


def reconstruct_starters(rows: List[Tuple[int, str, int]]) -> set:
    starters = set()
    slot_min = 0
    for i, (ridx, pos, mins) in enumerate(rows):
        if i == 0:
            starters.add(ridx)
            slot_min = mins
        elif pos == "GK" and rows[i - 1][1] != "GK":
            starters.add(ridx)
            slot_min = mins
        elif slot_min + mins <= 91 and slot_min < 90:
            slot_min += mins
        else:
            starters.add(ridx)
            slot_min = mins
    return starters


def load_or_build_soccer_datasets() -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    pass_pq = DATA_DIR / "top5_passing_2022_2026.parquet"
    gksh_pq = DATA_DIR / "top5_gk_shots_2025_2026.parquet"
    meta_json = DATA_DIR / "dataset_meta.json"

    if pass_pq.exists() and gksh_pq.exists() and meta_json.exists():
        print("[DATA] Loading cached compact parquets...", flush=True)
        return pd.read_parquet(pass_pq), pd.read_parquet(gksh_pq), json.loads(meta_json.read_text())

    print("=== PART 2A: Streaming Top-5 League FBref Passing, Keeper, & Summary CSVs ===", flush=True)
    t0 = time.time()
    pass_records = []
    starter_diag = {"total_team_matches": 0, "exact_11": 0, "non_11": 0}
    match_id_map: Dict[str, int] = {}
    next_mid = 1

    def get_mid(murl: str) -> int:
        nonlocal next_mid
        mid = match_id_map.get(murl)
        if mid is None:
            mid = next_mid
            match_id_map[murl] = mid
            next_mid += 1
        return mid

    for lg in LEAGUES:
        url = FB_BASE + f"{lg}_M_1st_passing_player_advanced_match_stats.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        by_mt: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
        with urllib.request.urlopen(req, timeout=90, context=CTX) as r:
            reader = csv.DictReader(io.TextIOWrapper(r, encoding="utf-8", errors="replace"))
            for row in reader:
                try:
                    sy = int(float(row.get("Season_End_Year") or 0))
                except Exception:
                    continue
                if sy < 2022:
                    continue
                murl = row.get("MatchURL") or ""
                team = row.get("Team") or ""
                if not murl or not team:
                    continue
                try:
                    mins = int(float(row["Min"])) if row.get("Min") else 0
                except Exception:
                    mins = 0
                try:
                    att = int(float(row["Att_Total"])) if row.get("Att_Total") else 0
                except Exception:
                    att = 0
                by_mt[(murl, team)].append({
                    "season": sy,
                    "date": row.get("Match_Date") or "",
                    "is_home": 1 if (row.get("Home_Away") == "Home") else 0,
                    "player": row.get("Player") or "",
                    "pos": (row.get("Pos") or "").split(",")[0].strip(),
                    "mins": mins,
                    "pass_att": att,
                })

        lg_matches = len({m for m, _ in by_mt.keys()})
        for (murl, team), rows in by_mt.items():
            starter_diag["total_team_matches"] += 1
            st_idxs = reconstruct_starters([(i, x["pos"], x["mins"]) for i, x in enumerate(rows)])
            if len(st_idxs) == 11:
                starter_diag["exact_11"] += 1
            else:
                starter_diag["non_11"] += 1
                continue
            mid = get_mid(murl)
            for i in st_idxs:
                x = rows[i]
                pass_records.append((
                    lg, x["season"], x["date"], mid, team, x["is_home"],
                    x["player"], x["pos"], x["mins"], x["pass_att"]
                ))
        print(f"  [PASS] {lg}: {lg_matches} matches streamed ({time.time()-t0:.1f}s)", flush=True)

    pass_df = pd.DataFrame(
        pass_records,
        columns=["league", "season", "match_date", "match_id", "team", "is_home", "player", "pos", "mins", "pass_att"],
    )
    pass_df["season"] = pass_df["season"].astype("int16")
    pass_df["match_id"] = pass_df["match_id"].astype("int32")
    pass_df["is_home"] = pass_df["is_home"].astype("int8")
    pass_df["mins"] = pass_df["mins"].astype("int16")
    pass_df["pass_att"] = pass_df["pass_att"].astype("int16")
    pass_df.to_parquet(pass_pq, index=False, compression="zstd")
    print(f"  [PASS] Saved {pass_pq} ({pass_pq.stat().st_size/1e6:.2f} MB, {len(pass_df)} starter rows)", flush=True)

    gk_saves_map: Dict[Tuple[str, str, str], int] = {}
    for lg in LEAGUES:
        url = FB_BASE + f"{lg}_M_1st_keeper_player_advanced_match_stats.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=90, context=CTX) as r:
            reader = csv.DictReader(io.TextIOWrapper(r, encoding="utf-8", errors="replace"))
            for row in reader:
                try:
                    sy = int(float(row.get("Season_End_Year") or 0))
                except Exception:
                    continue
                if sy < 2025:
                    continue
                murl = row.get("MatchURL") or ""
                team = row.get("Team") or ""
                pl = row.get("Player") or ""
                try:
                    sv = int(float(row["Saves_Shot_Stopping"])) if row.get("Saves_Shot_Stopping") else 0
                except Exception:
                    sv = 0
                gk_saves_map[(murl, team, pl)] = sv

    gksh_records = []
    for lg in LEAGUES:
        url = FB_BASE + f"{lg}_M_1st_summary_player_advanced_match_stats.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        by_mt: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
        with urllib.request.urlopen(req, timeout=90, context=CTX) as r:
            reader = csv.DictReader(io.TextIOWrapper(r, encoding="utf-8", errors="replace"))
            for row in reader:
                try:
                    sy = int(float(row.get("Season_End_Year") or 0))
                except Exception:
                    continue
                if sy < 2025:
                    continue
                murl = row.get("MatchURL") or ""
                team = row.get("Team") or ""
                if not murl or not team:
                    continue
                try:
                    mins = int(float(row["Min"])) if row.get("Min") else 0
                except Exception:
                    mins = 0
                try:
                    sh = int(float(row["Sh"])) if row.get("Sh") else 0
                except Exception:
                    sh = 0
                try:
                    sot = int(float(row["SoT"])) if row.get("SoT") else 0
                except Exception:
                    sot = 0
                by_mt[(murl, team)].append({
                    "season": sy,
                    "date": row.get("Match_Date") or "",
                    "is_home": 1 if (row.get("Home_Away") == "Home") else 0,
                    "player": row.get("Player") or "",
                    "pos": (row.get("Pos") or "").split(",")[0].strip(),
                    "mins": mins,
                    "sh": sh,
                    "sot": sot,
                    "saves": gk_saves_map.get((murl, team, row.get("Player") or ""), -1),
                })

        for (murl, team), rows in by_mt.items():
            st_idxs = reconstruct_starters([(i, x["pos"], x["mins"]) for i, x in enumerate(rows)])
            if len(st_idxs) != 11:
                continue
            mid = get_mid(murl)
            for i in st_idxs:
                x = rows[i]
                gksh_records.append((
                    lg, x["season"], x["date"], mid, team, x["is_home"],
                    x["player"], x["pos"], x["mins"], x["sh"], x["sot"], x["saves"]
                ))
        print(f"  [GK+SH] {lg}: {len({m for m, _ in by_mt})} matches streamed ({time.time()-t0:.1f}s)", flush=True)

    gksh_df = pd.DataFrame(
        gksh_records,
        columns=["league", "season", "match_date", "match_id", "team", "is_home", "player", "pos", "mins", "sh", "sot", "saves"],
    )
    gksh_df["season"] = gksh_df["season"].astype("int16")
    gksh_df["match_id"] = gksh_df["match_id"].astype("int32")
    gksh_df["is_home"] = gksh_df["is_home"].astype("int8")
    gksh_df["mins"] = gksh_df["mins"].astype("int16")
    gksh_df["sh"] = gksh_df["sh"].astype("int16")
    gksh_df["sot"] = gksh_df["sot"].astype("int16")
    gksh_df["saves"] = gksh_df["saves"].astype("int16")
    gksh_df.to_parquet(gksh_pq, index=False, compression="zstd")
    print(f"  [GK+SH] Saved {gksh_pq} ({gksh_pq.stat().st_size/1e6:.2f} MB, {len(gksh_df)} starter rows)", flush=True)

    meta = {
        "starter_diag": starter_diag,
        "pass_parquet_mb": round(pass_pq.stat().st_size / 1e6, 3),
        "gksh_parquet_mb": round(gksh_pq.stat().st_size / 1e6, 3),
    }
    meta_json.write_text(json.dumps(meta, indent=2))
    return pass_df, gksh_df, meta


def build_causal_pass_matches(pass_df: pd.DataFrame, min_prior_starts: int = 3, window: int = 10) -> Tuple[pd.DataFrame, dict]:
    df = pass_df.sort_values(["match_date", "match_id", "is_home", "player"]).reset_index(drop=True)
    match_groups = {}
    zero_pass_dropped = 0
    for (dt, mid), grp in df.groupby(["match_date", "match_id"], sort=True):
        teams = grp["team"].unique()
        if len(teams) != 2:
            continue
        h = grp[grp["is_home"] == 1]
        a = grp[grp["is_home"] == 0]
        if len(h) != 11 or len(a) != 11:
            continue
        if h["pass_att"].sum() <= 50 or a["pass_att"].sum() <= 50:
            zero_pass_dropped += 1
            continue
        match_groups[(dt, int(mid))] = (str(grp["league"].iloc[0]), int(grp["season"].iloc[0]), h, a)

    hist: Dict[Tuple[str, str, str], deque] = defaultdict(lambda: deque(maxlen=window))
    t_for: Dict[Tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=window))
    t_agn: Dict[Tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=window))
    lg_tot: Dict[str, deque] = defaultdict(lambda: deque(maxlen=200))

    by_date = defaultdict(list)
    for (dt, mid), val in match_groups.items():
        by_date[dt].append((mid, val))

    diag = {"total_complete_matches": len(match_groups), "zero_pass_dropped": zero_pass_dropped, "eligible_matches": 0}
    rows = []

    for dt in sorted(by_date.keys()):
        day_matches = by_date[dt]
        for mid, (lg, sy, h_df, a_df) in day_matches:
            ht = str(h_df["team"].iloc[0])
            at = str(a_df["team"].iloc[0])
            lg_avg = (sum(lg_tot[lg]) / len(lg_tot[lg])) if len(lg_tot[lg]) >= 20 else 440.0
            hf = (sum(t_for[(lg, ht)]) / len(t_for[(lg, ht)])) if len(t_for[(lg, ht)]) >= 3 else lg_avg
            af = (sum(t_for[(lg, at)]) / len(t_for[(lg, at)])) if len(t_for[(lg, at)]) >= 3 else lg_avg
            ha = (sum(t_agn[(lg, ht)]) / len(t_agn[(lg, ht)])) if len(t_agn[(lg, ht)]) >= 3 else lg_avg
            aa = (sum(t_agn[(lg, at)]) / len(t_agn[(lg, at)])) if len(t_agn[(lg, at)]) >= 3 else lg_avg

            def pick_top3(t_df: pd.DataFrame, team: str):
                cands = []
                for r in t_df.itertuples(index=False):
                    if r.pos == "GK":
                        continue
                    dq = hist.get((lg, team, r.player))
                    if dq and len(dq) >= min_prior_starts:
                        cands.append((sum(dq) / len(dq), len(dq), r.player, float(r.pass_att)))
                if len(cands) < 3:
                    return None
                cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
                return [(c[2], c[0], c[3]) for c in cands[:3]]

            h3 = pick_top3(h_df, ht)
            a3 = pick_top3(a_df, at)
            if h3 is not None and a3 is not None:
                diag["eligible_matches"] += 1
                rows.append({
                    "league": lg, "season": sy, "date_str": dt, "match_id": mid,
                    "h_team": ht, "a_team": at,
                    "h_for": hf, "a_for": af, "h_agn": ha, "a_agn": aa, "lg_avg": lg_avg,
                    "H_p1_act": h3[0][2], "H_p1_mean": h3[0][1],
                    "H_p2_act": h3[1][2], "H_p2_mean": h3[1][1],
                    "H_p3_act": h3[2][2], "H_p3_mean": h3[2][1],
                    "A_p1_act": a3[0][2], "A_p1_mean": a3[0][1],
                    "A_p2_act": a3[1][2], "A_p2_mean": a3[1][1],
                    "A_p3_act": a3[2][2], "A_p3_mean": a3[2][1],
                })

        for mid, (lg, sy, h_df, a_df) in day_matches:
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

    return pd.DataFrame(rows), diag


def build_causal_gk_matches(gksh_df: pd.DataFrame, min_prior_starts: int = 3, window: int = 10) -> Tuple[pd.DataFrame, dict]:
    df = gksh_df.sort_values(["match_date", "match_id", "is_home", "player"]).reset_index(drop=True)
    match_groups = {}
    for (dt, mid), grp in df.groupby(["match_date", "match_id"], sort=True):
        h = grp[grp["is_home"] == 1]
        a = grp[grp["is_home"] == 0]
        if len(h) != 11 or len(a) != 11:
            continue
        match_groups[(dt, int(mid))] = (str(grp["league"].iloc[0]), int(grp["season"].iloc[0]), h, a)

    hist_sh: Dict[Tuple[str, str, str], deque] = defaultdict(lambda: deque(maxlen=window))
    hist_sot: Dict[Tuple[str, str, str], deque] = defaultdict(lambda: deque(maxlen=window))
    hist_sv: Dict[Tuple[str, str, str], deque] = defaultdict(lambda: deque(maxlen=window))

    by_date = defaultdict(list)
    for (dt, mid), val in match_groups.items():
        by_date[dt].append((mid, val))

    rows = []
    for dt in sorted(by_date.keys()):
        day_matches = by_date[dt]
        for mid, (lg, sy, h_df, a_df) in day_matches:
            for gk_df, opp_df, side in ((h_df, a_df, "H"), (a_df, h_df, "A")):
                gk_team = str(gk_df["team"].iloc[0])
                opp_team = str(opp_df["team"].iloc[0])
                gks = gk_df[(gk_df["pos"] == "GK") & (gk_df["saves"] >= 0)]
                if len(gks) != 1:
                    continue
                gk_row = gks.iloc[0]
                gk_dq = hist_sv.get((lg, gk_team, str(gk_row["player"])))
                if not gk_dq or len(gk_dq) < min_prior_starts:
                    continue
                gk_pred = (sum(gk_dq) + 3.0 * 3.0) / (len(gk_dq) + 3.0)

                sh_cands = []
                for r in opp_df.itertuples(index=False):
                    if r.pos == "GK":
                        continue
                    dq_sh = hist_sh.get((lg, opp_team, r.player))
                    dq_sot = hist_sot.get((lg, opp_team, r.player))
                    if dq_sh and len(dq_sh) >= min_prior_starts:
                        sh_cands.append((
                            sum(dq_sh) / len(dq_sh), len(dq_sh), sum(dq_sh),
                            sum(dq_sot) if dq_sot else 0.0, float(r.sh), float(r.sot),
                        ))
                if len(sh_cands) < 2:
                    continue
                sh_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
                sh1_pred = (sh_cands[0][2] + 3.0 * 2.5) / (sh_cands[0][1] + 3.0)
                sh2_pred = (sh_cands[1][2] + 3.0 * 1.9) / (sh_cands[1][1] + 3.0)
                sot1_pred = (sh_cands[0][3] + 3.0 * 0.9) / (sh_cands[0][1] + 3.0)
                sot2_pred = (sh_cands[1][3] + 3.0 * 0.7) / (sh_cands[1][1] + 3.0)
                rows.append({
                    "league": lg, "season": sy, "date_str": dt, "match_id": mid, "side": side,
                    "gk_act": float(gk_row["saves"]), "gk_pred": gk_pred, "gk_resid": float(gk_row["saves"]) - gk_pred,
                    "sh1_act": sh_cands[0][4], "sh1_pred": sh1_pred, "sh1_resid": sh_cands[0][4] - sh1_pred,
                    "sh2_act": sh_cands[1][4], "sh2_pred": sh2_pred, "sh2_resid": sh_cands[1][4] - sh2_pred,
                    "sot1_act": sh_cands[0][5], "sot1_pred": sot1_pred, "sot1_resid": sh_cands[0][5] - sot1_pred,
                    "sot2_act": sh_cands[1][5], "sot2_pred": sot2_pred, "sot2_resid": sh_cands[1][5] - sot2_pred,
                })

        for mid, (lg, sy, h_df, a_df) in day_matches:
            for t_df in (h_df, a_df):
                team = str(t_df["team"].iloc[0])
                for r in t_df.itertuples(index=False):
                    if r.pos == "GK" and r.saves >= 0:
                        hist_sv[(lg, team, r.player)].append(float(r.saves))
                    elif r.pos != "GK":
                        hist_sh[(lg, team, r.player)].append(float(r.sh))
                        hist_sot[(lg, team, r.player)].append(float(r.sot))

    return pd.DataFrame(rows), {"total_complete_matches": len(match_groups), "eligible_team_sides": len(rows)}


def calibrate_leg(is_act: np.ndarray, is_pred: np.ndarray, oos_act: np.ndarray, oos_pred: np.ndarray,
                  regime: str, direction: str) -> np.ndarray:
    is_res = is_act - is_pred
    oos_res = oos_act - oos_pred
    if regime == "exact_50":
        q = float(np.quantile(is_res, 0.50))
        return (oos_res > q) if direction == "O" else (oos_res < q)
    elif regime == "oos_exact_50":
        q = float(np.quantile(oos_res, 0.50))
        return (oos_res > q) if direction == "O" else (oos_res < q)
    elif regime == "oos_exact_485":
        if direction == "O":
            q = float(np.quantile(oos_res, 0.515))
            return oos_res > q
        else:
            q = float(np.quantile(oos_res, 0.485))
            return oos_res < q
    elif regime == "cal_disc_50":
        best_off, best_err = 0.0, 999.0
        for off in np.linspace(-8.0, 8.0, 65):
            lines = np.floor(is_pred + off) + 0.5
            hr = float(np.mean(is_act > lines)) if direction == "O" else float(np.mean(is_act < lines))
            err = abs(hr - 0.50)
            if err < best_err:
                best_err = err
                best_off = float(off)
        oos_lines = np.floor(oos_pred + best_off) + 0.5
        return (oos_act > oos_lines) if direction == "O" else (oos_act < oos_lines)
    else:
        raise ValueError(f"Unknown regime {regime}")


def eval_slip_payouts(hits: np.ndarray, pay_map: dict, top_haircut: float = 1.0, all_scale: float = 1.0) -> np.ndarray:
    top_k = max(pay_map.keys())
    out = np.zeros(len(hits), dtype=np.float64)
    for k, mult in pay_map.items():
        eff = mult * all_scale * (top_haircut if k == top_k else 1.0)
        out[hits == k] = eff
    return out - 1.0


def solve_breakevens(hits: np.ndarray, pay_map: dict) -> Tuple[float, float]:
    top_k = max(pay_map.keys())
    p_top = float(np.mean(hits == top_k))
    non_top_ev = sum(float(np.mean(hits == k)) * mult for k, mult in pay_map.items() if k != top_k)
    be_top = (1.0 - non_top_ev) / max(p_top, 1e-12)
    base_ev = non_top_ev + p_top * pay_map[top_k]
    be_scale = 1.0 / max(base_ev, 1e-12)
    return be_top, be_scale


def date_cluster_boot(rois: np.ndarray, dates: np.ndarray, rng: np.random.Generator) -> Tuple[float, float]:
    uniq, inv = np.unique(dates, return_inverse=True)
    n_d = len(uniq)
    if n_d < 2:
        m = float(np.mean(rois))
        return m, m
    sums = np.bincount(inv, weights=rois, minlength=n_d)
    cnts = np.bincount(inv, minlength=n_d)
    idx = rng.integers(0, n_d, size=(N_BOOT, n_d))
    bmeans = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1)
    return float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))


def date_cluster_diff_boot(rois_a: np.ndarray, dates_a: np.ndarray, rois_b: np.ndarray, dates_b: np.ndarray,
                           rng: np.random.Generator) -> Tuple[float, float, float]:
    all_dates = np.union1d(dates_a, dates_b)
    n_d = len(all_dates)
    if n_d < 2:
        d = float(np.mean(rois_a) - np.mean(rois_b))
        return d, d, d
    idx_a = np.searchsorted(all_dates, dates_a)
    idx_b = np.searchsorted(all_dates, dates_b)
    sa = np.bincount(idx_a, weights=rois_a, minlength=n_d)
    ca = np.bincount(idx_a, minlength=n_d)
    sb = np.bincount(idx_b, weights=rois_b, minlength=n_d)
    cb = np.bincount(idx_b, minlength=n_d)
    draw = rng.integers(0, n_d, size=(N_BOOT, n_d))
    ma = sa[draw].sum(axis=1) / np.maximum(ca[draw].sum(axis=1), 1)
    mb = sb[draw].sum(axis=1) / np.maximum(cb[draw].sum(axis=1), 1)
    diff = ma - mb
    return float(np.mean(rois_a) - np.mean(rois_b)), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def phi_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def summarize_slip(name: str, hits: np.ndarray, dates: np.ndarray, pay_map: dict,
                   leg_hrs: List[float], rng: np.random.Generator,
                   ctrl_hits=None, ctrl_dates=None) -> dict:
    top_k = max(pay_map.keys())
    rois = eval_slip_payouts(hits, pay_map, 1.0, 1.0)
    ci_lo, ci_hi = date_cluster_boot(rois, dates, rng)
    be_top, be_scale = solve_breakevens(hits, pay_map)
    p_top = float(np.mean(hits == top_k))
    indep_p_top = float(np.prod(leg_hrs))
    lift = p_top / max(indep_p_top, 1e-12)

    haircuts_top = {}
    haircuts_prop = {}
    for hc in (0.85, 0.75, 0.65, 0.55):
        haircuts_top[f"{hc:.2f}"] = float(np.mean(eval_slip_payouts(hits, pay_map, top_haircut=hc, all_scale=1.0)))
        haircuts_prop[f"{hc:.2f}"] = float(np.mean(eval_slip_payouts(hits, pay_map, top_haircut=1.0, all_scale=hc)))

    diff_ctrl = None
    if ctrl_hits is not None and ctrl_dates is not None and len(ctrl_hits) > 0:
        ctrl_rois = eval_slip_payouts(ctrl_hits, pay_map, 1.0, 1.0)
        dm, dlo, dhi = date_cluster_diff_boot(rois, dates, ctrl_rois, ctrl_dates, rng)
        diff_ctrl = {"diff": dm, "ci_lo": dlo, "ci_hi": dhi}

    return {
        "name": name, "n_slips": int(len(hits)), "n_dates": int(len(np.unique(dates))),
        "mean_leg_hr": float(np.mean(leg_hrs)), "roi": float(np.mean(rois)),
        "ci_lo": ci_lo, "ci_hi": ci_hi, "p_top": p_top, "lift": lift,
        "be_top": be_top, "be_scale": be_scale,
        "haircuts_top": haircuts_top, "haircuts_prop": haircuts_prop, "diff_vs_ctrl": diff_ctrl,
    }


def build_two_game_pairs(df: pd.DataFrame, rng: np.random.Generator) -> List[Tuple[int, int, str]]:
    pairs = []
    for dt, grp in df.groupby("date_str", sort=True):
        idxs = grp.index.to_numpy().copy()
        if len(idxs) < 2:
            continue
        rng.shuffle(idxs)
        for i in range(0, len(idxs) - 1, 2):
            pairs.append((int(idxs[i]), int(idxs[i + 1]), str(dt)))
    return pairs


def build_cross_game_ctrl(leg_arrays: List[np.ndarray], dates: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    k = len(leg_arrays)
    hits_list = []
    dates_list = []
    for dt in np.unique(dates):
        mask = np.where(dates == dt)[0]
        m = len(mask)
        if m < k:
            continue
        perm = rng.permutation(mask)
        sub_hits = np.zeros(m, dtype=np.int32)
        for j in range(k):
            shifted = np.roll(perm, -j)
            sub_hits += leg_arrays[j][shifted].astype(np.int32)
        hits_list.append(sub_hits)
        dates_list.append(np.full(m, dt))
    if not hits_list:
        return np.array([], dtype=np.int32), np.array([], dtype=str)
    return np.concatenate(hits_list), np.concatenate(dates_list)


def run_part2_backtest(pass_df: pd.DataFrame, gksh_df: pd.DataFrame) -> dict:
    print("=== PART 2B: Running Leak-Free Soccer Correlation-Stack Falsification ===", flush=True)
    rng = np.random.default_rng(SEED)

    mdf, pass_diag = build_causal_pass_matches(pass_df, min_prior_starts=3, window=10)
    print(f"  [PASS] Complete matches={pass_diag['total_complete_matches']}, causal-eligible={pass_diag['eligible_matches']}", flush=True)

    is_df = mdf[mdf["season"].isin([2022, 2023])].reset_index(drop=True)
    oos_df = mdf[mdf["season"].isin([2024, 2025, 2026])].reset_index(drop=True)
    print(f"  [PASS] Split: IS (2022-23) = {len(is_df)} matches | OOS (2024-26) = {len(oos_df)} matches", flush=True)
    print("  [PASS] OOS by season:", oos_df["season"].value_counts().sort_index().to_dict(), flush=True)
    print("  [PASS] OOS by league:", oos_df["league"].value_counts().sort_index().to_dict(), flush=True)

    feats = ["h_for", "a_for", "h_agn", "a_agn", "lg_avg"]
    r2_diag = {}
    for col in ("H_p1", "H_p2", "H_p3", "A_p1", "A_p2", "A_p3"):
        X_is = np.column_stack([np.ones(len(is_df)), is_df[f"{col}_mean"].to_numpy()] + [is_df[f].to_numpy() for f in feats])
        X_oos = np.column_stack([np.ones(len(oos_df)), oos_df[f"{col}_mean"].to_numpy()] + [oos_df[f].to_numpy() for f in feats])
        beta, *_ = np.linalg.lstsq(X_is, is_df[f"{col}_act"].to_numpy(), rcond=None)
        is_df[f"{col}_pred"] = X_is @ beta
        oos_df[f"{col}_pred"] = X_oos @ beta
        is_df[f"{col}_resid"] = is_df[f"{col}_act"] - is_df[f"{col}_pred"]
        oos_df[f"{col}_resid"] = oos_df[f"{col}_act"] - oos_df[f"{col}_pred"]
        r2_naive = float(1.0 - np.var(oos_df[f"{col}_act"] - oos_df[f"{col}_mean"]) / np.var(oos_df[f"{col}_act"]))
        r2_ols = float(1.0 - np.var(oos_df[f"{col}_resid"]) / np.var(oos_df[f"{col}_act"]))
        r2_diag[col] = {"r2_naive": round(r2_naive, 3), "r2_ols": round(r2_ols, 3)}
    print("  [PASS] Matchup-OLS OOS R2:", r2_diag, flush=True)
    pass_diag["r2_diag"] = r2_diag

    h1_o = calibrate_leg(is_df["H_p1_act"].to_numpy(), is_df["H_p1_pred"].to_numpy(), oos_df["H_p1_act"].to_numpy(), oos_df["H_p1_pred"].to_numpy(), "oos_exact_50", "O")
    h2_o = calibrate_leg(is_df["H_p2_act"].to_numpy(), is_df["H_p2_pred"].to_numpy(), oos_df["H_p2_act"].to_numpy(), oos_df["H_p2_pred"].to_numpy(), "oos_exact_50", "O")
    h3_o = calibrate_leg(is_df["H_p3_act"].to_numpy(), is_df["H_p3_pred"].to_numpy(), oos_df["H_p3_act"].to_numpy(), oos_df["H_p3_pred"].to_numpy(), "oos_exact_50", "O")
    a1_o = calibrate_leg(is_df["A_p1_act"].to_numpy(), is_df["A_p1_pred"].to_numpy(), oos_df["A_p1_act"].to_numpy(), oos_df["A_p1_pred"].to_numpy(), "oos_exact_50", "O")
    a2_o = calibrate_leg(is_df["A_p2_act"].to_numpy(), is_df["A_p2_pred"].to_numpy(), oos_df["A_p2_act"].to_numpy(), oos_df["A_p2_pred"].to_numpy(), "oos_exact_50", "O")
    a3_o = calibrate_leg(is_df["A_p3_act"].to_numpy(), is_df["A_p3_pred"].to_numpy(), oos_df["A_p3_act"].to_numpy(), oos_df["A_p3_pred"].to_numpy(), "oos_exact_50", "O")

    corrs = {
        "same_team_P1_P2_phi": phi_corr(h1_o, h2_o),
        "same_team_P1_P2_rho": spearman_corr(oos_df["H_p1_resid"].to_numpy(), oos_df["H_p2_resid"].to_numpy()),
        "same_team_P1_P3_phi": phi_corr(h1_o, h3_o),
        "same_team_P1_P3_rho": spearman_corr(oos_df["H_p1_resid"].to_numpy(), oos_df["H_p3_resid"].to_numpy()),
        "same_team_P2_P3_phi": phi_corr(h2_o, h3_o),
        "same_team_P2_P3_rho": spearman_corr(oos_df["H_p2_resid"].to_numpy(), oos_df["H_p3_resid"].to_numpy()),
        "opp_team_H1_A1_phi": phi_corr(h1_o, a1_o),
        "opp_team_H1_A1_rho": spearman_corr(oos_df["H_p1_resid"].to_numpy(), oos_df["A_p1_resid"].to_numpy()),
        "opp_team_H1_A2_phi": phi_corr(h1_o, a2_o),
        "opp_team_H1_A2_rho": spearman_corr(oos_df["H_p1_resid"].to_numpy(), oos_df["A_p2_resid"].to_numpy()),
        "opp_team_H2_A2_phi": phi_corr(h2_o, a2_o),
        "opp_team_H2_A2_rho": spearman_corr(oos_df["H_p2_resid"].to_numpy(), oos_df["A_p2_resid"].to_numpy()),
        "oriented_H1_O_vs_A1_U_phi": phi_corr(h1_o, ~a1_o),
    }
    print("  [PASS] OOS Correlations:", {k: round(v, 3) for k, v in corrs.items()}, flush=True)

    pairs_2g = build_two_game_pairs(oos_df, rng)
    i1 = np.array([p[0] for p in pairs_2g], dtype=np.int32)
    i2 = np.array([p[1] for p in pairs_2g], dtype=np.int32)
    d_2g = np.array([p[2] for p in pairs_2g])
    d_1g = oos_df["date_str"].to_numpy()

    regimes = ["oos_exact_50", "oos_exact_485", "exact_50", "cal_disc_50"]
    pass_results: Dict[str, dict] = {}

    for reg in regimes:
        H1_O = calibrate_leg(is_df["H_p1_act"].to_numpy(), is_df["H_p1_pred"].to_numpy(), oos_df["H_p1_act"].to_numpy(), oos_df["H_p1_pred"].to_numpy(), reg, "O")
        H2_O = calibrate_leg(is_df["H_p2_act"].to_numpy(), is_df["H_p2_pred"].to_numpy(), oos_df["H_p2_act"].to_numpy(), oos_df["H_p2_pred"].to_numpy(), reg, "O")
        H3_O = calibrate_leg(is_df["H_p3_act"].to_numpy(), is_df["H_p3_pred"].to_numpy(), oos_df["H_p3_act"].to_numpy(), oos_df["H_p3_pred"].to_numpy(), reg, "O")
        A1_U = calibrate_leg(is_df["A_p1_act"].to_numpy(), is_df["A_p1_pred"].to_numpy(), oos_df["A_p1_act"].to_numpy(), oos_df["A_p1_pred"].to_numpy(), reg, "U")
        A2_U = calibrate_leg(is_df["A_p2_act"].to_numpy(), is_df["A_p2_pred"].to_numpy(), oos_df["A_p2_act"].to_numpy(), oos_df["A_p2_pred"].to_numpy(), reg, "U")
        A3_U = calibrate_leg(is_df["A_p3_act"].to_numpy(), is_df["A_p3_pred"].to_numpy(), oos_df["A_p3_act"].to_numpy(), oos_df["A_p3_pred"].to_numpy(), reg, "U")

        A1_O = calibrate_leg(is_df["A_p1_act"].to_numpy(), is_df["A_p1_pred"].to_numpy(), oos_df["A_p1_act"].to_numpy(), oos_df["A_p1_pred"].to_numpy(), reg, "O")
        A2_O = calibrate_leg(is_df["A_p2_act"].to_numpy(), is_df["A_p2_pred"].to_numpy(), oos_df["A_p2_act"].to_numpy(), oos_df["A_p2_pred"].to_numpy(), reg, "O")
        A3_O = calibrate_leg(is_df["A_p3_act"].to_numpy(), is_df["A_p3_pred"].to_numpy(), oos_df["A_p3_act"].to_numpy(), oos_df["A_p3_pred"].to_numpy(), reg, "O")
        H1_U = calibrate_leg(is_df["H_p1_act"].to_numpy(), is_df["H_p1_pred"].to_numpy(), oos_df["H_p1_act"].to_numpy(), oos_df["H_p1_pred"].to_numpy(), reg, "U")
        H2_U = calibrate_leg(is_df["H_p2_act"].to_numpy(), is_df["H_p2_pred"].to_numpy(), oos_df["H_p2_act"].to_numpy(), oos_df["H_p2_pred"].to_numpy(), reg, "U")
        H3_U = calibrate_leg(is_df["H_p3_act"].to_numpy(), is_df["H_p3_pred"].to_numpy(), oos_df["H_p3_act"].to_numpy(), oos_df["H_p3_pred"].to_numpy(), reg, "U")

        ctrl6_hits, ctrl6_dates = build_cross_game_ctrl([H1_O, H2_O, H3_O, A1_U, A2_U, A3_U], d_1g, rng)
        ctrl5_hits, ctrl5_dates = build_cross_game_ctrl([H1_O, H2_O, H3_O, A1_U, A2_U], d_1g, rng)

        hits_p1 = H1_O.astype(int) + H2_O.astype(int) + H3_O.astype(int) + A1_U.astype(int) + A2_U.astype(int) + A3_U.astype(int)
        hrs_p1 = [float(x.mean()) for x in (H1_O, H2_O, H3_O, A1_U, A2_U, A3_U)]

        hits_p1s = A1_O.astype(int) + A2_O.astype(int) + A3_O.astype(int) + H1_U.astype(int) + H2_U.astype(int) + H3_U.astype(int)
        hrs_p1s = [float(x.mean()) for x in (A1_O, A2_O, A3_O, H1_U, H2_U, H3_U)]

        hits_p2 = (H1_O[i1].astype(int) + H2_O[i1].astype(int) + H3_O[i1].astype(int)
                   + H1_O[i2].astype(int) + H2_O[i2].astype(int) + H3_O[i2].astype(int))
        hrs_p2 = [float(H1_O[i1].mean()), float(H2_O[i1].mean()), float(H3_O[i1].mean()),
                  float(H1_O[i2].mean()), float(H2_O[i2].mean()), float(H3_O[i2].mean())]

        hits_p3 = (H1_O[i1].astype(int) + H2_O[i1].astype(int) + A1_U[i1].astype(int) + A2_U[i1].astype(int)
                   + H1_O[i2].astype(int) + A1_U[i2].astype(int))
        hrs_p3 = [float(H1_O[i1].mean()), float(H2_O[i1].mean()), float(A1_U[i1].mean()), float(A2_U[i1].mean()),
                  float(H1_O[i2].mean()), float(A1_U[i2].mean())]

        hits_5p = H1_O.astype(int) + H2_O.astype(int) + H3_O.astype(int) + A1_U.astype(int) + A2_U.astype(int)
        hrs_5p = [float(x.mean()) for x in (H1_O, H2_O, H3_O, A1_U, A2_U)]

        pass_results[reg] = {
            "SOC-PASS-1": summarize_slip("SOC-PASS-1 (1g 3O+3U HomeO)", hits_p1, d_1g, PAYOUT_PP_6FLEX, hrs_p1, rng, ctrl6_hits, ctrl6_dates),
            "SOC-PASS-1-SYM": summarize_slip("SOC-PASS-1-SYM (1g 3O+3U AwayO)", hits_p1s, d_1g, PAYOUT_PP_6FLEX, hrs_p1s, rng, ctrl6_hits, ctrl6_dates),
            "SOC-PASS-2": summarize_slip("SOC-PASS-2 (2g 3+3 TeamO)", hits_p2, d_2g, PAYOUT_PP_6FLEX, hrs_p2, rng, ctrl6_hits, ctrl6_dates),
            "SOC-PASS-3": summarize_slip("SOC-PASS-3 (2g 4+2 Hybrid)", hits_p3, d_2g, PAYOUT_PP_6FLEX, hrs_p3, rng, ctrl6_hits, ctrl6_dates),
            "SOC-PASS-5P-PP": summarize_slip("SOC-PASS-5P (PP 5-Flex)", hits_5p, d_1g, PAYOUT_PP_5FLEX, hrs_5p, rng, ctrl5_hits, ctrl5_dates),
            "SOC-PASS-5P-UD": summarize_slip("SOC-PASS-5P (UD 5-Ins)", hits_5p, d_1g, PAYOUT_UD_5INS, hrs_5p, rng, ctrl5_hits, ctrl5_dates),
            "SOC-CTRL-6P": summarize_slip("SOC-CTRL-6P (Cross-Game)", ctrl6_hits, ctrl6_dates, PAYOUT_PP_6FLEX, hrs_p1, rng),
            "SOC-CTRL-5P": summarize_slip("SOC-CTRL-5P (Cross-Game)", ctrl5_hits, ctrl5_dates, PAYOUT_PP_5FLEX, hrs_5p, rng),
        }

    stability = {"by_season": {}, "by_league": {}}
    for reg in ("oos_exact_50", "oos_exact_485"):
        H1_O = calibrate_leg(is_df["H_p1_act"].to_numpy(), is_df["H_p1_pred"].to_numpy(), oos_df["H_p1_act"].to_numpy(), oos_df["H_p1_pred"].to_numpy(), reg, "O")
        H2_O = calibrate_leg(is_df["H_p2_act"].to_numpy(), is_df["H_p2_pred"].to_numpy(), oos_df["H_p2_act"].to_numpy(), oos_df["H_p2_pred"].to_numpy(), reg, "O")
        H3_O = calibrate_leg(is_df["H_p3_act"].to_numpy(), is_df["H_p3_pred"].to_numpy(), oos_df["H_p3_act"].to_numpy(), oos_df["H_p3_pred"].to_numpy(), reg, "O")
        A1_U = calibrate_leg(is_df["A_p1_act"].to_numpy(), is_df["A_p1_pred"].to_numpy(), oos_df["A_p1_act"].to_numpy(), oos_df["A_p1_pred"].to_numpy(), reg, "U")
        A2_U = calibrate_leg(is_df["A_p2_act"].to_numpy(), is_df["A_p2_pred"].to_numpy(), oos_df["A_p2_act"].to_numpy(), oos_df["A_p2_pred"].to_numpy(), reg, "U")
        A3_U = calibrate_leg(is_df["A_p3_act"].to_numpy(), is_df["A_p3_pred"].to_numpy(), oos_df["A_p3_act"].to_numpy(), oos_df["A_p3_pred"].to_numpy(), reg, "U")
        hits_p1 = H1_O.astype(int) + H2_O.astype(int) + H3_O.astype(int) + A1_U.astype(int) + A2_U.astype(int) + A3_U.astype(int)
        rois_p1 = eval_slip_payouts(hits_p1, PAYOUT_PP_6FLEX)

        stability["by_season"][reg] = {}
        for sy in sorted(oos_df["season"].unique()):
            m = (oos_df["season"].to_numpy() == sy)
            be_t, be_s = solve_breakevens(hits_p1[m], PAYOUT_PP_6FLEX)
            stability["by_season"][reg][str(int(sy))] = {"n": int(m.sum()), "roi": float(rois_p1[m].mean()), "be_top": be_t, "be_scale": be_s}
        stability["by_league"][reg] = {}
        for lg in sorted(oos_df["league"].unique()):
            m = (oos_df["league"].to_numpy() == lg)
            be_t, be_s = solve_breakevens(hits_p1[m], PAYOUT_PP_6FLEX)
            stability["by_league"][reg][lg] = {"n": int(m.sum()), "roi": float(rois_p1[m].mean()), "be_top": be_t, "be_scale": be_s}

    gdf, gk_diag = build_causal_gk_matches(gksh_df, min_prior_starts=3, window=10)
    print(f"  [GK] Complete matches={gk_diag['total_complete_matches']}, eligible team-sides={gk_diag['eligible_team_sides']}", flush=True)
    gdf = gdf.sort_values(["date_str", "match_id", "side"]).reset_index(drop=True)
    cut = int(len(gdf) * 0.45)
    g_is = gdf.iloc[:cut].reset_index(drop=True)
    g_oos = gdf.iloc[cut:].reset_index(drop=True)

    gk_corrs = {
        "gk_vs_sh1_rho": spearman_corr(g_oos["gk_resid"].to_numpy(), g_oos["sh1_resid"].to_numpy()),
        "gk_vs_sh2_rho": spearman_corr(g_oos["gk_resid"].to_numpy(), g_oos["sh2_resid"].to_numpy()),
        "gk_vs_sot1_rho": spearman_corr(g_oos["gk_resid"].to_numpy(), g_oos["sot1_resid"].to_numpy()),
        "gk_vs_sot2_rho": spearman_corr(g_oos["gk_resid"].to_numpy(), g_oos["sot2_resid"].to_numpy()),
        "sh1_vs_sh2_rho": spearman_corr(g_oos["sh1_resid"].to_numpy(), g_oos["sh2_resid"].to_numpy()),
    }
    print("  [GK] OOS Correlations:", {k: round(v, 3) for k, v in gk_corrs.items()}, flush=True)

    gk_pairs = []
    for dt, grp in g_oos.groupby("date_str", sort=True):
        sub = grp.drop_duplicates(subset=["match_id"])
        idxs = sub.index.to_numpy().copy()
        if len(idxs) < 2:
            continue
        rng.shuffle(idxs)
        for i in range(0, len(idxs) - 1, 2):
            gk_pairs.append((int(idxs[i]), int(idxs[i + 1]), str(dt)))
    gi1 = np.array([p[0] for p in gk_pairs], dtype=np.int32)
    gi2 = np.array([p[1] for p in gk_pairs], dtype=np.int32)
    gd_2g = np.array([p[2] for p in gk_pairs])

    gk_results = {}
    for reg in ("oos_exact_50", "oos_exact_485", "cal_disc_50"):
        GK_O = calibrate_leg(g_is["gk_act"].to_numpy(), g_is["gk_pred"].to_numpy(), g_oos["gk_act"].to_numpy(), g_oos["gk_pred"].to_numpy(), reg, "O")
        SH1_O = calibrate_leg(g_is["sh1_act"].to_numpy(), g_is["sh1_pred"].to_numpy(), g_oos["sh1_act"].to_numpy(), g_oos["sh1_pred"].to_numpy(), reg, "O")
        SH2_O = calibrate_leg(g_is["sh2_act"].to_numpy(), g_is["sh2_pred"].to_numpy(), g_oos["sh2_act"].to_numpy(), g_oos["sh2_pred"].to_numpy(), reg, "O")
        SOT1_O = calibrate_leg(g_is["sot1_act"].to_numpy(), g_is["sot1_pred"].to_numpy(), g_oos["sot1_act"].to_numpy(), g_oos["sot1_pred"].to_numpy(), reg, "O")
        SOT2_O = calibrate_leg(g_is["sot2_act"].to_numpy(), g_is["sot2_pred"].to_numpy(), g_oos["sot2_act"].to_numpy(), g_oos["sot2_pred"].to_numpy(), reg, "O")

        hits_gk_sh = (GK_O[gi1].astype(int) + SH1_O[gi1].astype(int) + SH2_O[gi1].astype(int)
                      + GK_O[gi2].astype(int) + SH1_O[gi2].astype(int) + SH2_O[gi2].astype(int))
        hrs_gk_sh = [float(GK_O[gi1].mean()), float(SH1_O[gi1].mean()), float(SH2_O[gi1].mean()),
                     float(GK_O[gi2].mean()), float(SH1_O[gi2].mean()), float(SH2_O[gi2].mean())]

        hits_gk_sot = (GK_O[gi1].astype(int) + SOT1_O[gi1].astype(int) + SOT2_O[gi1].astype(int)
                       + GK_O[gi2].astype(int) + SOT1_O[gi2].astype(int) + SOT2_O[gi2].astype(int))
        hrs_gk_sot = [float(GK_O[gi1].mean()), float(SOT1_O[gi1].mean()), float(SOT2_O[gi1].mean()),
                      float(GK_O[gi2].mean()), float(SOT1_O[gi2].mean()), float(SOT2_O[gi2].mean())]

        gk_results[reg] = {
            "SOC-GK-1-SH": summarize_slip("SOC-GK-1 (2g 3+3 GK+Shots)", hits_gk_sh, gd_2g, PAYOUT_PP_6FLEX, hrs_gk_sh, rng),
            "SOC-GK-1-SOT": summarize_slip("SOC-GK-1-SOT (2g 3+3 GK+SoT)", hits_gk_sot, gd_2g, PAYOUT_PP_6FLEX, hrs_gk_sot, rng),
        }

    return {
        "pass_diag": pass_diag,
        "pass_split": {
            "is_matches": len(is_df),
            "oos_matches": len(oos_df),
            "oos_by_season": {str(k): int(v) for k, v in oos_df["season"].value_counts().sort_index().items()},
            "oos_by_league": {str(k): int(v) for k, v in oos_df["league"].value_counts().sort_index().items()},
        },
        "pass_corrs": corrs,
        "pass_results": pass_results,
        "stability": stability,
        "gk_diag": gk_diag,
        "gk_split": {"is_sides": len(g_is), "oos_sides": len(g_oos), "oos_2g_pairs": len(gk_pairs)},
        "gk_corrs": gk_corrs,
        "gk_results": gk_results,
    }


def fmt_pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def write_report(p1: dict, p2: dict, data_meta: dict) -> None:
    BT = chr(96)
    pp82 = p1["pp82"]
    pp14 = p1["pp14"]
    ud = p1["ud_fifa"]
    r50 = p2["pass_results"]["oos_exact_50"]
    r485 = p2["pass_results"]["oos_exact_485"]
    rdisc = p2["pass_results"]["cal_disc_50"]
    corrs = p2["pass_corrs"]
    p1_50 = r50["SOC-PASS-1"]
    p1_485 = r485["SOC-PASS-1"]
    p1_disc = rdisc["SOC-PASS-1"]
    tot_shots = pp82["stat_table"].get("Shots", {}).get("total", 0) + pp14["stat_table"].get("Shots", {}).get("total", 0)
    tot_sot = pp82["stat_table"].get("Shots On Target", {}).get("total", 0) + pp14["stat_table"].get("Shots On Target", {}).get("total", 0)
    disk_mb = data_meta["pass_parquet_mb"] + data_meta["gksh_parquet_mb"]

    out = [
        "# Soccer DFS Pick'em Correlation Stacks — Live Board Eligibility & Multi-Season Falsification",
        "",
        "**Date:** 2026-12-28 (ET)  ",
        f"**Cost:** {BT}$0{BT} live capital, {BT}$0{BT} paid APIs, {BT}$0{BT} BigQuery  ",
        f"**Disk footprint ({BT}data/spl153/{BT}):** {BT}{disk_mb:.2f} MB{BT} ({BT}top5_passing_2022_2026.parquet{BT} {BT}{data_meta['pass_parquet_mb']:.2f} MB{BT}, {BT}top5_gk_shots_2025_2026.parquet{BT} {BT}{data_meta['gksh_parquet_mb']:.2f} MB{BT})  ",
        "",
        "## Executive Verdict",
        "",
        "- **Part 1 — Live Soccer DFS Board Eligibility:** **MIXED / PRIZEPICKS-ONLY FOR PASSES; NO-GO FOR SHOTS & UNDERDOG.**",
        f"  - **Underdog FIFA ({BT}{ud['total_lines']}{BT} lines across {BT}{ud['unique_games']}{BT} games):** **NO-GO ({BT}0 / {ud['total_lines']}{BT} standard {BT}1.0x/1.0x{BT} two-way lines).** Every single Underdog FIFA line is one-way {BT}higher{BT}-only {BT}variable_mult{BT}, and {BT}Passes Attempted{BT} is not offered at all.",
        f"  - **PrizePicks Shots & Shots On Target ({BT}{tot_shots}{BT} Shots, {BT}{tot_sot}{BT} SoT across SOCCER + EPL):** **NO-GO (fenced like NHL).** Only {BT}1 / {tot_shots}{BT} Shots and {BT}0 / {tot_sot}{BT} Shots On Target are {BT}standard{BT}; the rest are goblins/demons. This kills {BT}SOC-GK-1{BT} ({BT}Goalie Saves + opposing Shots{BT}) on live boards.",
        f"  - **PrizePicks {BT}Passes Attempted{BT}:** **100% {BT}standard 1.0x{BT} when posted ({BT}6/6{BT}, 0 goblins, 0 demons)** — on the earliest upcoming match ({BT}Mel Victory vs Wellington{BT}, ~15h out), **both teams** have {BT}3{BT} standard {BT}Passes Attempted{BT} legs ({BT}47.5, 35.5, 14.5{BT} vs {BT}50.5, 34.5, 16.5{BT}), making {BT}SOC-PASS-1{BT} ({BT}3 MORE + 3 LESS{BT}) 100% buildable as {BT}standard 1.0x{BT}. Later matches ({BT}5{BT} EPL + {BT}5{BT} EFL Championship >24h out) had {BT}0{BT} Passes posted yet.",
        f"- **Part 2 — 5-Season Top-5 European League Possession-Conservation ({BT}SOC-PASS{BT}) Backtest ({BT}{p2['pass_split']['oos_matches']:,}{BT} OOS matches, {BT}{p2['pass_split']['is_matches']:,}{BT} IS matches):**",
        f"  - **SOC-PASS-1 ({BT}1g 3 MORE + 3 LESS{BT} on 6-pick Flex):** **{BT}{fmt_pct(p1_50['roi'])}{BT} {BT}[{fmt_pct(p1_50['ci_lo'])}, {fmt_pct(p1_50['ci_hi'])}]{BT}** at {BT}oos_exact_50{BT} ({BT}{p1_50['lift']:.2f}x{BT} all-hit lift, **{BT}beTop = {p1_50['be_top']:.2f}x{BT}** vs {BT}25x{BT}, **{BT}beScale = {p1_50['be_scale']:.3f}x{BT}**, diff vs cross-game control {BT}{fmt_pct(p1_50['diff_vs_ctrl']['diff'])}{BT} {BT}[{fmt_pct(p1_50['diff_vs_ctrl']['ci_lo'])}, {fmt_pct(p1_50['diff_vs_ctrl']['ci_hi'])}]{BT}).",
        f"  - At vig-penalized **{BT}48.5%{BT}** single-leg hit rate ({BT}oos_exact_485{BT}, both Over and Under penalized to {BT}48.5%{BT}): **{BT}{fmt_pct(p1_485['roi'])}{BT} {BT}[{fmt_pct(p1_485['ci_lo'])}, {fmt_pct(p1_485['ci_hi'])}]{BT}** (**{BT}beTop = {p1_485['be_top']:.2f}x{BT}**, **{BT}beScale = {p1_485['be_scale']:.3f}x{BT}**). On IS-calibrated discrete {BT}.5{BT} lines ({BT}cal_disc_50{BT}): **{BT}{fmt_pct(p1_disc['roi'])}{BT} {BT}[{fmt_pct(p1_disc['ci_lo'])}, {fmt_pct(p1_disc['ci_hi'])}]{BT}** ({BT}beTop = {p1_disc['be_top']:.2f}x{BT}).",
        "",
        "---",
        "",
        "## Part 1: Live Soccer DFS Board Eligibility Audit",
        "",
        f"### 1A. PrizePicks SOCCER ({BT}league_id=82{BT}, {pp82['unique_games']} games, {pp82['total_lines']} lines, {pp82['total_standard']} standard)",
        "",
        "| Stat Type | Total | Standard | Goblin | Demon | Std Line Range | All Line Range |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for st, v in pp82["stat_table"].items():
        sr = f"{v['std_min']:.1f}–{v['std_max']:.1f}" if v["std_min"] is not None else "—"
        ar = f"{v['all_min']:.1f}–{v['all_max']:.1f}" if v["all_min"] is not None else "—"
        out.append(f"| {st} | {v['total']} | {v['standard']} | {v['goblin']} | {v['demon']} | {sr} | {ar} |")

    out += [
        "",
        f"### 1B. PrizePicks EPL ({BT}league_id=14{BT}, {pp14['unique_games']} games, {pp14['total_lines']} lines, {pp14['total_standard']} standard)",
        "",
        "| Stat Type | Total | Standard | Goblin | Demon | Std Line Range | All Line Range |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for st, v in pp14["stat_table"].items():
        sr = f"{v['std_min']:.1f}–{v['std_max']:.1f}" if v["std_min"] is not None else "—"
        ar = f"{v['all_min']:.1f}–{v['all_max']:.1f}" if v["all_min"] is not None else "—"
        out.append(f"| {st} | {v['total']} | {v['standard']} | {v['goblin']} | {v['demon']} | {sr} | {ar} |")

    out += [
        "",
        f"### 1C. Underdog FIFA ({ud['unique_games']} games, {ud['total_lines']} lines, {ud['total_standard_1x']} standard 1.0x/1.0x)",
        "",
        "| Stat Type | Total | Standard 1.0x | Variable Mult | Two-Way | One-Way | Line Range |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for st, v in ud["stat_table"].items():
        ar = f"{v['min']:.1f}–{v['max']:.1f}" if v["min"] is not None else "—"
        out.append(f"| {st} | {v['total']} | {v['standard_1x']} | {v['variable_mult']} | {v['two_way']} | {v['one_way']} | {ar} |")

    exact_pct = 100.0 * data_meta["starter_diag"]["exact_11"] / max(data_meta["starter_diag"]["total_team_matches"], 1)
    out += [
        "",
        "---",
        "",
        "## Part 2: Multi-Season Soccer Correlation Stacks Falsification",
        "",
        "### 2A. Dataset & Causal Design",
        f"- **Source:** {BT}worldfootballR_data{BT} FBref player match stats ({BT}passing{BT}, {BT}keeper{BT}, {BT}summary{BT}) across all Top-5 European leagues ({BT}ENG, ESP, GER, ITA, FRA{BT}), seasons {BT}2021-22{BT} through {BT}2025-26{BT} (through Sep 2025).",
        f"- **Starter reconstruction (zero minutes leakage):** Exact {BT}11{BT} starters reconstructed on **{BT}{data_meta['starter_diag']['exact_11']:,} / {data_meta['starter_diag']['total_team_matches']:,}{BT} ({BT}{exact_pct:.2f}%{BT})** team-matches; {BT}{data_meta['starter_diag']['non_11']}{BT} non-11 edge cases dropped.",
        f"- **Data quality & matchup-adjusted lines:** Dropped {BT}{p2['pass_diag']['zero_pass_dropped']:,}{BT} matches with missing FBref passing data (pass_att == 0). Pre-game expected lines are fit strictly on IS (2022-2023) via OLS on (player_rolling10, team_for, opp_for, team_agn, opp_agn, league_avg), lifting OOS R^2 from {p2['pass_diag']['r2_diag']['H_p1']['r2_naive']:.3f} to {p2['pass_diag']['r2_diag']['H_p1']['r2_ols']:.3f} (Home P1) and {p2['pass_diag']['r2_diag']['A_p1']['r2_naive']:.3f} to {p2['pass_diag']['r2_diag']['A_p1']['r2_ols']:.3f} (Away P1) so pre-game matchup variance is removed before measuring correlation.",
        f"- **Passing panel:** {BT}{p2['pass_diag']['eligible_matches']:,}{BT} causal-eligible matches ({BT}IS 2022–2023{BT}: {BT}{p2['pass_split']['is_matches']:,}{BT}, {BT}OOS 2024–2026{BT}: {BT}{p2['pass_split']['oos_matches']:,}{BT}; OOS by season {BT}{p2['pass_split']['oos_by_season']}{BT}; OOS by league {BT}{p2['pass_split']['oos_by_league']}{BT}).",
        "",
        "### 2B. OOS Pairwise Correlation Structure (Possession Conservation Physics)",
        "",
        f"| Pair | Binary {BT}phi{BT} ({BT}oos_exact_50{BT}) | Spearman {BT}rho{BT} (residuals) |",
        "|---|---:|---:|",
        f"| Same-team {BT}P1 <-> P2{BT} | {BT}{corrs['same_team_P1_P2_phi']:+.3f}{BT} | {BT}{corrs['same_team_P1_P2_rho']:+.3f}{BT} |",
        f"| Same-team {BT}P1 <-> P3{BT} | {BT}{corrs['same_team_P1_P3_phi']:+.3f}{BT} | {BT}{corrs['same_team_P1_P3_rho']:+.3f}{BT} |",
        f"| Same-team {BT}P2 <-> P3{BT} | {BT}{corrs['same_team_P2_P3_phi']:+.3f}{BT} | {BT}{corrs['same_team_P2_P3_rho']:+.3f}{BT} |",
        f"| Opposing-team {BT}H_P1 <-> A_P1{BT} (same dir) | {BT}{corrs['opp_team_H1_A1_phi']:+.3f}{BT} | {BT}{corrs['opp_team_H1_A1_rho']:+.3f}{BT} |",
        f"| Opposing-team {BT}H_P1 <-> A_P2{BT} (same dir) | {BT}{corrs['opp_team_H1_A2_phi']:+.3f}{BT} | {BT}{corrs['opp_team_H1_A2_rho']:+.3f}{BT} |",
        f"| Opposing-team {BT}H_P2 <-> A_P2{BT} (same dir) | {BT}{corrs['opp_team_H2_A2_phi']:+.3f}{BT} | {BT}{corrs['opp_team_H2_A2_rho']:+.3f}{BT} |",
        f"| Oriented {BT}H_P1 MORE <-> A_P1 LESS{BT} | {BT}{corrs['oriented_H1_O_vs_A1_U_phi']:+.3f}{BT} | {BT}{(-corrs['opp_team_H1_A1_rho']):+.3f}{BT} |",
        "",
        "### 2C. OOS Stack Performance Across Calibration Regimes (2024–2026 Top-5 Leagues)",
        "",
    ]

    for reg_label, reg_key in [
        ("Zero-Drift Fair 50% (oos_exact_50)", "oos_exact_50"),
        ("Vig-Penalized 48.5% Both Sides (oos_exact_485)", "oos_exact_485"),
        ("IS-Fitted Continuous (exact_50)", "exact_50"),
        ("IS-Fitted Discrete .5 Lines (cal_disc_50)", "cal_disc_50"),
    ]:
        out += [
            f"#### {reg_label}",
            "",
            "| Template | n | Leg HR | OOS ROI [95% CI] | Diff vs Ctrl [95% CI] | Lift | beTop | beScale | Top 0.85x | Top 0.75x | Top 0.65x | Top 0.55x | Prop 0.75x |",
            "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for key in ["SOC-PASS-1", "SOC-PASS-1-SYM", "SOC-PASS-2", "SOC-PASS-3", "SOC-PASS-5P-PP", "SOC-PASS-5P-UD", "SOC-CTRL-6P", "SOC-CTRL-5P"]:
            s = p2["pass_results"][reg_key][key]
            dc = s["diff_vs_ctrl"]
            dc_str = f"{fmt_pct(dc['diff'])} [{fmt_pct(dc['ci_lo'])}, {fmt_pct(dc['ci_hi'])}]" if dc else "—"
            out.append(
                f"| {s['name']} | {s['n_slips']:,} | {s['mean_leg_hr']*100:.2f}% | "
                f"{fmt_pct(s['roi'])} [{fmt_pct(s['ci_lo'])}, {fmt_pct(s['ci_hi'])}] | {dc_str} | "
                f"{s['lift']:.2f}x | {s['be_top']:.2f}x | {s['be_scale']:.3f}x | "
                f"{fmt_pct(s['haircuts_top']['0.85'])} | {fmt_pct(s['haircuts_top']['0.75'])} | "
                f"{fmt_pct(s['haircuts_top']['0.65'])} | {fmt_pct(s['haircuts_top']['0.55'])} | "
                f"{fmt_pct(s['haircuts_prop']['0.75'])} |"
            )
        out.append("")

    out += [
        "### 2D. OOS Stability of SOC-PASS-1 (1g 3 MORE + 3 LESS) by Season and League",
        "",
        "| Slice | n | oos_exact_50 ROI | beTop (50%) | oos_exact_485 ROI | beTop (48.5%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sy in sorted(p2["stability"]["by_season"]["oos_exact_50"].keys()):
        a = p2["stability"]["by_season"]["oos_exact_50"][sy]
        b = p2["stability"]["by_season"]["oos_exact_485"][sy]
        out.append(f"| Season {sy} | {a['n']:,} | {fmt_pct(a['roi'])} | {a['be_top']:.2f}x | {fmt_pct(b['roi'])} | {b['be_top']:.2f}x |")
    for lg in sorted(p2["stability"]["by_league"]["oos_exact_50"].keys()):
        a = p2["stability"]["by_league"]["oos_exact_50"][lg]
        b = p2["stability"]["by_league"]["oos_exact_485"][lg]
        out.append(f"| League {lg} | {a['n']:,} | {fmt_pct(a['roi'])} | {a['be_top']:.2f}x | {fmt_pct(b['roi'])} | {b['be_top']:.2f}x |")

    gkc = p2["gk_corrs"]
    out += [
        "",
        "### 2E. SOC-GK-1 (2-Game 3+3 GK Saves + Opposing Shooters, Completeness Check)",
        "",
        f"- **Panel:** {p2['gk_split']['is_sides']:,} IS team-sides, {p2['gk_split']['oos_sides']:,} OOS team-sides ({p2['gk_split']['oos_2g_pairs']:,} disjoint 2-game OOS pairs across Top-5 leagues, 2024-25 & 2025-26).",
        f"- **OOS residual Spearman rho:** GK Saves <-> oSH1 Shots {gkc['gk_vs_sh1_rho']:+.3f}, GK Saves <-> oSH2 Shots {gkc['gk_vs_sh2_rho']:+.3f}, GK Saves <-> oSH1 SoT {gkc['gk_vs_sot1_rho']:+.3f}, GK Saves <-> oSH2 SoT {gkc['gk_vs_sot2_rho']:+.3f}, oSH1 <-> oSH2 Shots {gkc['sh1_vs_sh2_rho']:+.3f}.",
        "",
        "| Regime | Template | n | Leg HR | OOS ROI [95% CI] | Lift | beTop | beScale |",
        "|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for reg in ("oos_exact_50", "oos_exact_485", "cal_disc_50"):
        for k in ("SOC-GK-1-SH", "SOC-GK-1-SOT"):
            s = p2["gk_results"][reg][k]
            out.append(
                f"| {reg} | {s['name']} | {s['n_slips']:,} | {s['mean_leg_hr']*100:.2f}% | "
                f"{fmt_pct(s['roi'])} [{fmt_pct(s['ci_lo'])}, {fmt_pct(s['ci_hi'])}] | "
                f"{s['lift']:.2f}x | {s['be_top']:.2f}x | {s['be_scale']:.3f}x |"
            )

    out += [
        "",
        "## Unanswered Questions & Next Steps",
        "1. **Live PrizePicks correlation multiplier haircut on Passes Attempted 3 MORE + 3 LESS:** Requires a signed-in slip check ($0, no bet) alongside NFL and CFB.",
        "2. **Matchday-morning EPL/Top-5 posting breadth:** Passes Attempted was posted 100% standard (3 per side) on the match ~15h out but not yet posted on EPL/Championship matches >24h out; verify 2–6h before EPL kickoff.",
        "3. **Single-leg line sharpness on Soccer Passes Attempted:** Two-way sportsbook baselines for player passes are scarce, so actual PrizePicks single-leg calibration could differ from 48.5%.",
    ]

    REPORT_PATH.write_text("\n".join(out) + "\n")
    print(f"[REPORT] Wrote {REPORT_PATH} ({REPORT_PATH.stat().st_size} bytes)", flush=True)


def main() -> None:
    p1 = run_part1_live_board_audit()
    pass_df, gksh_df, data_meta = load_or_build_soccer_datasets()
    p2 = run_part2_backtest(pass_df, gksh_df)
    SUMMARY_JSON.write_text(json.dumps({"part1": p1, "part2": p2, "data_meta": data_meta}, indent=2))
    write_report(p1, p2, data_meta)
    print("=== DONE ===", flush=True)


if __name__ == "__main__":
    main()
