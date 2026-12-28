#!/usr/bin/env python3
"""Live-slate $0 falsification audit of retail-capped player prop +EV:
1. Fixed-payout DFS Pick'em (PrizePicks standard & Underdog 1.0x standard) vs devigged
   sportsbook fair probabilities (Pinnacle sharp benchmark + multi-book consensus).
2. Soft US/retail sportsbooks (FanDuel, BetRivers/Kambi, Bovada main & alt lines) vs
   Pinnacle sharp devigged fair value and leave-one-out (LOO) multi-book consensus.
3. Multi-snapshot (~5 min spaced) staleness and lead-lag persistence check.

Read-only public unauthenticated HTTP GETs only. $0 live capital, $0 paid APIs, $0 BigQuery.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import gzip
import json
import math
import os
import re
import statistics
import time
import unicodedata
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import requests
from scipy.optimize import brentq

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}

TODAY_PREFIXES = ("2026-12-28", "2026-12-29")


# ---------------- Odds & Devigging ----------------

def american_to_decimal(odds: float) -> float:
    if odds > 0:
        return 1.0 + odds / 100.0
    return 1.0 + 100.0 / abs(odds)


def parse_american(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        v = int(round(val))
        return v if abs(v) >= 100 else None
    s = str(val).strip().upper()
    if s in ("EVEN", "EV"):
        return 100
    s = s.replace("+", "")
    try:
        v = int(round(float(s)))
        return v if abs(v) >= 100 else None
    except ValueError:
        return None


def devig_all(over_odds: int, under_odds: int) -> dict[str, float]:
    """Return raw implied probs, hold/overround, and mult/power/shin devigged p_over."""
    d_o = american_to_decimal(over_odds)
    d_u = american_to_decimal(under_odds)
    q_o = 1.0 / d_o
    q_u = 1.0 / d_u
    s = q_o + q_u
    overround = s - 1.0
    hold = overround / s if s > 0 else 0.0

    # 1. Multiplicative
    p_mult = q_o / s

    # 2. Power: q_o^k + q_u^k = 1
    if s <= 1.0 + 1e-12:
        p_power = p_mult
    else:
        try:
            k = brentq(lambda x: (q_o ** x) + (q_u ** x) - 1.0, 1.0, 50.0, xtol=1e-10)
            p_power = q_o ** k
        except Exception:
            p_power = p_mult

    # 3. Shin (1993): solve z in [0, 0.999) for sum p_i(z) = 1
    def shin_p(q: float, z: float) -> float:
        return (math.sqrt(z * z + 4.0 * (1.0 - z) * (q * q) / s) - z) / (2.0 * (1.0 - z))

    if s <= 1.0 + 1e-12:
        p_shin = p_mult
    else:
        try:
            z = brentq(lambda zz: shin_p(q_o, zz) + shin_p(q_u, zz) - 1.0, 0.0, 0.999, xtol=1e-10)
            p_shin = shin_p(q_o, z)
        except Exception:
            p_shin = p_mult

    return {
        "d_over": d_o,
        "d_under": d_u,
        "q_over": q_o,
        "q_under": q_u,
        "overround": overround,
        "hold": hold,
        "p_mult": p_mult,
        "p_power": p_power,
        "p_shin": p_shin,
        "p_min": min(p_mult, p_power, p_shin),
        "p_max": max(p_mult, p_power, p_shin),
    }


def dfs_flex_ev(p: float, n: int, payouts: dict[int, float]) -> float:
    """Expected payout multiplier (minus 1 = ROI) for an n-pick slip with i.i.d. win prob p."""
    ev = 0.0
    for k, mult in payouts.items():
        ev += math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k)) * mult
    return ev - 1.0


def solve_dfs_breakeven(n: int, payouts: dict[int, float]) -> float:
    return brentq(lambda p: dfs_flex_ev(p, n, payouts), 0.01, 0.999, xtol=1e-10)


# ---------------- Canonicalization ----------------

PLAYER_ALIASES = {
    "nic claxton": "nicolas claxton",
    "cam thomas": "cameron thomas",
    "cam johnson": "cameron johnson",
    "herb jones": "herbert jones",
    "hollywood brown": "marquise brown",
    "mitchell marner": "mitch marner",
    "alex ovechkin": "alexander ovechkin",
    "matt boldy": "matthew boldy",
    "zach werenski": "zachary werenski",
}


def norm_player(name: str) -> str:
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"\s*\([A-Z]{2,4}\)\s*$", "", s)
    s = s.lower().replace(".", " ").replace("'", "").replace("-", " ")
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\b([a-z])\s+([a-z])\b", r"\1\2", s)
    return PLAYER_ALIASES.get(s, s)


def norm_stat(sport: str, raw: str) -> str | None:
    s = raw.lower().strip()
    s = re.sub(r"\s+", " ", s)
    if any(
        tok in s
        for tok in (
            "quarter", "qtr", "1st half", "2nd half", "1st period", "2nd period", "3rd period",
            "1q", "1h", "1p", "first 3", "longest", "1st basket", "milestones", "(combo)",
            "fantasy", "two pointer", "2-point", "free throw", "fg ", "field goal",
            "offensive rebound", "defensive rebound", "blocked shot", "to score",
        )
    ):
        return None

    if sport == "NBA":
        if "attempted" in s:
            return None
        if any(k in s for k in (
            "pts+rebs+asts", "points, rebounds & assists", "points, rebounds and assists",
            "pts + reb + ast", "points + rebounds + assists", "pra",
        )):
            return "pts_reb_ast"
        if any(k in s for k in (
            "pts+rebs", "pts + reb", "points + rebounds", "points & rebounds", "points and rebounds",
        )):
            return "pts_reb"
        if any(k in s for k in (
            "pts+asts", "pts + ast", "points + assists", "points & assists", "points and assists",
        )):
            return "pts_ast"
        if any(k in s for k in (
            "rebs+asts", "reb + ast", "rebounds + assists", "rebounds & assists", "rebounds and assists",
        )):
            return "reb_ast"
        if any(k in s for k in ("blks+stls", "blocks + steals", "steals + blocks")):
            return "blk_stl"
        if any(k in s for k in ("3-pt made", "3-point", "3 points", "made threes", "three", "threes", "3pt")):
            return "threes"
        if s in ("points", "total points", "pts", "points scored by the player - including overtime"):
            return "points"
        if s in ("rebounds", "total rebounds", "reb", "rebounds by the player - including overtime"):
            return "rebounds"
        if s in ("assists", "total assists", "ast", "assists by the player - including overtime"):
            return "assists"
        if s in ("steals", "total steals"):
            return "steals"
        if s in ("blocks", "total blocks"):
            return "blocks"
        if s in ("turnovers", "total turnovers"):
            return "turnovers"
        return None

    if sport == "NFL":
        if any(k in s for k in ("pass+rush", "passing & rushing", "passing + rushing", "pass + rush")):
            return "pass_rush_yds"
        if any(k in s for k in ("rush+rec", "rushing & receiving", "rushing + receiving", "rush + rec")):
            return "rush_rec_yds"
        if any(k in s for k in ("passing yard", "pass yds", "passing yds", "pass yards")):
            return "pass_yds"
        if any(k in s for k in ("passing td", "pass td", "touchdown passes", "passing touchdown")):
            return "pass_tds"
        if any(k in s for k in ("pass attempt", "passing attempt")):
            return "pass_att"
        if any(k in s for k in ("pass completion", "passing completion", "completions")):
            return "pass_comp"
        if "interception" in s or s == "ints":
            return "interceptions"
        if any(k in s for k in ("rushing yard", "rush yds", "rushing yds", "rush yards")):
            return "rush_yds"
        if any(k in s for k in ("rush attempt", "rushing attempt", "carries")):
            return "rush_att"
        if any(k in s for k in ("receiving yard", "rec yds", "receiving yds", "rec yards")):
            return "rec_yds"
        if "reception" in s:
            return "receptions"
        if any(k in s for k in ("anytime td", "total touchdowns", "rush+rec tds", "touchdowns")):
            return "anytime_td"
        return None

    if sport == "NHL":
        if any(k in s for k in ("shots on goal", "total shots on goal")) or s == "shots":
            return "shots_on_goal"
        if "goalie save" in s or s in ("saves", "total saves"):
            return "saves"
        if s in ("goals", "total goals"):
            return "goals"
        if s in ("assists", "total assists"):
            return "assists"
        if s in ("points", "total points"):
            return "points"
        return None

    return None


@dataclass
class BookProp:
    book: str
    sport: str
    player_raw: str
    player: str
    stat: str
    line: float
    over_odds: int
    under_odds: int
    is_alt: bool = False
    event_name: str = ""


@dataclass
class DfsProp:
    venue: str
    sport: str
    player_raw: str
    player: str
    stat: str
    line: float
    tier: str  # "standard", "goblin", "demon", "variable_mult", "promo"
    over_mult: float = 1.0
    under_mult: float = 1.0


# ---------------- Fetchers ----------------

def safe_get_json(sess: requests.Session, url: str, timeout: int = 20, retries: int = 2) -> tuple[int, Any]:
    last_code = -1
    for attempt in range(retries + 1):
        try:
            r = sess.get(url, headers=HEADERS, timeout=timeout)
            last_code = r.status_code
            if r.status_code == 200:
                return 200, r.json()
            if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2.5 * (attempt + 1))
                continue
            return r.status_code, None
        except Exception:
            if attempt < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            return -1, None
    return last_code, None


def fetch_pinnacle(sess: requests.Session) -> tuple[list[BookProp], dict[str, Any]]:
    out: list[BookProp] = []
    meta: dict[str, Any] = {}
    leagues = [("NBA", 487), ("NFL", 889), ("NHL", 1456), ("NCAAB", 493)]
    for sport, lid in leagues:
        st1, ms = safe_get_json(sess, f"https://guest.api.arcadia.pinnacle.com/0.1/leagues/{lid}/matchups")
        st2, mkts = safe_get_json(sess, f"https://guest.api.arcadia.pinnacle.com/0.1/leagues/{lid}/markets/straight")
        if st1 != 200 or st2 != 200 or not ms or not mkts:
            meta[sport] = {"status": (st1, st2), "count": 0}
            continue
        m_by_id = {}
        for m in ms:
            if m.get("type") == "special" and m.get("special", {}).get("category") == "Player Props":
                start = m.get("startTime") or ""
                if start and not start.startswith(TODAY_PREFIXES):
                    continue
                m_by_id[m["id"]] = m

        cnt = 0
        for mk in mkts:
            mid = mk.get("matchupId")
            if mid not in m_by_id:
                continue
            if mk.get("status") == "offline":
                continue
            m = m_by_id[mid]
            desc = m.get("special", {}).get("description") or ""
            match = re.match(r"^(.+?)\s+(Total .+)$", desc)
            if not match:
                continue
            player_raw, stat_raw = match.group(1).strip(), match.group(2).strip()
            stat = norm_stat(sport, stat_raw)
            if not stat:
                continue
            parts = {p["id"]: (p.get("name") or "").lower() for p in m.get("participants", [])}
            prices = mk.get("prices") or []
            over_p = under_p = None
            line_val = None
            for pr in prices:
                side = parts.get(pr.get("participantId"), "")
                o = parse_american(pr.get("price"))
                pts = pr.get("points")
                if o is None or pts is None:
                    continue
                if side == "over":
                    over_p = o
                    line_val = float(pts)
                elif side == "under":
                    under_p = o
            if over_p is not None and under_p is not None and line_val is not None:
                out.append(BookProp(
                    book="pinnacle", sport=sport, player_raw=player_raw,
                    player=norm_player(player_raw), stat=stat, line=round(line_val, 2),
                    over_odds=over_p, under_odds=under_p, is_alt=False, event_name=desc,
                ))
                cnt += 1
        meta[sport] = {"status": 200, "count": cnt}
    return out, meta


def fetch_fanduel(sess: requests.Session) -> tuple[list[BookProp], dict[str, Any]]:
    out: list[BookProp] = []
    meta: dict[str, Any] = {}
    sport_tabs = {
        "NBA": ("nba", ["player-points", "player-rebounds", "player-assists", "player-threes", "player-combos"]),
        "NFL": ("nfl", ["passing-props", "receiving-props", "rushing-props"]),
        "NHL": ("nhl", ["goals", "shots"]),
    }
    seen_keys = set()
    for sport, (cid, tabs) in sport_tabs.items():
        st, d = safe_get_json(
            sess,
            f"https://sbapi.nj.sportsbook.fanduel.com/api/content-managed-page?page=CUSTOM&customPageId={cid}&_ak=FhMFpcPWXMeyZxOx",
        )
        if st != 200 or not d:
            meta[sport] = {"status": st, "events": 0, "count": 0}
            continue
        evs = [
            e for e in d.get("attachments", {}).get("events", {}).values()
            if " @ " in (e.get("name") or "") and (e.get("openDate") or "").startswith(TODAY_PREFIXES)
        ]
        cnt = 0
        for ev in evs:
            eid = ev["eventId"]
            ename = ev.get("name", "")
            for tab in tabs:
                st2, ep = safe_get_json(
                    sess,
                    f"https://sbapi.nj.sportsbook.fanduel.com/api/event-page?eventId={eid}&tab={tab}&_ak=FhMFpcPWXMeyZxOx",
                )
                if st2 != 200 or not ep:
                    continue
                mkts = ep.get("attachments", {}).get("markets", {})
                for mk in mkts.values():
                    if mk.get("marketStatus") not in (None, "OPEN"):
                        continue
                    runners = mk.get("runners") or []
                    if len(runners) != 2:
                        continue
                    mname = mk.get("marketName") or ""
                    r0n = runners[0].get("runnerName") or ""
                    r1n = runners[1].get("runnerName") or ""
                    if not ("Over" in r0n or "Over" in r1n):
                        continue
                    player_raw = ""
                    stat_raw = ""
                    if " - " in mname:
                        parts = mname.split(" - ", 1)
                        player_raw, stat_raw = parts[0].strip(), parts[1].strip()
                    else:
                        mm = re.match(r"^(.+?)\s+(Total Goals|Shots on Goal|Total Points|Total Assists|Points|Assists|Goals)$", mname)
                        if not mm:
                            continue
                        player_raw, stat_raw = mm.group(1).strip(), mm.group(2).strip()
                    if player_raw.lower() in ("total", "game", "match", ""):
                        continue
                    stat = norm_stat(sport, stat_raw)
                    if not stat:
                        continue
                    over_o = under_o = None
                    line_val = None
                    for rn in runners:
                        rname = rn.get("runnerName") or ""
                        h = rn.get("handicap")
                        ao = rn.get("winRunnerOdds", {}).get("americanDisplayOdds", {}).get("americanOdds")
                        o = parse_american(ao)
                        if o is None or h is None:
                            continue
                        if rname.endswith("Over") or rname == "Over":
                            over_o = o
                            line_val = float(h)
                        elif rname.endswith("Under") or rname == "Under":
                            under_o = o
                    if over_o is not None and under_o is not None and line_val is not None:
                        pnorm = norm_player(player_raw)
                        key = (sport, pnorm, stat, round(line_val, 2))
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        out.append(BookProp(
                            book="fanduel", sport=sport, player_raw=player_raw,
                            player=pnorm, stat=stat, line=round(line_val, 2),
                            over_odds=over_o, under_odds=under_o, is_alt=False, event_name=ename,
                        ))
                        cnt += 1
        meta[sport] = {"status": 200, "events": len(evs), "count": cnt}
    return out, meta


def fetch_betrivers(sess: requests.Session) -> tuple[list[BookProp], dict[str, Any]]:
    out: list[BookProp] = []
    meta: dict[str, Any] = {}
    sport_paths = {
        "NBA": "basketball/nba",
        "NFL": "american_football/nfl",
        "NHL": "ice_hockey/nhl",
    }
    seen_keys = set()
    for sport, path in sport_paths.items():
        st, d = safe_get_json(
            sess,
            f"https://eu-offering-api.kambicdn.com/offering/v2018/rsiuspa/listView/{path}.json?lang=en_US&market=US",
        )
        if st != 200 or not d:
            meta[sport] = {"status": st, "events": 0, "count": 0}
            continue
        evs = [
            e["event"] for e in d.get("events", [])
            if (e.get("event", {}).get("start") or "").startswith(TODAY_PREFIXES)
        ]
        cnt = 0
        for ev in evs:
            eid = ev["id"]
            ename = ev.get("name", "")
            st2, bo_doc = safe_get_json(
                sess,
                f"https://eu-offering-api.kambicdn.com/offering/v2018/rsiuspa/betoffer/event/{eid}.json?lang=en_US&market=US&includeParticipants=true",
            )
            if st2 != 200 or not bo_doc:
                continue
            for bo in bo_doc.get("betOffers", []):
                if bo.get("suspended"):
                    continue
                outs = bo.get("outcomes") or []
                if len(outs) != 2:
                    continue
                crit = bo.get("criterion", {}).get("label") or ""
                stat = norm_stat(sport, crit)
                if not stat:
                    continue
                over_o = under_o = None
                line_val = None
                player_raw = ""
                for o in outs:
                    if o.get("status") not in (None, "OPEN"):
                        continue
                    part = o.get("participant") or ""
                    if not part:
                        continue
                    player_raw = part
                    lbl = (o.get("label") or "").lower()
                    ao = parse_american(o.get("oddsAmerican"))
                    ln = o.get("line")
                    if ao is None or ln is None:
                        continue
                    if lbl == "over":
                        over_o = ao
                        line_val = float(ln) / 1000.0
                    elif lbl == "under":
                        under_o = ao
                if player_raw and over_o is not None and under_o is not None and line_val is not None:
                    pnorm = norm_player(player_raw)
                    key = (sport, pnorm, stat, round(line_val, 2))
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    out.append(BookProp(
                        book="betrivers", sport=sport, player_raw=player_raw,
                        player=pnorm, stat=stat, line=round(line_val, 2),
                        over_odds=over_o, under_odds=under_o, is_alt=False, event_name=ename,
                    ))
                    cnt += 1
        meta[sport] = {"status": 200, "events": len(evs), "count": cnt}
    return out, meta


def fetch_bovada(sess: requests.Session) -> tuple[list[BookProp], dict[str, Any]]:
    out: list[BookProp] = []
    meta: dict[str, Any] = {}
    sport_cfg = {
        "NBA": ("basketball/nba", {"Player Points", "Player Rebounds", "Assists & Threes", "Player Combos"}),
        "NFL": ("football/nfl", {"Passing Props", "Passing Yards", "Rushing Props", "Rushing Yards", "Receiving Props", "Receiving Yards"}),
        "NHL": ("hockey/nhl", {"Shots on Goal", "Points/Assists"}),
    }
    seen_keys = set()
    for sport, (path, allowed_groups) in sport_cfg.items():
        st, d = safe_get_json(
            sess,
            f"https://www.bovada.lv/services/sports/event/coupon/events/A/description/{path}",
        )
        if st != 200 or not d:
            meta[sport] = {"status": st, "events": 0, "count": 0}
            continue
        raw_evs = d[0].get("events", []) if d else []
        t_min = int(dt.datetime(2026, 12, 28, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
        t_max = int(dt.datetime(2026, 12, 29, 12, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
        evs = [e for e in raw_evs if t_min <= (e.get("startTime") or 0) <= t_max]
        cnt = 0
        for ev in evs:
            link = ev.get("link")
            if not link:
                continue
            ename = ev.get("description", "")
            st2, ed = safe_get_json(
                sess,
                f"https://www.bovada.lv/services/sports/event/coupon/events/A/description{link}",
            )
            if st2 != 200 or not ed:
                continue
            dgroups = ed[0]["events"][0].get("displayGroups", [])
            for dg in dgroups:
                if dg.get("description") not in allowed_groups:
                    continue
                for mk in dg.get("markets", []):
                    if mk.get("status") not in (None, "O"):
                        continue
                    mdesc = mk.get("description") or ""
                    if " - " not in mdesc:
                        continue
                    stat_raw, player_raw = mdesc.split(" - ", 1)
                    stat = norm_stat(sport, stat_raw)
                    if not stat:
                        continue
                    pnorm = norm_player(player_raw)
                    if not pnorm:
                        continue
                    by_line: dict[float, dict[str, int]] = collections.defaultdict(dict)
                    for oc in mk.get("outcomes", []):
                        if oc.get("status") not in (None, "O"):
                            continue
                        odesc = (oc.get("description") or "").lower()
                        pr = oc.get("price") or {}
                        h = pr.get("handicap")
                        ao = parse_american(pr.get("american"))
                        if h is None or ao is None:
                            continue
                        try:
                            lv = round(float(h), 2)
                        except ValueError:
                            continue
                        if odesc == "over":
                            by_line[lv]["over"] = ao
                        elif odesc == "under":
                            by_line[lv]["under"] = ao
                    pairs = [(lv, sides["over"], sides["under"]) for lv, sides in by_line.items() if "over" in sides and "under" in sides]
                    if not pairs:
                        continue
                    best_idx = min(
                        range(len(pairs)),
                        key=lambda i: abs(devig_all(pairs[i][1], pairs[i][2])["p_mult"] - 0.5),
                    )
                    for i, (lv, oo, uo) in enumerate(pairs):
                        key = (sport, pnorm, stat, lv)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        out.append(BookProp(
                            book="bovada", sport=sport, player_raw=player_raw.strip(),
                            player=pnorm, stat=stat, line=lv,
                            over_odds=oo, under_odds=uo, is_alt=(i != best_idx), event_name=ename,
                        ))
                        cnt += 1
        meta[sport] = {"status": 200, "events": len(evs), "count": cnt}
    return out, meta


def fetch_prizepicks(sess: requests.Session) -> tuple[list[DfsProp], dict[str, Any]]:
    st, d = safe_get_json(sess, "https://partner-api.prizepicks.com/projections?per_page=1000", timeout=20)
    if st != 200 or not d:
        return [], {"status": st}
    inc = {(x["type"], x["id"]): x for x in d.get("included", [])}
    out: list[DfsProp] = []
    tier_counts = collections.Counter()
    sport_counts = collections.Counter()
    for p in d.get("data", []):
        a = p.get("attributes") or {}
        if a.get("status") not in (None, "pre_game"):
            continue
        lg_id = p.get("relationships", {}).get("league", {}).get("data", {}).get("id")
        lg_name = inc.get(("league", lg_id), {}).get("attributes", {}).get("name", "")
        if lg_name not in ("NBA", "NFL", "NHL"):
            continue
        pl_id = p.get("relationships", {}).get("new_player", {}).get("data", {}).get("id")
        player_raw = inc.get(("new_player", pl_id), {}).get("attributes", {}).get("name", "")
        if not player_raw or "+" in player_raw:
            continue
        stat_raw = a.get("stat_type") or ""
        stat = norm_stat(lg_name, stat_raw)
        if not stat:
            continue
        ls = a.get("line_score")
        if ls is None:
            continue
        odds_type = a.get("odds_type") or "standard"
        if a.get("is_promo") or a.get("flash_sale_line_score") is not None:
            tier = "promo"
        elif odds_type == "standard":
            tier = "standard"
        elif odds_type in ("goblin", "demon"):
            tier = odds_type
        else:
            tier = str(odds_type)
        tier_counts[tier] += 1
        sport_counts[(lg_name, tier)] += 1
        out.append(DfsProp(
            venue="prizepicks", sport=lg_name, player_raw=player_raw,
            player=norm_player(player_raw), stat=stat, line=round(float(ls), 2),
            tier=tier, over_mult=1.0, under_mult=1.0,
        ))
    return out, {"status": 200, "tiers": dict(tier_counts), "by_sport_tier": {f"{k[0]}_{k[1]}": v for k, v in sport_counts.items()}}


def fetch_underdog(sess: requests.Session) -> tuple[list[DfsProp], dict[str, Any]]:
    st, d = safe_get_json(sess, "https://api.underdogfantasy.com/v1/over_under_lines", timeout=20)
    if st != 200 or not d:
        return [], {"status": st}
    players = {p["id"]: p for p in d.get("players", [])}
    apps = {a["id"]: a for a in d.get("appearances", [])}
    out: list[DfsProp] = []
    tier_counts = collections.Counter()
    sport_counts = collections.Counter()
    for ln in d.get("over_under_lines", []):
        if ln.get("status") not in (None, "active"):
            continue
        ou = ln.get("over_under") or {}
        app_stat = ou.get("appearance_stat") or {}
        app = apps.get(app_stat.get("appearance_id")) or {}
        pl = players.get(app.get("player_id")) or {}
        sport = pl.get("sport_id") or ""
        if sport not in ("NBA", "NFL", "NHL"):
            continue
        player_raw = f"{pl.get('first_name', '')} {pl.get('last_name', '')}".strip()
        if not player_raw:
            continue
        stat_raw = app_stat.get("display_stat") or app_stat.get("stat") or ""
        stat = norm_stat(sport, stat_raw)
        if not stat:
            continue
        sv = ln.get("stat_value")
        if sv is None:
            continue
        opts = {o.get("choice"): o for o in (ln.get("options") or [])}
        hi = opts.get("higher")
        lo = opts.get("lower")
        hi_m = float(hi["payout_multiplier"]) if hi and hi.get("payout_multiplier") is not None else 0.0
        lo_m = float(lo["payout_multiplier"]) if lo and lo.get("payout_multiplier") is not None else 0.0
        is_std = (hi is not None and lo is not None and abs(hi_m - 1.0) < 1e-4 and abs(lo_m - 1.0) < 1e-4)
        tier = "standard" if is_std else "variable_mult"
        tier_counts[tier] += 1
        sport_counts[(sport, tier)] += 1
        out.append(DfsProp(
            venue="underdog", sport=sport, player_raw=player_raw,
            player=norm_player(player_raw), stat=stat, line=round(float(sv), 2),
            tier=tier, over_mult=hi_m, under_mult=lo_m,
        ))
    return out, {"status": 200, "tiers": dict(tier_counts), "by_sport_tier": {f"{k[0]}_{k[1]}": v for k, v in sport_counts.items()}}


# ---------------- Analysis ----------------

def take_snapshot(snap_idx: int) -> dict[str, Any]:
    sess = requests.Session()
    t0 = time.time()
    ts_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    pin_props, pin_meta = fetch_pinnacle(sess)
    fd_props, fd_meta = fetch_fanduel(sess)
    br_props, br_meta = fetch_betrivers(sess)
    bv_props, bv_meta = fetch_bovada(sess)
    pp_props, pp_meta = fetch_prizepicks(sess)
    ud_props, ud_meta = fetch_underdog(sess)
    elapsed = round(time.time() - t0, 2)
    return {
        "snap_idx": snap_idx,
        "ts_utc": ts_utc,
        "elapsed_s": elapsed,
        "meta": {
            "pinnacle": pin_meta,
            "fanduel": fd_meta,
            "betrivers": br_meta,
            "bovada": bv_meta,
            "prizepicks": pp_meta,
            "underdog": ud_meta,
        },
        "book_props": [asdict(p) for p in (pin_props + fd_props + br_props + bv_props)],
        "dfs_props": [asdict(p) for p in (pp_props + ud_props)],
    }


def analyze_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    book_props = snap["book_props"]
    dfs_props = snap["dfs_props"]

    by_key: dict[tuple, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    book_holds: dict[tuple[str, str, bool], list[float]] = collections.defaultdict(list)
    for bp in book_props:
        dv = devig_all(bp["over_odds"], bp["under_odds"])
        row = {**bp, **dv}
        k = (bp["sport"], bp["player"], bp["stat"], bp["line"])
        by_key[k][bp["book"]] = row
        book_holds[(bp["book"], bp["sport"], bp["is_alt"])].append(dv["hold"])

    hold_summary = {}
    for (bk, sp, is_alt), vals in sorted(book_holds.items()):
        tag = f"{bk}_{sp}_{'alt' if is_alt else 'main'}"
        hold_summary[tag] = {
            "n": len(vals),
            "mean_hold_pct": round(100.0 * statistics.mean(vals), 2),
            "median_hold_pct": round(100.0 * statistics.median(vals), 2),
            "p90_hold_pct": round(100.0 * float(np.percentile(vals, 90)), 2),
        }

    # --- PART 1: DFS vs Devigged Sportsbooks ---
    be_5flex = solve_dfs_breakeven(5, {5: 10.0, 4: 2.0, 3: 0.4})
    be_6flex = solve_dfs_breakeven(6, {6: 25.0, 5: 2.0, 4: 0.4})
    be_2pow = solve_dfs_breakeven(2, {2: 3.0})
    HURDLE_FLEX_BRIEF = 0.5434
    HURDLE_2POW = 0.5774

    dfs_results = {}
    for venue in ("prizepicks", "underdog"):
        v_all = [d for d in dfs_props if d["venue"] == venue]
        v_std = [d for d in v_all if d["tier"] == "standard"]
        v_nonstd = [d for d in v_all if d["tier"] != "standard"]

        matched_pin = []
        matched_cons = []
        for d in v_std:
            k = (d["sport"], d["player"], d["stat"], d["line"])
            bmap = by_key.get(k)
            if not bmap:
                continue
            p_mults = [r["p_mult"] for r in bmap.values()]
            p_powers = [r["p_power"] for r in bmap.values()]
            p_shins = [r["p_shin"] for r in bmap.values()]
            c_mult_o = statistics.mean(p_mults)
            c_pow_o = statistics.mean(p_powers)
            c_shin_o = statistics.mean(p_shins)
            best_side = "over" if c_mult_o >= 0.5 else "under"
            if best_side == "over":
                pm, pp_, ps = c_mult_o, c_pow_o, c_shin_o
            else:
                pm, pp_, ps = 1.0 - c_mult_o, 1.0 - c_pow_o, 1.0 - c_shin_o
            disagree = max(p_mults) - min(p_mults)
            p_cons_worst = min(pm, pp_, ps)
            matched_cons.append({
                "sport": d["sport"], "player": d["player_raw"], "stat": d["stat"], "line": d["line"],
                "side": best_side, "n_books": len(bmap), "books": sorted(bmap.keys()),
                "p_mult": round(pm, 4), "p_power": round(pp_, 4), "p_shin": round(ps, 4),
                "p_worst": round(p_cons_worst, 4), "book_disagree": round(disagree, 4),
                "has_pinnacle": "pinnacle" in bmap,
            })

            if "pinnacle" in bmap:
                pr = bmap["pinnacle"]
                pside = "over" if pr["p_mult"] >= 0.5 else "under"
                if pside == "over":
                    ppm, ppp, pps = pr["p_mult"], pr["p_power"], pr["p_shin"]
                else:
                    ppm, ppp, pps = 1.0 - pr["p_mult"], 1.0 - pr["p_power"], 1.0 - pr["p_shin"]
                matched_pin.append({
                    "sport": d["sport"], "player": d["player_raw"], "stat": d["stat"], "line": d["line"],
                    "side": pside, "pin_over": pr["over_odds"], "pin_under": pr["under_odds"],
                    "p_mult": round(ppm, 4), "p_power": round(ppp, 4), "p_shin": round(pps, 4),
                    "p_worst": round(min(ppm, ppp, pps), 4),
                    "book_disagree": round(disagree, 4), "n_books": len(bmap),
                })

        nonstd_pin_high = 0
        nonstd_pin_total = 0
        for d in v_nonstd:
            k = (d["sport"], d["player"], d["stat"], d["line"])
            bmap = by_key.get(k)
            if not bmap or "pinnacle" not in bmap:
                continue
            nonstd_pin_total += 1
            pr = bmap["pinnacle"]
            best_p = max(pr["p_mult"], 1.0 - pr["p_mult"])
            if best_p > HURDLE_FLEX_BRIEF:
                nonstd_pin_high += 1

        matched_pin.sort(key=lambda x: x["p_worst"], reverse=True)
        matched_cons.sort(key=lambda x: x["p_worst"], reverse=True)

        def summarize_dfs_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(rows)
            if n == 0:
                return {"n_matched": 0}
            c_5434_mult = sum(1 for r in rows if r["p_mult"] > HURDLE_FLEX_BRIEF)
            c_5434_pow = sum(1 for r in rows if r["p_power"] > HURDLE_FLEX_BRIEF)
            c_5434_shin = sum(1 for r in rows if r["p_shin"] > HURDLE_FLEX_BRIEF)
            c_5434_worst = sum(1 for r in rows if r["p_worst"] > HURDLE_FLEX_BRIEF)
            c_5774_worst = sum(1 for r in rows if r["p_worst"] > HURDLE_2POW)
            top5_p = statistics.mean([r["p_worst"] for r in rows[:5]]) if n >= 5 else None
            top6_p = statistics.mean([r["p_worst"] for r in rows[:6]]) if n >= 6 else None
            return {
                "n_matched": n,
                "median_p_worst": round(statistics.median([r["p_worst"] for r in rows]), 4),
                "max_p_worst": rows[0]["p_worst"],
                "clear_5434_mult": c_5434_mult,
                "clear_5434_power": c_5434_pow,
                "clear_5434_shin": c_5434_shin,
                "clear_5434_worst": c_5434_worst,
                "clear_5774_worst": c_5774_worst,
                "top5_avg_p_worst": round(top5_p, 4) if top5_p is not None else None,
                "top5_flex_ev_pct": round(100.0 * dfs_flex_ev(top5_p, 5, {5: 10.0, 4: 2.0, 3: 0.4}), 2) if top5_p is not None else None,
                "top6_avg_p_worst": round(top6_p, 4) if top6_p is not None else None,
                "top6_flex_ev_pct": round(100.0 * dfs_flex_ev(top6_p, 6, {6: 25.0, 5: 2.0, 4: 0.4}), 2) if top6_p is not None else None,
                "top_legs": rows[:10],
            }

        dfs_results[venue] = {
            "total_parsed": len(v_all),
            "total_standard": len(v_std),
            "total_nonstandard_excluded": len(v_nonstd),
            "nonstd_matched_pin": nonstd_pin_total,
            "nonstd_pin_gt_5434": nonstd_pin_high,
            "vs_pinnacle": summarize_dfs_bucket(matched_pin),
            "vs_consensus": summarize_dfs_bucket(matched_cons),
        }

    # --- PART 2: Soft Sportsbooks vs Pinnacle & Leave-One-Out Consensus ---
    soft_vs_pin_legs: list[dict[str, Any]] = []
    soft_vs_loo_legs: list[dict[str, Any]] = []

    for k, bmap in by_key.items():
        sport, player, stat, line = k
        if "pinnacle" in bmap:
            pr = bmap["pinnacle"]
            for bk, sr in bmap.items():
                if bk == "pinnacle":
                    continue
                for side in ("over", "under"):
                    d_soft = sr["d_over"] if side == "over" else sr["d_under"]
                    soft_am = sr["over_odds"] if side == "over" else sr["under_odds"]
                    pm = pr["p_mult"] if side == "over" else 1.0 - pr["p_mult"]
                    pp_ = pr["p_power"] if side == "over" else 1.0 - pr["p_power"]
                    ps = pr["p_shin"] if side == "over" else 1.0 - pr["p_shin"]
                    pw = min(pm, pp_, ps)
                    soft_vs_pin_legs.append({
                        "key": f"{bk}|{sport}|{player}|{stat}|{line}|{side}",
                        "book": bk, "sport": sport, "player": sr["player_raw"], "player_norm": player,
                        "stat": stat, "line": line, "side": side, "is_alt": sr["is_alt"],
                        "soft_odds": soft_am, "pin_over": pr["over_odds"], "pin_under": pr["under_odds"],
                        "pin_hold_pct": round(100.0 * pr["hold"], 2),
                        "soft_hold_pct": round(100.0 * sr["hold"], 2),
                        "p_pin_mult": round(pm, 4), "p_pin_worst": round(pw, 4),
                        "ev_mult_pct": round(100.0 * (pm * d_soft - 1.0), 2),
                        "ev_power_pct": round(100.0 * (pp_ * d_soft - 1.0), 2),
                        "ev_shin_pct": round(100.0 * (ps * d_soft - 1.0), 2),
                        "ev_worst_pct": round(100.0 * (pw * d_soft - 1.0), 2),
                    })

        if len(bmap) >= 2:
            for bk, sr in bmap.items():
                others = [r for ob, r in bmap.items() if ob != bk]
                for side in ("over", "under"):
                    d_soft = sr["d_over"] if side == "over" else sr["d_under"]
                    soft_am = sr["over_odds"] if side == "over" else sr["under_odds"]
                    om = statistics.mean([r["p_mult"] if side == "over" else 1.0 - r["p_mult"] for r in others])
                    op = statistics.mean([r["p_power"] if side == "over" else 1.0 - r["p_power"] for r in others])
                    os_ = statistics.mean([r["p_shin"] if side == "over" else 1.0 - r["p_shin"] for r in others])
                    ow = min(om, op, os_)
                    soft_vs_loo_legs.append({
                        "key": f"{bk}|{sport}|{player}|{stat}|{line}|{side}",
                        "book": bk, "sport": sport, "player": sr["player_raw"], "player_norm": player,
                        "stat": stat, "line": line, "side": side, "is_alt": sr["is_alt"],
                        "n_other_books": len(others),
                        "other_books": sorted([ob for ob in bmap if ob != bk]),
                        "soft_odds": soft_am,
                        "p_loo_worst": round(ow, 4),
                        "ev_mult_pct": round(100.0 * (om * d_soft - 1.0), 2),
                        "ev_worst_pct": round(100.0 * (ow * d_soft - 1.0), 2),
                    })

    def summarize_ev_legs(legs: list[dict[str, Any]], group_by_book: bool = True) -> dict[str, Any]:
        legs_sorted = sorted(legs, key=lambda x: x["ev_worst_pct"], reverse=True)
        out_s: dict[str, Any] = {
            "total_sides": len(legs),
            "gt_0_worst": sum(1 for x in legs if x["ev_worst_pct"] > 0.0),
            "gt_2_worst": sum(1 for x in legs if x["ev_worst_pct"] >= 2.0),
            "gt_5_worst": sum(1 for x in legs if x["ev_worst_pct"] >= 5.0),
            "gt_2_mult": sum(1 for x in legs if x["ev_mult_pct"] >= 2.0),
            "gt_5_mult": sum(1 for x in legs if x["ev_mult_pct"] >= 5.0),
            "top_legs": legs_sorted[:20],
        }
        if group_by_book:
            by_b = collections.defaultdict(list)
            for x in legs:
                by_b[(x["book"], x["is_alt"])].append(x)
            out_s["by_book"] = {
                f"{bk}_{'alt' if alt else 'main'}": {
                    "n_sides": len(v),
                    "gt_0_worst": sum(1 for x in v if x["ev_worst_pct"] > 0.0),
                    "gt_2_worst": sum(1 for x in v if x["ev_worst_pct"] >= 2.0),
                    "gt_5_worst": sum(1 for x in v if x["ev_worst_pct"] >= 5.0),
                    "max_ev_worst_pct": max(x["ev_worst_pct"] for x in v),
                    "median_ev_worst_pct": round(statistics.median([x["ev_worst_pct"] for x in v]), 2),
                }
                for (bk, alt), v in sorted(by_b.items())
            }
        return out_s

    loo_ge3 = [x for x in soft_vs_loo_legs if x["n_other_books"] >= 2]

    return {
        "ts_utc": snap["ts_utc"],
        "breakevens": {
            "5pick_flex_10_2_0.4": round(be_5flex, 5),
            "6pick_flex_25_2_0.4": round(be_6flex, 5),
            "2pick_power_3x": round(be_2pow, 5),
        },
        "hold_summary": hold_summary,
        "dfs": dfs_results,
        "soft_vs_pinnacle": summarize_ev_legs(soft_vs_pin_legs),
        "soft_vs_loo_all": summarize_ev_legs(soft_vs_loo_legs),
        "soft_vs_loo_ge3books": summarize_ev_legs(loo_ge3),
        "_pin_legs_map": {x["key"]: x for x in soft_vs_pin_legs},
        "_loo_legs_map": {x["key"]: x for x in soft_vs_loo_legs},
    }


def analyze_persistence(analyses: list[dict[str, Any]]) -> dict[str, Any]:
    """Track T0 >= +2% EV legs (vs Pinnacle) across T1..Tk to measure staleness & lead-lag."""
    if len(analyses) < 2:
        return {"n_snapshots": len(analyses), "note": "Need >= 2 snapshots for persistence"}
    m0 = analyses[0]["_pin_legs_map"]
    mk = analyses[-1]["_pin_legs_map"]
    t0_pos2 = [v for v in m0.values() if v["ev_worst_pct"] >= 2.0]
    t0_pos2.sort(key=lambda x: x["ev_worst_pct"], reverse=True)

    rows = []
    still_ge2 = 0
    still_ge0 = 0
    soft_moved_toward_pin = 0
    pin_moved_toward_soft = 0
    both_unchanged = 0

    for r0 in t0_pos2:
        key = r0["key"]
        rk = mk.get(key)
        if not rk:
            rows.append({**r0, "status_end": "disappeared"})
            continue
        ev0, evk = r0["ev_worst_pct"], rk["ev_worst_pct"]
        if evk >= 2.0:
            still_ge2 += 1
        if evk > 0.0:
            still_ge0 += 1
        soft_changed = rk["soft_odds"] != r0["soft_odds"]
        pin_changed = (rk["pin_over"] != r0["pin_over"]) or (rk["pin_under"] != r0["pin_under"])
        if not soft_changed and not pin_changed:
            both_unchanged += 1
            move = "unchanged"
        else:
            d0 = american_to_decimal(r0["soft_odds"])
            dk = american_to_decimal(rk["soft_odds"])
            p0 = r0["p_pin_worst"]
            pk = rk["p_pin_worst"]
            if dk < d0:
                soft_moved_toward_pin += 1
                move = "soft_cut_toward_pin"
            elif pk < p0:
                pin_moved_toward_soft += 1
                move = "pin_moved_toward_soft"
            else:
                move = "diverged_wider"
        rows.append({
            "key": key, "book": r0["book"], "sport": r0["sport"], "player": r0["player"],
            "stat": r0["stat"], "line": r0["line"], "side": r0["side"],
            "ev0_pct": ev0, "ev_end_pct": evk,
            "soft_odds_0": r0["soft_odds"], "soft_odds_end": rk["soft_odds"],
            "pin_0": f"{r0['pin_over']}/{r0['pin_under']}",
            "pin_end": f"{rk['pin_over']}/{rk['pin_under']}",
            "move": move,
        })

    return {
        "n_snapshots": len(analyses),
        "t0_utc": analyses[0]["ts_utc"],
        "t_end_utc": analyses[-1]["ts_utc"],
        "t0_ge2_count": len(t0_pos2),
        "still_ge2_at_end": still_ge2,
        "still_ge0_at_end": still_ge0,
        "both_unchanged": both_unchanged,
        "soft_moved_toward_pin": soft_moved_toward_pin,
        "pin_moved_toward_soft": pin_moved_toward_soft,
        "tracked_legs": rows[:25],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", type=int, default=3)
    ap.add_argument("--interval", type=int, default=300, help="Seconds between snapshots")
    ap.add_argument("--out-dir", type=str, default="data/spl147")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    analyses = []
    for i in range(args.snapshots):
        if i > 0:
            print(f"[sleep] waiting {args.interval}s before snapshot {i+1}/{args.snapshots}...", flush=True)
            time.sleep(args.interval)
        print(f"[snap {i+1}/{args.snapshots}] fetching live feeds...", flush=True)
        snap = take_snapshot(i)
        snap_path = os.path.join(args.out_dir, f"snapshot_{i}.json.gz")
        with gzip.open(snap_path, "wt", encoding="utf-8") as f:
            json.dump(snap, f)
        an = analyze_snapshot(snap)
        analyses.append(an)
        print(
            f"  done in {snap['elapsed_s']}s | book_props={len(snap['book_props'])} "
            f"dfs_props={len(snap['dfs_props'])} | "
            f"soft_vs_pin >=2%EV={an['soft_vs_pinnacle']['gt_2_worst']} "
            f"(>=5%EV={an['soft_vs_pinnacle']['gt_5_worst']}) | "
            f"PP_vs_pin >54.34%={an['dfs']['prizepicks']['vs_pinnacle'].get('clear_5434_worst', 0)} | "
            f"UD_vs_pin >54.34%={an['dfs']['underdog']['vs_pinnacle'].get('clear_5434_worst', 0)}",
            flush=True,
        )

    persistence = analyze_persistence(analyses)
    clean_analyses = [{k: v for k, v in an.items() if not k.startswith("_")} for an in analyses]
    summary = {"snapshots": clean_analyses, "persistence": persistence}
    sum_path = os.path.join(args.out_dir, "audit_summary.json.gz")
    with gzip.open(sum_path, "wt", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved] {sum_path}", flush=True)


if __name__ == "__main__":
    main()
