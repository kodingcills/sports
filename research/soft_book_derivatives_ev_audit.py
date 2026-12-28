#!/usr/bin/env python3
"""Live-slate $0 falsification audit of soft-book +EV on LOWER-HOLD markets and derivatives.

Question: player props carry ~6.0-7.0% two-way hold even on Pinnacle (SPL-147), which left only
0.69% of soft-book sides at >= +2% EV. Do full-game sides, 1st-half / 1st-quarter / 1st-period
derivatives, team totals, and alternate spreads/totals (where sharp hold is lower) produce
materially more net-of-vig +EV opportunities on soft books?

Books: Pinnacle (sharp benchmark, guest API), FanDuel NJ, BetRivers/Kambi PA, Bovada.
Matching: exact event + period + market + team + line. No interpolation.
Devig: multiplicative, power, Shin, and conservative worst-case (min across the three).
Snapshots: 3 spaced live snapshots; T0 >= +1% / >= +2% legs tracked through T1 and T2.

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

BOOKS = ("pinnacle", "fanduel", "betrivers", "bovada")
SOFT = ("fanduel", "betrivers", "bovada")
# Today's ET slate: games starting 2026-12-28 05:00 ET through 2026-12-29 05:00 ET.
SLATE_START_UTC = dt.datetime(2026, 12, 28, 10, 0, tzinfo=dt.timezone.utc)
SLATE_END_UTC = dt.datetime(2026, 12, 29, 10, 0, tzinfo=dt.timezone.utc)


# ---------------- Odds & devig ----------------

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
    s = s.replace("+", "").replace(",", "")
    try:
        v = int(round(float(s)))
        return v if abs(v) >= 100 else None
    except ValueError:
        return None


def devig_pair(odds_a: int, odds_b: int) -> dict[str, float]:
    """Two-way devig. Returns hold and fair probability of side A under mult/power/Shin."""
    d_a = american_to_decimal(odds_a)
    d_b = american_to_decimal(odds_b)
    q_a = 1.0 / d_a
    q_b = 1.0 / d_b
    s = q_a + q_b
    overround = s - 1.0
    hold = overround / s if s > 0 else 0.0
    p_mult = q_a / s
    if s <= 1.0 + 1e-12:
        p_power = p_mult
        p_shin = p_mult
    else:
        try:
            k = brentq(lambda x: (q_a ** x) + (q_b ** x) - 1.0, 1.0, 80.0, xtol=1e-10)
            p_power = q_a ** k
        except Exception:
            p_power = p_mult

        def shin_p(q: float, z: float) -> float:
            return (math.sqrt(z * z + 4.0 * (1.0 - z) * (q * q) / s) - z) / (2.0 * (1.0 - z))

        try:
            z = brentq(lambda zz: shin_p(q_a, zz) + shin_p(q_b, zz) - 1.0, 0.0, 0.999, xtol=1e-10)
            p_shin = shin_p(q_a, z)
        except Exception:
            p_shin = p_mult
    return {
        "overround": overround,
        "hold": hold,
        "p_mult": p_mult,
        "p_power": p_power,
        "p_shin": p_shin,
    }


# ---------------- Team / event canonicalization ----------------

TEAM_ALIASES = {
    "ole miss": "mississippi",
    "tarleton st": "tarleton state",
    "ul monroe": "ul monroe",
    "gardner webb": "gardner webb",
}


def norm_team(name: str) -> str:
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = s.lower()
    s = re.sub(r"\(\s*#?\d+\s*\)", " ", s)
    s = re.sub(r"#\d+", " ", s)
    s = s.replace(".", " ").replace("-", " ").replace("'", "")
    s = re.sub(r"\s+", " ", s).strip()
    return TEAM_ALIASES.get(s, s)


PRO_NICKS = {
    "NBA": ["hawks", "celtics", "nets", "hornets", "bulls", "cavaliers", "mavericks", "nuggets", "pistons",
            "warriors", "rockets", "pacers", "clippers", "lakers", "grizzlies", "heat", "bucks",
            "timberwolves", "pelicans", "knicks", "thunder", "magic", "76ers", "sixers", "suns",
            "trail blazers", "blazers", "kings", "spurs", "raptors", "jazz", "wizards"],
    "NFL": ["cardinals", "falcons", "ravens", "bills", "panthers", "bears", "bengals", "browns", "cowboys",
            "broncos", "lions", "packers", "texans", "colts", "jaguars", "chiefs", "raiders", "chargers",
            "rams", "dolphins", "vikings", "patriots", "saints", "giants", "jets", "eagles", "steelers",
            "49ers", "seahawks", "buccaneers", "titans", "commanders"],
    "NHL": ["ducks", "bruins", "sabres", "flames", "hurricanes", "blackhawks", "avalanche", "blue jackets",
            "stars", "red wings", "oilers", "panthers", "kings", "wild", "canadiens", "predators",
            "devils", "islanders", "rangers", "senators", "flyers", "penguins", "sharks", "kraken",
            "blues", "lightning", "maple leafs", "utah", "mammoth", "canucks", "golden knights",
            "knights", "capitals", "jets"],
}


def team_id(sport: str, name: str) -> str:
    s = norm_team(name)
    if sport in PRO_NICKS:
        for nick in sorted(PRO_NICKS[sport], key=len, reverse=True):
            if s == nick or s.endswith(" " + nick):
                return "golden knights" if nick == "knights" else nick
        return s
    return s


def parse_iso(s: str) -> dt.datetime | None:
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def in_slate(t: dt.datetime | None) -> bool:
    return t is not None and SLATE_START_UTC <= t < SLATE_END_UTC


def safe_get_json(sess: requests.Session, url: str, timeout: int = 25, retries: int = 2) -> tuple[int, Any]:
    last = -1
    for attempt in range(retries + 1):
        try:
            r = sess.get(url, headers=HEADERS, timeout=timeout)
            last = r.status_code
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
    return last, None


# ---------------- Quote container ----------------
# A quote is one two-way market at one exact line:
#   period: FG | 1H | 1Q | 1P
#   kind: spread | total | moneyline | team_total
#   team: home/away for team_total, else ""
#   line: home handicap for spread; total line for total/team_total; None for moneyline
#   odds_a: home (spread/moneyline) or over (total/team_total)
#   odds_b: away or under
#   main: True if this is the book's main line for that (event, period, kind, team)

def mk_quote(book, sport, away, home, period, kind, team, line, odds_a, odds_b, main, start):
    return {
        "book": book, "sport": sport, "away": away, "home": home,
        "event": f"{away} @ {home}", "period": period, "kind": kind, "team": team,
        "line": None if line is None else round(float(line), 2),
        "odds_a": int(odds_a), "odds_b": int(odds_b), "main": bool(main), "start": start,
    }


def qkey(q: dict) -> tuple:
    return (q["sport"], q["event"], q["period"], q["kind"], q["team"], q["line"])


def mark_main_by_balance(quotes: list[dict]) -> None:
    """For books without an explicit main flag: main = most balanced pair per (event, period, kind, team)."""
    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    for q in quotes:
        groups[(q["sport"], q["event"], q["period"], q["kind"], q["team"])].append(q)
    for g in groups.values():
        if any(q["main"] for q in g):
            continue
        best = min(g, key=lambda q: abs(devig_pair(q["odds_a"], q["odds_b"])["p_mult"] - 0.5))
        best["main"] = True


# ---------------- Pinnacle ----------------

PIN_LEAGUES = [("NBA", 487), ("NFL", 889), ("NHL", 1456), ("NCAAB", 493)]


def pin_period(sport: str, p: int) -> str | None:
    if p == 0:
        return "FG"
    if sport == "NHL":
        return "1P" if p == 1 else None
    if p == 1:
        return "1H"
    if p == 3 and sport in ("NBA", "NFL"):
        return "1Q"
    return None


def fetch_pinnacle(sess) -> tuple[list[dict], dict]:
    out: list[dict] = []
    meta: dict[str, Any] = {}
    for sport, lid in PIN_LEAGUES:
        st1, ms = safe_get_json(sess, f"https://guest.api.arcadia.pinnacle.com/0.1/leagues/{lid}/matchups")
        st2, mk = safe_get_json(sess, f"https://guest.api.arcadia.pinnacle.com/0.1/leagues/{lid}/markets/straight")
        if st1 != 200 or st2 != 200 or not ms or not mk:
            meta[sport] = {"status": [st1, st2], "events": 0, "quotes": 0}
            continue
        games = {}
        for m in ms:
            if m.get("type") != "matchup" or m.get("isLive"):
                continue
            t = parse_iso(m.get("startTime") or "")
            if not in_slate(t):
                continue
            parts = {p.get("alignment"): p.get("name") for p in m.get("participants", [])}
            if "home" not in parts or "away" not in parts:
                continue
            if "goals (" in parts["home"].lower():
                continue
            games[m["id"]] = (team_id(sport, parts["away"]), team_id(sport, parts["home"]), m.get("startTime"))
        cnt = 0
        for m in mk:
            gid = m.get("matchupId")
            if gid not in games or m.get("status") not in (None, "open"):
                continue
            period = pin_period(sport, m.get("period"))
            if period is None:
                continue
            typ = m.get("type")
            prices = m.get("prices") or []
            if len(prices) != 2:
                continue  # 3-way markets excluded
            away, home, start = games[gid]
            alt = bool(m.get("isAlternate"))
            if typ in ("spread", "moneyline"):
                d = {p.get("designation"): p for p in prices}
                if "home" not in d or "away" not in d:
                    continue
                oa, ob = parse_american(d["home"].get("price")), parse_american(d["away"].get("price"))
                if oa is None or ob is None:
                    continue
                if typ == "spread":
                    line = d["home"].get("points")
                    if line is None:
                        continue
                    out.append(mk_quote("pinnacle", sport, away, home, period, "spread", "", line, oa, ob, not alt, start))
                else:
                    out.append(mk_quote("pinnacle", sport, away, home, period, "moneyline", "", None, oa, ob, True, start))
                cnt += 1
            elif typ in ("total", "team_total"):
                d = {p.get("designation"): p for p in prices}
                if "over" not in d or "under" not in d:
                    continue
                oa, ob = parse_american(d["over"].get("price")), parse_american(d["under"].get("price"))
                line = d["over"].get("points")
                if oa is None or ob is None or line is None:
                    continue
                if typ == "total":
                    out.append(mk_quote("pinnacle", sport, away, home, period, "total", "", line, oa, ob, not alt, start))
                else:
                    side = m.get("side")
                    if side not in ("home", "away"):
                        continue
                    out.append(mk_quote("pinnacle", sport, away, home, period, "team_total", side, line, oa, ob, not alt, start))
                cnt += 1
        meta[sport] = {"status": 200, "events": len(games), "quotes": cnt}
    return out, meta


# ---------------- FanDuel ----------------

FD_AK = "FhMFpcPWXMeyZxOx"
FD_PAGES = {"NBA": "nba", "NFL": "nfl", "NHL": "nhl", "NCAAB": "ncaab"}
FD_TABS = {
    "NBA": ["popular", "half", "1st-quarter", "team-props"],
    "NFL": ["popular", "1st-half", "1st-quarter"],
    "NHL": ["popular", "1st-period", "game-props"],
    "NCAAB": ["popular", "half", "team-props", "alternates"],
}

# marketType -> (period, kind, team, is_alt_ladder)
FD_TYPES = {
    "MONEY_LINE": ("FG", "moneyline", "", False),
    "MATCH_HANDICAP_(2-WAY)": ("FG", "spread", "", False),
    "TOTAL_POINTS_(OVER/UNDER)": ("FG", "total", "", False),
    "ALTERNATE_HANDICAPS": ("FG", "spread", "", True),
    "ALTERNATE_HANDICAP": ("FG", "spread", "", True),
    "ALTERNATE_TOTAL_POINTS": ("FG", "total", "", True),
    "ALTERNATE_TOTAL": ("FG", "total", "", True),
    "ALTERNATE_PUCK_LINE": ("FG", "spread", "", True),
    "ALTERNATE_TOTAL_GOALS": ("FG", "total", "", True),
    "HOME_TEAM_TOTAL_POINTS": ("FG", "team_total", "home", False),
    "AWAY_TEAM_TOTAL_POINTS": ("FG", "team_total", "away", False),
    "HOME_TEAM_TOTAL_POINTS_CBB": ("FG", "team_total", "home", False),
    "AWAY_TEAM_TOTAL_POINTS_CBB": ("FG", "team_total", "away", False),
    "HOME_TOTAL_GOALS": ("FG", "team_total", "home", False),
    "AWAY_TOTAL_GOALS": ("FG", "team_total", "away", False),
    "HOME_TEAM_ALTERNATE_TOTAL_POINTS": ("FG", "team_total", "home", True),
    "AWAY_TEAM_ALTERNATE_TOTAL_POINTS": ("FG", "team_total", "away", True),
    "HOME_TEAM_ALTERNATE_TOTAL": ("FG", "team_total", "home", True),
    "AWAY_TEAM_ALTERNATE_TOTAL": ("FG", "team_total", "away", True),
    "HOME_TEAM_ALTERNATE_TOTAL_GOALS": ("FG", "team_total", "home", True),
    "AWAY_TEAM_ALTERNATE_TOTAL_GOALS": ("FG", "team_total", "away", True),
    # 1st half
    "1ST_HALF_WINNER": ("1H", "moneyline", "", False),
    "1ST_HALF_HANDICAP": ("1H", "spread", "", False),
    "1ST_HALF_TOTAL_POINTS": ("1H", "total", "", False),
    "FIRST_HALF_HANDICAP": ("1H", "spread", "", False),
    "FIRST_HALF_TOTAL": ("1H", "total", "", False),
    "1ST_HALF_ALTERNATE_HANDICAP": ("1H", "spread", "", True),
    "FIRST_HALF_ALTERNATE_HANDICAP": ("1H", "spread", "", True),
    "1ST_HALF_ALTERNATE_TOTAL_POINTS": ("1H", "total", "", True),
    "FIRST_HALF_ALTERNATE_TOTAL_POINTS": ("1H", "total", "", True),
    "1ST_HALF_HOME_TEAM_TOTAL": ("1H", "team_total", "home", False),
    "1ST_HALF_AWAY_TEAM_TOTAL": ("1H", "team_total", "away", False),
    "1ST_HALF_HOME_TEAM_TOTAL_POINTS": ("1H", "team_total", "home", False),
    "1ST_HALF_AWAY_TEAM_TOTAL_POINTS": ("1H", "team_total", "away", False),
    "1ST_HALF_HOME_TEAM_TOTAL_CBB": ("1H", "team_total", "home", False),
    "1ST_HALF_AWAY_TEAM_TOTAL_CBB": ("1H", "team_total", "away", False),
    "HOME_-_FIRST_HALF_ALTERNATE_TOTAL_POINTS": ("1H", "team_total", "home", True),
    "AWAY_-_FIRST_HALF_ALTERNATE_TOTAL_POINTS": ("1H", "team_total", "away", True),
    # 1st quarter
    "1ST_QUARTER_WINNER": ("1Q", "moneyline", "", False),
    "1ST_QUARTER_HANDICAP": ("1Q", "spread", "", False),
    "1ST_QUARTER_TOTAL_POINTS": ("1Q", "total", "", False),
    "1ST_QUARTER_TOTAL": ("1Q", "total", "", False),
    "1ST_QUARTER_ALTERNATE_HANDICAP": ("1Q", "spread", "", True),
    "1ST_QUARTER_ALTERNATE_TOTAL_POINTS": ("1Q", "total", "", True),
    "1ST_QUARTER_HOME_TEAM_TOTAL": ("1Q", "team_total", "home", False),
    "1ST_QUARTER_AWAY_TEAM_TOTAL": ("1Q", "team_total", "away", False),
    # 1st period (NHL)
    "1ST_PERIOD_MONEY_LINE": ("1P", "moneyline", "", False),
    "1ST_PERIOD_HANDICAP": ("1P", "spread", "", False),
    "1ST_PERIOD_TOTAL_GOALS": ("1P", "total", "", False),
    "1ST_PERIOD_ALTERNATE_PUCK_LINE": ("1P", "spread", "", True),
    "1ST_PERIOD_ALTERNATE_TOTAL_GOALS": ("1P", "total", "", True),
    "1ST_PERIOD_HOME_TOTAL": ("1P", "team_total", "home", False),
    "1ST_PERIOD_AWAY_TOTAL": ("1P", "team_total", "away", False),
    "1ST_PERIOD_HOME_TEAM_ALTERNATE_TOTAL_GOALS": ("1P", "team_total", "home", True),
    "1ST_PERIOD_AWAY_TEAM_ALTERNATE_TOTAL_GOALS": ("1P", "team_total", "away", True),
}
for i in range(1, 12):
    FD_TYPES[f"ALTERNATE_HANDICAP_{i}"] = ("FG", "spread", "", False)
    FD_TYPES[f"ALTERNATE_TOTAL_POINTS_{i}"] = ("FG", "total", "", False)
    FD_TYPES[f"HOME_TEAM_ALTERNATE_TOTAL_POINTS_{i}"] = ("FG", "team_total", "home", False)
    FD_TYPES[f"AWAY_TEAM_ALTERNATE_TOTAL_POINTS_{i}"] = ("FG", "team_total", "away", False)
    FD_TYPES[f"1ST_HALF_ALTERNATE_TOTAL_POINTS_{i}"] = ("1H", "total", "", False)
    FD_TYPES[f"1ST_HALF_ALTERNATE_HANDICAP_{i}"] = ("1H", "spread", "", False)


def fd_odds(rn: dict) -> int | None:
    return parse_american(rn.get("winRunnerOdds", {}).get("americanDisplayOdds", {}).get("americanOdds"))


def fd_ladder_line(name: str) -> float | None:
    m = re.search(r"\(?\s*([+-]?\d+(?:\.\d+)?)\s*\)?\s*$", name.strip())
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def fetch_fanduel(sess) -> tuple[list[dict], dict]:
    out: list[dict] = []
    meta: dict[str, Any] = {}
    for sport, cid in FD_PAGES.items():
        st, d = safe_get_json(sess, f"https://sbapi.nj.sportsbook.fanduel.com/api/content-managed-page?page=CUSTOM&customPageId={cid}&_ak={FD_AK}")
        if st != 200 or not d:
            meta[sport] = {"status": st, "events": 0, "quotes": 0}
            continue
        evs = []
        for e in d.get("attachments", {}).get("events", {}).values():
            nm = e.get("name") or ""
            if " @ " not in nm or "(W)" in nm or "(" in nm:
                continue
            t = parse_iso(e.get("openDate") or "")
            if in_slate(t):
                evs.append(e)
        cnt = 0
        seen = set()
        for ev in evs:
            a_raw, h_raw = [x.strip() for x in ev["name"].split(" @ ", 1)]
            away, home = team_id(sport, a_raw), team_id(sport, h_raw)
            start = ev.get("openDate")
            for tab in FD_TABS[sport]:
                st2, ep = safe_get_json(sess, f"https://sbapi.nj.sportsbook.fanduel.com/api/event-page?eventId={ev['eventId']}&tab={tab}&_ak={FD_AK}")
                if st2 != 200 or not ep:
                    continue
                for m in ep.get("attachments", {}).get("markets", {}).values():
                    mt = m.get("marketType") or ""
                    if mt not in FD_TYPES or m.get("marketStatus") not in (None, "OPEN"):
                        continue
                    period, kind, team, ladder = FD_TYPES[mt]
                    if sport == "NHL" and period in ("1H", "1Q"):
                        continue
                    if sport != "NHL" and period == "1P":
                        continue
                    runners = [r for r in (m.get("runners") or []) if r.get("runnerStatus") in (None, "ACTIVE")]
                    home_names = {norm_team(h_raw), home}
                    away_names = {norm_team(a_raw), away}
                    new: list[dict] = []
                    if not ladder:
                        if len(runners) != 2:
                            continue
                        if kind in ("total", "team_total"):
                            o = {("over" if (r.get("runnerName") or "").lower().startswith("over") else
                                  "under" if (r.get("runnerName") or "").lower().startswith("under") else "?"): r for r in runners}
                            if "over" not in o or "under" not in o:
                                continue
                            oa, ob = fd_odds(o["over"]), fd_odds(o["under"])
                            line = o["over"].get("handicap")
                            if oa is None or ob is None or line is None:
                                continue
                            new.append(mk_quote("fanduel", sport, away, home, period, kind, team, line, oa, ob, False, start))
                        else:
                            hh = aa = None
                            for r in runners:
                                tid = team_id(sport, r.get("runnerName") or "")
                                if tid == home:
                                    hh = r
                                elif tid == away:
                                    aa = r
                            if hh is None or aa is None:
                                continue
                            oa, ob = fd_odds(hh), fd_odds(aa)
                            if oa is None or ob is None:
                                continue
                            if kind == "spread":
                                line = hh.get("handicap")
                                if line is None:
                                    continue
                                new.append(mk_quote("fanduel", sport, away, home, period, "spread", "", line, oa, ob, False, start))
                            else:
                                new.append(mk_quote("fanduel", sport, away, home, period, "moneyline", "", None, oa, ob, True, start))
                    else:
                        if kind in ("total", "team_total"):
                            by_line: dict[float, dict[str, int]] = collections.defaultdict(dict)
                            for r in runners:
                                nm = (r.get("runnerName") or "").strip()
                                lv = fd_ladder_line(nm)
                                o = fd_odds(r)
                                if lv is None or o is None:
                                    continue
                                low = nm.lower()
                                if low.startswith("over"):
                                    by_line[lv]["over"] = o
                                elif low.startswith("under"):
                                    by_line[lv]["under"] = o
                            for lv, sd in by_line.items():
                                if "over" in sd and "under" in sd:
                                    new.append(mk_quote("fanduel", sport, away, home, period, kind, team, lv, sd["over"], sd["under"], False, start))
                        else:
                            by_home: dict[float, dict[str, int]] = collections.defaultdict(dict)
                            for r in runners:
                                nm = (r.get("runnerName") or "").strip()
                                lv = fd_ladder_line(nm)
                                o = fd_odds(r)
                                if lv is None or o is None:
                                    continue
                                tname = re.sub(r"\(?\s*[+-]?\d+(?:\.\d+)?\s*\)?\s*$", "", nm).strip()
                                tid = team_id(sport, tname)
                                if tid == home:
                                    by_home[round(lv, 2)]["home"] = o
                                elif tid == away:
                                    by_home[round(-lv, 2)]["away"] = o
                            for lv, sd in by_home.items():
                                if "home" in sd and "away" in sd:
                                    new.append(mk_quote("fanduel", sport, away, home, period, "spread", "", lv, sd["home"], sd["away"], False, start))
                    for q in new:
                        k = qkey(q)
                        if k in seen:
                            continue
                        seen.add(k)
                        out.append(q)
                        cnt += 1
                time.sleep(0.15)
        meta[sport] = {"status": 200, "events": len(evs), "quotes": cnt}
    mark_main_by_balance([q for q in out if q["book"] == "fanduel"])
    return out, meta


# ---------------- BetRivers / Kambi ----------------

KB_PATHS = {"NBA": "basketball/nba", "NFL": "american_football/nfl", "NHL": "ice_hockey/nhl", "NCAAB": "basketball/ncaab"}


def kambi_label(sport: str, label: str, home_raw: str, away_raw: str) -> tuple | None:
    """Map a Kambi criterion label to (period, kind, team, is_alt_candidate)."""
    lab = label.strip()
    low = lab.lower()
    if "3-way" in low or "(3 way)" in low or "regular time" in low or "early win" in low:
        return None
    per = "FG"
    if sport == "NHL":
        if "period 1" in low:
            per = "1P"
        elif "period" in low:
            return None
        elif "inc. ot" not in low and low not in ("moneyline",):
            # NHL full-game labels carry 'Inc. OT and Shootout'; be permissive for plain labels
            pass
    else:
        if "1st half" in low:
            per = "1H"
        elif "quarter 1" in low or "1st quarter" in low:
            per = "1Q" if sport in ("NBA", "NFL") else None
            if per is None:
                return None
        elif "2nd half" in low or "quarter" in low or "half" in low:
            return None
    base = low
    for tok in (" - including overtime", " - inc. ot and shootout", " - 1st half", " - 1st quarter",
                " - quarter 1", " - period 1"):
        base = base.replace(tok, "")
    base = base.strip()
    if base in ("moneyline",):
        return (per, "moneyline", "", False)
    if base in ("point spread", "spread", "puck line"):
        return (per, "spread", "", True)
    if base in ("total points", "total goals"):
        return (per, "total", "", True)
    m = re.match(r"^total (?:points|goals) by (.+)$", base)
    if m:
        tid = team_id(sport, m.group(1))
        if tid == team_id(sport, home_raw):
            return (per, "team_total", "home", True)
        if tid == team_id(sport, away_raw):
            return (per, "team_total", "away", True)
    return None


def fetch_betrivers(sess) -> tuple[list[dict], dict]:
    out: list[dict] = []
    meta: dict[str, Any] = {}
    for sport, path in KB_PATHS.items():
        st, d = safe_get_json(sess, f"https://eu-offering-api.kambicdn.com/offering/v2018/rsiuspa/listView/{path}.json?lang=en_US&market=US")
        if st != 200 or not d:
            meta[sport] = {"status": st, "events": 0, "quotes": 0}
            continue
        evs = []
        for e in d.get("events", []):
            ev = e.get("event", {})
            if ev.get("state") not in (None, "NOT_STARTED"):
                continue
            if in_slate(parse_iso(ev.get("start") or "")):
                evs.append(ev)
        cnt = 0
        unknown = collections.Counter()
        for ev in evs:
            home_raw, away_raw = ev.get("homeName") or "", ev.get("awayName") or ""
            home, away = team_id(sport, home_raw), team_id(sport, away_raw)
            start = ev.get("start")
            st2, bo = safe_get_json(sess, f"https://eu-offering-api.kambicdn.com/offering/v2018/rsiuspa/betoffer/event/{ev['id']}.json?lang=en_US&market=US&includeParticipants=true")
            if st2 != 200 or not bo:
                continue
            for b in bo.get("betOffers", []):
                if b.get("suspended"):
                    continue
                outs = b.get("outcomes") or []
                if len(outs) != 2:
                    continue
                lab = b.get("criterion", {}).get("label") or ""
                mp = kambi_label(sport, lab, home_raw, away_raw)
                if mp is None:
                    unknown[lab] += 1
                    continue
                period, kind, team, _ = mp
                if any(o.get("status") not in (None, "OPEN") for o in outs):
                    continue
                if kind in ("total", "team_total"):
                    d2 = {(o.get("label") or "").lower(): o for o in outs}
                    if "over" not in d2 or "under" not in d2:
                        continue
                    oa, ob = parse_american(d2["over"].get("oddsAmerican")), parse_american(d2["under"].get("oddsAmerican"))
                    ln = d2["over"].get("line")
                    if oa is None or ob is None or ln is None:
                        continue
                    out.append(mk_quote("betrivers", sport, away, home, period, kind, team, float(ln) / 1000.0, oa, ob, False, start))
                    cnt += 1
                else:
                    hh = aa = None
                    for o in outs:
                        cand = o.get("participant") or o.get("label") or ""
                        tid = team_id(sport, cand)
                        if tid == home:
                            hh = o
                        elif tid == away:
                            aa = o
                    if hh is None or aa is None:
                        # fallback to '1'/'2' labels: 1 = home, 2 = away
                        d2 = {str(o.get("label")): o for o in outs}
                        if "1" in d2 and "2" in d2:
                            hh, aa = d2["1"], d2["2"]
                    if hh is None or aa is None:
                        continue
                    oa, ob = parse_american(hh.get("oddsAmerican")), parse_american(aa.get("oddsAmerican"))
                    if oa is None or ob is None:
                        continue
                    if kind == "spread":
                        ln = hh.get("line")
                        if ln is None:
                            continue
                        out.append(mk_quote("betrivers", sport, away, home, period, "spread", "", float(ln) / 1000.0, oa, ob, False, start))
                    else:
                        out.append(mk_quote("betrivers", sport, away, home, period, "moneyline", "", None, oa, ob, True, start))
                    cnt += 1
            time.sleep(0.15)
        meta[sport] = {"status": 200, "events": len(evs), "quotes": cnt}
    mark_main_by_balance(out)
    return out, meta


# ---------------- Bovada ----------------

BV_PATHS = {"NBA": "basketball/nba", "NFL": "football/nfl", "NHL": "hockey/nhl", "NCAAB": "basketball/college-basketball"}
BV_PERIOD = {"G": "FG", "1H": "1H", "Q1": "1Q", "P1": "1P"}


def strip_period_suffix(name: str) -> str:
    return re.sub(r"\s+-\s+(1H|1Q|1P|2H|2Q|3Q|4Q|2P|3P|RT)\s*$", "", name or "").strip()


def fetch_bovada(sess) -> tuple[list[dict], dict]:
    out: list[dict] = []
    meta: dict[str, Any] = {}
    for sport, path in BV_PATHS.items():
        st, d = safe_get_json(sess, f"https://www.bovada.lv/services/sports/event/coupon/events/A/description/{path}")
        if st != 200 or not d:
            meta[sport] = {"status": st, "events": 0, "quotes": 0}
            continue
        cnt = 0
        nev = 0
        for grp in d:
            for e in grp.get("events", []):
                if e.get("live"):
                    continue
                ts = e.get("startTime")
                t = dt.datetime.fromtimestamp(ts / 1000.0, dt.timezone.utc) if ts else None
                if not in_slate(t):
                    continue
                comps = e.get("competitors", [])
                h_raw = next((c.get("name") for c in comps if c.get("home")), None)
                a_raw = next((c.get("name") for c in comps if not c.get("home")), None)
                if not h_raw or not a_raw or "(W)" in (e.get("description") or ""):
                    continue
                home, away = team_id(sport, h_raw), team_id(sport, a_raw)
                start = t.isoformat()
                nev += 1
                for dg in e.get("displayGroups", []):
                    gname = dg.get("description") or ""
                    if gname not in ("Game Lines", "Alternate Lines"):
                        continue
                    is_alt_group = gname == "Alternate Lines"
                    for m in dg.get("markets", []):
                        if m.get("status") not in (None, "O"):
                            continue
                        pab = (m.get("period") or {}).get("abbreviation")
                        period = BV_PERIOD.get(pab)
                        if period is None:
                            continue
                        if sport == "NHL" and period in ("1H", "1Q"):
                            continue
                        if sport != "NHL" and period == "1P":
                            continue
                        if sport == "NCAAB" and period == "1Q":
                            continue
                        desc = (m.get("description") or "").strip()
                        outs = [o for o in m.get("outcomes", []) if o.get("status") in (None, "O")]
                        if desc in ("Point Spread", "Puck Line", "Spread"):
                            kind = "spread"
                        elif desc in ("Total", "Total Points", "Total Goals O/U"):
                            kind = "total"
                        elif desc == "Moneyline":
                            kind = "moneyline"
                        elif desc.startswith(("Total Points - ", "Total Goals O/U - ")):
                            kind = "team_total"
                        else:
                            continue
                        team = ""
                        if kind == "team_total":
                            tname = desc.split(" - ", 1)[1]
                            tid = team_id(sport, tname)
                            if tid == home:
                                team = "home"
                            elif tid == away:
                                team = "away"
                            else:
                                continue
                        if kind == "moneyline":
                            if len(outs) != 2:
                                continue
                            hh = aa = None
                            for o in outs:
                                tid = team_id(sport, strip_period_suffix(o.get("description") or ""))
                                if tid == home:
                                    hh = o
                                elif tid == away:
                                    aa = o
                            if hh is None or aa is None:
                                continue
                            oa = parse_american(hh.get("price", {}).get("american"))
                            ob = parse_american(aa.get("price", {}).get("american"))
                            if oa is None or ob is None:
                                continue
                            out.append(mk_quote("bovada", sport, away, home, period, "moneyline", "", None, oa, ob, True, start))
                            cnt += 1
                        elif kind == "spread":
                            by_home: dict[float, dict[str, int]] = collections.defaultdict(dict)
                            for o in outs:
                                tid = team_id(sport, strip_period_suffix(o.get("description") or ""))
                                h = o.get("price", {}).get("handicap")
                                od = parse_american(o.get("price", {}).get("american"))
                                if h is None or od is None:
                                    continue
                                try:
                                    hv = float(h)
                                except ValueError:
                                    continue
                                if tid == home:
                                    by_home[round(hv, 2)]["home"] = od
                                elif tid == away:
                                    by_home[round(-hv, 2)]["away"] = od
                            for lv, sd in by_home.items():
                                if "home" in sd and "away" in sd:
                                    out.append(mk_quote("bovada", sport, away, home, period, "spread", "", lv, sd["home"], sd["away"], (not is_alt_group), start))
                                    cnt += 1
                        else:
                            by_line: dict[float, dict[str, int]] = collections.defaultdict(dict)
                            for o in outs:
                                od_desc = (o.get("description") or "").lower()
                                h = o.get("price", {}).get("handicap")
                                od = parse_american(o.get("price", {}).get("american"))
                                if h is None or od is None:
                                    continue
                                try:
                                    hv = round(float(h), 2)
                                except ValueError:
                                    continue
                                if od_desc.startswith("over"):
                                    by_line[hv]["over"] = od
                                elif od_desc.startswith("under"):
                                    by_line[hv]["under"] = od
                            for lv, sd in by_line.items():
                                if "over" in sd and "under" in sd:
                                    main = (not is_alt_group)
                                    out.append(mk_quote("bovada", sport, away, home, period, kind, team, lv, sd["over"], sd["under"], main, start))
                                    cnt += 1
        meta[sport] = {"status": 200, "events": nev, "quotes": cnt}
    # Bovada lists team totals only under "Alternate Lines"; main = most balanced line there.
    mark_main_by_balance(out)
    return out, meta


# ---------------- Snapshot ----------------

def take_snapshot(idx: int) -> dict:
    sess = requests.Session()
    t0 = time.time()
    ts = dt.datetime.now(dt.timezone.utc)
    pin, pin_meta = fetch_pinnacle(sess)
    fd, fd_meta = fetch_fanduel(sess)
    br, br_meta = fetch_betrivers(sess)
    bv, bv_meta = fetch_bovada(sess)
    return {
        "snap_idx": idx,
        "ts_utc": ts.isoformat(),
        "ts_local": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 1),
        "meta": {"pinnacle": pin_meta, "fanduel": fd_meta, "betrivers": br_meta, "bovada": bv_meta},
        "quotes": pin + fd + br + bv,
    }


# ---------------- Analysis ----------------

def market_group(q: dict, pin_main_lines: dict) -> str:
    """Group for a matched quote. Alt = the exact line is not Pinnacle's main line for that market."""
    mk = (q["sport"], q["event"], q["period"], q["kind"], q["team"])
    main_line = pin_main_lines.get(mk)
    if q["kind"] != "moneyline" and main_line is not None and q["line"] != main_line:
        return "alt_lines"
    if q["kind"] == "team_total":
        return "team_totals"
    if q["period"] == "FG":
        return "full_game"
    if q["period"] == "1H":
        return "1H"
    return "1Q_1P"


GROUPS = ("full_game", "1H", "1Q_1P", "team_totals", "alt_lines")


def pct(x: float) -> float:
    return round(100.0 * x, 2)


def analyze_snapshot(snap: dict) -> dict:
    # De-duplicate identical (book, market, line) quotes (e.g. Bovada listing the main line again
    # under Alternate Lines at a worse price): keep the main-flagged quote, else the lower-hold one.
    dedup: dict[tuple, dict] = {}
    for q in snap["quotes"]:
        k = (q["book"],) + qkey(q)
        prev = dedup.get(k)
        if prev is None:
            dedup[k] = q
        elif q["main"] and not prev["main"]:
            dedup[k] = q
        elif q["main"] == prev["main"] and devig_pair(q["odds_a"], q["odds_b"])["hold"] < devig_pair(prev["odds_a"], prev["odds_b"])["hold"]:
            dedup[k] = q
    quotes = list(dedup.values())
    by_key: dict[tuple, dict[str, dict]] = collections.defaultdict(dict)
    for q in quotes:
        by_key[qkey(q)][q["book"]] = q

    pin_main_lines: dict[tuple, float] = {}
    for q in quotes:
        if q["book"] == "pinnacle" and q["main"] and q["line"] is not None:
            pin_main_lines[(q["sport"], q["event"], q["period"], q["kind"], q["team"])] = q["line"]

    # events per book
    events = {b: sorted({(q["sport"], q["event"]) for q in quotes if q["book"] == b}) for b in BOOKS}
    pin_events = set(events["pinnacle"])
    coverage = {b: {"events": len(events[b]), "matched_to_pinnacle": len(set(events[b]) & pin_events),
                    "unmatched": sorted(f"{s}:{e}" for s, e in set(events[b]) - pin_events)} for b in BOOKS}

    # hold table by (book, sport, group) -- group uses Pinnacle main line where the event matched Pinnacle
    holds: dict[tuple, list[float]] = collections.defaultdict(list)
    overrounds: dict[tuple, list[float]] = collections.defaultdict(list)
    for q in quotes:
        dv = devig_pair(q["odds_a"], q["odds_b"])
        mk = (q["sport"], q["event"], q["period"], q["kind"], q["team"])
        if q["book"] == "pinnacle":
            g = market_group(q, pin_main_lines)
        elif (q["sport"], q["event"]) in pin_events and mk in pin_main_lines or q["kind"] == "moneyline":
            g = market_group(q, pin_main_lines)
        else:
            # soft-book market with no Pinnacle counterpart: classify by own main flag
            if not q["main"] and q["kind"] != "moneyline":
                g = "alt_lines"
            elif q["kind"] == "team_total":
                g = "team_totals"
            elif q["period"] == "FG":
                g = "full_game"
            elif q["period"] == "1H":
                g = "1H"
            else:
                g = "1Q_1P"
        holds[(q["book"], q["sport"], g)].append(dv["hold"])
        overrounds[(q["book"], q["sport"], g)].append(dv["overround"])
        holds[(q["book"], "ALL", g)].append(dv["hold"])
        overrounds[(q["book"], "ALL", g)].append(dv["overround"])
    hold_table = []
    for k in sorted(holds):
        v = holds[k]
        hold_table.append({
            "book": k[0], "sport": k[1], "group": k[2], "n": len(v),
            "median_hold_pct": pct(statistics.median(v)),
            "mean_hold_pct": pct(statistics.mean(v)),
            "median_overround_pct": pct(statistics.median(overrounds[k])),
        })

    # quote counts by book/sport/period/kind
    qcount = collections.Counter((q["book"], q["sport"], q["period"], q["kind"]) for q in quotes)
    quote_counts = [{"book": k[0], "sport": k[1], "period": k[2], "kind": k[3], "n": v} for k, v in sorted(qcount.items())]

    # +EV evaluation of every soft-book side with an exact Pinnacle match
    legs = []
    for key, bm in by_key.items():
        pin = bm.get("pinnacle")
        if pin is None:
            continue
        pdv = devig_pair(pin["odds_a"], pin["odds_b"])
        grp = market_group(pin, pin_main_lines)
        for b in SOFT:
            sq = bm.get(b)
            if sq is None:
                continue
            # leave-one-out consensus: all books quoting this exact line except the evaluated soft book
            others = [ob for ob in bm if ob != b]
            cons = None
            if len(others) >= 3:
                dvs = [devig_pair(bm[ob]["odds_a"], bm[ob]["odds_b"]) for ob in others]
                cons = {m: statistics.mean(d[m] for d in dvs) for m in ("p_mult", "p_power", "p_shin")}
            for side_idx, side in enumerate(("a", "b")):
                soft_odds = sq["odds_a"] if side == "a" else sq["odds_b"]
                d = american_to_decimal(soft_odds)
                if side == "a":
                    ps = {m: pdv[m] for m in ("p_mult", "p_power", "p_shin")}
                    cs = cons
                else:
                    ps = {m: 1.0 - pdv[m] for m in ("p_mult", "p_power", "p_shin")}
                    cs = None if cons is None else {m: 1.0 - cons[m] for m in cons}
                p_worst = min(ps.values())
                ev_worst = p_worst * d - 1.0
                ev_mult = ps["p_mult"] * d - 1.0
                if pin["kind"] in ("total", "team_total"):
                    side_name = "over" if side == "a" else "under"
                    line_txt = f"{pin['line']}"
                elif pin["kind"] == "spread":
                    side_name = "home" if side == "a" else "away"
                    line_txt = f"{pin['line']:+g}" if side == "a" else f"{-pin['line']:+g}"
                else:
                    side_name = "home" if side == "a" else "away"
                    line_txt = "ML"
                team_name = pin["home"] if side_name == "home" else (pin["away"] if side_name == "away" else "")
                if pin["kind"] == "team_total":
                    team_name = pin["home"] if pin["team"] == "home" else pin["away"]
                leg = {
                    "key": "|".join(str(x) for x in key) + "|" + side,
                    "book": b, "sport": pin["sport"], "event": pin["event"], "period": pin["period"],
                    "kind": pin["kind"], "team_scope": pin["team"], "group": grp,
                    "side": side_name, "team": team_name, "line_txt": line_txt,
                    "soft_odds": soft_odds, "pin_a": pin["odds_a"], "pin_b": pin["odds_b"],
                    "pin_hold_pct": pct(pdv["hold"]),
                    "p_mult": round(ps["p_mult"], 4), "p_power": round(ps["p_power"], 4), "p_shin": round(ps["p_shin"], 4),
                    "p_worst": round(p_worst, 4),
                    "ev_mult_pct": pct(ev_mult), "ev_worst_pct": pct(ev_worst),
                    "n_books_loo": len(others),
                }
                if cs is not None:
                    cw = min(cs.values())
                    leg["cons_p_worst"] = round(cw, 4)
                    leg["cons_ev_worst_pct"] = pct(cw * d - 1.0)
                legs.append(leg)

    def summarize(rows: list[dict], ev_field: str) -> dict:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        evs = [r[ev_field] for r in rows]
        return {
            "n": n,
            "gt_0": sum(1 for e in evs if e > 0),
            "ge_1": sum(1 for e in evs if e >= 1.0),
            "ge_2": sum(1 for e in evs if e >= 2.0),
            "ge_5": sum(1 for e in evs if e >= 5.0),
            "pct_ge_2": round(100.0 * sum(1 for e in evs if e >= 2.0) / n, 2),
            "median_ev_pct": round(statistics.median(evs), 2),
            "mean_ev_pct": round(statistics.mean(evs), 2),
            "max_ev_pct": round(max(evs), 2),
        }

    def breakdown(rows: list[dict], ev_field: str, field: str) -> dict:
        out = {}
        for v in sorted({r[field] for r in rows}):
            out[v] = summarize([r for r in rows if r[field] == v], ev_field)
        return out

    cons_legs = [l for l in legs if "cons_ev_worst_pct" in l]
    # distinct market lines (a line has two sides); count lines with at least one side >= 2
    res = {
        "ts_utc": snap["ts_utc"], "ts_local": snap["ts_local"], "elapsed_s": snap["elapsed_s"],
        "meta": snap["meta"],
        "coverage": coverage,
        "quote_counts": quote_counts,
        "hold_table": hold_table,
        "vs_pinnacle": {
            "all": summarize(legs, "ev_worst_pct"),
            "all_mult": summarize(legs, "ev_mult_pct"),
            "by_group": breakdown(legs, "ev_worst_pct", "group"),
            "by_book": breakdown(legs, "ev_worst_pct", "book"),
            "by_sport": breakdown(legs, "ev_worst_pct", "sport"),
            "by_book_group": {f"{b}|{g}": summarize([l for l in legs if l["book"] == b and l["group"] == g], "ev_worst_pct")
                              for b in SOFT for g in GROUPS},
            "by_period_kind": {f"{p}|{k}": summarize([l for l in legs if l["period"] == p and l["kind"] == k], "ev_worst_pct")
                               for p, k in sorted({(l["period"], l["kind"]) for l in legs})},
        },
        "vs_consensus_loo3": {
            "all": summarize(cons_legs, "cons_ev_worst_pct"),
            "by_group": breakdown(cons_legs, "cons_ev_worst_pct", "group"),
            "by_book": breakdown(cons_legs, "cons_ev_worst_pct", "book"),
        },
        "top_legs": sorted(legs, key=lambda l: -l["ev_worst_pct"])[:25],
        "_legs": legs,
    }
    return res


def leg_index(an: dict) -> dict[str, dict]:
    return {l["key"] + "|" + l["book"]: l for l in an["_legs"]}


def classify_move(r0: dict, rk: dict | None) -> str:
    if rk is None:
        return "disappeared"
    soft_changed = rk["soft_odds"] != r0["soft_odds"]
    pin_changed = (rk["pin_a"] != r0["pin_a"]) or (rk["pin_b"] != r0["pin_b"])
    if not soft_changed and not pin_changed:
        return "unchanged"
    d0 = american_to_decimal(r0["soft_odds"])
    dk = american_to_decimal(rk["soft_odds"])
    p0 = r0["p_worst"]
    pk = rk["p_worst"]
    soft_shortened = dk < d0 - 1e-12
    pin_toward_soft = pk < p0 - 1e-9
    if soft_changed and soft_shortened and not pin_toward_soft:
        return "soft_converged_toward_pin"
    if pin_toward_soft and not soft_shortened:
        return "pin_moved_toward_soft"
    if soft_shortened and pin_toward_soft:
        return "both_converged"
    return "diverged_or_other"


def analyze_persistence(analyses: list[dict]) -> dict:
    idx = [leg_index(a) for a in analyses]
    out = {}
    for thr, name in ((2.0, "ge2"), (1.0, "ge1")):
        t0 = [l for l in analyses[0]["_legs"] if l["ev_worst_pct"] >= thr]
        rows = []
        for l0 in t0:
            k = l0["key"] + "|" + l0["book"]
            row = {kk: l0[kk] for kk in ("book", "sport", "event", "period", "kind", "group", "side", "team", "line_txt",
                                         "soft_odds", "pin_a", "pin_b", "ev_worst_pct")}
            for j in range(1, len(analyses)):
                lj = idx[j].get(k)
                row[f"t{j}_ev_worst_pct"] = None if lj is None else lj["ev_worst_pct"]
                row[f"t{j}_soft_odds"] = None if lj is None else lj["soft_odds"]
                row[f"t{j}_pin"] = None if lj is None else f"{lj['pin_a']}/{lj['pin_b']}"
                row[f"t{j}_move"] = classify_move(l0, lj)
            rows.append(row)
        summ = {"t0_count": len(t0)}
        for j in range(1, len(analyses)):
            evs = [r[f"t{j}_ev_worst_pct"] for r in rows]
            summ[f"t{j}_still_ge_thr"] = sum(1 for e in evs if e is not None and e >= thr)
            summ[f"t{j}_still_gt_0"] = sum(1 for e in evs if e is not None and e > 0)
            summ[f"t{j}_moves"] = dict(collections.Counter(r[f"t{j}_move"] for r in rows))
        summ["rows"] = rows
        out[name] = summ
    # new >=2% legs appearing after T0
    k0 = {l["key"] + "|" + l["book"] for l in analyses[0]["_legs"] if l["ev_worst_pct"] >= 2.0}
    for j in range(1, len(analyses)):
        kj = [l for l in analyses[j]["_legs"] if l["ev_worst_pct"] >= 2.0]
        out[f"t{j}_ge2_total"] = len(kj)
        out[f"t{j}_ge2_new_since_t0"] = sum(1 for l in kj if (l["key"] + "|" + l["book"]) not in k0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", type=int, default=3)
    ap.add_argument("--interval", type=int, default=270, help="Seconds between snapshot starts")
    ap.add_argument("--out-dir", type=str, default="data/spl148")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    snaps = []
    if args.analyze_only:
        for i in range(args.snapshots):
            with gzip.open(os.path.join(args.out_dir, f"snapshot_{i}.json.gz"), "rt", encoding="utf-8") as f:
                snaps.append(json.load(f))
    else:
        for i in range(args.snapshots):
            start = time.time()
            print(f"[snap {i}] fetching live feeds...", flush=True)
            snap = take_snapshot(i)
            snaps.append(snap)
            with gzip.open(os.path.join(args.out_dir, f"snapshot_{i}.json.gz"), "wt", encoding="utf-8") as f:
                json.dump(snap, f)
            print(f"  {snap['ts_local']} done in {snap['elapsed_s']}s quotes={len(snap['quotes'])} meta={json.dumps(snap['meta'])}", flush=True)
            if i < args.snapshots - 1:
                wait = max(0.0, args.interval - (time.time() - start))
                print(f"[sleep] {wait:.0f}s", flush=True)
                time.sleep(wait)

    analyses = [analyze_snapshot(s) for s in snaps]
    persistence = analyze_persistence(analyses) if len(analyses) >= 2 else {}
    clean = [{k: v for k, v in a.items() if not k.startswith("_")} for a in analyses]
    summary = {"snapshots": clean, "persistence": persistence}
    sp = os.path.join(args.out_dir, "audit_summary.json.gz")
    with gzip.open(sp, "wt", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    # leg-level rows for audit (compact)
    with gzip.open(os.path.join(args.out_dir, "legs.json.gz"), "wt", encoding="utf-8") as f:
        json.dump([a["_legs"] for a in analyses], f)
    for i, a in enumerate(analyses):
        vp = a["vs_pinnacle"]["all"]
        print(f"[T{i}] matched soft sides vs pinnacle={vp.get('n')} >0={vp.get('gt_0')} >=1={vp.get('ge_1')} >=2={vp.get('ge_2')} >=5={vp.get('ge_5')}", flush=True)
    print(f"[saved] {sp}", flush=True)


if __name__ == "__main__":
    main()
