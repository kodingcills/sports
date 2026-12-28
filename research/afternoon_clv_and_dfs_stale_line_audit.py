#!/usr/bin/env python3
"""Afternoon 4-hour CLV and DFS stale-line latency audit (Dec 28, 2026).

Reuses the feed fetching, normalization, devigging and +EV definitions from
research/soft_book_player_prop_ev_audit.py (morning snapshots in data/spl147/).

Parts:
  A. Score the morning (10 AM ET) >= +2% EV soft-book legs and > 54.34% PrizePicks
     standard legs against the afternoon Pinnacle devigged fair probability.
  B. Afternoon hold structure and +EV counts at T_pm0 and T_pm1 vs 10 AM ET.
  C. Direct DFS stale-line lag: sharp (Pinnacle or FanDuel) moves >= 0.5 line points
     or >= 3.0% devigged fair probability, and whether PrizePicks / Underdog
     standard 1.0x legs followed, were bumped/pulled/retiered, or stayed stale.
  D. Exact expected ROI of the best afternoon uncorrelated 5-pick / 6-pick Flex
     slips built only from standard 1.0x DFS legs priced vs Pinnacle.

Read-only public unauthenticated HTTP GETs, paced >= 1 s apart.
$0 live capital, $0 paid APIs, $0 BigQuery.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import gzip
import itertools
import json
import math
import os
import statistics
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import soft_book_player_prop_ev_audit as base  # noqa: E402

HURDLE = 0.5434
FLEX = {5: {5: 10.0, 4: 2.0, 3: 0.4}, 6: {6: 25.0, 5: 2.0, 4: 0.4}}
ET = dt.timezone(dt.timedelta(hours=-5))


# ---------------- paced fetching ----------------

def install_pacing(min_gap: float = 1.05) -> None:
    import requests

    orig = requests.Session.get
    last = [0.0]

    def paced(self, *a, **k):
        wait = min_gap - (time.time() - last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            return orig(self, *a, **k)
        finally:
            last[0] = time.time()

    requests.Session.get = paced


def fetch(label: str, out_dir: str) -> str:
    install_pacing()
    snap = base.take_snapshot(0)
    snap["label"] = label
    path = os.path.join(out_dir, f"snapshot_{label}.json.gz")
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(snap, f)
    print(f"[saved] {path} ts={snap['ts_utc']} elapsed={snap['elapsed_s']}s "
          f"book_props={len(snap['book_props'])} dfs_props={len(snap['dfs_props'])}", flush=True)
    return path


def load(path: str) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def et(ts: str) -> str:
    return dt.datetime.fromisoformat(ts).astimezone(ET).strftime("%I:%M:%S %p ET").lstrip("0")


# ---------------- indexing ----------------

def side_p(row: dict[str, Any], side: str) -> dict[str, float]:
    dv = base.devig_all(row["over_odds"], row["under_odds"])
    if side == "over":
        return {"mult": dv["p_mult"], "worst": dv["p_min"], "hold": dv["hold"]}
    return {"mult": 1.0 - dv["p_mult"], "worst": 1.0 - dv["p_max"], "hold": dv["hold"]}


class Snap:
    def __init__(self, raw: dict[str, Any], label: str):
        self.raw = raw
        self.label = label
        self.ts = raw["ts_utc"]
        self.book: dict[tuple, dict[str, Any]] = {}
        self.ps: dict[tuple, list[dict[str, Any]]] = collections.defaultdict(list)
        for x in raw["book_props"]:
            self.book[(x["book"], x["sport"], x["player"], x["stat"], x["line"])] = x
            self.ps[(x["book"], x["sport"], x["player"], x["stat"])].append(x)
        self.dfs: dict[tuple, list[dict[str, Any]]] = collections.defaultdict(list)
        for x in raw["dfs_props"]:
            self.dfs[(x["venue"], x["sport"], x["player"], x["stat"])].append(x)
        self.analysis = base.analyze_snapshot(raw)
        # player -> game mapping from sportsbook event names
        self.game: dict[tuple, str] = {}
        for x in raw["book_props"]:
            if x["book"] in ("fanduel", "bovada", "betrivers") and x.get("event_name"):
                self.game.setdefault((x["sport"], x["player"]), f"{x['sport']}|{x['event_name']}")

    def quote(self, book: str, sport: str, player: str, stat: str, line: float):
        return self.book.get((book, sport, player, stat, line))

    def main(self, book: str, sport: str, player: str, stat: str):
        rows = self.ps.get((book, sport, player, stat), [])
        if book == "bovada":
            rows = [r for r in rows if not r["is_alt"]] or rows
        return rows[0] if rows else None


def r2(x, n=2):
    return None if x is None else round(x, n)


# ---------------- Part A ----------------

def pinnacle_fair_at(snaps: list[Snap], sport, player, stat, line, side):
    """Pinnacle quote at the exact line; fall back to FanDuel exact line."""
    for s in snaps:
        q = s.quote("pinnacle", sport, player, stat, line)
        if q:
            return s.label, "pinnacle", q
    for s in snaps:
        q = s.quote("fanduel", sport, player, stat, line)
        if q:
            return s.label, "fanduel", q
    return None, None, None


def part_a(morning: Snap, pm: list[Snap]) -> dict[str, Any]:
    an = morning.analysis
    soft = sorted([v for v in an["_pin_legs_map"].values() if v["ev_worst_pct"] >= 2.0],
                  key=lambda x: -x["ev_worst_pct"])
    rows = []
    for l in soft:
        sport, player, stat, line, side = l["sport"], l["player_norm"], l["stat"], l["line"], l["side"]
        d_m = base.american_to_decimal(l["soft_odds"])
        row = {
            "book": l["book"], "sport": sport, "player": l["player"], "stat": stat, "line": line,
            "side": side, "tier": "alt" if l["is_alt"] else "main",
            "morning_soft_odds": l["soft_odds"],
            "morning_pin": f"{l['pin_over']}/{l['pin_under']}",
            "morning_p_worst": l["p_pin_worst"], "morning_ev_worst_pct": l["ev_worst_pct"],
        }
        for s in pm:
            lab, src, q = pinnacle_fair_at([s], sport, player, stat, line, side)
            sq = s.quote(l["book"], sport, player, stat, line)
            if q is None:
                # line moved: report Pinnacle's current main line instead
                cur = s.main("pinnacle", sport, player, stat)
                row[s.label] = {"status": "exact_line_missing",
                                "pin_main_now": None if cur is None else [cur["line"], cur["over_odds"], cur["under_odds"]]}
                continue
            sp = side_p(q, side)
            ev_close = 100.0 * (sp["worst"] * d_m - 1.0)
            dp = sp["worst"] - l["p_pin_worst"]
            if dp > 0.0005:
                verdict = "gained_clv"
            elif dp < -0.0005:
                verdict = "pin_moved_toward_soft"
            else:
                verdict = "unchanged"
            aft_soft_odds = None
            aft_soft_ev = None
            if sq is not None:
                aft_soft_odds = sq["over_odds"] if side == "over" else sq["under_odds"]
                aft_soft_ev = 100.0 * (sp["worst"] * base.american_to_decimal(aft_soft_odds) - 1.0)
            row[s.label] = {
                "status": "scored", "fair_source": src,
                "pin_now": f"{q['over_odds']}/{q['under_odds']}",
                "p_worst_now": round(sp["worst"], 4),
                "p_mult_now": round(sp["mult"], 4),
                "clv_prob_pts": round(100.0 * dp, 2),
                "morning_price_ev_vs_afternoon_fair_pct": round(ev_close, 2),
                "afternoon_soft_odds": aft_soft_odds,
                "afternoon_soft_ev_pct": r2(aft_soft_ev),
                "verdict": verdict,
            }
        rows.append(row)

    pp_rows = []
    top = an["dfs"]["prizepicks"]["vs_pinnacle"].get("top_legs", [])
    # top_legs only stores 10; recompute full list to be safe
    pp_legs = prizepicks_pin_legs(morning)
    for l in sorted([x for x in pp_legs if x["p_worst"] > HURDLE], key=lambda x: -x["p_worst"]):
        sport, player, stat, line, side = l["sport"], l["player_norm"], l["stat"], l["line"], l["side"]
        row = {"sport": sport, "player": l["player"], "stat": stat, "line": line, "side": side,
               "morning_pin": f"{l['pin_over']}/{l['pin_under']}", "morning_p_worst": l["p_worst"]}
        mk = [d for d in morning.dfs.get(("prizepicks", sport, player, stat), []) if d["line"] == line]
        row["morning_pp"] = [(d["line"], d["tier"]) for d in mk]
        for s in pm:
            now = [(d["line"], d["tier"]) for d in s.dfs.get(("prizepicks", sport, player, stat), [])]
            same = [d for d in s.dfs.get(("prizepicks", sport, player, stat), []) if d["line"] == line]
            lab, src, q = pinnacle_fair_at([s], sport, player, stat, line, side)
            ent: dict[str, Any] = {"pp_lines_now": now,
                                   "still_standard_same_line": any(d["tier"] == "standard" for d in same)}
            if same:
                ent["tier_now"] = "standard" if any(d["tier"] == "standard" for d in same) else same[0]["tier"]
            elif now:
                ent["tier_now"] = "line_changed"
            else:
                ent["tier_now"] = "pulled"
            if q is not None:
                sp = side_p(q, side)
                ent.update({"fair_source": src, "pin_now": f"{q['over_odds']}/{q['under_odds']}",
                            "p_worst_now": round(sp["worst"], 4),
                            "clv_prob_pts": round(100.0 * (sp["worst"] - l["p_worst"]), 2),
                            "still_above_5434": sp["worst"] > HURDLE})
            row[s.label] = ent
        pp_rows.append(row)
    return {"morning_snapshot": morning.label, "morning_ts_et": et(morning.ts),
            "soft_legs": rows, "prizepicks_legs": pp_rows}


def prizepicks_pin_legs(s: Snap) -> list[dict[str, Any]]:
    out = []
    for d in s.raw["dfs_props"]:
        if d["venue"] != "prizepicks" or d["tier"] != "standard":
            continue
        q = s.quote("pinnacle", d["sport"], d["player"], d["stat"], d["line"])
        if not q:
            continue
        po = side_p(q, "over")["mult"]
        side = "over" if po >= 0.5 else "under"
        sp = side_p(q, side)
        out.append({"sport": d["sport"], "player": d["player_raw"], "player_norm": d["player"],
                    "stat": d["stat"], "line": d["line"], "side": side,
                    "pin_over": q["over_odds"], "pin_under": q["under_odds"],
                    "p_worst": round(sp["worst"], 4)})
    return out


# ---------------- Part B ----------------

def part_b(snaps: list[Snap]) -> dict[str, Any]:
    out = {}
    for s in snaps:
        an = s.analysis
        hold = {k: v for k, v in an["hold_summary"].items() if k.startswith("pinnacle")}
        pin_all = []
        for x in s.raw["book_props"]:
            if x["book"] == "pinnacle":
                pin_all.append(base.devig_all(x["over_odds"], x["under_odds"])["hold"])
        svp = an["soft_vs_pinnacle"]
        by_sport = collections.defaultdict(lambda: {"sides": 0, "ge2": 0, "ge5": 0})
        for v in an["_pin_legs_map"].values():
            b = by_sport[v["sport"]]
            b["sides"] += 1
            b["ge2"] += v["ev_worst_pct"] >= 2.0
            b["ge5"] += v["ev_worst_pct"] >= 5.0
        dfs = {}
        for ven in ("prizepicks", "underdog"):
            vp = an["dfs"][ven]["vs_pinnacle"]
            legs = dfs_pin_legs(s, ven)
            dfs[ven] = {
                "standard_total": an["dfs"][ven]["total_standard"],
                "matched_pin": vp.get("n_matched", 0),
                "clear_5434_worst": vp.get("clear_5434_worst", 0),
                "clear_5434_by_sport": dict(collections.Counter(x["sport"] for x in legs if x["p_worst"] > HURDLE)),
                "max_p_worst": vp.get("max_p_worst"),
                "top5_flex_ev_pct_iid_mean": vp.get("top5_flex_ev_pct"),
                "top6_flex_ev_pct_iid_mean": vp.get("top6_flex_ev_pct"),
            }
        out[s.label] = {
            "ts_et": et(s.ts),
            "pinnacle_props": len(pin_all),
            "pinnacle_mean_hold_pct": round(100 * statistics.mean(pin_all), 2) if pin_all else None,
            "pinnacle_hold_by_sport": hold,
            "hold_summary": an["hold_summary"],
            "soft_vs_pin": {"sides": svp["total_sides"], "gt0": svp["gt_0_worst"],
                            "ge2": svp["gt_2_worst"], "ge5": svp["gt_5_worst"],
                            "by_book": svp.get("by_book"), "by_sport": dict(by_sport)},
            "soft_ge2_legs": [
                {k: v[k] for k in ("book", "sport", "player", "stat", "line", "side", "is_alt",
                                   "soft_odds", "pin_over", "pin_under", "ev_worst_pct")}
                for v in sorted(an["_pin_legs_map"].values(), key=lambda x: -x["ev_worst_pct"])
                if v["ev_worst_pct"] >= 2.0
            ],
            "dfs": dfs,
        }
    return out


def dfs_pin_legs(s: Snap, venue: str) -> list[dict[str, Any]]:
    out = []
    seen = set()
    for d in s.raw["dfs_props"]:
        if d["venue"] != venue or d["tier"] != "standard":
            continue
        key = (d["sport"], d["player"], d["stat"], d["line"])
        if key in seen:
            continue
        seen.add(key)
        q = s.quote("pinnacle", d["sport"], d["player"], d["stat"], d["line"])
        if not q:
            continue
        po = side_p(q, "over")["mult"]
        side = "over" if po >= 0.5 else "under"
        sp = side_p(q, side)
        out.append({"venue": venue, "sport": d["sport"], "player": d["player_raw"], "player_norm": d["player"],
                    "stat": d["stat"], "line": d["line"], "side": side,
                    "pin_over": q["over_odds"], "pin_under": q["under_odds"],
                    "p_worst": sp["worst"], "p_mult": sp["mult"],
                    "game": s.game.get((d["sport"], d["player"]))})
    return out


# ---------------- Part C ----------------

def sharp_moves(a: Snap, c: Snap) -> list[dict[str, Any]]:
    moves = []
    keys = set()
    for s in (a, c):
        for (bk, sport, player, stat) in s.ps:
            if bk in ("pinnacle", "fanduel"):
                keys.add((sport, player, stat))
    for k in sorted(keys):
        sport, player, stat = k
        info: dict[str, Any] = {"sport": sport, "player": player, "stat": stat, "books": {}}
        moved = False
        for bk in ("pinnacle", "fanduel"):
            ra = a.main(bk, sport, player, stat)
            rc = c.main(bk, sport, player, stat)
            if ra is None or rc is None:
                if ra is not None or rc is not None:
                    info["books"][bk] = {"status": "only_one_snapshot",
                                         "a": None if ra is None else [ra["line"], ra["over_odds"], ra["under_odds"]],
                                         "c": None if rc is None else [rc["line"], rc["over_odds"], rc["under_odds"]]}
                continue
            dl = round(rc["line"] - ra["line"], 2)
            pa = base.devig_all(ra["over_odds"], ra["under_odds"])["p_mult"]
            pc = base.devig_all(rc["over_odds"], rc["under_odds"])["p_mult"]
            ent = {"a": [ra["line"], ra["over_odds"], ra["under_odds"]],
                   "c": [rc["line"], rc["over_odds"], rc["under_odds"]],
                   "line_change": dl}
            if abs(dl) >= 0.5:
                ent["move"] = "line"
                # Direction is expressed as the side the market moved toward:
                # a higher line means the Over became less likely.
                ent["direction"] = "under" if dl > 0 else "over"
                moved = True
            elif abs(pc - pa) >= 0.03:
                ent["move"] = "prob"
                ent["dp_over_pts"] = round(100 * (pc - pa), 2)
                ent["direction"] = "over" if pc > pa else "under"
                moved = True
            else:
                ent["move"] = "none"
                ent["dp_over_pts"] = round(100 * (pc - pa), 2)
            info["books"][bk] = ent
        if moved:
            dirs = {v.get("direction") for v in info["books"].values() if v.get("move") in ("line", "prob")}
            info["sharp_direction"] = dirs.pop() if len(dirs) == 1 else "mixed"
            info["moved_by"] = [bk for bk, v in info["books"].items() if v.get("move") in ("line", "prob")]
            moves.append(info)
    return moves


DERIVATIVE_TOKENS = ("first", "per carry", "consecutive", "quarter", "half", "longest", "period")


def is_derivative_stat(raw: str) -> bool:
    rl = (raw or "").lower()
    return any(t in rl for t in DERIVATIVE_TOKENS)


def sharp_ref_line(a: Snap, sport, player, stat):
    for bk in ("pinnacle", "fanduel"):
        r = a.main(bk, sport, player, stat)
        if r is not None:
            return r["line"]
    return None


def pick_main_standard(rows: list[dict[str, Any]], ref: float | None):
    """PrizePicks lists some derivative NFL stats (e.g. 'Rush Yards in First 5 Attempts')
    that normalize onto the full-game stat. When several standard lines share a
    player-stat, keep the one closest to the sharp book's main line."""
    if not rows:
        return None
    if len(rows) == 1 or ref is None:
        return max(rows, key=lambda d: d["line"]) if ref is None else rows[0]
    return min(rows, key=lambda d: abs(d["line"] - ref))


def classify_dfs(a: Snap, c: Snap, venue: str, sport, player, stat, direction) -> dict[str, Any]:
    da = a.dfs.get((venue, sport, player, stat), [])
    dc = c.dfs.get((venue, sport, player, stat), [])
    ref = sharp_ref_line(a, sport, player, stat)
    sa_all = [d for d in da if d["tier"] == "standard"]
    sc_all = [d for d in dc if d["tier"] == "standard"]
    main_a = pick_main_standard(sa_all, ref)
    sa = [main_a] if main_a else []
    sc = sc_all
    res: dict[str, Any] = {
        "a": sorted((d["line"], d["tier"]) for d in da),
        "c": sorted((d["line"], d["tier"]) for d in dc),
    }
    if not sa:
        res["status"] = "not_standard_at_start" if da else "not_listed_at_start"
        return res
    la = sa[0]["line"]
    res["start_standard_line"] = la
    if not dc:
        res["status"] = "pulled"
        return res
    if not sc:
        res["status"] = "retiered_nonstandard"
        return res
    same = [d for d in sc if d["line"] == la]
    if same:
        res["status"] = "stale_same_line"
        res["line_now"] = la
        return res
    lc = min((d["line"] for d in sc), key=lambda x: abs(x - la))
    # If the start line was a derivative, or the closest current line is far away,
    # do not call it a move of the main line.
    if ref is not None and abs(la - ref) > 0.5 * max(1.0, abs(ref)) and abs(lc - la) > 0.5 * max(1.0, abs(la)):
        res["status"] = "ambiguous_derivative_line"
        return res
    res["line_now"] = lc
    dl = lc - la
    if direction in ("over", "under"):
        # DFS raising its line follows a market move toward the Under.
        same_dir = (dl > 0 and direction == "under") or (dl < 0 and direction == "over")
        res["status"] = "moved_with_sharp" if same_dir else "moved_against_sharp"
    else:
        res["status"] = "moved_line"
    return res


def price_dfs_leg(c: Snap, venue, sport, player, stat, line) -> dict[str, Any] | None:
    q = c.quote("pinnacle", sport, player, stat, line)
    src = "pinnacle"
    if q is None:
        q = c.quote("fanduel", sport, player, stat, line)
        src = "fanduel"
    if q is None:
        return None
    po = side_p(q, "over")
    side = "over" if po["mult"] >= 0.5 else "under"
    sp = side_p(q, side)
    return {"side": side, "fair_source": src, "odds": f"{q['over_odds']}/{q['under_odds']}",
            "p_worst": round(sp["worst"], 4), "p_mult": round(sp["mult"], 4)}


def part_c(a: Snap, c: Snap) -> dict[str, Any]:
    moves = sharp_moves(a, c)
    rows = []
    for mv in moves:
        sport, player, stat = mv["sport"], mv["player"], mv["stat"]
        row = dict(mv)
        for ven in ("prizepicks", "underdog"):
            cl = classify_dfs(a, c, ven, sport, player, stat, mv["sharp_direction"])
            if cl["status"] == "stale_same_line":
                pr = price_dfs_leg(c, ven, sport, player, stat, cl["line_now"])
                cl["priced_at_end"] = pr
                # morning price for comparison
                pr0 = price_dfs_leg(a, ven, sport, player, stat, cl["line_now"])
                cl["priced_at_start"] = pr0
            row[ven] = cl
        rows.append(row)
    summary = {}
    for ven in ("prizepicks", "underdog"):
        cnt = collections.Counter(r[ven]["status"] for r in rows)
        stale = [r for r in rows if r[ven]["status"] == "stale_same_line"]
        priced = [r for r in stale if r[ven].get("priced_at_end")]
        clears = [r for r in priced if r[ven]["priced_at_end"]["p_worst"] > HURDLE]
        summary[ven] = {
            "status_counts": dict(cnt),
            "stale_count": len(stale),
            "stale_priced_at_end": len(priced),
            "stale_mean_p_worst_end": round(statistics.mean([r[ven]["priced_at_end"]["p_worst"] for r in priced]), 4) if priced else None,
            "stale_mean_p_worst_start": round(statistics.mean([r[ven]["priced_at_start"]["p_worst"] for r in priced if r[ven].get("priced_at_start")]), 4) if any(r[ven].get("priced_at_start") for r in priced) else None,
            "stale_clear_5434": len(clears),
            "stale_clear_legs": [
                {"sport": r["sport"], "player": r["player"], "stat": r["stat"],
                 "line": r[ven]["line_now"], **r[ven]["priced_at_end"],
                 "p_start": None if not r[ven].get("priced_at_start") else r[ven]["priced_at_start"]["p_worst"]}
                for r in clears
            ],
            "stale_legs": [
                {"sport": r["sport"], "player": r["player"], "stat": r["stat"], "line": r[ven]["line_now"],
                 "moved_by": r["moved_by"], "sharp_direction": r["sharp_direction"],
                 "pin": r["books"].get("pinnacle"), "fd": r["books"].get("fanduel"),
                 "end": r[ven].get("priced_at_end"), "start": r[ven].get("priced_at_start")}
                for r in stale
            ],
        }
    return {"from": a.label, "from_ts_et": et(a.ts), "to": c.label, "to_ts_et": et(c.ts),
            "sharp_moved_player_stats": len(moves),
            "sharp_moved_by_sport": dict(collections.Counter(mv["sport"] for mv in moves)),
            "sharp_moved_by_book": dict(collections.Counter(bk for mv in moves for bk in mv["moved_by"])),
            "summary": summary, "rows": rows}


# ---------------- Part D ----------------

def pois_binom(ps: list[float]) -> list[float]:
    dist = [1.0]
    for p in ps:
        nd = [0.0] * (len(dist) + 1)
        for k, v in enumerate(dist):
            nd[k] += v * (1 - p)
            nd[k + 1] += v * p
        dist = nd
    return dist


def flex_ev(ps: list[float]) -> float:
    n = len(ps)
    dist = pois_binom(ps)
    return sum(dist[k] * m for k, m in FLEX[n].items()) - 1.0


def best_slip(legs: list[dict[str, Any]], n: int, mode: str) -> dict[str, Any] | None:
    """mode: 'game' = at most one leg per game; 'player' = at most one leg per player;
    'none' = no constraint (top-n by p, morning-report style)."""
    pool = sorted(legs, key=lambda x: -x["p_worst"])
    # candidate pool: top legs, plus best per group
    cand = pool[:40]
    if len(cand) < n:
        return None
    best = None
    for combo in itertools.combinations(cand, n):
        if mode == "game":
            gs = [x["game"] or f"unk|{x['player_norm']}" for x in combo]
            if len(set(gs)) < n:
                continue
        elif mode == "player":
            if len({x["player_norm"] for x in combo}) < n:
                continue
        ps = [x["p_worst"] for x in combo]
        ev = flex_ev(ps)
        if best is None or ev > best[0]:
            best = (ev, combo)
    if best is None:
        return None
    ev, combo = best
    return {
        "n": n, "constraint": mode, "ev_pct": round(100 * ev, 2),
        "mean_p_worst": round(statistics.mean([x["p_worst"] for x in combo]), 4),
        "legs": [{k: x[k] for k in ("sport", "player", "stat", "line", "side", "game")}
                 | {"p_worst": round(x["p_worst"], 4), "pin": f"{x['pin_over']}/{x['pin_under']}"}
                 for x in combo],
    }


def part_d(snaps: list[Snap]) -> dict[str, Any]:
    out = {}
    for s in snaps:
        out[s.label] = {}
        for ven in ("prizepicks", "underdog"):
            legs = dfs_pin_legs(s, ven)
            unmapped = sum(1 for x in legs if not x["game"])
            res = {"matched_standard_legs": len(legs), "unmapped_game": unmapped,
                   "games_represented": len({x["game"] for x in legs if x["game"]}),
                   "clear_5434": sum(1 for x in legs if x["p_worst"] > HURDLE)}
            for n in (5, 6):
                for mode in ("game", "player", "none"):
                    res[f"{n}flex_{mode}"] = best_slip(legs, n, mode)
            out[s.label][ven] = res
    return out


# ---------------- main ----------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", choices=["pm0", "pm1"], help="Take one paced afternoon snapshot")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--out-dir", default="data/spl160")
    ap.add_argument("--morning", default="data/spl147/snapshot_2.json.gz")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.fetch:
        fetch(args.fetch, args.out_dir)
        return
    if not args.analyze:
        ap.error("pass --fetch or --analyze")

    morning = Snap(load(args.morning), "am_t2")
    pm = [Snap(load(os.path.join(args.out_dir, f"snapshot_{lab}.json.gz")), lab) for lab in ("pm0", "pm1")]
    morning0 = Snap(load("data/spl147/snapshot_0.json.gz"), "am_t0")
    res = {
        "snapshots": {s.label: {"ts_utc": s.ts, "ts_et": et(s.ts), "meta": s.raw["meta"],
                                "book_props": len(s.raw["book_props"]), "dfs_props": len(s.raw["dfs_props"])}
                      for s in [morning0, morning] + pm},
        "A_clv": part_a(morning, pm),
        "A_clv_from_morning_t0": part_a(morning0, pm),
        "B_afternoon": part_b([morning0, morning] + pm),
        "C_stale": {
            "am_t2_to_pm0": part_c(morning, pm[0]),
            "pm0_to_pm1": part_c(pm[0], pm[1]),
            "am_t0_to_pm0": part_c(morning0, pm[0]),
        },
        "D_portfolio": part_d([morning, pm[0], pm[1]]),
    }
    path = os.path.join(args.out_dir, "audit_summary.json.gz")
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()

