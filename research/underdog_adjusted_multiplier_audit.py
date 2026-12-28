#!/usr/bin/env python3
"""Underdog Fantasy adjusted-multiplier (payout_multiplier != 1.0) leg audit.

Audits every Underdog pick'em option on tonight's NFL MNF, NBA and NHL boards
against a simultaneous snapshot of Pinnacle, FanDuel NJ, BetRivers (Kambi) and
Bovada two-way player-prop ladders (main and alternate lines).

Questions:
  1. How does Underdog's per-leg payout_multiplier enter the entry payout?
     Checked from the payload: payout_multiplier vs odds.fantasy.decimal /
     probability vs the top-level decimal_price / american_price.
  2. What internal hold does Underdog embed in each two-sided line, from its
     own multipliers, including lines no sportsbook posts?
  3. What is the true edge (p_fair - p_breakeven) of each leg against
     de-vigged sharp sportsbook probabilities at the exact same line?
  4. Does any multiplier bucket, sport, or discrete stat clear 0% / +2% EV?

Snapshot: data/spl165/snapshot_live.json.gz (public unauthenticated GETs,
paced). $0 live capital, $0 paid APIs, $0 BigQuery.
"""
from __future__ import annotations

import collections
import datetime as dt
import gzip
import itertools
import json
import math
import os
import statistics
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import soft_book_player_prop_ev_audit as base  # noqa: E402

ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "spl165")
SNAP = os.path.join(DATA, "snapshot_live.json.gz")
ET = dt.timezone(dt.timedelta(hours=-5))

# Published Underdog Pick'em ladders (help centre, 2026): Standard 2=3.5x,
# 3=6.5x, 4=12x, 5=20x; Flex 3=3.25x/1.09x, 5=10x/2.5x. The brief's 3x/6x/10x
# ladder is the older (pre-Feb-2026) Standard ladder; reported as sensitivity.
LADDERS = {
    "current": {"std2": 3.5, "std3": 6.5, "std5": 20.0, "flex5": (10.0, 2.5), "flex3": (3.25, 1.09)},
    "legacy_brief": {"std2": 3.0, "std3": 6.0, "std5": 20.0, "flex5": (10.0, 2.5), "flex3": (3.0, 1.0)},
}
SHARP = ("pinnacle", "fanduel", "betrivers")
CLEAN_HOLD = 0.08
AGREE_TOL = 0.03
TONIGHT_CUTOFF_UTC = "2026-12-29T06:00:00Z"


def bucket(m: float) -> str:
    if m <= 0.80:
        return "1_deep_discount(<=0.80)"
    if m < 0.98:
        return "2_mild_discount(0.80-0.98)"
    if m <= 1.02:
        return "3_standard(0.98-1.02)"
    if m <= 1.25:
        return "4_mild_boost(1.02-1.25)"
    return "5_heavy_boost(>1.25)"


BUCKETS = ["1_deep_discount(<=0.80)", "2_mild_discount(0.80-0.98)", "3_standard(0.98-1.02)",
           "4_mild_boost(1.02-1.25)", "5_heavy_boost(>1.25)"]


def map_stat(sport: str, disp: str) -> str | None:
    d = (disp or "").lower().strip()
    if sport == "NBA" and d.replace(" ", "") == "pts+rebs+asts":
        return "pts_reb_ast"  # base.norm_stat maps this to pts_reb (substring bug)
    return base.norm_stat(sport, d)


def fnum(x: Any) -> float | None:
    if x is None:
        return None
    try:
        return float(str(x).replace("+", ""))
    except ValueError:
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def r(x, n=4):
    return None if x is None else round(x, n)


def pct(x, n=2):
    return None if x is None else round(100 * x, n)


def pois_binom(ps: list[float]) -> list[float]:
    dist = [1.0]
    for p in ps:
        nd = [0.0] * (len(dist) + 1)
        for k, v in enumerate(dist):
            nd[k] += v * (1 - p)
            nd[k + 1] += v * p
        dist = nd
    return dist


def load() -> dict[str, Any]:
    with gzip.open(SNAP, "rt") as f:
        return json.load(f)


# ---------------- Underdog legs ----------------

def build_ud(snap: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    lines = []
    for x in snap["underdog"]:
        if not x.get("game_start") or x["game_start"] >= TONIGHT_CUTOFF_UTC:
            continue
        if x.get("game_status") != "scheduled" or x.get("live_event"):
            continue
        stat = map_stat(x["sport"], x["stat_display"])
        opts = {}
        for o in x["options"]:
            if o.get("status") not in (None, "active"):
                continue
            opts[o["choice"]] = o
        if not opts:
            continue
        lines.append({
            "sport": x["sport"], "player_raw": x["player"], "player": base.norm_player(x["player"]),
            "stat_display": x["stat_display"], "stat": stat, "line": round(float(x["stat_value"]), 2),
            "game": f"{x['sport']}|{x['game']}", "opts": opts, "updated_at": x["line_updated_at"],
            "has_alternates": x["has_alternates"],
        })
    legs = []
    for li, ln in enumerate(lines):
        for ch, o in ln["opts"].items():
            m = fnum(o["payout_multiplier"])
            legs.append({
                "line_idx": li, "sport": ln["sport"], "player": ln["player"], "player_raw": ln["player_raw"],
                "stat_display": ln["stat_display"], "stat": ln["stat"], "line": ln["line"], "game": ln["game"],
                "choice": ch, "side": "over" if ch == "higher" else "under", "M": m,
                "bucket": bucket(m), "two_sided": len(ln["opts"]) == 2,
                "decimal_price": fnum(o["decimal_price"]), "american_price": o["american_price"],
                "fantasy_decimal": fnum(o["fantasy_decimal"]),
                "fantasy_prob": (fnum(o["fantasy_probability"]) or 0) / 100.0,
            })
    return lines, legs


# ---------------- sportsbook reference ----------------

def build_books(snap: dict[str, Any]) -> dict[tuple, dict[str, dict]]:
    idx: dict[tuple, dict[str, dict]] = collections.defaultdict(dict)
    for b in snap["book_props"]:
        dv = base.devig_all(b["over_odds"], b["under_odds"])
        key = (b["sport"], b["player"], b["stat"], round(float(b["line"]), 2))
        idx[key][b["book"]] = {
            "over_odds": b["over_odds"], "under_odds": b["under_odds"], "hold": dv["hold"],
            "over": {"mult": dv["p_mult"], "power": dv["p_power"], "shin": dv["p_shin"]},
            "is_alt": b["is_alt"],
        }
    return idx


def side_p(q: dict, side: str, meth: str) -> float:
    p = q[side if side == "over" else "over"][meth]
    return p if side == "over" else 1.0 - p


def reference(idx, leg) -> dict[str, Any]:
    if not leg["stat"]:
        return {"matched": False}
    q = idx.get((leg["sport"], leg["player"], leg["stat"], leg["line"]))
    if not q:
        return {"matched": False}
    out: dict[str, Any] = {"matched": True, "books": {}}
    clean = {}
    for bk, v in q.items():
        rec = {m: side_p(v, leg["side"], m) for m in ("mult", "power", "shin")}
        rec["hold"] = v["hold"]
        rec["mid"] = statistics.median(rec[m] for m in ("mult", "power", "shin"))
        out["books"][bk] = rec
        if v["hold"] <= CLEAN_HOLD:
            clean[bk] = rec
    sharp_clean = {bk: v for bk, v in clean.items() if bk in SHARP}
    out["n_sharp_clean"] = len(sharp_clean)
    if sharp_clean:
        out["p_fair"] = statistics.median(v["mid"] for v in sharp_clean.values())
        out["p_fair_worst"] = min(min(v[m] for m in ("mult", "power", "shin")) for v in sharp_clean.values())
        out["ref"] = "+".join(sorted(sharp_clean))
        if len(sharp_clean) >= 2:
            vals = [v["mid"] for v in sharp_clean.values()]
            out["agree"] = (max(vals) - min(vals)) <= AGREE_TOL
        else:
            out["agree"] = None
    if "bovada" in clean:
        out["p_bovada"] = clean["bovada"]["mid"]
    # consensus incl. bovada for cross-check
    if clean:
        out["p_all_clean"] = statistics.median(v["mid"] for v in clean.values())
    return out


# ---------------- slips ----------------

def std_ev(legs, B):
    p = math.prod(l["p_fair"] for l in legs)
    m = math.prod(l["M"] for l in legs)
    return B * m * p - 1.0


def flex5_ev(legs, top=10.0, one=2.5, drop_loser=True):
    """Exact enumeration over 2^5 outcomes. Primary rule: a losing leg's own
    multiplier is not applied (Underdog help: losing selections disqualify
    their multipliers; the 1-loss Flex payout depends on the multiplier of the
    loss). Sensitivity: all multipliers applied regardless."""
    n = len(legs)
    ev = 0.0
    for mask in range(1 << n):
        pr = 1.0
        losers = []
        for i, l in enumerate(legs):
            if mask >> i & 1:
                pr *= l["p_fair"]
            else:
                pr *= 1 - l["p_fair"]
                losers.append(i)
        if len(losers) == 0:
            pay = top * math.prod(l["M"] for l in legs)
        elif len(losers) == 1:
            if drop_loser:
                pay = one * math.prod(l["M"] for i, l in enumerate(legs) if i != losers[0])
            else:
                pay = one * math.prod(l["M"] for l in legs)
        else:
            pay = 0.0
        ev += pr * pay
    return ev - 1.0


def uncorrelated_ok(legs) -> bool:
    if len({l["player"] for l in legs}) != len(legs):
        return False
    if len({l["game"] for l in legs}) != len(legs):
        return False
    return True


def best_slips(cands: list[dict], k: int, fn, pool_n: int = 36) -> dict | None:
    pool = sorted(cands, key=lambda l: -l["ev_leg5"])[:pool_n]
    best = None
    for combo in itertools.combinations(pool, k):
        if not uncorrelated_ok(combo):
            continue
        ev = fn(list(combo))
        if best is None or ev > best[0]:
            best = (ev, combo)
    if best is None:
        return None
    ev, combo = best
    return {
        "ev_pct": pct(ev),
        "legs": [f"{l['sport']} {l['player_raw']} {l['stat_display']} {l['choice']} {l['line']} "
                 f"(M={l['M']}, p_fair={l['p_fair']:.3f}, legEV5={100 * l['ev_leg5']:+.1f}%)" for l in combo],
    }


# ---------------- main ----------------

def main() -> None:
    snap = load()
    lines, legs = build_ud(snap)
    idx = build_books(snap)
    lad = LADDERS["current"]
    g = {"std2": lad["std2"] ** 0.5, "std3": lad["std3"] ** (1 / 3), "std5": lad["std5"] ** 0.2}
    g_old = {"std3": 6.0 ** (1 / 3), "std2": 3.0 ** 0.5}

    # payload pricing-mechanism check
    mech = {}
    ms = [l for l in legs if l["fantasy_prob"] > 0]
    mech["n_options"] = len(legs)
    mech["median_M_times_fantasy_prob"] = r(med(l["M"] * l["fantasy_prob"] for l in ms))
    mech["median_fantasy_decimal_over_M"] = r(med(l["fantasy_decimal"] / l["M"] for l in ms if l["M"]))
    std = [l for l in ms if abs(l["M"] - 1.0) < 1e-9]
    mech["standard_M1_options"] = len(std)
    mech["standard_M1_fantasy_decimal_counts"] = dict(collections.Counter(l["fantasy_decimal"] for l in std).most_common(3))
    mech["standard_M1_fantasy_prob_counts"] = dict(collections.Counter(l["fantasy_prob"] for l in std).most_common(3))
    mech["standard_M1_top_level_decimal_price_range"] = [min(l["decimal_price"] for l in std), max(l["decimal_price"] for l in std)] if std else None
    for k in (2, 3, 4, 5):
        mech[f"1.87^{k}"] = r(1.87 ** k, 3)
    by_b = {}
    for b in BUCKETS:
        sub = [l for l in ms if l["bucket"] == b]
        if sub:
            by_b[b] = {"n": len(sub), "median_fantasy_decimal_over_M": r(med(l["fantasy_decimal"] / l["M"] for l in sub)),
                       "median_M_times_fantasy_prob": r(med(l["M"] * l["fantasy_prob"] for l in sub))}
    mech["by_bucket"] = by_b

    # internal hold on two-sided lines
    two = []
    for li, ln in enumerate(lines):
        if "higher" in ln["opts"] and "lower" in ln["opts"]:
            mh = fnum(ln["opts"]["higher"]["payout_multiplier"])
            ml = fnum(ln["opts"]["lower"]["payout_multiplier"])
            if not mh or not ml:
                continue
            rec = {"sport": ln["sport"], "stat": ln["stat_display"], "Mh": mh, "Ml": ml,
                   "line_idx": li, "player": ln["player"]}
            for name, gg in (("std5", g["std5"]), ("std3", g["std3"]), ("std2", g["std2"]), ("legacy_std3", g_old["std3"])):
                rec[f"hold_{name}"] = 1 / (mh * gg) + 1 / (ml * gg) - 1
            # Underdog's own probability sum (integer %)
            ph = fnum(ln["opts"]["higher"]["fantasy_probability"]) / 100
            pl = fnum(ln["opts"]["lower"]["fantasy_probability"]) / 100
            rec["ud_prob_sum"] = ph + pl
            # top-level decimal price hold (sportsbook-style quote)
            dh = fnum(ln["opts"]["higher"]["decimal_price"])
            dl = fnum(ln["opts"]["lower"]["decimal_price"])
            rec["decimal_price_hold"] = 1 - 1 / (1 / dh + 1 / dl)
            two.append(rec)
    hold_by_line = {t["line_idx"]: t for t in two}

    # reference matching
    for l in legs:
        ref = reference(idx, l)
        l.update({k: v for k, v in ref.items() if k != "books"})
        l["books"] = ref.get("books", {})
        for name in ("std5", "std3", "std2"):
            l[f"p_be_{name}"] = 1 / (l["M"] * g[name])
        l["p_be_legacy_std3"] = 1 / (l["M"] * g_old["std3"])
        if l.get("p_fair") is not None:
            for name in ("std5", "std3", "std2"):
                l[f"ev_leg_{name}"] = l["p_fair"] * l["M"] * g[name] - 1
            l["ev_leg5"] = l["ev_leg_std5"]
            l["ev_leg_legacy_std3"] = l["p_fair"] * l["M"] * g_old["std3"] - 1
            l["edge_std5"] = l["p_fair"] - l["p_be_std5"]
            l["ud_prob_minus_fair"] = l["fantasy_prob"] - l["p_fair"]

    matched = [l for l in legs if l.get("p_fair") is not None]
    bov_only = [l for l in legs if l.get("p_fair") is None and l.get("p_bovada") is not None]

    def summarize(sub_all, sub_m):
        li = {l["line_idx"] for l in sub_all}
        holds = [hold_by_line[i]["hold_std5"] for i in li if i in hold_by_line]
        holds3 = [hold_by_line[i]["hold_std3"] for i in li if i in hold_by_line]
        return {
            "legs": len(sub_all),
            "two_sided_legs": sum(1 for l in sub_all if l["two_sided"]),
            "mean_M": r(mean(l["M"] for l in sub_all), 3),
            "lines_with_internal_hold": len(holds),
            "mean_internal_hold_std5_pct": pct(mean(holds)),
            "median_internal_hold_std5_pct": pct(med(holds)),
            "mean_internal_hold_std3_pct": pct(mean(holds3)),
            "sharp_matched_legs": len(sub_m),
            "mean_p_fair": r(mean(l["p_fair"] for l in sub_m)),
            "mean_ud_fantasy_prob": r(mean(l["fantasy_prob"] for l in sub_m)),
            "mean_leg_ev_std5_pct": pct(mean(l["ev_leg_std5"] for l in sub_m)),
            "median_leg_ev_std5_pct": pct(med(l["ev_leg_std5"] for l in sub_m)),
            "mean_leg_ev_std3_pct": pct(mean(l["ev_leg_std3"] for l in sub_m)),
            "mean_leg_ev_std2_pct": pct(mean(l["ev_leg_std2"] for l in sub_m)),
            "mean_leg_ev_legacy_std3_pct": pct(mean(l["ev_leg_legacy_std3"] for l in sub_m)),
            "mean_leg_ev_std5_worst_devig_pct": pct(mean(l["p_fair_worst"] * l["M"] * g["std5"] - 1 for l in sub_m)),
            "legs_ev_std5_gt0": sum(1 for l in sub_m if l["ev_leg_std5"] > 0),
            "legs_ev_std5_gt2": sum(1 for l in sub_m if l["ev_leg_std5"] > 0.02),
            "legs_ev_std3_gt0": sum(1 for l in sub_m if l["ev_leg_std3"] > 0),
            "legs_ev_std3_gt2": sum(1 for l in sub_m if l["ev_leg_std3"] > 0.02),
            "legs_ev_std2_gt0": sum(1 for l in sub_m if l["ev_leg_std2"] > 0),
        }

    res: dict[str, Any] = {
        "snapshot_ts_utc": snap["ts"], "meta": snap["meta"],
        "ladder_current": lad, "per_leg_base": {k: r(v) for k, v in g.items()},
        "breakeven_M1": {k: r(1 / v) for k, v in g.items()},
        "mechanism": mech,
        "universe": {
            "tonight_lines": len(lines), "tonight_options": len(legs),
            "by_sport_lines": dict(collections.Counter(l["sport"] for l in lines)),
            "two_sided_lines": len(two), "one_sided_lines": len(lines) - len(two),
            "options_by_bucket": dict(collections.Counter(l["bucket"] for l in legs)),
            "adjusted_options": sum(1 for l in legs if abs(l["M"] - 1) > 1e-9),
            "lines_has_alternates_flag": sum(1 for l in lines if l["has_alternates"]),
            "distinct_lines_per_player_stat": max(collections.Counter((l["sport"], l["player"], l["stat_display"]) for l in lines).values()),
            "sharp_matched_legs": len(matched), "bovada_only_legs": len(bov_only),
            "sharp_matched_by_n_books": dict(collections.Counter(l["n_sharp_clean"] for l in matched)),
        },
    }

    res["internal_hold_all_two_sided"] = {
        "lines": len(two),
        "mean_hold_std5_pct": pct(mean(t["hold_std5"] for t in two)),
        "median_hold_std5_pct": pct(med(t["hold_std5"] for t in two)),
        "mean_hold_std3_pct": pct(mean(t["hold_std3"] for t in two)),
        "mean_hold_std2_pct": pct(mean(t["hold_std2"] for t in two)),
        "mean_hold_legacy_std3_pct": pct(mean(t["hold_legacy_std3"] for t in two)),
        "mean_ud_prob_sum": r(mean(t["ud_prob_sum"] for t in two)),
        "mean_decimal_price_hold_pct": pct(mean(t["decimal_price_hold"] for t in two)),
    }
    # internal hold by line type: both sides standard vs any adjusted
    std_lines = [t for t in two if abs(t["Mh"] - 1) < 1e-9 and abs(t["Ml"] - 1) < 1e-9]
    adj_lines = [t for t in two if not (abs(t["Mh"] - 1) < 1e-9 and abs(t["Ml"] - 1) < 1e-9)]
    res["internal_hold_all_two_sided"]["standard_lines"] = {"n": len(std_lines), "mean_hold_std5_pct": pct(mean(t["hold_std5"] for t in std_lines)), "mean_hold_std3_pct": pct(mean(t["hold_std3"] for t in std_lines))}
    res["internal_hold_all_two_sided"]["adjusted_lines"] = {"n": len(adj_lines), "mean_hold_std5_pct": pct(mean(t["hold_std5"] for t in adj_lines)), "mean_hold_std3_pct": pct(mean(t["hold_std3"] for t in adj_lines))}
    res["internal_hold_by_sport"] = {
        sp: {"n": len([t for t in two if t["sport"] == sp]),
             "mean_hold_std5_pct": pct(mean(t["hold_std5"] for t in two if t["sport"] == sp)),
             "mean_hold_std3_pct": pct(mean(t["hold_std3"] for t in two if t["sport"] == sp))}
        for sp in ("NFL", "NBA", "NHL")}

    res["by_bucket"] = {b: summarize([l for l in legs if l["bucket"] == b], [l for l in matched if l["bucket"] == b]) for b in BUCKETS}
    res["by_sport"] = {sp: summarize([l for l in legs if l["sport"] == sp], [l for l in matched if l["sport"] == sp]) for sp in ("NFL", "NBA", "NHL")}
    res["by_side"] = {sd: summarize([l for l in legs if l["side"] == sd], [l for l in matched if l["side"] == sd]) for sd in ("over", "under")}
    res["all"] = summarize(legs, matched)
    stats = sorted({(l["sport"], l["stat_display"]) for l in legs})
    res["by_stat"] = {f"{sp} {st}": summarize([l for l in legs if l["sport"] == sp and l["stat_display"] == st],
                                             [l for l in matched if l["sport"] == sp and l["stat_display"] == st])
                      for sp, st in stats}
    res["by_stat_bucket"] = {}
    for sp, st in stats:
        for b in BUCKETS:
            sub_m = [l for l in matched if l["sport"] == sp and l["stat_display"] == st and l["bucket"] == b]
            if sub_m:
                res["by_stat_bucket"][f"{sp} {st} | {b}"] = {
                    "n": len(sub_m), "mean_leg_ev_std5_pct": pct(mean(l["ev_leg_std5"] for l in sub_m)),
                    "mean_leg_ev_std3_pct": pct(mean(l["ev_leg_std3"] for l in sub_m)),
                    "gt0_std5": sum(1 for l in sub_m if l["ev_leg_std5"] > 0),
                }

    # positive legs detail + agreement / staleness checks
    pos = sorted([l for l in matched if l["ev_leg_std3"] > 0 or l["ev_leg_std5"] > 0], key=lambda l: -l["ev_leg_std3"])
    det = []
    for l in pos:
        bk = {b: {"p_side": r(v["mid"], 4), "hold_pct": pct(v["hold"])} for b, v in l["books"].items()}
        # is the UD line the book's main line? compare to nearest line books post
        det.append({
            "leg": f"{l['sport']} {l['player_raw']} {l['stat_display']} {l['choice']} {l['line']}",
            "M": l["M"], "bucket": l["bucket"], "p_fair": r(l["p_fair"]), "p_fair_worst": r(l["p_fair_worst"]),
            "ud_fantasy_prob": l["fantasy_prob"], "p_be_std5": r(l["p_be_std5"]), "p_be_std3": r(l["p_be_std3"]),
            "ev_std5_pct": pct(l["ev_leg_std5"]), "ev_std3_pct": pct(l["ev_leg_std3"]), "ev_std2_pct": pct(l["ev_leg_std2"]),
            "n_sharp_clean": l["n_sharp_clean"], "agree_within_3pp": l.get("agree"), "books": bk,
            "game": l["game"],
        })
    res["positive_legs"] = det
    top = sorted(matched, key=lambda l: -l["ev_leg_std3"])[:15]
    res["top15_legs_by_std3_ev"] = [{
        "leg": f"{l['sport']} {l['player_raw']} {l['stat_display']} {l['choice']} {l['line']}", "M": l["M"],
        "p_fair": r(l["p_fair"]), "ud_fantasy_prob": l["fantasy_prob"], "ev_std5_pct": pct(l["ev_leg_std5"]),
        "ev_std3_pct": pct(l["ev_leg_std3"]), "n_sharp_clean": l["n_sharp_clean"], "agree": l.get("agree"),
        "books": {b: r(v["mid"]) for b, v in l["books"].items()},
    } for l in top]

    # calibration of Underdog's own probability vs sharp fair
    res["ud_prob_vs_sharp"] = {
        "n": len(matched),
        "mean_ud_minus_fair": r(mean(l["ud_prob_minus_fair"] for l in matched)),
        "median_abs_diff": r(med(abs(l["ud_prob_minus_fair"]) for l in matched)),
        "by_bucket_mean_ud_minus_fair": {b: r(mean(l["ud_prob_minus_fair"] for l in matched if l["bucket"] == b)) for b in BUCKETS},
    }
    # agreement stats
    multi = [l for l in matched if l["n_sharp_clean"] >= 2]
    res["cross_book_agreement"] = {"legs_with_2plus_sharp": len(multi), "agree_within_3pp": sum(1 for l in multi if l.get("agree"))}

    # bovada-only legs (not sharp) as secondary
    for l in bov_only:
        l["ev_bov_std5"] = l["p_bovada"] * l["M"] * g["std5"] - 1
    res["bovada_only"] = {"legs": len(bov_only), "mean_leg_ev_std5_pct": pct(mean(l["ev_bov_std5"] for l in bov_only)),
                          "gt0": sum(1 for l in bov_only if l["ev_bov_std5"] > 0)}

    # slips
    slips = {}
    slips["best_3pick_standard_6.5x"] = best_slips(matched, 3, lambda c: std_ev(c, lad["std3"]))
    slips["best_2pick_standard_3.5x"] = best_slips(matched, 2, lambda c: std_ev(c, lad["std2"]))
    slips["best_5pick_standard_20x"] = best_slips(matched, 5, lambda c: std_ev(c, lad["std5"]))
    slips["best_5pick_flex_10x_2.5x_loser_mult_dropped"] = best_slips(matched, 5, lambda c: flex5_ev(c, 10.0, 2.5, True))
    slips["best_5pick_flex_10x_2.5x_all_mults_kept"] = best_slips(matched, 5, lambda c: flex5_ev(c, 10.0, 2.5, False))
    slips["best_3pick_standard_legacy_6x"] = best_slips(matched, 3, lambda c: std_ev(c, 6.0))
    # adjusted-only slips
    adj_m = [l for l in matched if abs(l["M"] - 1) > 1e-9]
    slips["adjusted_only_best_3pick_standard_6.5x"] = best_slips(adj_m, 3, lambda c: std_ev(c, lad["std3"]))
    slips["adjusted_only_best_5pick_flex"] = best_slips(adj_m, 5, lambda c: flex5_ev(c, 10.0, 2.5, True))
    # conservative devig slips: use worst devig
    cons = [dict(l, p_fair=l["p_fair_worst"], ev_leg5=l["p_fair_worst"] * l["M"] * g["std5"] - 1) for l in matched]
    slips["conservative_worst_devig_best_3pick_standard_6.5x"] = best_slips(cons, 3, lambda c: std_ev(c, lad["std3"]))
    slips["conservative_worst_devig_best_5pick_flex"] = best_slips(cons, 5, lambda c: flex5_ev(c, 10.0, 2.5, True))
    # agreed-only (>=2 sharp agreeing)
    agr = [l for l in matched if l["n_sharp_clean"] >= 2 and l.get("agree")]
    slips["agreed_2plus_sharp_best_3pick_standard_6.5x"] = best_slips(agr, 3, lambda c: std_ev(c, lad["std3"]))
    slips["agreed_2plus_sharp_best_5pick_standard_20x"] = best_slips(agr, 5, lambda c: std_ev(c, lad["std5"]))
    slips["agreed_2plus_sharp_best_5pick_flex"] = best_slips(agr, 5, lambda c: flex5_ev(c, 10.0, 2.5, True))
    res["slips"] = slips
    res["slip_pool"] = {"matched_legs": len(matched), "agreed_legs": len(agr), "adjusted_matched_legs": len(adj_m)}

    # robustness: consensus including Bovada (soft) at the same exact line
    for l in matched:
        l["p_cons_all"] = statistics.median(v["mid"] for v in l["books"].values())
        l["ev3_all"] = l["p_cons_all"] * l["M"] * g["std3"] - 1
        l["ev5_all"] = l["p_cons_all"] * l["M"] * g["std5"] - 1
    with_bv = [l for l in matched if "bovada" in l["books"]]
    res["bovada_crosscheck"] = {
        "matched_legs_with_bovada": len(with_bv),
        "mean_sharp_minus_bovada": r(mean(l["p_fair"] - l["books"]["bovada"]["mid"] for l in with_bv)),
        "median_abs_sharp_minus_bovada": r(med(abs(l["p_fair"] - l["books"]["bovada"]["mid"]) for l in with_bv)),
        "consensus_incl_bovada_mean_leg_ev_std5_pct": pct(mean(l["ev5_all"] for l in matched)),
        "consensus_incl_bovada_mean_leg_ev_std3_pct": pct(mean(l["ev3_all"] for l in matched)),
        "consensus_incl_bovada_legs_std3_gt0": sum(1 for l in matched if l["ev3_all"] > 0),
        "consensus_incl_bovada_legs_std5_gt0": sum(1 for l in matched if l["ev5_all"] > 0),
        "by_bucket_mean_leg_ev_std5_pct": {b: pct(mean(l["ev5_all"] for l in matched if l["bucket"] == b)) for b in BUCKETS},
        "by_n_sharp_books": {str(n): {"legs": len([l for l in matched if l["n_sharp_clean"] == n]),
                                     "mean_leg_ev_std5_pct": pct(mean(l["ev_leg_std5"] for l in matched if l["n_sharp_clean"] == n)),
                                     "mean_leg_ev_std3_pct": pct(mean(l["ev_leg_std3"] for l in matched if l["n_sharp_clean"] == n))}
                             for n in (1, 2, 3)},
    }
    cons_all = [dict(l, p_fair=l["p_cons_all"], ev_leg5=l["ev5_all"]) for l in matched]
    slips["consensus_incl_bovada_best_2pick_standard_3.5x"] = best_slips(cons_all, 2, lambda c: std_ev(c, lad["std2"]), pool_n=40)
    slips["consensus_incl_bovada_best_3pick_standard_6.5x"] = best_slips(cons_all, 3, lambda c: std_ev(c, lad["std3"]), pool_n=40)
    slips["consensus_incl_bovada_best_5pick_standard_20x"] = best_slips(cons_all, 5, lambda c: std_ev(c, lad["std5"]), pool_n=40)
    slips["consensus_incl_bovada_best_5pick_flex"] = best_slips(cons_all, 5, lambda c: flex5_ev(c, 10.0, 2.5, True), pool_n=40)
    qs5 = sorted(l["ev_leg_std5"] for l in matched)
    qs3 = sorted(l["ev_leg_std3"] for l in matched)
    res["leg_ev_quantiles_pct"] = {
        "std5": {str(q): pct(qs5[int(q * (len(qs5) - 1))]) for q in (0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)},
        "std3": {str(q): pct(qs3[int(q * (len(qs3) - 1))]) for q in (0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)},
    }
    res["positive_legs_std3"] = [{
        "leg": f"{l['sport']} {l['player_raw']} {l['stat_display']} {l['choice']} {l['line']}", "M": l["M"],
        "p_fair_sharp": r(l["p_fair"]), "p_consensus_incl_bovada": r(l["p_cons_all"]),
        "ev_std3_pct": pct(l["ev_leg_std3"]), "ev_std3_consensus_incl_bovada_pct": pct(l["ev3_all"]),
        "ev_std5_pct": pct(l["ev_leg_std5"]), "n_sharp_clean": l["n_sharp_clean"],
        "books": {b: r(v["mid"]) for b, v in l["books"].items()}} for l in sorted(matched, key=lambda l: -l["ev_leg_std3"]) if l["ev_leg_std3"] > 0]

    out = os.path.join(DATA, "results_summary.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    # leg-level csv-ish json for inspection
    with gzip.open(os.path.join(DATA, "legs.json.gz"), "wt") as f:
        json.dump([{k: v for k, v in l.items()} for l in legs], f, default=str)
    print(json.dumps({k: res[k] for k in ("universe", "internal_hold_all_two_sided", "mechanism")}, indent=1, default=str))


if __name__ == "__main__":
    main()

