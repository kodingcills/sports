#!/usr/bin/env python3
"""Read-only spot check: live DFS pick'em lines (PrizePicks partner board, Underdog v1 board,
Sleeper public lines) vs Kalshi player-prop ladders for the same player/stat.

No logins, no entries. Inputs are JSON snapshots already saved under data/spl96/.
Output: data/spl96/leg_spotcheck.json and a printed summary.

Method
- Kalshi ladder: each market "X+ stat" has floor_strike = X - 0.5 and yes price = P(stat >= X).
  Mid = (yes_bid + yes_ask) / 2. Only quotes with spread <= 0.10 and 0 < bid, ask < 1 are used.
- For a DFS line L (half-point): P(over) = Kalshi survival at L, linearly interpolated in strike
  between the two bracketing strikes. Legs whose line is outside the quoted ladder are skipped.
- For an integer DFS line L: push at L. P(over wins) = S(L+0.5), P(under wins) = 1 - S(L-0.5);
  conditional P(over | no push) = P(over) / (P(over) + P(under)).
- A leg "clears" the 54.25% Flex hurdle if the better side's Kalshi-implied probability >= 0.5425.
"""
import json, re, unicodedata, collections, statistics, os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "spl96")
HURDLE = 0.5425
MAX_SPREAD = 0.10
PREGAME_NFL_EVENTS = ("26DEC27TENLV", "26DEC27SFKC", "26DEC27JACDAL", "26DEC28NYGDET")

def norm(name):
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()

def load(fn):
    with open(os.path.join(D, fn)) as f:
        return json.load(f)

# ---------- Kalshi ladders ----------
def kalshi_ladders(series, fname, nfl):
    d = load(fname)
    lad = collections.defaultdict(dict)
    dropped = 0
    for m in d["markets"]:
        ev = m["event_ticker"].split("-")[1]
        if nfl and ev not in PREGAME_NFL_EVENTS:
            continue
        try:
            b = float(m["yes_bid_dollars"]); a = float(m["yes_ask_dollars"])
        except (TypeError, ValueError):
            dropped += 1; continue
        if not (0 < b and a < 1) or a - b > MAX_SPREAD or m.get("floor_strike") is None:
            dropped += 1; continue
        name = norm(m["title"].split(":")[0])
        lad[name][float(m["floor_strike"])] = (a + b) / 2
    return lad, dropped

def survival(ladder, k):
    """P(stat > k) interpolated; None if k outside quoted strikes."""
    ks = sorted(ladder)
    if not ks or k < ks[0] or k > ks[-1]:
        return None
    if k in ladder:
        return ladder[k]
    lo = max(x for x in ks if x < k); hi = min(x for x in ks if x > k)
    w = (k - lo) / (hi - lo)
    return ladder[lo] * (1 - w) + ladder[hi] * w

def kalshi_leg_probs(ladder, line):
    line = float(line)
    if abs(line - round(line)) < 1e-9:  # integer line, push possible
        po = survival(ladder, line + 0.5)
        pu_surv = survival(ladder, line - 0.5)
        if po is None or pu_surv is None:
            return None
        pu = 1 - pu_surv
        if po + pu <= 0:
            return None
        return po / (po + pu), pu / (po + pu), True
    po = survival(ladder, line)
    if po is None:
        return None
    return po, 1 - po, False

# ---------- DFS boards ----------
def prizepicks_legs():
    pp = load("pp_partner.json")
    players = {x["id"]: x["attributes"] for x in pp["included"] if x["type"] == "new_player"}
    leagues = {x["id"]: x["attributes"]["name"] for x in pp["included"] if x["type"] == "league"}
    out = []
    for d in pp["data"]:
        a = d["attributes"]
        lg = leagues.get(d["relationships"]["league"]["data"]["id"])
        p = players.get(d["relationships"]["new_player"]["data"]["id"], {})
        if p.get("combo"):
            continue
        stat = {("NFL", "Receiving Yards"): "recyds", ("NFL", "Receptions"): "rec",
                ("NFL", "Pass Yards"): "passyds", ("NBA", "Points"): "pts"}.get((lg, a["stat_type"]))
        if not stat:
            continue
        out.append(dict(app="PrizePicks", sport=lg, player=p.get("name"), team=p.get("team"), stat=stat,
                        line=a["line_score"], kind=a["odds_type"],
                        sides=a.get("allowed_wager_types"), app_p_more=a.get("probability_of_more")))
    return out

def underdog_legs():
    ud = load("ud_v1.json")
    players = {p["id"]: p for p in ud["players"]}
    apps = {a["id"]: a for a in ud["appearances"]}
    out = []
    for l in ud["over_under_lines"]:
        st = l["over_under"]["appearance_stat"]
        ap = apps.get(st["appearance_id"])
        if not ap:
            continue
        p = players[ap["player_id"]]
        stat = {(("NFL"), "Receiving Yards"): "recyds", ("NFL", "Receptions"): "rec",
                ("NFL", "Pass Yards"): "passyds", ("NBA", "Points"): "pts"}.get((p["sport_id"], st["display_stat"]))
        if not stat:
            continue
        opts = {o["choice"]: o for o in l["options"]}
        def prob(c):
            o = opts.get(c)
            if not o:
                return None
            f = (o.get("odds") or {}).get("fantasy") or {}
            try:
                return float(f.get("probability")) / 100
            except (TypeError, ValueError):
                return None
        out.append(dict(app="Underdog", sport=p["sport_id"], player=((p["first_name"] or "") + " " + (p["last_name"] or "")).strip(),
                        stat=stat, line=float(l["stat_value"]), kind="balanced",
                        sides="under_or_over" if "lower" in opts else "over",
                        app_p_more=prob("higher"),
                        mult_more=opts.get("higher", {}).get("payout_multiplier"),
                        mult_less=opts.get("lower", {}).get("payout_multiplier")))
    return out

def sleeper_legs():
    sl = load("sleeper_lines.json")
    pl = load("sleeper_players_nfl.json")
    out = []
    for l in sl:
        stat = {("nfl", "receiving_yards"): "recyds", ("nfl", "receptions"): "rec",
                ("nfl", "passing_yards"): "passyds", ("nba", "points"): "pts"}.get((l["sport"], l["wager_type"]))
        if not stat or l.get("line_type") != "normal":
            continue
        opts = {o["outcome"]: o for o in l["options"]}
        if "over" not in opts:
            continue
        name = None
        if l["sport"] == "nfl":
            name = (pl.get(l["subject_id"]) or {}).get("full_name")
        else:
            name = l["subject_id"]  # NBA ids are not names; resolved below if possible
        def dec(c):
            try:
                return float(opts[c]["payout_multiplier"])
            except (KeyError, TypeError, ValueError):
                return None
        do, du = dec("over"), dec("under")
        p_more = None
        if do and du:
            p_more = (1 / do) / (1 / do + 1 / du)
        out.append(dict(app="Sleeper", sport=l["sport"].upper(), player=name, subject_id=l["subject_id"], stat=stat,
                        line=float(opts["over"]["outcome_value"]), kind="normal",
                        sides="under_or_over" if du else "over", app_p_more=p_more,
                        mult_more=do, mult_less=du, team=opts["over"].get("subject_team")))
    return out

def main():
    ladders = {}
    drops = {}
    for key, series, fn, nfl in [
        ("recyds", "KXNFLRECYDS", "kalshi_open_KXNFLRECYDS_all.json", True),
        ("rec", "KXNFLREC", "kalshi_open_KXNFLREC.json", True),
        ("passyds", "KXNFLPASSYDS", "kalshi_open_KXNFLPASSYDS.json", True),
        ("pts", "KXNBAPTS", "kalshi_open_KXNBAPTS.json", False),
    ]:
        ladders[key], drops[series] = kalshi_ladders(series, fn, nfl)

    legs = prizepicks_legs() + underdog_legs() + sleeper_legs()
    results = []
    unmatched = collections.Counter()
    outside = collections.Counter()
    for leg in legs:
        if leg["app"] == "Sleeper" and leg["sport"] == "NBA":
            unmatched[("Sleeper", "NBA", "no name map")] += 1
            continue
        lad = ladders[leg["stat"]].get(norm(leg["player"]))
        if not lad:
            unmatched[(leg["app"], leg["sport"], leg["stat"])] += 1
            continue
        pr = kalshi_leg_probs(lad, leg["line"])
        if pr is None:
            outside[(leg["app"], leg["sport"], leg["stat"])] += 1
            continue
        po, pu, push = pr
        best = max(po, pu)
        # Respect one-sided legs: demon/goblin and over-only legs can only be taken More.
        over_only = leg.get("sides") == "over"
        if over_only:
            best_side, best = "more", po
        else:
            best_side = "more" if po >= pu else "less"
        results.append(dict(leg, kalshi_p_more=round(po, 4), kalshi_p_less=round(pu, 4), push_possible=push,
                            best_side=best_side, best_p=round(best, 4), clears=best >= HURDLE,
                            n_strikes=len(lad)))

    summary = {}
    groups = collections.defaultdict(list)
    for r in results:
        groups[(r["app"], r["sport"], r["stat"], r["kind"])].append(r)
        groups[(r["app"], "ALL", "ALL", r["kind"])].append(r)
    for k, rs in sorted(groups.items()):
        bp = [r["best_p"] for r in rs]
        summary[" | ".join(k)] = dict(n=len(rs), clears=sum(r["clears"] for r in rs),
                                      share_clears=round(sum(r["clears"] for r in rs) / len(rs), 3),
                                      median_best_p=round(statistics.median(bp), 4),
                                      mean_best_p=round(statistics.mean(bp), 4),
                                      p90_best_p=round(sorted(bp)[int(0.9 * (len(bp) - 1))], 4))
    # Underdog / Sleeper app-quoted probabilities vs Kalshi, standard two-way legs
    agree = {}
    for app in ("Underdog", "Sleeper"):
        diffs = [r["app_p_more"] - r["kalshi_p_more"] for r in results
                 if r["app"] == app and r.get("app_p_more") is not None and r["kind"] in ("balanced", "normal")]
        if diffs:
            agree[app] = dict(n=len(diffs), mean_app_minus_kalshi=round(statistics.mean(diffs), 4),
                              median_abs=round(statistics.median(abs(x) for x in diffs), 4),
                              share_app_side_ge_hurdle=round(sum(max(r["app_p_more"], 1 - r["app_p_more"]) >= HURDLE
                                                                for r in results if r["app"] == app and r.get("app_p_more") is not None
                                                                and r["kind"] in ("balanced", "normal")) /
                                                             max(1, sum(1 for r in results if r["app"] == app and r.get("app_p_more") is not None
                                                                        and r["kind"] in ("balanced", "normal"))), 3))
    out = dict(hurdle=HURDLE, max_spread=MAX_SPREAD, kalshi_quote_drops=drops,
               ladder_players={k: len(v) for k, v in ladders.items()},
               unmatched={str(k): v for k, v in unmatched.items()},
               line_outside_ladder={str(k): v for k, v in outside.items()},
               summary=summary, app_vs_kalshi=agree, legs=results)
    with open(os.path.join(D, "leg_spotcheck.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "legs"}, indent=1))
    print("clearing legs:")
    for r in sorted(results, key=lambda r: -r["best_p"]):
        if r["clears"]:
            print(f"  {r['app']:10s} {r['sport']} {r['stat']:7s} {r['kind']:8s} {r['player']:24s} line {r['line']} "
                  f"best {r['best_side']} p={r['best_p']} strikes={r['n_strikes']} sides={r.get('sides')}")

if __name__ == "__main__":
    main()

