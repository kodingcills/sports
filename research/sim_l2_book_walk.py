#!/usr/bin/env python3
"""Read-only L2 book-walk / touch-refresh execution simulation on the WS L2 tape (single or multi-day).
$0 BigQuery, $0 capital. Reads data/ws_l2_tape/<date>/raw_events.jsonl[.gz] and data/step2b_full_year_preds.parquet.
Default (no args) = 2026-12-21 only, writing data/sim_l2_book_walk.json,
data/sim_l2_book_walk_samples.parquet, data/sim_l2_book_walk_refresh.parquet (legacy behaviour).

Multi-day usage:
  --dates 2026-12-21,2026-12-22   analyse these ET tape days (each day's same-day markets at local 06h/10h)
  --scan-closed                   analyse every closed (ET date < today) tape day; skips the open day
  --include-open                  with --scan-closed, also include the still-open active day (partial)
  --out / --samples-out / --refresh-out   output paths (multi-day runs default to *_multiday names so the
                                  legacy Dec-21 outputs are not overwritten)
  --tape-root DIR                 default data/ws_l2_tape
Days after the first recorded day are replayed with the preceding day files as warmup, because day
files start with deltas and book state carries across ET midnight."""
from __future__ import annotations
import argparse, json, datetime as dt, sys
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import ws_tape_io as WTO  # noqa: E402

ET = ZoneInfo("America/New_York")
LEGACY_DAY = dt.date(2026, 12, 21)

_ap = argparse.ArgumentParser(description="L2 book-walk simulation on WS tape")
_ap.add_argument("--dates", default=None, help="comma-separated ET tape dates YYYY-MM-DD")
_ap.add_argument("--scan-closed", action="store_true", help="use all closed tape days")
_ap.add_argument("--include-open", action="store_true", help="with --scan-closed, include the open active day")
_ap.add_argument("--tape-root", default=str(REPO / "data/ws_l2_tape"))
_ap.add_argument("--out", default=None)
_ap.add_argument("--samples-out", default=None)
_ap.add_argument("--refresh-out", default=None)
ARGS = _ap.parse_args()
TAPE_ROOT = Path(ARGS.tape_root)
DAYS, DAY_NOTES = WTO.select_days(TAPE_ROOT, ARGS.dates, ARGS.scan_closed, ARGS.include_open, [LEGACY_DAY])
PLAN, WARMUP = WTO.plan_replay(TAPE_ROOT, DAYS)
LEGACY = (ARGS.dates is None and not ARGS.scan_closed and DAYS == [LEGACY_DAY])
_suffix = "" if LEGACY else "_multiday"
OUT = Path(ARGS.out) if ARGS.out else REPO / ("data/sim_l2_book_walk%s.json" % _suffix)
SAMPLES_OUT = Path(ARGS.samples_out) if ARGS.samples_out else REPO / ("data/sim_l2_book_walk_samples%s.parquet" % _suffix)
REFRESH_OUT = Path(ARGS.refresh_out) if ARGS.refresh_out else REPO / ("data/sim_l2_book_walk_refresh%s.parquet" % _suffix)
DAYSET = set(DAYS)
SAME_TAGS = {WTO.same_day_tag(d): d for d in DAYS}
print("tape days", [d.isoformat() for d in DAYS], "warmup", [d.isoformat() for d in WARMUP],
      "files", [str(pth) for _, pth in PLAN], DAY_NOTES, flush=True)

SERIES_STN = {"KXHIGHAUS": "KAUS", "KXHIGHCHI": "KMDW", "KXHIGHDEN": "KDEN", "KXHIGHLAX": "KLAX", "KXHIGHTATL": "KATL",
              "KXHIGHTBOS": "KBOS", "KXHIGHTDC": "KDCA", "KXHIGHTDAL": "KDFW", "KXHIGHTEWR": "KEWR", "KXHIGHTHOU": "KHOU",
              "KXHIGHTLV": "KLAS", "KXHIGHTMIN": "KMSP", "KXHIGHTNOLA": "KMSY", "KXHIGHNY": "KNYC", "KXHIGHTOKC": "KOKC",
              "KXHIGHPHIL": "KPHL", "KXHIGHTPHX": "KPHX", "KXHIGHTSAN": "KSAN", "KXHIGHTSATX": "KSAT", "KXHIGHTSDF": "KSDF",
              "KXHIGHTSEA": "KSEA", "KXHIGHTSFO": "KSFO", "KXHIGHTTTN": "KTTN", "KXHIGHMIA": "KMIA"}
TZ = {**{s: "America/New_York" for s in ["KATL", "KBOS", "KDCA", "KEWR", "KMIA", "KNYC", "KPHL", "KTTN", "KSDF"]},
      **{s: "America/Chicago" for s in ["KAUS", "KDFW", "KHOU", "KMDW", "KMSP", "KMSY", "KOKC", "KSAT"]},
      **{s: "America/Denver" for s in ["KDEN"]}, "KPHX": "America/Phoenix",
      **{s: "America/Los_Angeles" for s in ["KLAS", "KLAX", "KSAN", "KSEA", "KSFO"]}}
L13 = {"KATL", "KBOS", "KDCA", "KDFW", "KHOU", "KLAS", "KMSP", "KMSY", "KOKC", "KPHX", "KSAT", "KSEA", "KSFO"}
DEV5 = {"KAUS", "KDEN", "KMDW", "KMIA", "KNYC"}
def cohort(s):
    return "L13" if s in L13 else ("dev5" if s in DEV5 else "new6")

SIZES = [5, 15, 30, 50, 100, 200]
GRID = list(range(1, 201))
HORIZ = [5, 15, 30]

def meta(t):
    p = t.split("-")
    return SERIES_STN.get(p[0]), (p[1] if len(p) > 1 else None)

books: dict = {}
valid: dict = {}

def asks_for(t, side):
    """Ascending [(price_cents, qty)] to BUY side. Buy YES lifts NO bids (price = 100 - no_bid); buy NO lifts YES bids."""
    b = books.get(t)
    if not b:
        return []
    opp = b["no"] if side == "yes" else b["yes"]
    lv = [(int(round((1.0 - p) * 100)), q) for p, q in opp.items() if q > 1e-9]
    lv.sort()
    return lv

def bids_for(t, side):
    """Resting bids on this side as {side_price_cents: qty}."""
    b = books.get(t)
    if not b:
        return {}
    return {int(round(p * 100)): q for p, q in b[side].items() if q > 1e-9}

def top(t):
    b = books.get(t)
    if not b:
        return None, None
    yb = [p for p, q in b["yes"].items() if q > 1e-9]
    nb = [p for p, q in b["no"].items() if q > 1e-9]
    bb = int(round(max(yb) * 100)) if yb else None
    ba = 100 - int(round(max(nb) * 100)) if nb else None
    return bb, ba

def walk(lv, N, maxp=None):
    need, cost, filled = float(N), 0.0, 0.0
    for p, q in lv:
        if maxp is not None and p > maxp:
            break
        take = min(q, need)
        cost += take * p
        filled += take
        need -= take
        if need <= 1e-9:
            break
    return filled, (cost / filled if filled > 0 else np.nan)

def qty_within(lv, lim):
    return float(sum(q for p, q in lv if p <= lim))

events = []
for DAY in DAYS:
    SAME = WTO.same_day_tag(DAY)
    for tzname in sorted(set(TZ.values())):
        z = ZoneInfo(tzname)
        for h in (6, 10):
            base = dt.datetime(DAY.year, DAY.month, DAY.day, h, 0, tzinfo=z)
            events.append((int(base.timestamp() * 1e9), "anchor", tzname, h, 0, SAME, DAY))
            for m in range(1, 31):
                events.append((int((base + dt.timedelta(minutes=m)).timestamp() * 1e9), "mark", tzname, h, m, SAME, DAY))
events.sort()
ei = 0
samples, refresh_rows = [], []
tracks = {}
first_ts = last_ts = None
n_lines = 0

def anchor(ts, tzname, h, SAME, DAY):
    for t in list(books):
        stn, d = meta(t)
        if stn is None or TZ.get(stn) != tzname or d != SAME or not valid.get(t, False):
            continue
        bb, ba = top(t)
        if bb is None or ba is None or ba <= bb:
            continue
        mid = (bb + ba) / 2
        if not (20 <= mid <= 80):
            continue
        tr = {"tape_date": DAY.isoformat(), "ticker": t, "station": stn, "hour": h, "mid0": mid, "sides": {}, "marks": {},
              "max_adv": {"yes": 0.0, "no": 0.0}, "end_mid": mid}
        for side in ("yes", "no"):
            lv = asks_for(t, side)
            if not lv:
                continue
            best = lv[0][0]
            row = {"tape_date": DAY.isoformat(), "ticker": t, "station": stn, "cohort": cohort(stn), "hour": h, "side": side, "best_c": best,
                   "spread_c": ba - bb, "mid": mid, "tob_qty": lv[0][1],
                   "within1c_qty": qty_within(lv, best + 1), "total_depth": float(sum(q for _, q in lv)),
                   "n_levels": len(lv)}
            for N in GRID:
                f, v = walk(lv, N)
                row["fill_%d" % N] = f
                row["slip_%d" % N] = (v - best) if f > 0 else np.nan
                f1, v1 = walk(lv, N, maxp=best + 1)
                row["w1fill_%d" % N] = f1
                row["w1slip_%d" % N] = (v1 - best) if f1 > 0 else 0.0
            samples.append(row)
            sb = bids_for(t, side)
            bid0 = bb if side == "yes" else 100 - ba
            tr["sides"][side] = {"a0": best, "bid0": bid0, "queue_bid0": float(sb.get(bid0, 0.0)),
                                 "queue_a0": float(sb.get(best, 0.0)),
                                 "init0": qty_within(lv, best), "init1": qty_within(lv, best + 1),
                                 "prev0": qty_within(lv, best), "prev1": qty_within(lv, best + 1),
                                 "rep0": 0.0, "rep1": 0.0, "tr0": 0.0, "tr1": 0.0, "tr_any": 0.0,
                                 "opp_at_bid0": 0.0, "opp_at_a0": 0.0, "opp_below_a0": 0.0}
        tracks[(t, h)] = tr

def upd(t):
    for h in (6, 10):
        tr = tracks.get((t, h))
        if tr is None or tr.get("done"):
            continue
        bb, ba = top(t)
        if bb is not None and ba is not None and ba > bb:
            mid = (bb + ba) / 2
            tr["end_mid"] = mid
            tr["max_adv"]["yes"] = max(tr["max_adv"]["yes"], mid - tr["mid0"])
            tr["max_adv"]["no"] = max(tr["max_adv"]["no"], tr["mid0"] - mid)
        for side, s in tr["sides"].items():
            lv = asks_for(t, side)
            c0, c1 = qty_within(lv, s["a0"]), qty_within(lv, s["a0"] + 1)
            if c0 > s["prev0"]:
                s["rep0"] += c0 - s["prev0"]
            if c1 > s["prev1"]:
                s["rep1"] += c1 - s["prev1"]
            s["prev0"], s["prev1"] = c0, c1

def on_trade(t, mm):
    taker = mm.get("taker_side")
    cnt = float(mm.get("count_fp", 0))
    for h in (6, 10):
        tr = tracks.get((t, h))
        if tr is None or tr.get("done"):
            continue
        for side, s in tr["sides"].items():
            if taker == side:
                px = int(round(float(mm["yes_price_dollars"] if side == "yes" else mm["no_price_dollars"]) * 100))
                s["tr_any"] += cnt
                if px <= s["a0"]:
                    s["tr0"] += cnt
                if px <= s["a0"] + 1:
                    s["tr1"] += cnt
            elif taker is not None:
                opx = float(mm["no_price_dollars"] if side == "yes" else mm["yes_price_dollars"])
                x = 100 - int(round(opx * 100))
                if x == s["bid0"]:
                    s["opp_at_bid0"] += cnt
                if x == s["a0"]:
                    s["opp_at_a0"] += cnt
                if x < s["a0"]:
                    s["opp_below_a0"] += cnt

KEYS = ("a0", "bid0", "queue_bid0", "queue_a0", "init0", "init1", "rep0", "rep1", "tr0", "tr1", "tr_any",
        "opp_at_bid0", "opp_at_a0", "opp_below_a0")

def mark(ts, tzname, h, m):
    for (t, hh), tr in tracks.items():
        if hh != h or tr.get("done"):
            continue
        stn, _ = meta(t)
        if TZ.get(stn) != tzname:
            continue
        if m in HORIZ:
            for side, s in tr["sides"].items():
                lv = asks_for(t, side)
                row = {"tape_date": tr["tape_date"], "ticker": t, "station": stn, "cohort": cohort(stn), "hour": h, "side": side, "h_min": m,
                       "max_adv_c": tr["max_adv"][side],
                       "end_adv_c": (tr["end_mid"] - tr["mid0"]) * (1 if side == "yes" else -1),
                       "disp0_now": qty_within(lv, s["a0"]), "best_now": lv[0][0] if lv else np.nan}
                row.update({k: s[k] for k in KEYS})
                refresh_rows.append(row)
        if m == 30:
            tr["done"] = True

def fire(ts):
    global ei
    while ei < len(events) and events[ei][0] <= ts:
        _, kind, tzname, h, m, SAME, DAY = events[ei]
        if kind == "anchor":
            anchor(ts, tzname, h, SAME, DAY)
        else:
            mark(ts, tzname, h, m)
        ei += 1

for _file_day, line in WTO.iter_lines(PLAN):
        n_lines += 1
        if '"dir":"out"' in line or '"dir": "out"' in line:
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        m = o.get("msg") or {}
        typ = m.get("type")
        if typ not in ("orderbook_snapshot", "orderbook_delta", "trade"):
            continue
        ts = o["recv_ts_ns"]
        if first_ts is None:
            first_ts = ts
        last_ts = ts
        if ei < len(events):
            fire(ts)
        mm = m["msg"]
        t = mm["market_ticker"]
        if typ == "orderbook_snapshot":
            books[t] = {"yes": {float(p): float(q) for p, q in mm.get("yes_dollars_fp", []) or []},
                        "no": {float(p): float(q) for p, q in mm.get("no_dollars_fp", []) or []}}
            valid[t] = True
            upd(t)
        elif typ == "orderbook_delta":
            if not valid.get(t, False):
                continue
            b = books[t]
            side = mm["side"]
            p = float(mm["price_dollars"])
            b[side][p] = b[side].get(p, 0.0) + float(mm["delta_fp"])
            upd(t)
        else:
            on_trade(t, mm)
if last_ts is not None:
    fire(last_ts + 1)

S = pd.DataFrame(samples)
R = pd.DataFrame(refresh_rows)
S.to_parquet(SAMPLES_OUT)
R.to_parquet(REFRESH_OUT)

def r2(x):
    try:
        return None if x is None or not np.isfinite(float(x)) else round(float(x), 2)
    except Exception:
        return None

def walk_summary(sub):
    if len(sub) == 0:
        return {"n": 0}
    out = {"n_book_sides": int(len(sub)), "n_markets": int(sub["ticker"].nunique()), "n_stations": int(sub["station"].nunique()),
           "spread_c_median": r2(sub["spread_c"].median()), "tob_qty_median": r2(sub["tob_qty"].median()),
           "within1c_qty_median": r2(sub["within1c_qty"].median()), "total_depth_median": r2(sub["total_depth"].median()),
           "sizes": {}}
    for N in SIZES:
        f = sub["fill_%d" % N]
        full = f >= N - 1e-6
        sf = sub.loc[full, "slip_%d" % N]
        out["sizes"][str(N)] = {
            "pct_full_fill": r2(100 * full.mean()),
            "mean_fill_frac": r2((f / N).mean()),
            "slip_c_mean_full": r2(sf.mean()) if full.any() else None,
            "slip_c_median_full": r2(sf.median()) if full.any() else None,
            "slip_c_p75_full": r2(sf.quantile(0.75)) if full.any() else None,
            "slip_c_vwap_weighted_all": r2(np.nansum(sub["slip_%d" % N].fillna(0) * f) / max(f.sum(), 1e-9)),
        }
    return out

res = {"created_local": dt.datetime.now().isoformat(timespec="seconds"),
       "tape": {"first_event_et": dt.datetime.fromtimestamp(first_ts / 1e9, ET).isoformat(),
                "last_event_et": dt.datetime.fromtimestamp(last_ts / 1e9, ET).isoformat(), "lines": n_lines},
       "tape_days": [d.isoformat() for d in DAYS],
       "tape_files": [str(pth) for _, pth in PLAN],
       "warmup_days": [d.isoformat() for d in WARMUP],
       "day_notes": DAY_NOTES,
       "universe": ("same-day (%s) markets," % "+".join(WTO.same_day_tag(d) for d in DAYS))[:-1] + " two-sided, mid 20-80c, book snapshot at local 06:00 and 10:00; both buy-YES (lift asks) and buy-NO (hit bids)",
       "definitions": {
           "slip": "VWAP fill minus best price on that side at the anchor (cents), BEFORE fees; *_full conditioned on book-sides that can fill all N; vwap_weighted_all = contract-weighted over whatever fills (IOC partial)",
           "pct_full_fill": "% of book-sides whose total displayed depth on that side >= N"}}
W = {"overall_06_10": walk_summary(S)}
for h in (6, 10):
    W["%02dh" % h] = walk_summary(S[S.hour == h])
    for sd in ("yes", "no"):
        W["%02dh_buy_%s" % (h, sd)] = walk_summary(S[(S.hour == h) & (S.side == sd)])
if len(DAYS) > 1:
    for dd, sub in S.groupby("tape_date"):
        W["day_%s" % dd] = walk_summary(sub)
        for h in (6, 10):
            W["day_%s_%02dh" % (dd, h)] = walk_summary(sub[sub.hour == h])
for c in ("L13", "dev5", "new6"):
    W[c] = walk_summary(S[S.cohort == c])
    for h in (6, 10):
        W["%s_%02dh" % (c, h)] = walk_summary(S[(S.cohort == c) & (S.hour == h)])
for stn, sub in S.groupby("station"):
    W["city_%s" % stn] = {"cohort": cohort(stn), **walk_summary(sub)}
    for h in (6, 10):
        W["city_%s_%02dh" % (stn, h)] = walk_summary(sub[sub.hour == h])
res["book_walk"] = W

def refresh_summary(sub):
    if len(sub) == 0:
        return {"n": 0}
    o = {"n_book_sides": int(sub[sub.h_min == HORIZ[0]].shape[0])}
    for m in HORIZ:
        x = sub[sub.h_min == m]
        if len(x) == 0:
            continue
        passive_bid = np.maximum(0.0, x["opp_at_bid0"] - x["queue_bid0"])
        passive_a0 = np.maximum(0.0, x["opp_at_a0"] + x["opp_below_a0"] - x["queue_a0"])
        o["%dm" % m] = {
            "init_touch_qty_median": r2(x["init0"].median()), "init_touch_qty_mean": r2(x["init0"].mean()),
            "init_within1c_qty_median": r2(x["init1"].median()),
            "replenished_at_or_better_touch_median": r2(x["rep0"].median()),
            "replenished_at_or_better_touch_mean": r2(x["rep0"].mean()),
            "replenished_within_1c_median": r2(x["rep1"].median()),
            "same_side_taker_vol_at_or_better_touch_median": r2(x["tr0"].median()),
            "same_side_taker_vol_at_or_better_touch_mean": r2(x["tr0"].mean()),
            "same_side_taker_vol_within1c_median": r2(x["tr1"].median()),
            "same_side_taker_vol_any_price_median": r2(x["tr_any"].median()),
            "displayed_at_or_better_touch_at_end_median": r2(x["disp0_now"].median()),
            "share_best_not_worse_than_touch_at_end": r2((x["best_now"] <= x["a0"]).mean()),
            "passive_at_best_bid_queue_ahead_median": r2(x["queue_bid0"].median()),
            "passive_fill_at_best_bid_back_of_queue_median": r2(passive_bid.median()),
            "passive_fill_at_best_bid_back_of_queue_mean": r2(passive_bid.mean()),
            "passive_fill_resting_at_initial_ask_back_of_queue_mean": r2(passive_a0.mean()),
            "drift_share_mid_adverse_ge_1c_ever": r2((x["max_adv_c"] >= 1 - 1e-9).mean()),
            "drift_share_mid_adverse_ge_2c_ever": r2((x["max_adv_c"] >= 2 - 1e-9).mean()),
            "share_mid_favorable_ge_1c_at_end": r2((x["end_adv_c"] <= -1 + 1e-9).mean()),
            "share_mid_adverse_ge_1c_at_end": r2((x["end_adv_c"] >= 1 - 1e-9).mean()),
            "end_mid_change_adverse_c_mean": r2(x["end_adv_c"].mean()),
            "end_mid_change_adverse_c_median": r2(x["end_adv_c"].median()),
        }
    return o

RF = {"overall": refresh_summary(R)}
for h in (6, 10):
    RF["%02dh" % h] = refresh_summary(R[R.hour == h])
for c in ("L13", "dev5", "new6"):
    RF[c] = refresh_summary(R[R.cohort == c])
for stn, sub in R.groupby("station"):
    RF["city_%s" % stn] = refresh_summary(sub)
res["touch_refresh_and_drift"] = RF
res["touch_refresh_notes"] = {
    "replenished": "gross sum of positive increases in displayed ask-side qty priced <= initial touch after the anchor (includes cancel/repost churn; upper bound)",
    "same_side_taker_vol": "printed trades where takers on our side bought at <= initial touch (volume consumed by others at-or-better than our touch)",
    "passive": "back-of-queue: opposite-side taker volume hitting our resting bid minus displayed queue ahead at anchor; ignores cancels ahead",
    "drift": "adverse = mid up for YES buyer / mid down for NO buyer vs anchor mid"}

# ---------------- capacity ----------------
def fee(p):
    return np.ceil(np.round(0.07 * p * (1 - p) * 100.0, 9)) / 100.0

P = pd.read_parquet(REPO / "data/step2b_full_year_preds.parquet")
P["climate_date"] = pd.to_datetime(P["climate_date"]).dt.date

def build_trades(df, pcol):
    s = df[(df["p_market"] >= 0.20) & (df["p_market"] <= 0.80) & df[pcol].notna()].copy()
    q = s["p_market"].to_numpy(float); p = s[pcol].to_numpy(float); y = s["y"].to_numpy(float)
    yb = s["yes_bid"].to_numpy(float); ya = s["yes_ask"].to_numpy(float)
    an = 1.0 - yb
    ok = (s["two_sided"].fillna(False).astype(bool).to_numpy() & np.isfinite(yb) & np.isfinite(ya)
          & (ya > 0) & (ya < 1) & (an > 0) & (an < 1) & (ya > yb))
    ev_y = p - ya - fee(ya); ev_n = (1 - p) - an - fee(an)
    by = ev_y >= ev_n
    s["buy_yes"] = by
    s["price"] = np.where(by, ya, an)
    s["feec"] = np.where(by, fee(ya), fee(an))
    s["model_ev"] = np.where(by, ev_y, ev_n)
    s["abs_edge"] = np.abs(p - q)
    s["win"] = np.where(by, y, 1 - y)
    s["pnl"] = s["win"] - s["price"] - s["feec"]
    s["side"] = np.where(by, "yes", "no")
    return s[ok].reset_index(drop=True)

def dedupe(t):
    return (t.sort_values(["climate_date", "as_of_ts", "market_ticker"], kind="mergesort")
            .drop_duplicates(subset=["market_ticker"], keep="first").reset_index(drop=True))

FALL = dt.date(2026, 9, 17)
T5 = build_trades(P, "wn3_h5_stack")
lut_css = {k: v for k, v in S.groupby(["station", "hour", "side"])}
lut_cs = {k: v for k, v in S.groupby(["station", "side"])}
lut_hs = {k: v for k, v in S.groupby(["cohort", "hour", "side"])}
lut_level = {}

def get_curve(stn, hour, side):
    for lut, k, lab in ((lut_css, (stn, hour, side), "station_hour_side"), (lut_cs, (stn, side), "station_side"),
                        (lut_hs, (cohort(stn), hour, side), "cohort_hour_side")):
        if k in lut and len(lut[k]) > 0:
            lut_level[lab] = lut_level.get(lab, 0) + 1
            return lut[k]
    lut_level["all_side"] = lut_level.get("all_side", 0) + 1
    return S[S.side == side]

SCEN = {
    "FW_06h_ge5c": {"hours": (6,), "rule": 0.05, "season": "fw"},
    "FW_06h_ge10c": {"hours": (6,), "rule": 0.10, "season": "fw"},
    "FW_06h10h_ge5c": {"hours": (6, 10), "rule": 0.05, "season": "fw"},
    "FY_06h_ge5c": {"hours": (6,), "rule": 0.05, "season": "fy"},
    "FY_06h_ge10c": {"hours": (6,), "rule": 0.10, "season": "fy"},
    "FY_06h10h_ge5c": {"hours": (6, 10), "rule": 0.05, "season": "fy"},
}
POLICIES = ["sweep_full_only", "sweep_partial_ioc", "take_touch_only", "take_within1c"]
SHOW = [1, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200]
cap = {}
for name, sc in SCEN.items():
    lut_level.clear()
    c = T5[T5["local_hour"].isin(sc["hours"])]
    c = c[(c["model_ev"] > 0) & (c["abs_edge"] >= sc["rule"])]
    c = dedupe(c)
    if sc["season"] == "fw":
        c = c[c["climate_date"] >= FALL]
        nd = P[P["climate_date"] >= FALL]["climate_date"].nunique()
    else:
        nd = P["climate_date"].nunique()
    curves = [get_curve(r.station_id, int(r.local_hour), r.side) for r in c.itertuples()]
    e_arr = c["pnl"].to_numpy()
    px_arr = c["price"].to_numpy()
    fee_arr = c["feec"].to_numpy()
    res_pol = {}
    for pol in POLICIES:
        prof = np.zeros(len(GRID)); contr = np.zeros(len(GRID)); stake = np.zeros(len(GRID)); slipw = np.zeros(len(GRID))
        for i, sub in enumerate(curves):
            e = e_arr[i]
            for j, N in enumerate(GRID):
                if pol == "sweep_full_only":
                    full = (sub["fill_%d" % N] >= N - 1e-6).to_numpy()
                    if not full.any():
                        continue
                    sl = np.nanmean(sub.loc[full, "slip_%d" % N].to_numpy()) / 100
                    filled = N * full.mean()
                elif pol == "sweep_partial_ioc":
                    f = sub["fill_%d" % N].to_numpy()
                    filled = f.mean()
                    sl = np.nansum(sub["slip_%d" % N].fillna(0).to_numpy() * f) / max(f.sum(), 1e-9) / 100
                elif pol == "take_touch_only":
                    filled = np.minimum(sub["tob_qty"].to_numpy(), N).mean(); sl = 0.0
                else:
                    f1 = sub["w1fill_%d" % N].to_numpy()
                    filled = f1.mean()
                    sl = np.nansum(sub["w1slip_%d" % N].to_numpy() * f1) / max(f1.sum(), 1e-9) / 100
                dfee = max(0.0, float(fee(np.array([min(px_arr[i] + sl, 0.99)]))[0] - fee_arr[i])) if sl > 0 else 0.0
                prof[j] += filled * (e - sl - dfee)
                contr[j] += filled
                stake[j] += filled * (px_arr[i] + sl)
                slipw[j] += filled * sl
        prof /= nd; contr /= nd; stake /= nd
        avgslip = slipw / nd / np.maximum(contr, 1e-9) * 100
        j = int(np.argmax(prof))
        res_pol[pol] = {"opt_N_per_signal": GRID[j], "opt_profit_usd_per_day": r2(prof[j]),
                        "contracts_per_day_at_opt": r2(contr[j]), "stake_usd_per_day_at_opt": r2(stake[j]),
                        "annualized_365d_usd": r2(prof[j] * 365),
                        "curve": {str(N): {"profit_usd_per_day": r2(prof[GRID.index(N)]), "contracts_per_day": r2(contr[GRID.index(N)]),
                                           "stake_usd_per_day": r2(stake[GRID.index(N)]), "avg_walk_slip_c": r2(avgslip[GRID.index(N)])}
                                  for N in SHOW}}
    sliced = {}
    for hm in (15, 30):
        Rh = R[R.h_min == hm]
        l_css = {k: v for k, v in Rh.groupby(["station", "hour", "side"])}
        l_cs = {k: v for k, v in Rh.groupby(["station", "side"])}
        prof = np.zeros(len(GRID)); contr = np.zeros(len(GRID))
        drift_cost = []
        for i, r in enumerate(c.itertuples()):
            sub = l_css.get((r.station_id, int(r.local_hour), r.side))
            if sub is None or len(sub) == 0:
                sub = l_cs.get((r.station_id, r.side), Rh[Rh.side == r.side])
            avail = (sub["init0"] + sub["rep0"]).to_numpy()
            drift_cost.append(float((sub["max_adv_c"] >= 1 - 1e-9).mean()))
            for j, N in enumerate(GRID):
                filled = np.minimum(avail, N).mean()
                prof[j] += filled * e_arr[i]
                contr[j] += filled
        prof /= nd; contr /= nd
        j = int(np.argmax(prof))
        sliced["wait_%dm_at_touch" % hm] = {"opt_N_per_signal": GRID[j], "opt_profit_usd_per_day": r2(prof[j]),
                                            "contracts_per_day_at_opt": r2(contr[j]), "annualized_365d_usd": r2(prof[j] * 365),
                                            "mean_share_mid_adverse_ge_1c": r2(np.mean(drift_cost)),
                                            "curve": {str(N): {"profit_usd_per_day": r2(prof[GRID.index(N)]), "contracts_per_day": r2(contr[GRID.index(N)])}
                                                      for N in SHOW}}
    res_pol.update(sliced)
    cap[name] = {"n_signals": int(len(c)), "n_dates": int(nd), "signals_per_day": r2(len(c) / nd),
                 "mean_net_edge_c_1lot": r2(100 * e_arr.mean()), "mean_price": r2(px_arr.mean()),
                 "curve_lookup_levels": dict(lut_level), "by_station_signals": c.groupby("station_id").size().to_dict(),
                 "policies": res_pol}
res["capacity"] = cap
res["capacity_notes"] = {
    "method": "each historical WN3 h5_stack signal (1 per market_ticker, first qualifying) mapped to the Dec-21 book-walk curve of the same station/hour/side (fallback station/side, then cohort/hour/side); expected filled contracts and contract-weighted walk slippage averaged over that curve; profit = filled*(realized 1-lot net pnl at touch - walk slip - extra fee). Per-day = total / n eval dates; annualized = x365.",
    "sweep_full_only": "send N; if book cannot fill N entirely skip that market",
    "sweep_partial_ioc": "send N, take whatever is displayed (IOC), unfilled remainder lost",
    "take_touch_only": "take min(N, touch qty) at best price, no walk",
    "take_within1c": "walk only levels within +1c of touch",
    "wait": "take initial touch qty plus ALL gross replenishment at-or-better than initial touch within 15/30m at zero extra slippage; ignores competition, drift adverse selection and that replenishment may be consumed by others (upper bound)"}
OUT.write_text(json.dumps(res, indent=1, default=str))
print("wrote", OUT, "samples", len(S), "refresh rows", len(R))
