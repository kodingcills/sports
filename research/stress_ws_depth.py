#!/usr/bin/env python3
"""Read-only live WS L2 depth / spread / capacity check for the WS tape (single or multi-day).
Replays raw_events.jsonl[.gz] orderbook snapshots+deltas; samples books at local 06-10h (and hourly).
Default (no args) = 2026-12-21 only, writing data/stress_ws_depth.json and
data/stress_ws_depth_samples.parquet (legacy behaviour).

Multi-day usage:
  --dates 2026-12-21,2026-12-22   analyse these ET tape days
  --scan-closed                   analyse every closed (ET date < today) tape day; skips the open day
  --include-open                  with --scan-closed, also include the still-open active day (partial)
  --out / --samples-out           output paths (multi-day runs default to *_multiday names)
  --tape-root DIR                 default data/ws_l2_tape
Days after the first recorded day are replayed with preceding day files as warmup (day files start
with deltas; book state carries across ET midnight)."""
from __future__ import annotations
import argparse, json, datetime as dt, sys
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import ws_tape_io as WTO  # noqa: E402

LEGACY_DAY = dt.date(2026, 12, 21)
_ap = argparse.ArgumentParser(description="WS L2 depth / spread check")
_ap.add_argument("--dates", default=None, help="comma-separated ET tape dates YYYY-MM-DD")
_ap.add_argument("--scan-closed", action="store_true", help="use all closed tape days")
_ap.add_argument("--include-open", action="store_true", help="with --scan-closed, include the open active day")
_ap.add_argument("--tape-root", default=str(REPO / "data/ws_l2_tape"))
_ap.add_argument("--out", default=None)
_ap.add_argument("--samples-out", default=None)
ARGS = _ap.parse_args()
TAPE_ROOT = Path(ARGS.tape_root)
DAYS, DAY_NOTES = WTO.select_days(TAPE_ROOT, ARGS.dates, ARGS.scan_closed, ARGS.include_open, [LEGACY_DAY])
PLAN, WARMUP = WTO.plan_replay(TAPE_ROOT, DAYS)
LEGACY = (ARGS.dates is None and not ARGS.scan_closed and DAYS == [LEGACY_DAY])
_suffix = "" if LEGACY else "_multiday"
OUT = Path(ARGS.out) if ARGS.out else REPO / ("data/stress_ws_depth%s.json" % _suffix)
SAMPLES_OUT = Path(ARGS.samples_out) if ARGS.samples_out else REPO / ("data/stress_ws_depth_samples%s.parquet" % _suffix)
print("tape days", [d.isoformat() for d in DAYS], "warmup", [d.isoformat() for d in WARMUP],
      "files", [str(pth) for _, pth in PLAN], DAY_NOTES, flush=True)
ET = ZoneInfo("America/New_York")

SERIES_STN = {"KXHIGHAUS": "KAUS", "KXHIGHCHI": "KMDW", "KXHIGHDEN": "KDEN", "KXHIGHLAX": "KLAX", "KXHIGHTATL": "KATL",
              "KXHIGHTBOS": "KBOS", "KXHIGHTDC": "KDCA", "KXHIGHTDAL": "KDFW", "KXHIGHTEWR": "KEWR", "KXHIGHTHOU": "KHOU",
              "KXHIGHTLV": "KLAS", "KXHIGHTMIN": "KMSP", "KXHIGHTNOLA": "KMSY", "KXHIGHNY": "KNYC", "KXHIGHTOKC": "KOKC",
              "KXHIGHPHIL": "KPHL", "KXHIGHTPHX": "KPHX", "KXHIGHTSAN": "KSAN", "KXHIGHTSATX": "KSAT", "KXHIGHTSDF": "KSDF",
              "KXHIGHTSEA": "KSEA", "KXHIGHTSFO": "KSFO", "KXHIGHTTTN": "KTTN", "KXHIGHMIA": "KMIA"}
TZ = {**{s: "America/New_York" for s in ["KATL", "KBOS", "KDCA", "KEWR", "KMIA", "KNYC", "KPHL", "KTTN", "KSDF"]},
      **{s: "America/Chicago" for s in ["KAUS", "KDFW", "KHOU", "KMDW", "KMSP", "KMSY", "KOKC", "KSAT"]},
      **{s: "America/Denver" for s in ["KDEN"]}, "KPHX": "America/Phoenix",
      **{s: "America/Los_Angeles" for s in ["KLAS", "KLAX", "KSAN", "KSEA", "KSFO"]}}

books: dict[str, dict[str, dict[float, float]]] = {}
samples = []  # (ticker, target_label, ts_ns)


def meta(t):
    parts = t.split("-")
    stn = SERIES_STN.get(parts[0])
    return stn, parts[1] if len(parts) > 1 else None


# Build target timestamps: for each local hour h in 6..10 and 12,14,16 on each analysis day local, per tz
targets = []  # (ts_ns, tz, hour, day)
for day in DAYS:
    for tzname in sorted(set(TZ.values())):
        z = ZoneInfo(tzname)
        for h in (6, 7, 8, 9, 10, 12, 14, 16):
            ts = dt.datetime(day.year, day.month, day.day, h, 0, tzinfo=z)
            targets.append((int(ts.timestamp() * 1e9), tzname, h, day))
targets.sort()

snaps_at = []
ti = 0
first_ts = None
last_ts = None
n = 0
state_snaps = {}


def book_metrics(t):
    b = books.get(t)
    if b is None:
        return None
    yes = {p: q for p, q in b["yes"].items() if q > 1e-9}
    no = {p: q for p, q in b["no"].items() if q > 1e-9}
    yb = sorted(yes, reverse=True)
    nb = sorted(no, reverse=True)
    best_bid = yb[0] if yb else None
    best_ask = round(1 - nb[0], 4) if nb else None
    out = {"best_yes_bid": best_bid, "best_yes_ask": best_ask}
    if best_bid is None or best_ask is None:
        out["two_sided"] = False
        return out
    out["two_sided"] = True
    out["spread_c"] = round((best_ask - best_bid) * 100, 2)
    out["mid"] = (best_ask + best_bid) / 2
    # buy YES: lift asks = NO bids from best
    ask_lv = [(round(1 - p, 4), no[p]) for p in nb[:3]]
    bid_lv = [(p, yes[p]) for p in yb[:3]]
    out["yes_ask_tob_qty"] = ask_lv[0][1]
    out["yes_ask_top3_qty"] = sum(q for _, q in ask_lv)
    out["yes_ask_top3_usd"] = sum(p * q for p, q in ask_lv)
    out["yes_ask_within1c_qty"] = sum(q for p, q in ask_lv if p <= ask_lv[0][0] + 0.0101)
    # buy NO: lift NO asks = YES bids; NO ask price = 1 - yes bid
    out["no_ask_tob_qty"] = bid_lv[0][1]
    out["no_ask_top3_qty"] = sum(q for _, q in bid_lv)
    out["no_ask_top3_usd"] = sum((1 - p) * q for p, q in bid_lv)
    out["total_yes_bid_qty"] = sum(yes.values())
    out["total_no_bid_qty"] = sum(no.values())
    return out


def take_snapshot(ts_ns, tzname, h, day):
    for t in list(books):
        stn, d = meta(t)
        if stn is None or TZ.get(stn) != tzname:
            continue
        m = book_metrics(t)
        if m is None:
            continue
        m.update({"ticker": t, "station": stn, "mkt_date": d, "tape_date": day.isoformat(),
                  "day_rel": ("sameday" if d == WTO.same_day_tag(day) else
                              "nextday" if d == WTO.next_day_tag(day) else "other"),
                  "tz": tzname, "local_hour": h,
                  "sample_et": dt.datetime.fromtimestamp(ts_ns / 1e9, ET).isoformat()})
        snaps_at.append(m)


for _file_day, line in WTO.iter_lines(PLAN):
        n += 1
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("dir") != "in":
            continue
        m = o.get("msg") or {}
        typ = m.get("type")
        if typ not in ("orderbook_snapshot", "orderbook_delta"):
            continue
        ts = o["recv_ts_ns"]
        if first_ts is None:
            first_ts = ts
        last_ts = ts
        while ti < len(targets) and targets[ti][0] <= ts:
            take_snapshot(*targets[ti])
            ti += 1
        mm = m["msg"]
        t = mm["market_ticker"]
        if typ == "orderbook_snapshot":
            books[t] = {"yes": {float(p): float(q) for p, q in mm.get("yes_dollars_fp", []) or []},
                        "no": {float(p): float(q) for p, q in mm.get("no_dollars_fp", []) or []}}
        else:
            b = books.setdefault(t, {"yes": {}, "no": {}})
            side = mm["side"]
            p = float(mm["price_dollars"])
            b[side][p] = b[side].get(p, 0.0) + float(mm["delta_fp"])
while ti < len(targets) and targets[ti][0] <= last_ts:
    take_snapshot(*targets[ti])
    ti += 1

S = pd.DataFrame(snaps_at)
S.to_parquet(SAMPLES_OUT)
res = {"tape_days": [d.isoformat() for d in DAYS],
       "tape_files": [str(pth) for _, pth in PLAN],
       "warmup_days": [d.isoformat() for d in WARMUP],
       "day_notes": DAY_NOTES,
       "tape_first_event_et": dt.datetime.fromtimestamp(first_ts / 1e9, ET).isoformat(),
       "tape_last_event_et": dt.datetime.fromtimestamp(last_ts / 1e9, ET).isoformat(),
       "lines": n, "targets_sampled": len(snaps_at),
       "unsampled_future_targets": [(tz, h) for _, tz, h, _d in targets[ti:]]}
cov = S.groupby(["local_hour", "mkt_date"]).agg(n=("ticker", "size"), stations=("station", "nunique")).reset_index()
res["coverage"] = cov.astype(str).to_dict("records")

T = S[S["two_sided"] == True].copy()
T = T[(T["mid"] >= 0.2) & (T["mid"] <= 0.8)]


def q(s, p):
    return round(float(np.nanpercentile(s, p)), 2) if len(s) else None


def summarize(sub):
    if len(sub) == 0:
        return {"n": 0}
    tob = pd.concat([sub["yes_ask_tob_qty"], sub["no_ask_tob_qty"]])
    t3 = pd.concat([sub["yes_ask_top3_qty"], sub["no_ask_top3_qty"]])
    t3u = pd.concat([sub["yes_ask_top3_usd"], sub["no_ask_top3_usd"]])
    return {"n_books": int(len(sub)), "n_stations": int(sub["station"].nunique()),
            "spread_c": {"median": q(sub["spread_c"], 50), "mean": round(float(sub["spread_c"].mean()), 2),
                         "p25": q(sub["spread_c"], 25), "p75": q(sub["spread_c"], 75),
                         "share_le_2c": round(float((sub["spread_c"] <= 2.01).mean()), 3),
                         "share_ge_5c": round(float((sub["spread_c"] >= 4.99).mean()), 3)},
            "half_spread_c_median": round(float(sub["spread_c"].median() / 2), 2),
            "tob_qty_contracts_either_side": {"median": q(tob, 50), "p25": q(tob, 25), "p75": q(tob, 75), "mean": round(float(tob.mean()), 1)},
            "top3_qty_contracts_either_side": {"median": q(t3, 50), "p25": q(t3, 25), "p75": q(t3, 75)},
            "top3_usd_either_side": {"median": q(t3u, 50), "p25": q(t3u, 25)},
            "yes_ask_tob_qty_median": q(sub["yes_ask_tob_qty"], 50), "no_ask_tob_qty_median": q(sub["no_ask_tob_qty"], 50)}


res["by_hour_sameday_26DEC21"] = {f"{h:02d}h": summarize(T[(T["local_hour"] == h) & (T["day_rel"] == "sameday")]) for h in (6, 7, 8, 9, 10, 12, 14, 16)}
res["by_hour_nextday_26DEC22"] = {f"{h:02d}h": summarize(T[(T["local_hour"] == h) & (T["day_rel"] == "nextday")]) for h in (6, 7, 8, 9, 10, 12, 14, 16)}
res["morning_06_10_pooled_sameday"] = summarize(T[(T["local_hour"].between(6, 10)) & (T["day_rel"] == "sameday")])
res["morning_06_10_pooled_nextday"] = summarize(T[(T["local_hour"].between(6, 10)) & (T["day_rel"] == "nextday")])
if len(DAYS) > 1:
    res["by_tape_day_morning_06_10_sameday"] = {
        dd: summarize(T[(T["tape_date"] == dd) & T["local_hour"].between(6, 10) & (T["day_rel"] == "sameday")])
        for dd in sorted(T["tape_date"].unique())}
bys = {}
for stn, sub in T[(T["local_hour"].between(6, 10))].groupby("station"):
    bys[stn] = summarize(sub)
res["by_station_morning_06_10_all_dates"] = bys
# per (station,date,hour) aggregate top-of-book capacity across brackets 20-80
agg = T.groupby(["station", "mkt_date", "local_hour"]).agg(brackets=("ticker", "size"),
                                                         tob_yes=("yes_ask_tob_qty", "sum"), tob_no=("no_ask_tob_qty", "sum")).reset_index()
res["per_city_event_hour_sum_tob_qty_median_morning"] = {
    "sameday": round(float((agg[(agg.local_hour.between(6, 10)) & (agg.mkt_date == "26DEC21")][["tob_yes", "tob_no"]].mean(axis=1)).median()), 1) if len(agg) else None}
OUT.write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: res[k] for k in ("tape_first_event_et", "tape_last_event_et", "lines")}, indent=0))
print("wrote", OUT)
