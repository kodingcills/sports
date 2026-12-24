#!/usr/bin/env python3
"""Pre-registered holdout check of the model-free KXRAIN contested 06h always-NO bias.

Holdout: settled binary KXRAIN markets with climate_date strictly after 2026-12-18, through the latest
settled climate date. Zero BigQuery: only the public Kalshi REST API (market listings + hourly candles),
paced at <= 2.4 req/s.

Definitions copied verbatim from research/build_kxrain_dataset.py (listing, station tz, 06h/10h local
anchors, two-sided / early-close / opened-after-anchor filters, contested band 0.20 <= mid <= 0.80) and
research/eval_kxrain_falsification.py (NO price = 1 - yes_bid + (slip_mult - 1) * spread, capped at 0.99;
taker fee ceil(round(0.07*p*(1-p)*100, 9))/100; 3-day date-block bootstrap of EV; flat 1% stake on $5k).
The trade and statistics functions are imported from the dev evaluator so they are identical.
No parameter is tuned on the holdout.

Primary pre-registered test: 06h contested 20-80c always-NO at 1.0x and 1.5x slippage.
Secondary diagnostic only: 10h contested always-NO.

Usage:
  .venv/bin/python research/eval_kxrain_no_bias_holdout.py [--refresh-listing]

Writes (gitignored) under data/kxrain/holdout/:
  kxrain_markets_gt_20261218.json, candles/*.json, kxrain_holdout_dataset.parquet,
  kxrain_no_bias_holdout_results.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np  # noqa: F401
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))
import eval_kxrain_falsification as EV  # noqa: E402  (reuse exact trade/stat functions)

D = REPO / "data" / "kxrain"
H = D / "holdout"
CACHE = H / "candles"
AUDIT = REPO / "data" / "audit_kxrain_history.json"
DEV_RESULTS = D / "kxrain_falsification_results.json"
LISTING = H / "kxrain_markets_gt_20261218.json"
DATASET = H / "kxrain_holdout_dataset.parquet"
OUT = H / "kxrain_no_bias_holdout_results.json"
KBASE = "https://api.elections.kalshi.com/trade-api/v2"
UTC = dt.timezone.utc
DEV_END = dt.date(2026, 12, 18)
MIN_INTERVAL = 0.42  # <= ~2.4 req/s, same as build_kxrain_dataset.py
_last = [0.0]
CALLS = {"kalshi": 0, "http_429": 0, "errors": 0}


def kget(path, params=None, retries=7):
    q = ("?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})) if params else ""
    url = KBASE + path + q
    for i in range(retries):
        wait = MIN_INTERVAL - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        CALLS["kalshi"] += 1
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sports-research-readonly",
                                                       "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                CALLS["http_429"] += 1
                time.sleep(min(60, 2.0 * (2 ** i)))
                continue
            if e.code >= 500:
                time.sleep(min(60, 2.0 * (2 ** i)))
                continue
            CALLS["errors"] += 1
            return {"_error": e.code}
        except Exception:  # noqa: BLE001
            time.sleep(min(30, 1.5 * (i + 1)))
    CALLS["errors"] += 1
    return {"_error": "retries_exhausted"}


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def event_date(ev):
    return dt.datetime.strptime(ev.split("-")[1], "%y%b%d").date()


def parse_ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def paged(path, params):
    out, cur = [], None
    for _ in range(60):
        d = kget(path, {**params, "limit": 1000, "cursor": cur})
        if "_error" in d:
            break
        ms = d.get("markets", [])
        out.extend(ms)
        cur = d.get("cursor")
        if not cur or not ms:
            break
    return out


def city_map():
    d = json.loads(AUDIT.read_text())
    return {c["city_code"]: {"icao": c["icao"], "tz": c["tz"]} for c in d["cities"]}


def list_markets(refresh):
    if LISTING.exists() and not refresh:
        return json.loads(LISTING.read_text())
    live = paged("/markets", {"series_ticker": "KXRAIN"})
    hist = paged("/historical/markets", {"series_ticker": "KXRAIN"})
    tier, by = {}, {}
    for m in hist:
        by[m["ticker"]] = m
        tier[m["ticker"]] = "historical"
    for m in live:
        by[m["ticker"]] = m
        tier[m["ticker"]] = "live"
    rows, unsettled = [], []
    for tk, m in by.items():
        cd = event_date(m["event_ticker"])
        if cd <= DEV_END:
            continue  # holdout only: strictly after 2026-12-18
        rec = {k: m.get(k) for k in ("ticker", "event_ticker", "status", "result", "open_time", "close_time",
                                     "settlement_ts", "expiration_value", "settlement_value_dollars",
                                     "volume_fp", "rules_primary")} | {"tier": tier[tk], "climate_date": cd.isoformat()}
        if m.get("status") in ("finalized", "settled"):
            rows.append(rec)
        else:
            unsettled.append(rec)
    payload = {"settled": rows, "unsettled": unsettled, "listed_after_cap": len(rows) + len(unsettled)}
    LISTING.write_text(json.dumps(payload))
    return payload


def candles(tk, tier, s, e):
    cf = CACHE / f"{tk}.json"
    if cf.exists():
        return json.loads(cf.read_text())
    paths = ([f"/historical/markets/{tk}/candlesticks", f"/series/KXRAIN/markets/{tk}/candlesticks"]
             if tier == "historical"
             else [f"/series/KXRAIN/markets/{tk}/candlesticks", f"/historical/markets/{tk}/candlesticks"])
    for p in paths:
        r = kget(p, {"start_ts": s, "end_ts": e, "period_interval": 60})
        if isinstance(r, dict) and "_error" not in r and r.get("candlesticks"):
            cs = r["candlesticks"]
            cf.write_text(json.dumps(cs))
            return cs
    return None


def qclose(c, side):
    v = c.get(side) or {}
    return fnum(v.get("close_dollars", v.get("close")))


def build(refresh):
    CACHE.mkdir(parents=True, exist_ok=True)
    cm = city_map()
    lst = list_markets(refresh)
    mk = pd.DataFrame(lst["settled"])
    mk["climate_date"] = pd.to_datetime(mk["climate_date"]).dt.date
    assert (mk["climate_date"] > DEV_END).all()
    n_listed = len(mk)
    mk = mk[mk["status"].isin(["finalized", "settled"])].copy()
    n_scalar = int((mk["result"] == "scalar").sum())
    mk = mk[mk["result"].isin(["yes", "no"])].copy()
    mk["city_code"] = mk["ticker"].str.split("-").str[-1]
    mk["station_id"] = mk["city_code"].map(lambda c: cm[c]["icao"])
    mk["tz"] = mk["city_code"].map(lambda c: cm[c]["tz"])
    mk["rule_station"] = mk["rules_primary"].str.extract(r"precipitation at (\S+) in ")[0]
    mk["y"] = (mk["result"] == "yes").astype(int)
    print(f"settled listed > cap {n_listed}; settled binary {len(mk)}; scalar excluded {n_scalar}; "
          f"unsettled after cap {len(lst['unsettled'])}", flush=True)

    recs = []
    for m in mk.itertuples(index=False):
        tz = ZoneInfo(m.tz)
        op = parse_ts(m.open_time)
        cl = parse_ts(m.close_time)
        cs = candles(m.ticker, m.tier, int(op.timestamp()) - 3600, int(cl.timestamp()) + 3600)
        by_end = {int(c["end_period_ts"]): c for c in (cs or [])}
        for hr in (6, 10):
            anchor = dt.datetime.combine(m.climate_date, dt.time(hr), tzinfo=tz)
            a_ts = int(anchor.timestamp())
            c = by_end.get(a_ts)
            bid = qclose(c, "yes_bid") if c else None
            ask = qclose(c, "yes_ask") if c else None
            last = fnum((c.get("price") or {}).get("close_dollars")) if c else None
            hv = fnum(c.get("volume_fp", c.get("volume"))) if c else None
            cumv = sum((fnum(x.get("volume_fp", x.get("volume"))) or 0.0) for t, x in by_end.items() if t <= a_ts)
            recs.append({
                "ticker": m.ticker, "climate_date": m.climate_date, "city_code": m.city_code,
                "station_id": m.station_id, "tz": m.tz, "rule_station": m.rule_station, "tier": m.tier,
                "local_hour": hr, "y": m.y, "anchor_utc": anchor.astimezone(UTC), "open_utc": op, "close_utc": cl,
                "expiration_value": m.expiration_value, "volume_total": fnum(m.volume_fp),
                "closed_before_anchor": cl <= anchor, "opened_after_anchor": op >= anchor,
                "has_candles": cs is not None, "yes_bid": bid, "yes_ask": ask, "last_trade": last,
                "hour_volume": hv, "cum_volume_to_anchor": cumv,
            })
    df = pd.DataFrame(recs)
    df["two_sided"] = df["yes_bid"].notna() & df["yes_ask"].notna() & (df["yes_ask"] > 0) & (df["yes_ask"] < 1)
    df["spread"] = df["yes_ask"] - df["yes_bid"]
    df["mid"] = (df["yes_ask"] + df["yes_bid"]) / 2
    df["tradable"] = (~df["closed_before_anchor"]) & (~df["opened_after_anchor"]) & df["two_sided"]
    df["contested_20_80"] = df["tradable"] & (df["mid"] >= 0.20) & (df["mid"] <= 0.80)
    df.to_parquet(DATASET, index=False)
    meta = {"settled_listed_after_cap": n_listed, "settled_binary_markets": int(len(mk)),
            "scalar_excluded": n_scalar, "unsettled_after_cap": len(lst["unsettled"]),
            "unsettled_dates": sorted({r["climate_date"] for r in lst["unsettled"]}),
            "unsettled_status": (pd.Series([r["status"] for r in lst["unsettled"]]).value_counts().to_dict()
                                 if lst["unsettled"] else {}),
            "hou_rule_stations": mk[mk.city_code == "HOU"]["rule_station"].value_counts().to_dict()}
    return df, meta


def always_no(rows, mult):
    """Always-NO trades via the dev evaluator's own trade function (force_side='no', slip_mult)."""
    return EV.trades_for(rows, 0.0, 0.0, (0.20, 0.80), "mid", slip_mult=mult, force_side="no")


def r4(x):
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else round(x, 4)


def date_cluster_ci(tr, n_boot=10000, seed=EV.SEED):
    """Resample whole climate dates (1-day clusters) with replacement; ratio-of-sums EV per contract."""
    dd = tr.groupby("climate_date")["pnl_ct"].agg(["sum", "count"])
    sums, cnts = dd["sum"].to_numpy(), dd["count"].to_numpy()
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        k = rng.integers(0, len(dd), len(dd))
        bs.append(sums[k].sum() / cnts[k].sum() * 100)
    return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def trade_iid_ci(tr, n_boot=10000, seed=EV.SEED):
    """Trade-level iid bootstrap (ignores same-day weather correlation; optimistic)."""
    v = tr["pnl_ct"].to_numpy(float) * 100
    rng = np.random.default_rng(seed)
    bs = [rng.choice(v, len(v)).mean() for _ in range(n_boot)]
    return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def evaluate_hour(df, hr):
    g = df[df.local_hour == hr]
    con = g[g.contested_20_80].copy()
    dates = sorted(g.climate_date.unique())
    out = {
        "rows": int(len(g)),
        "closed_before_anchor": int(g.closed_before_anchor.sum()),
        "opened_after_anchor": int(g.opened_after_anchor.sum()),
        "no_two_sided_quote": int((~g.two_sided).sum()),
        "tradable": int(g.tradable.sum()),
        "contested_20_80": int(len(con)),
        "dates": [str(d) for d in dates],
        "mean_mid": r4(con.mid.mean()) if len(con) else None,
        "realized_yes_rate": r4(con.y.mean()) if len(con) else None,
        "calibration_gap_mid_minus_y": r4(con.mid.mean() - con.y.mean()) if len(con) else None,
        "no_settlement_rate": r4(1 - con.y.mean()) if len(con) else None,
        "spread_c": ({"median": r4(con.spread.median() * 100), "mean": r4(con.spread.mean() * 100),
                      "p90": r4(con.spread.quantile(0.9) * 100), "max": r4(con.spread.max() * 100)}
                     if len(con) else None),
    }
    for mult in (1.0, 1.5, 2.0):
        tr = always_no(con, mult)
        st = EV.trade_stats(tr, dates) if len(tr) else {"trades": 0}
        st.pop("kelly_5k_quarter", None)  # Kelly undefined for a model-free baseline (p placeholder = mid)
        # The dev 3-day moving-block bootstrap is degenerate when there are <= 3 trade dates (every
        # resample is a rotation of all dates), so add two supplementary CIs for short holdouts.
        if len(tr):
            st["net_ev_ci95_c_dev_block3_degenerate"] = bool(tr.climate_date.nunique() <= 3)
            st["net_ev_ci95_c_date_cluster"] = date_cluster_ci(tr)
            st["net_ev_ci95_c_trade_iid"] = trade_iid_ci(tr)
        out[f"always_no_slipmult_{mult}x"] = st
    per_date = []
    t1 = always_no(con, 1.0)
    t15 = always_no(con, 1.5)
    for d in dates:
        gd = g[g.climate_date == d]
        cd = con[con.climate_date == d]
        a = t1[t1.climate_date == d]
        b = t15[t15.climate_date == d]
        per_date.append({
            "date": str(d), "markets": int(len(gd)), "tradable": int(gd.tradable.sum()), "contested": int(len(cd)),
            "mean_mid": r4(cd.mid.mean()) if len(cd) else None,
            "yes_rate": r4(cd.y.mean()) if len(cd) else None,
            "no_win_rate": r4(1 - cd.y.mean()) if len(cd) else None,
            "ev_1x_c": r4(a.pnl_ct.mean() * 100) if len(a) else None,
            "ev_15x_c": r4(b.pnl_ct.mean() * 100) if len(b) else None,
            "flat_1ct_pnl_1x_usd": r4(a.pnl_ct.sum()) if len(a) else 0.0,
        })
    out["per_date"] = per_date
    if len(t1):
        by = t1.groupby("station_id").agg(trades=("pnl_ct", "size"), wins=("win", "sum"),
                                          pnl_ct=("pnl_ct", "sum"),
                                          ev_c=("pnl_ct", lambda s: s.mean() * 100)).reset_index()
        by = by.sort_values("pnl_ct", ascending=False)
        out["per_city_1x"] = [{"station_id": r.station_id, "trades": int(r.trades), "wins": int(r.wins),
                               "pnl_flat_1ct_usd": r4(r.pnl_ct), "ev_c": r4(r.ev_c)} for r in by.itertuples()]
        tot = float(by.pnl_ct.sum())
        pos = float(by[by.pnl_ct > 0].pnl_ct.sum())
        top = by.iloc[0].station_id
        rest = t1[t1.station_id != top]
        out["city_concentration_1x"] = {
            "cities_traded": int(len(by)),
            "cities_positive": int((by.pnl_ct > 0).sum()),
            "top_city": str(top),
            "top_city_pnl_usd": r4(by.iloc[0].pnl_ct),
            "top_city_share_of_total_pnl": r4(by.iloc[0].pnl_ct / tot) if tot > 0 else None,
            "top_city_share_of_positive_pnl": r4(by.iloc[0].pnl_ct / pos) if pos > 0 else None,
            "ev_1x_c_excluding_top_city": r4(rest.pnl_ct.mean() * 100) if len(rest) else None,
        }
    return out


def dev_reference():
    ref = {}
    if not DEV_RESULTS.exists():
        return ref
    d = json.loads(DEV_RESULTS.read_text())
    for key, hr in (("contested_20_80|06h", "06h"), ("contested_20_80|10h", "10h")):
        b = d[key]["econ"]["_baseline_no_model"]
        ref[hr] = {}
        for mult in (1.0, 1.5, 2.0):
            s = b[f"always_no|contested_20_80|slipmult={mult}x"]
            ref[hr][f"{mult}x"] = {k: s.get(k) for k in ("trades", "win_rate", "avg_price", "net_ev_c_per_contract",
                                                        "net_ev_ci95_c", "flat_1pct_stake_5k",
                                                        "top_city", "top_city_share_of_pnl")}
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-listing", action="store_true")
    args = ap.parse_args()
    H.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df, meta = build(args.refresh_listing)
    assert (df.climate_date > DEV_END).all()
    res = {"holdout_window": [str(df.climate_date.min()), str(df.climate_date.max())],
           "n_holdout_dates": int(df.climate_date.nunique()), "meta": meta,
           "bigquery_queries": 0, "bigquery_cost_usd": 0.0}
    for hr in (6, 10):
        res[f"h{hr:02d}"] = evaluate_hour(df, hr)
    res["dev_reference_oos"] = dev_reference()
    res["api_calls"] = dict(CALLS)
    res["wall_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
