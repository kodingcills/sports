#!/usr/bin/env python3
"""Kalshi weather capacity expansion audit (read-only public REST, no auth, no trading).

Question: KXHIGH* daily-high capacity saturates near a $5k bankroll (~$100/d at $5k, ~$107/d at $10k).
Can daily low-temp (KXLOWT*) or other WeatherNext-covered series add capacity with the same
WeatherNext 3 station data already on disk?

Writes data/audit_kalshi_weather_capacity.json. $0 BigQuery, $0 capital. Does not touch src/ or daemons.
"""
from __future__ import annotations

import datetime as dt
import json
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
OUT = REPO / "data" / "audit_kalshi_weather_capacity.json"
BASE = "https://api.elections.kalshi.com/trade-api/v2"
SLEEP = 0.18
CALLS = 0

# Our 24 WeatherNext stations -> Kalshi high-temp series (from the prediction frame event tickers)
HIGH_SERIES_TO_STN = {
    "KXHIGHTATL": "KATL", "KXHIGHTBOS": "KBOS", "KXHIGHTDC": "KDCA", "KXHIGHTDAL": "KDFW",
    "KXHIGHTHOU": "KHOU", "KXHIGHTLV": "KLAS", "KXHIGHTMIN": "KMSP", "KXHIGHTNOLA": "KMSY",
    "KXHIGHTOKC": "KOKC", "KXHIGHTPHX": "KPHX", "KXHIGHTSATX": "KSAT", "KXHIGHTSEA": "KSEA",
    "KXHIGHTSFO": "KSFO", "KXHIGHAUS": "KAUS", "KXHIGHDEN": "KDEN", "KXHIGHCHI": "KMDW",
    "KXHIGHMIA": "KMIA", "KXHIGHNY": "KNYC", "KXHIGHTEWR": "KEWR", "KXHIGHLAX": "KLAX",
    "KXHIGHPHIL": "KPHL", "KXHIGHTSAN": "KSAN", "KXHIGHTSDF": "KSDF", "KXHIGHTTTN": "KTTN",
}
LOW_SERIES_TO_STN = {
    "KXLOWTATL": "KATL", "KXLOWTBOS": "KBOS", "KXLOWTDC": "KDCA", "KXLOWTDAL": "KDFW",
    "KXLOWTHOU": "KHOU", "KXLOWTLV": "KLAS", "KXLOWTMIN": "KMSP", "KXLOWTNOLA": "KMSY",
    "KXLOWTOKC": "KOKC", "KXLOWTPHX": "KPHX", "KXLOWTSATX": "KSAT", "KXLOWTSEA": "KSEA",
    "KXLOWTSFO": "KSFO", "KXLOWTAUS": "KAUS", "KXLOWTDEN": "KDEN", "KXLOWTCHI": "KMDW",
    "KXLOWTMIA": "KMIA", "KXLOWTNYC": "KNYC", "KXLOWTEWR": "KEWR", "KXLOWTLAX": "KLAX",
    "KXLOWTPHIL": "KPHL", "KXLOWTSAN": "KSAN", "KXLOWTSDF": "KSDF", "KXLOWTTTN": "KTTN",
}


def get(path: str, params: dict | None = None, retries: int = 4):
    global CALLS
    q = ""
    if params:
        q = "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    url = BASE + path + q
    for i in range(retries):
        time.sleep(SLEEP)
        CALLS += 1
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sports-research-readonly", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(1.5 * (i + 1))
                continue
            return {"_error": e.code}
        except Exception as e:  # noqa: BLE001
            time.sleep(1.0 * (i + 1))
            last = str(e)
    return {"_error": "retries_exhausted"}


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fetch_markets(series: str, status: str) -> list[dict]:
    out, cursor = [], None
    for _ in range(20):
        d = get("/markets", {"series_ticker": series, "status": status, "limit": 1000, "cursor": cursor})
        if "_error" in d:
            break
        out.extend(d.get("markets", []))
        cursor = d.get("cursor")
        if not cursor or not d.get("markets"):
            break
    return out


def summarize_series(series: str, mk: list[dict]) -> dict:
    ev = defaultdict(list)
    for m in mk:
        ev[m["event_ticker"]].append(m)
    vol24 = sum(f(m.get("volume_24h_fp")) or 0 for m in mk)
    vol = sum(f(m.get("volume_fp")) or 0 for m in mk)
    oi = sum(f(m.get("open_interest_fp")) or 0 for m in mk)
    spreads, tob_bid, tob_ask, two_sided = [], [], [], 0
    for m in mk:
        b, a = f(m.get("yes_bid_dollars")), f(m.get("yes_ask_dollars"))
        if b is not None and a is not None and b > 0 and a < 1:
            two_sided += 1
            spreads.append(a - b)
            tob_bid.append(f(m.get("yes_bid_size_fp")) or 0)
            tob_ask.append(f(m.get("yes_ask_size_fp")) or 0)
    # near-the-money brackets: mid in [0.15, 0.85]
    ntm = [m for m in mk if (f(m.get("yes_bid_dollars")) or 0) > 0 and (f(m.get("yes_ask_dollars")) or 1) < 1
           and 0.15 <= ((f(m.get("yes_bid_dollars")) + f(m.get("yes_ask_dollars"))) / 2) <= 0.85]
    dates = sorted({e.split("-", 1)[1] for e in ev})
    return {
        "series": series,
        "n_open_markets": len(mk),
        "n_open_events": len(ev),
        "event_dates": dates,
        "volume_24h_contracts": round(vol24, 1),
        "volume_total_open_contracts": round(vol, 1),
        "open_interest_contracts": round(oi, 1),
        "n_two_sided": two_sided,
        "median_spread_c": round(100 * statistics.median(spreads), 2) if spreads else None,
        "median_top_bid_size": statistics.median(tob_bid) if tob_bid else None,
        "median_top_ask_size": statistics.median(tob_ask) if tob_ask else None,
        "n_near_money": len(ntm),
        "near_money_median_spread_c": round(100 * statistics.median(
            [f(m["yes_ask_dollars"]) - f(m["yes_bid_dollars"]) for m in ntm]), 2) if ntm else None,
        "near_money_tickers": [m["ticker"] for m in ntm],
    }


def book_depth(ticker: str) -> dict | None:
    d = get(f"/markets/{ticker}/orderbook", {"depth": 50})
    if "_error" in d:
        return None
    ob = d.get("orderbook_fp") or d.get("orderbook") or {}
    yes = [(float(p), float(s)) for p, s in (ob.get("yes_dollars") or [])]
    no = [(float(p), float(s)) for p, s in (ob.get("no_dollars") or [])]
    if not yes and not no:
        return {"ticker": ticker, "empty": True}
    best_yes_bid = max((p for p, _ in yes), default=None)
    best_no_bid = max((p for p, _ in no), default=None)
    best_yes_ask = (1 - best_no_bid) if best_no_bid is not None else None
    # buying YES lifts NO bids: cost = 1 - no_bid; buying NO lifts YES bids: cost = 1 - yes_bid
    def within(levels, best_cost, cents):
        return sum(s for p, s in levels if (1 - p) <= best_cost + cents / 100 + 1e-9)
    res = {"ticker": ticker, "best_yes_bid": best_yes_bid, "best_yes_ask": best_yes_ask}
    if best_yes_ask is not None:
        res["spread_c"] = round(100 * (best_yes_ask - (best_yes_bid or 0)), 2)
        res["buy_yes_tob"] = sum(s for p, s in no if abs((1 - p) - best_yes_ask) < 1e-9)
        res["buy_yes_within_2c"] = within(no, best_yes_ask, 2)
        res["buy_yes_within_5c"] = within(no, best_yes_ask, 5)
        res["buy_yes_cost_usd_within_5c"] = round(sum(s * (1 - p) for p, s in no if (1 - p) <= best_yes_ask + 0.05 + 1e-9), 2)
    if best_yes_bid is not None:
        best_no_cost = 1 - best_yes_bid
        res["buy_no_tob"] = sum(s for p, s in yes if abs((1 - p) - best_no_cost) < 1e-9)
        res["buy_no_within_2c"] = within(yes, best_no_cost, 2)
        res["buy_no_within_5c"] = within(yes, best_no_cost, 5)
    return res


def agg(rows: list[dict]) -> dict:
    keys = ["n_open_markets", "n_open_events", "volume_24h_contracts", "volume_total_open_contracts",
            "open_interest_contracts", "n_two_sided", "n_near_money"]
    out = {k: round(sum(r[k] for r in rows), 1) for k in keys}
    out["n_series_listed"] = len(rows)
    out["n_series_with_open_markets"] = sum(1 for r in rows if r["n_open_markets"] > 0)
    sp = [r["median_spread_c"] for r in rows if r["median_spread_c"] is not None]
    nsp = [r["near_money_median_spread_c"] for r in rows if r["near_money_median_spread_c"] is not None]
    tb = [r["median_top_bid_size"] for r in rows if r["median_top_bid_size"] is not None]
    ta = [r["median_top_ask_size"] for r in rows if r["median_top_ask_size"] is not None]
    out["median_of_series_median_spread_c"] = statistics.median(sp) if sp else None
    out["median_of_series_near_money_spread_c"] = statistics.median(nsp) if nsp else None
    out["median_of_series_top_bid_size"] = statistics.median(tb) if tb else None
    out["median_of_series_top_ask_size"] = statistics.median(ta) if ta else None
    return out


def depth_summary(books: list[dict]) -> dict:
    bs = [b for b in books if b and not b.get("empty")]
    if not bs:
        return {"n": 0}
    def med(k):
        v = [b[k] for b in bs if b.get(k) is not None]
        return round(statistics.median(v), 2) if v else None
    return {"n": len(bs), "median_spread_c": med("spread_c"),
            "median_buy_yes_tob": med("buy_yes_tob"), "median_buy_yes_within_2c": med("buy_yes_within_2c"),
            "median_buy_yes_within_5c": med("buy_yes_within_5c"),
            "median_buy_yes_cost_usd_within_5c": med("buy_yes_cost_usd_within_5c"),
            "median_buy_no_tob": med("buy_no_tob"), "median_buy_no_within_2c": med("buy_no_within_2c"),
            "median_buy_no_within_5c": med("buy_no_within_5c")}


def main():
    t0 = time.time()
    now = dt.datetime.now().astimezone()
    series = get("/series").get("series", [])  # full list; category filter is unnecessary
    listed = {s["ticker"]: s for s in series}

    # discovery: all daily/hourly weather series whose ticker suggests temp/low/rain/snow/precip
    disc = []
    for t, s in sorted(listed.items()):
        if any(k in t for k in ("LOW", "RAIN", "SNOW", "TEMP", "HIGH", "PRECIP")):
            disc.append({"series": t, "frequency": s.get("frequency"), "title": s.get("title")})

    groups: dict[str, list[str]] = {
        "KXHIGH_baseline_24stn": sorted(HIGH_SERIES_TO_STN),
        "KXLOWT_us": sorted(t for t in listed if t.startswith("KXLOWT")),
        "KXLOW_legacy_us": sorted(t for t in listed if t.startswith("KXLOW") and not t.startswith("KXLOWT") and not t.startswith("KXLOWC")),
        "KXLOWC_KXLOWT_international": sorted(t for t in listed if (t.startswith("KXLOWC") or t.startswith("KXLOWT")) and t not in LOW_SERIES_TO_STN and not t.startswith("KXLOWC")) ,
        "KXRAIND_daily_rain": sorted(t for t in listed if t.startswith("KXRAIN")),
        "KXSNOW_daily": sorted(t for t in listed if t.startswith("KXSNOW") and listed[t].get("frequency") == "daily"),
        "KXTEMP_hourly": sorted(t for t in listed if t.startswith("KXTEMP") and listed[t].get("frequency") == "hourly"),
    }
    # fix international grouping explicitly
    groups["KXLOWT_us"] = sorted(t for t in groups["KXLOWT_us"] if t in LOW_SERIES_TO_STN or t in ("KXLOWTORL", "KXLOWTMEM", "KXLOWTKSAN"))
    intl = sorted(t for t in listed if (t.startswith("KXLOWC") or (t.startswith("KXLOWT") and t not in groups["KXLOWT_us"])))
    groups["KXLOWC_KXLOWT_international"] = intl
    intl_high = sorted(t for t in listed if (t.startswith("KXHIGH") and t not in HIGH_SERIES_TO_STN and listed[t].get("frequency") == "daily"
                                             and t not in ("KXHIGHUS", "KXHIGHNYD")) and any(ch.isdigit() is False for ch in t)
                       and (t.startswith("KXHIGHCE") or t.startswith("KXHIGHCL") or t.startswith("KXHIGHCM") or t.startswith("KXHIGHCR")
                            or t.startswith("KXHIGHCS") or t.startswith("KXHIGHCV") or t.startswith("KXHIGHTE") or t.startswith("KXHIGHTL")
                            or t.startswith("KXHIGHTM") or t.startswith("KXHIGHTO") and t != "KXHIGHTOKC" or t.startswith("KXHIGHTR")
                            or t.startswith("KXHIGHTSB") or t.startswith("KXHIGHTV") or t.startswith("KXHIGHTW") or t.startswith("KXHIGHTY")
                            or t.startswith("KXHIGHTZ") or t == "KXHIGHTCYYZ"))
    groups["KXHIGH_international"] = intl_high

    per_series = {}
    for g, lst in groups.items():
        for s in lst:
            if s in per_series:
                continue
            mk = fetch_markets(s, "open")
            summ = summarize_series(s, mk)
            summ["title"] = listed.get(s, {}).get("title")
            summ["frequency"] = listed.get(s, {}).get("frequency")
            per_series[s] = summ

    # settled markets in the last ~36h give a trailing full-day volume per series (still public, read-only)
    trailing = {}
    min_close = int(time.time()) - 40 * 3600
    for g in ["KXHIGH_baseline_24stn", "KXLOWT_us", "KXRAIND_daily_rain"]:
        for s in groups[g]:
            mk = []
            cursor = None
            for _ in range(5):
                d = get("/markets", {"series_ticker": s, "status": "settled", "limit": 1000, "min_close_ts": min_close, "cursor": cursor})
                if "_error" in d:
                    break
                mk.extend(d.get("markets", []))
                cursor = d.get("cursor")
                if not cursor or not d.get("markets"):
                    break
            by_ev = defaultdict(float)
            for m in mk:
                by_ev[m["event_ticker"]] += f(m.get("volume_fp")) or 0
            trailing[s] = {"n_settled_markets": len(mk), "events": dict(sorted(by_ev.items())),
                           "settled_volume_contracts": round(sum(by_ev.values()), 1)}

    # orderbook depth on near-the-money markets: up to 2 per series, cap per group
    books = {}
    for g, cap in [("KXHIGH_baseline_24stn", 48), ("KXLOWT_us", 48), ("KXRAIND_daily_rain", 12)]:
        cand = []
        for s in groups[g]:
            cand.extend(per_series[s]["near_money_tickers"][:2])
        books[g] = [b for b in (book_depth(t) for t in cand[:cap]) if b]

    res_groups = {}
    for g, lst in groups.items():
        rows = [per_series[s] for s in lst if s in per_series]
        a = agg(rows)
        a["series"] = lst
        if g in books:
            a["orderbook_depth_near_money"] = depth_summary(books[g])
        tr = [trailing[s] for s in lst if s in trailing]
        if tr:
            a["trailing_settled_volume_contracts_last40h"] = round(sum(x["settled_volume_contracts"] for x in tr), 1)
        res_groups[g] = a

    # station overlap KXLOWT vs our 24 WN3 stations
    wn3 = pd.read_parquet(REPO / "data" / "wn3_24stn_d0_00z.parquet",
                          columns=["station_id", "climate_date", "wn3_n_hours", "wn3_tmin_mean_f", "wn3_tmax_mean_f"])
    wn3_stns = sorted(wn3["station_id"].unique())
    low_open = {s: per_series[s]["n_open_markets"] for s in groups["KXLOWT_us"]}
    overlap = {
        "wn3_stations_on_disk": wn3_stns,
        "kxlowt_us_series_to_station": {s: LOW_SERIES_TO_STN.get(s) for s in groups["KXLOWT_us"]},
        "kxlowt_series_mapped_to_wn3_station": sorted(s for s in groups["KXLOWT_us"] if LOW_SERIES_TO_STN.get(s) in wn3_stns),
        "kxlowt_series_not_in_wn3_24": sorted(s for s in groups["KXLOWT_us"] if LOW_SERIES_TO_STN.get(s) not in wn3_stns),
        "wn3_hourly_steps": {"min_n_hours": int(wn3["wn3_n_hours"].min()), "max_n_hours": int(wn3["wn3_n_hours"].max()),
                             "note": "d0 00Z extract stores station_head_temperature_2m_{mean,p10,p90} at hourly steps for all 24 LST hours; wn3_tmin_mean_f is already computed as min over the LST day"},
        "wn3_tmin_nonnull_frac": round(float(wn3["wn3_tmin_mean_f"].notna().mean()), 4),
        "wn3_date_range": [str(wn3["climate_date"].min()), str(wn3["climate_date"].max())],
        "low_open_markets_by_series": low_open,
    }

    # capacity estimate: scale the KXHIGH* saturation economics by liquidity ratios (rough order of magnitude)
    base = res_groups["KXHIGH_baseline_24stn"]
    low = res_groups["KXLOWT_us"]
    def ratio(a, b):
        return round(a / b, 3) if b else None
    low_depth = low.get("orderbook_depth_near_money", {})
    base_depth = base.get("orderbook_depth_near_money", {})
    ratios = {
        "vol24_low_over_high": ratio(low["volume_24h_contracts"], base["volume_24h_contracts"]),
        "open_interest_low_over_high": ratio(low["open_interest_contracts"], base["open_interest_contracts"]),
        "trailing_settled_vol_low_over_high": ratio(low.get("trailing_settled_volume_contracts_last40h", 0),
                                                    base.get("trailing_settled_volume_contracts_last40h", 0)),
        "depth_within_5c_low_over_high": ratio((low_depth.get("median_buy_yes_within_5c") or 0) + (low_depth.get("median_buy_no_within_5c") or 0),
                                               (base_depth.get("median_buy_yes_within_5c") or 0) + (base_depth.get("median_buy_no_within_5c") or 0)),
    }
    out = {
        "created_local": now.isoformat(timespec="seconds"),
        "api_calls": CALLS,
        "discovered_weather_series": disc,
        "groups": res_groups,
        "per_series": {s: {k: v for k, v in r.items() if k != "near_money_tickers"} for s, r in per_series.items()},
        "trailing_settled": trailing,
        "orderbook_samples": books,
        "station_overlap": overlap,
        "liquidity_ratios_low_vs_high": ratios,
        "wall_s": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"api_calls": CALLS, "ratios": ratios,
                      "groups": {g: {k: v for k, v in a.items() if k != "series"} for g, a in res_groups.items()},
                      "overlap": {k: overlap[k] for k in ("kxlowt_series_mapped_to_wn3_station", "kxlowt_series_not_in_wn3_24", "wn3_hourly_steps")}},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
