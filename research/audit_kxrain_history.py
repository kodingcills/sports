#!/usr/bin/env python3
"""KXRAIN daily-rain history audit + WeatherNext 3 precipitation availability/cost check.

Read-only. Public unauthenticated Kalshi GETs (>= 0.18 s apart), free IEM CLI / ASOS metadata,
BigQuery metadata (get_table) and dry_run=True queries only ($0 billed). No src/ edits, no daemon
touches, no git writes. Writes data/audit_kxrain_history.json.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import math
import os
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path("/Users/tofuinparis/Projects/sports")
OUT = REPO / "data" / "audit_kxrain_history.json"
KBASE = "https://api.elections.kalshi.com/trade-api/v2"
IEM = "https://mesonet.agron.iastate.edu"
SLEEP = 0.2
CALLS = collections.Counter()
UTC = dt.timezone.utc

# 24 WeatherNext stations used by the KXHIGH work (CLI settlement station of each KXHIGH series)
WN3_24 = ["KATL", "KBOS", "KDCA", "KDFW", "KHOU", "KLAS", "KMSP", "KMSY", "KOKC", "KPHX", "KSAT", "KSEA",
          "KSFO", "KAUS", "KDEN", "KMDW", "KMIA", "KNYC", "KEWR", "KLAX", "KPHL", "KSAN", "KSDF", "KTTN"]
WN3_24_COORDS = {
    "KNYC": (40.7789, -73.9692), "KMDW": (41.7860, -87.7524), "KMIA": (25.7906, -80.3164),
    "KAUS": (30.1830, -97.6799), "KDEN": (39.8466, -104.6562), "KPHL": (39.8683, -75.2311),
    "KLAX": (33.9382, -118.3866), "KLAS": (36.0719, -115.1634), "KSAN": (32.7336, -117.1831),
    "KATL": (33.6403, -84.4269), "KHOU": (29.6375, -95.2825), "KPHX": (33.4278, -112.0035),
    "KMSY": (29.9928, -90.2508), "KSDF": (38.1741, -85.7365), "KSEA": (47.4447, -122.3136),
    "KBOS": (42.3606, -71.0106), "KOKC": (35.3886, -97.6003), "KDFW": (32.8974, -97.022),
    "KDCA": (38.8483, -77.0342), "KSAT": (29.5328, -98.4636), "KTTN": (40.2764, -74.8164),
    "KMSP": (44.8831, -93.2289), "KSFO": (37.6196, -122.3656), "KEWR": (40.6825, -74.1694),
}
STATES = ["NM", "GA", "TX", "MA", "IL", "OH", "CO", "MI", "NJ", "IN", "KY", "NV", "LA", "NY", "OK", "FL",
          "PA", "AZ", "RI", "MO", "CA", "WA", "DC", "VA", "MD", "WI"]


def http_json(url: str, kind: str, retries: int = 4):
    err = ""
    for i in range(retries):
        time.sleep(SLEEP)
        CALLS[kind] += 1
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sports-research-readonly", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(1.5 * (i + 1))
                continue
            return {"_error": e.code}
        except Exception as e:  # noqa: BLE001
            time.sleep(1.0 * (i + 1))
            err = str(e)
    return {"_error": "retries_exhausted " + err}


def kget(path: str, params: dict | None = None):
    q = ("?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})) if params else ""
    return http_json(KBASE + path + q, "kalshi")


def paged(path: str, params: dict) -> list[dict]:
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


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def event_date(ev: str) -> dt.date:
    return dt.datetime.strptime(ev.split("-")[1], "%y%b%d").date()


def parse_ts(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def haversine_km(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    dp, dl = math.radians(c - a), math.radians(d - b)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def cli_station_to_icao(cli: str) -> str:
    core = cli[3:] if cli.startswith("CLI") else cli
    return core if core.startswith("K") else "K" + core


def qclose(c: dict, side: str):
    v = c.get(side) or {}
    return fnum(v.get("close_dollars", v.get("close")))


def main() -> None:
    t0 = time.time()
    res: dict = {"created_local": dt.datetime.now().astimezone().isoformat(timespec="seconds")}

    # ---------- 1. series metadata + rules ----------
    series = kget("/series/KXRAIN").get("series", {})
    cutoff = kget("/historical/cutoff")
    res["series_metadata"] = {k: series.get(k) for k in ("ticker", "title", "frequency", "settlement_sources",
                                                         "contract_terms_url", "fee_type", "fee_multiplier")}
    res["historical_cutoff"] = cutoff

    live = paged("/markets", {"series_ticker": "KXRAIN"})
    hist = paged("/historical/markets", {"series_ticker": "KXRAIN"})
    tier: dict[str, str] = {}
    by: dict[str, dict] = {}
    for m in hist:
        by[m["ticker"]] = m
        tier[m["ticker"]] = "historical"
    for m in live:
        by[m["ticker"]] = m
        tier[m["ticker"]] = "live"
    A = list(by.values())
    events_ep = kget("/events", {"series_ticker": "KXRAIN", "limit": 200}).get("events", [])

    rules_primary = collections.Counter()
    thr_phrases = collections.Counter()
    trace_clause = collections.Counter()
    cities: dict[str, dict] = {}
    for m in A:
        rp = m.get("rules_primary", "")
        mm = re.search(r"precipitation at (\S+) in (.+?) (?:in|on) ([A-Z][a-z]{2} \d{1,2}, \d{4})", rp)
        code = m["ticker"].split("-")[-1]
        c = cities.setdefault(code, {"city_code": code, "names": collections.Counter(),
                                     "rule_stations": collections.Counter(), "n_markets": 0, "dates": []})
        c["n_markets"] += 1
        c["dates"].append(event_date(m["event_ticker"]).isoformat())
        if mm:
            c["rule_stations"][mm.group(1)] += 1
            c["names"][mm.group(2)] += 1
        rules_primary["parsed" if mm else "unparsed"] += 1
        thr_phrases[rp.split(" is ")[-1]] += 1
        rs = m.get("rules_secondary", "")
        trace_clause["trace_and_missing_count_as_0" if "Trace" in rs and "missing" in rs else "other"] += 1

    settled = [m for m in A if m.get("status") in ("finalized", "settled") and m.get("result") in ("yes", "no", "scalar")]
    settled_ids = {id(m) for m in settled}
    sd = sorted(event_date(m["event_ticker"]) for m in settled)
    all_dates = sorted(set(event_date(e["event_ticker"]) for e in events_ep))
    missing_dates = []
    if all_dates:
        dset = set(all_dates)
        d = all_dates[0]
        while d <= all_dates[-1]:
            if d not in dset:
                missing_dates.append(d.isoformat())
            d += dt.timedelta(days=1)

    monthly = collections.defaultdict(lambda: {"events": set(), "markets": 0, "settled_binary": 0, "yes": 0,
                                               "scalar": 0, "volume_contracts": 0.0, "cities": set()})
    for m in A:
        d = event_date(m["event_ticker"])
        v = monthly[d.strftime("%Y-%m")]
        v["events"].add(m["event_ticker"])
        v["markets"] += 1
        v["cities"].add(m["ticker"].split("-")[-1])
        v["volume_contracts"] += fnum(m.get("volume_fp")) or 0.0
        if id(m) in settled_ids:
            if m.get("result") in ("yes", "no"):
                v["settled_binary"] += 1
                v["yes"] += m["result"] == "yes"
            elif m.get("result") == "scalar":
                v["scalar"] += 1
    monthly_out = {}
    for k in sorted(monthly):
        v = monthly[k]
        monthly_out[k] = {"events": len(v["events"]), "markets": v["markets"],
                          "distinct_city_codes": len(v["cities"]),
                          "markets_per_event": round(v["markets"] / len(v["events"]), 2),
                          "settled_binary": v["settled_binary"], "yes": v["yes"], "scalar_settlements": v["scalar"],
                          "yes_rate": round(v["yes"] / v["settled_binary"], 4) if v["settled_binary"] else None,
                          "volume_contracts": round(v["volume_contracts"], 1)}

    binary = [m for m in settled if m["result"] in ("yes", "no")]
    yes_rate = sum(m["result"] == "yes" for m in binary) / len(binary) if binary else None
    scalar = [{"ticker": m["ticker"], "settlement_value_dollars": m.get("settlement_value_dollars"),
               "volume": fnum(m.get("volume_fp"))} for m in settled if m["result"] == "scalar"]
    expval_yesno = sum(1 for m in settled if m.get("expiration_value") in ("Yes", "No"))

    mism = []
    for m in binary:
        ev = fnum(m.get("expiration_value"))
        if ev is not None and (ev > 0) != (m["result"] == "yes"):
            mism.append(m["ticker"])
    small_yes = collections.Counter()
    for m in binary:
        ev = fnum(m.get("expiration_value"))
        if m["result"] == "yes" and ev is not None and ev <= 0.05:
            small_yes[f"{ev:.2f}"] += 1

    # ---------- station coordinates from IEM ASOS network metadata ----------
    net: dict[str, dict] = {}
    for st in STATES:
        d = http_json(f"{IEM}/geojson/network/{st}_ASOS.geojson", "iem")
        for ft in d.get("features", []) if isinstance(d, dict) else []:
            p = ft["properties"]
            lon, lat = ft["geometry"]["coordinates"][:2]
            net.setdefault("K" + p["sid"], {"lat": lat, "lon": lon, "tz": p.get("tzname"), "name": p.get("sname"),
                                            "state": st})

    city_rows = []
    for code, c in sorted(cities.items()):
        stations = dict(c["rule_stations"])
        main_station = max(stations, key=stations.get) if stations else None
        icao = cli_station_to_icao(main_station) if main_station else None
        meta = net.get(icao) if icao else None
        if meta is None and icao in WN3_24_COORDS:
            meta = {"lat": WN3_24_COORDS[icao][0], "lon": WN3_24_COORDS[icao][1], "tz": None}
        latlon = (meta["lat"], meta["lon"]) if meta else None
        nearest = None
        if latlon:
            best = min(WN3_24, key=lambda s: haversine_km(latlon[0], latlon[1], *WN3_24_COORDS[s]))
            nearest = {"wn3_station": best, "km": round(haversine_km(latlon[0], latlon[1], *WN3_24_COORDS[best]), 1)}
        ds = sorted(c["dates"])
        city_rows.append({
            "city_code": code, "name": max(c["names"], key=c["names"].get) if c["names"] else None,
            "rule_stations": stations, "icao": icao, "n_markets": c["n_markets"],
            "first_date": ds[0], "last_date": ds[-1],
            "lat": latlon[0] if latlon else None, "lon": latlon[1] if latlon else None,
            "tz": meta["tz"] if meta else None,
            "coords_source": "iem_asos_network" if (meta and meta.get("tz")) else ("wn3_station_descriptors" if latlon else None),
            "icao_by_market": {},
            "icao_in_wn3_24": icao in WN3_24,
            "nearest_wn3_24": nearest,
        })
    city_by_code = {r["city_code"]: r for r in city_rows}
    TZ_FALLBACK = {"KMSP": "America/Chicago", "KMKE": "America/Chicago"}
    for r in city_rows:
        if not r["tz"] and r["icao"] in TZ_FALLBACK:
            r["tz"] = TZ_FALLBACK[r["icao"]]
    # station actually named in each market's rules (HOU switched CLIIAH -> CLIHOU)
    mkt_icao: dict[str, str] = {}
    for m in A:
        mm = re.search(r"precipitation at (\S+) in ", m.get("rules_primary", ""))
        if mm:
            mkt_icao[m["ticker"]] = cli_station_to_icao(mm.group(1))
    for code, c in city_by_code.items():
        c["icao_by_market"] = dict(collections.Counter(v for k, v in mkt_icao.items() if k.split("-")[-1] == code))

    # close-time / day-boundary check: local civil midnight vs local STANDARD midnight (CLI day) at end of event day
    day_chk = collections.Counter()
    close_examples = []
    civil_dst_dates = set()
    for m in A:
        c = city_by_code.get(m["ticker"].split("-")[-1])
        tz = c["tz"] if c and c["tz"] else None
        if not tz:
            day_chk["no_tz"] += 1
            continue
        z = ZoneInfo(tz)
        ct = parse_ts(m["close_time"]).astimezone(z)
        d = event_date(m["event_ticker"])
        end_mid = dt.datetime.combine(d + dt.timedelta(days=1), dt.time(0, 0), tzinfo=z)
        dd_ = event_date(m["event_ticker"])
        jan = dt.datetime(dd_.year, 1, 15, tzinfo=z).utcoffset()
        jul = dt.datetime(dd_.year, 7, 15, tzinfo=z).utcoffset()
        stdoff = min(jan, jul)
        is_dst = end_mid.utcoffset() != stdoff
        lst_end = dt.datetime.combine(dd_ + dt.timedelta(days=1), dt.time(0), tzinfo=dt.timezone(stdoff))
        a_ = abs((ct - end_mid).total_seconds()) <= 60
        b_ = abs((ct - lst_end).total_seconds()) <= 60
        season = "DST" if is_dst else "STD"
        if a_ and b_:
            day_chk[f"{season}:close_at_local_midnight(civil==LST)"] += 1
        elif b_:
            day_chk[f"{season}:close_at_LST_midnight(01:00_local_daylight)"] += 1
        elif a_:
            day_chk[f"{season}:close_at_civil_midnight(23:00_LST)"] += 1
            civil_dst_dates.add(dd_.isoformat())
        else:
            day_chk["neither(launch_day_or_special_listing)"] += 1
            close_examples.append({"ticker": m["ticker"], "close_local": ct.isoformat(), "result": m.get("result"),
                                   "open_time": m["open_time"]})

    leads = []
    for m in A:
        c = city_by_code.get(m["ticker"].split("-")[-1])
        if not (c and c["tz"]):
            continue
        d = event_date(m["event_ticker"])
        start_local = dt.datetime.combine(d, dt.time(0, 0), tzinfo=ZoneInfo(c["tz"]))
        leads.append((start_local - parse_ts(m["open_time"])).total_seconds() / 3600.0)
    ls = sorted(leads)
    lead_stats = {"median_hours_open_before_local_day_start": round(statistics.median(leads), 2),
                  "p10": round(ls[int(0.1 * len(ls))], 2), "p90": round(ls[int(0.9 * len(ls))], 2),
                  "share_open_before_local_day_start": round(sum(x > 0 for x in leads) / len(leads), 4)}

    # ---------- CLI cross-check (what the settlement value actually matches) ----------
    cli_checks = {}
    cli_cache: dict[str, dict] = {}

    def cli_for(icao):
        if icao not in cli_cache:
            dd0 = http_json(f"{IEM}/json/cli.py?station={icao}&year=2026", "iem")
            rows_ = dd0.get("results", []) if isinstance(dd0, dict) else []
            cli_cache[icao] = {r["valid"]: r for r in rows_}
        return cli_cache[icao]

    groups: dict[tuple, list] = collections.defaultdict(list)
    for m in binary:
        groups[(m["ticker"].split("-")[-1], mkt_icao.get(m["ticker"]))].append(m)
    for (code, icao) in sorted(groups, key=lambda x: (x[0], str(x[1]))):
        key = code if len(city_by_code[code]["icao_by_market"]) <= 1 else f"{code}:{icao}"
        if not icao:
            continue
        cli = cli_for(icao)
        rows = list(cli.values())
        if not rows:
            cli_checks[key] = {"icao": icao, "cli_rows": 0}
            continue
        n = match = val_match = val_cmp = trace_days = trace_no = 0
        bad = []
        issue_hours = []
        for m in groups[(code, icao)]:
            dd = event_date(m["event_ticker"]).isoformat()
            r = cli.get(dd)
            if not r:
                continue
            p = r.get("precip")
            if p in (None, "M"):
                continue
            try:
                wet = float(p) > 0
            except (TypeError, ValueError):
                wet = False  # "T"
            n += 1
            ok = wet == (m["result"] == "yes")
            match += ok
            if not ok and len(bad) < 5:
                bad.append({"ticker": m["ticker"], "result": m["result"], "cli_precip": p})
            ev = fnum(m.get("expiration_value"))
            if ev is not None:
                try:
                    pv = float(p)
                except (TypeError, ValueError):
                    pv = 0.0
                val_cmp += 1
                val_match += abs(ev - pv) < 0.005
            if p == "T":
                trace_days += 1
                trace_no += m["result"] == "no"
            pr = r.get("product") or ""
            if len(pr) >= 12:
                try:
                    iss = dt.datetime.strptime(pr[:12], "%Y%m%d%H%M").replace(tzinfo=UTC)
                    nxt = dt.datetime.combine(dt.date.fromisoformat(dd) + dt.timedelta(days=1), dt.time(0), tzinfo=UTC)
                    issue_hours.append((iss - nxt).total_seconds() / 3600.0)
                except ValueError:
                    pass
        cli_checks[key] = {"icao": icao, "cli_rows": len(rows), "compared": n, "result_matches_cli": match,
                            "match_rate": round(match / n, 4) if n else None,
                            "numeric_value_compared": val_cmp, "numeric_value_equal": val_match,
                            "cli_trace_days": trace_days, "cli_trace_days_settled_no": trace_no,
                            "mismatches_sample": bad,
                            "cli_issue_hours_after_00z_following_day_median":
                                round(statistics.median(issue_hours), 2) if issue_hours else None}

    # ---------- candlesticks / trades availability ----------
    candle_tests = []
    picks = ["KXRAIN-26OCT10-NYC", "KXRAIN-26OCT25-MIA", "KXRAIN-26NOV15-CHI", "KXRAIN-26DEC05-LAX",
             "KXRAIN-26NOV20-NYC"]
    for tk in picks:
        m = by.get(tk)
        if not m:
            candle_tests.append({"ticker": tk, "error": "market_not_found"})
            continue
        code = tk.split("-")[-1]
        tz = ZoneInfo(city_by_code[code]["tz"])
        d = event_date(m["event_ticker"])
        s = int(parse_ts(m["open_time"]).timestamp()) - 3600
        e = int(parse_ts(m["close_time"]).timestamp()) + 3600
        row = {"ticker": tk, "tier": tier.get(tk), "result": m.get("result"), "open_time": m["open_time"],
               "close_time": m["close_time"], "volume": fnum(m.get("volume_fp"))}
        hourly = None
        for path in (f"/historical/markets/{tk}/candlesticks", f"/series/KXRAIN/markets/{tk}/candlesticks"):
            for interval in (60, 1):
                r = kget(path, {"start_ts": s, "end_ts": e, "period_interval": interval})
                cs = r.get("candlesticks") if isinstance(r, dict) else None
                key = f"{'hist' if 'historical' in path else 'live'}_{interval}m"
                if "_error" in r:
                    row[key] = {"error": r.get("_error")}
                    continue
                cs = cs or []
                row[key] = {"n": len(cs),
                            "n_with_bid_or_ask": sum(1 for c in cs if qclose(c, "yes_bid") is not None
                                                     or qclose(c, "yes_ask") is not None)}
                if cs and interval == 60 and hourly is None:
                    hourly = cs
        if hourly:
            snaps = {}
            for label, hour, dayoff in (("prev_day_18h_local", 18, -1), ("06h_local", 6, 0),
                                        ("10h_local", 10, 0), ("14h_local", 14, 0)):
                tgt = dt.datetime.combine(d + dt.timedelta(days=dayoff), dt.time(hour), tzinfo=tz)
                best = next((c for c in hourly if c["end_period_ts"] == int(tgt.timestamp())), None)
                if best is None:
                    snaps[label] = None
                    continue
                bid, ask = qclose(best, "yes_bid"), qclose(best, "yes_ask")
                snaps[label] = {"local": tgt.isoformat(), "yes_bid": bid, "yes_ask": ask,
                                "spread_c": round((ask - bid) * 100, 1) if bid is not None and ask is not None else None,
                                "hour_volume": fnum(best.get("volume_fp", best.get("volume")))}
            row["hourly_snapshots"] = snaps
            row["hourly_candles_two_sided"] = sum(
                1 for c in hourly if qclose(c, "yes_bid") is not None and qclose(c, "yes_ask") is not None)
        tr_path = "/historical/trades" if tier.get(tk) == "historical" else "/markets/trades"
        trs, cur = [], None
        for _ in range(30):
            r = kget(tr_path, {"ticker": tk, "limit": 1000, "cursor": cur})
            if "_error" in r:
                row["trades_error"] = r["_error"]
                break
            trs.extend(r.get("trades", []))
            cur = r.get("cursor")
            if not cur or not r.get("trades"):
                break
        tinfo: dict = {"path": tr_path, "n": len(trs)}
        if trs:
            tss = sorted(parse_ts(t["created_time"]) for t in trs)
            tinfo.update({"first": tss[0].isoformat(), "last": tss[-1].isoformat()})
            for label, hour in (("06h_local", 6), ("10h_local", 10)):
                tgt = dt.datetime.combine(d, dt.time(hour), tzinfo=tz)
                before = [t for t in trs if parse_ts(t["created_time"]) <= tgt]
                if before:
                    last = max(before, key=lambda t: t["created_time"])
                    tinfo[f"last_trade_before_{label}"] = {"ts": last["created_time"],
                                                         "yes_price": fnum(last.get("yes_price_dollars"))}
                tinfo[f"n_trades_within_1h_before_{label}"] = sum(
                    1 for t in trs if tgt - dt.timedelta(hours=1) < parse_ts(t["created_time"]) <= tgt)
        row["trades"] = tinfo
        candle_tests.append(row)

    distinct_icao = sorted(set(r["icao"] for r in city_rows if r["icao"]))
    overlap = {
        "n_city_codes_seen": len(city_rows),
        "n_distinct_icao_stations": len(distinct_icao),
        "city_codes": [r["city_code"] for r in city_rows],
        "icao_in_wn3_24": sorted(s for s in distinct_icao if s in WN3_24),
        "icao_not_in_wn3_24": sorted(s for s in distinct_icao if s not in WN3_24),
        "wn3_24_not_in_kxrain": sorted(s for s in WN3_24 if s not in distinct_icao),
        "city_codes_with_coordinates": sum(1 for r in city_rows if r["lat"] is not None),
        "note_chicago": "KXRAIN Chicago settles on CLIORD (KORD O'Hare); our WN3 Chicago station is KMDW (Midway)",
    }

    city_gaps = {}
    for code in sorted(city_by_code):
        ds = sorted(set(dt.date.fromisoformat(x) for x in cities[code]["dates"]))
        gaps = []
        x = ds[0]
        while x <= ds[-1]:
            if x not in ds:
                gaps.append(x.isoformat())
            x += dt.timedelta(days=1)
        if gaps:
            city_gaps[code] = {"n_missing_within_span": len(gaps), "missing": gaps}
    city_yes = {}
    for code in sorted(city_by_code):
        bb = [m for m in binary if m["ticker"].split("-")[-1] == code]
        city_yes[code] = {"settled_binary": len(bb), "yes_rate": round(sum(m["result"] == "yes" for m in bb) / len(bb), 4) if bb else None,
                          "volume_contracts": round(sum(fnum(m.get("volume_fp")) or 0 for m in by.values() if m["ticker"].split("-")[-1] == code), 1)}

    res.update({
        "city_date_gaps": city_gaps,
        "city_yes_rate_and_volume": city_yes,
        "market_listing": {
            "live_tier_rows": len(live), "historical_tier_rows": len(hist), "union_unique_markets": len(A),
            "status_counts": dict(collections.Counter(m.get("status") for m in A)),
            "result_counts": dict(collections.Counter(m.get("result") or "" for m in A)),
            "events_endpoint_count": len(events_ep),
            "events_endpoint_first": all_dates[0].isoformat() if all_dates else None,
            "events_endpoint_last": all_dates[-1].isoformat() if all_dates else None,
            "missing_event_dates_within_span": missing_dates,
        },
        "settled_summary": {
            "settled_markets_total": len(settled), "settled_binary": len(binary), "scalar_settlements": scalar,
            "earliest_settled_date": sd[0].isoformat() if sd else None,
            "latest_settled_date": sd[-1].isoformat() if sd else None,
            "yes_base_rate": round(yes_rate, 4) if yes_rate is not None else None,
            "expiration_value_yes_no_instead_of_numeric": expval_yesno,
            "expiration_value_vs_result_mismatches": mism,
            "yes_with_expiration_value_le_0.05in": dict(small_yes),
            "total_settled_volume_contracts": round(sum(fnum(m.get("volume_fp")) or 0 for m in settled), 1),
        },
        "monthly": monthly_out,
        "rules": {
            "rules_primary_parsed": dict(rules_primary),
            "threshold_phrases": dict(thr_phrases),
            "trace_clause": dict(trace_clause),
            "strike_type_counts": dict(collections.Counter(m.get("strike_type") for m in A)),
            "floor_strike_counts": dict(collections.Counter(str(m.get("floor_strike")) for m in A)),
            "can_close_early_counts": dict(collections.Counter(str(m.get("can_close_early")) for m in A)),
            "early_close_condition": collections.Counter(m.get("early_close_condition") for m in A).most_common(2),
            "rules_secondary_example": A[0].get("rules_secondary"),
            "rules_primary_example": A[0].get("rules_primary"),
            "day_boundary_check_close_time": dict(day_chk),
            "day_boundary_examples": close_examples,
            "dst_dates_closing_at_civil_midnight_range": [min(civil_dst_dates), max(civil_dst_dates)] if civil_dst_dates else None,
            "listing_lead": lead_stats,
        },
        "cities": city_rows,
        "station_overlap": overlap,
        "cli_cross_check": cli_checks,
        "candle_trade_tests": candle_tests,
    })

    # ---------- 2. BigQuery metadata + dry runs ----------
    bq: dict = {}
    try:
        from google.cloud import bigquery
        client = bigquery.Client.from_service_account_json(
            os.path.expanduser("~/.gcp/weathernext_readonly.json"), project="weather-518407")

        def flat(fields, p=""):
            out = []
            for fld in fields:
                out.append({"name": p + fld.name, "type": fld.field_type})
                out.extend(flat(fld.fields, p + fld.name + "."))
            return out

        for tn in ("weathernext_3_0_0_0p05deg", "weathernext_3_0_0_0p1deg"):
            t = client.get_table(f"weather-518407.weathernext_3.{tn}")
            cols = flat(t.schema)
            bq[tn] = {"table_type": t.table_type, "n_leaf_fields": len(cols),
                      "precip_fields": [c["name"] for c in cols if re.search(r"precip|_tp_|tp_1hr", c["name"])],
                      "all_forecast_fields": [c["name"] for c in cols if c["name"].startswith("forecast.")]}

        seen: dict[str, tuple] = {}
        for r in city_rows:
            if r["lat"] is not None and r["icao"]:
                seen.setdefault(r["icao"], (r["lat"], r["lon"]))
        or_clause = " OR ".join(f"ST_DWITHIN(geography, ST_GEOGPOINT({lo}, {la}), 4000)" for la, lo in seen.values())
        bq["n_distinct_station_points"] = len(seen)
        bq["station_points"] = sorted(seen)

        def dry(sql):
            j = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
            b = int(j.total_bytes_processed or 0)
            return {"dry_run_bytes": b, "dry_run_gb": round(b / 1e9, 3),
                    "dry_run_usd_at_6.25_per_tib": round(b / 2**40 * 6.25, 4),
                    "dry_run_usd_at_6.25_per_tb": round(b / 1e12 * 6.25, 4)}

        def ts_list(dates, hour):
            return ", ".join(
                "TIMESTAMP('" + dt.datetime.combine(d, dt.time(hour), tzinfo=UTC).strftime("%Y-%m-%d %H:00:00+00:00") + "')"
                for d in dates)

        def drange(a, b):
            out, d = [], a
            while d <= b:
                out.append(d)
                d += dt.timedelta(days=1)
            return out

        T01 = "`weather-518407.weathernext_3.weathernext_3_0_0_0p1deg`"
        T005 = "`weather-518407.weathernext_3.weathernext_3_0_0_0p05deg`"
        precip_cols = ", ".join("f." + c.split(".", 1)[1] for c in bq["weathernext_3_0_0_0p1deg"]["precip_fields"])
        windows = {
            "oct_dec_2026(2026-10-01..2026-12-21)": drange(dt.date(2026, 10, 1), dt.date(2026, 12, 21)),
            "kxrain_history(2026-07-15..2026-12-21)": drange(dt.date(2026, 7, 15), dt.date(2026, 12, 21)),
            "calendar_2026(2026-01-01..2026-12-21)": drange(dt.date(2026, 1, 1), dt.date(2026, 12, 21)),
        }
        dryruns = {}
        for wname, dates in windows.items():
            # d0 00Z: init = event date 00Z; d-1 17Z: init = day before event date 17Z
            for init_hour, label, hmin, hmax, shift in ((0, "d0_00Z", 0, 36, 0), (17, "d-1_17Z", 4, 44, 1)):
                inits = [d - dt.timedelta(days=shift) for d in dates]
                sql = f"""SELECT init_time, ST_X(geography) AS glon, ST_Y(geography) AS glat, f.hours, {precip_cols}
                FROM {T01}, UNNEST(forecast) AS f
                WHERE init_time IN ({ts_list(inits, init_hour)}) AND ({or_clause})
                  AND f.hours BETWEEN {hmin} AND {hmax}"""
                dryruns[f"0p1deg_{label}_{wname}"] = {"n_inits": len(inits), **dry(sql)}
        # mean-only variant (cheaper column set) for d0 00Z over KXRAIN history
        dates = windows["kxrain_history(2026-07-15..2026-12-21)"]
        sql = f"""SELECT init_time, ST_X(geography) AS glon, ST_Y(geography) AS glat, f.hours,
                  f.total_precipitation_1hr_mean, f.total_precipitation_1hr_p50, f.total_precipitation_1hr_p90
                FROM {T01}, UNNEST(forecast) AS f
                WHERE init_time IN ({ts_list(dates, 0)}) AND ({or_clause})
                  AND f.hours BETWEEN 0 AND 36"""
        dryruns["0p1deg_d0_00Z_kxrain_history_mean_p50_p90_only"] = {"n_inits": len(dates), **dry(sql)}

        # calibration: reproduce backfill batch b01_00Z shape on 0.05deg (12 dates x 5 stations) and compare to
        # the actual billed bytes recorded in data/wn3_24stn_d0_00z_meta.json (5,549,064,192)
        cal_dates = drange(dt.date(2026, 1, 2), dt.date(2026, 1, 13))
        or5 = " OR ".join(f"ST_DWITHIN(geography, ST_GEOGPOINT({WN3_24_COORDS[s][1]}, {WN3_24_COORDS[s][0]}), 4000)"
                          for s in ["KNYC", "KMIA", "KAUS", "KMDW", "KDEN"])
        sql = f"""SELECT init_time, ST_X(geography) AS glon, ST_Y(geography) AS glat, f.hours,
                  f.station_head_temperature_2m_mean, f.station_head_temperature_2m_p10, f.station_head_temperature_2m_p90
                  FROM {T005}, UNNEST(forecast) AS f WHERE init_time IN ({ts_list(cal_dates, 0)}) AND ({or5})
                  AND f.hours BETWEEN 5 AND 31"""
        dryruns["calibration_0p05deg_b01_00Z_shape"] = dry(sql)
        dryruns["calibration_actual_billed_bytes_from_backfill_meta"] = 5549064192
        cal = dryruns["calibration_0p05deg_b01_00Z_shape"]["dry_run_bytes"] / 5549064192
        dryruns["calibration_dry_over_actual_billed_ratio"] = round(cal, 1)
        est = {}
        for k, v in dryruns.items():
            if k.startswith("0p1deg_") and isinstance(v, dict):
                eb = v["dry_run_bytes"] / cal
                est[k] = {"est_actual_bytes_if_same_pruning_ratio": int(eb), "est_gb": round(eb / 1e9, 2),
                          "est_usd_at_6.25_per_tib": round(eb / 2**40 * 6.25, 3),
                          "est_usd_at_6.25_per_tb": round(eb / 1e12 * 6.25, 3)}
        bq["estimated_actual_cost_from_calibration"] = est
        bq["dry_runs"] = dryruns
    except Exception as e:  # noqa: BLE001
        bq["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    res["bigquery"] = bq
    res["api_calls"] = dict(CALLS)
    res["wall_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", OUT, "calls", dict(CALLS), "wall", res["wall_s"])


if __name__ == "__main__":
    main()
