#!/usr/bin/env python3
"""Build the KXRAIN research dataset (climate dates 2026-07-15..2026-12-18 ONLY).

- Lists settled KXRAIN markets from the public Kalshi API (live + historical tiers), drops the 5 scalar
  settlements and anything with climate_date > 2026-12-18 immediately after listing.
- Fetches hourly YES bid/ask candlesticks per market (cached under data/kxrain/candles/, paced <= 2.5 req/s,
  exponential backoff on 429/5xx) and snapshots the book at 06:00 and 10:00 local civil time.
- Flags early-closed markets (close_time before the anchor) and markets already pinned (>=95c / <=5c).
- Joins WeatherNext 3 precip aggregates from data/kxrain/wn3_precip_20260715_20261218.parquet.
Writes data/kxrain/kxrain_dataset.parquet and data/kxrain/kxrain_dataset_summary.json.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
D = REPO / "data" / "kxrain"
CACHE = D / "candles"
AUDIT = REPO / "data" / "audit_kxrain_history.json"
WN = D / "wn3_precip_20260715_20261218.parquet"
OUT = D / "kxrain_dataset.parquet"
SUMM = D / "kxrain_dataset_summary.json"
KBASE = "https://api.elections.kalshi.com/trade-api/v2"
UTC = dt.timezone.utc
START = dt.date(2026, 7, 15)
END = dt.date(2026, 12, 18)
MIN_INTERVAL = 0.42  # <= ~2.4 req/s
_last = [0.0]
CALLS = {"kalshi": 0, "http_429": 0, "errors": 0}


def kget(path: str, params: dict | None = None, retries: int = 7):
    q = ("?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})) if params else ""
    url = KBASE + path + q
    for i in range(retries):
        wait = MIN_INTERVAL - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        CALLS["kalshi"] += 1
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sports-research-readonly", "Accept": "application/json"})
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


def event_date(ev: str) -> dt.date:
    return dt.datetime.strptime(ev.split("-")[1], "%y%b%d").date()


def parse_ts(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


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


def city_map() -> dict[str, dict]:
    d = json.loads(AUDIT.read_text())
    return {c["city_code"]: {"icao": c["icao"], "tz": c["tz"], "lat": c["lat"], "lon": c["lon"]} for c in d["cities"]}


def list_markets() -> pd.DataFrame:
    cache = D / "kxrain_markets_le_20261218.json"
    if cache.exists():
        return pd.DataFrame(json.loads(cache.read_text()))
    live = paged("/markets", {"series_ticker": "KXRAIN"})
    hist = paged("/historical/markets", {"series_ticker": "KXRAIN"})
    tier = {}
    by = {}
    for m in hist:
        by[m["ticker"]] = m
        tier[m["ticker"]] = "historical"
    for m in live:
        by[m["ticker"]] = m
        tier[m["ticker"]] = "live"
    rows = []
    for tk, m in by.items():
        cd = event_date(m["event_ticker"])
        if cd < START or cd > END:
            continue  # strict dev cap: never keep holdout dates
        rows.append({k: m.get(k) for k in ("ticker", "event_ticker", "status", "result", "open_time", "close_time",
                                           "settlement_ts", "expiration_value", "settlement_value_dollars",
                                           "volume_fp", "rules_primary")} | {"tier": tier[tk], "climate_date": cd.isoformat()})
    cache.write_text(json.dumps(rows))
    return pd.DataFrame(rows)


def candles(tk: str, tier: str, s: int, e: int) -> list[dict] | None:
    cf = CACHE / f"{tk}.json"
    if cf.exists():
        return json.loads(cf.read_text())
    paths = ([f"/historical/markets/{tk}/candlesticks", f"/series/KXRAIN/markets/{tk}/candlesticks"] if tier == "historical"
             else [f"/series/KXRAIN/markets/{tk}/candlesticks", f"/historical/markets/{tk}/candlesticks"])
    for p in paths:
        r = kget(p, {"start_ts": s, "end_ts": e, "period_interval": 60})
        if isinstance(r, dict) and "_error" not in r and r.get("candlesticks"):
            cs = r["candlesticks"]
            cf.write_text(json.dumps(cs))
            return cs
    return None


def qclose(c: dict, side: str):
    v = c.get(side) or {}
    return fnum(v.get("close_dollars", v.get("close")))


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    cm = city_map()
    mk = list_markets()
    mk["climate_date"] = pd.to_datetime(mk["climate_date"]).dt.date
    assert mk["climate_date"].max() <= END
    n_listed = len(mk)
    mk = mk[mk["status"].isin(["finalized", "settled"])].copy()
    n_scalar = int((mk["result"] == "scalar").sum())
    mk = mk[mk["result"].isin(["yes", "no"])].copy()
    mk["city_code"] = mk["ticker"].str.split("-").str[-1]
    mk["station_id"] = mk["city_code"].map(lambda c: cm[c]["icao"])
    mk["tz"] = mk["city_code"].map(lambda c: cm[c]["tz"])
    mk["rule_station"] = mk["rules_primary"].str.extract(r"precipitation at (\S+) in ")[0]
    mk["y"] = (mk["result"] == "yes").astype(int)
    print(f"listed<=cap {n_listed}; settled binary {len(mk)}; scalar excluded {n_scalar}", flush=True)

    recs = []
    t0 = time.time()
    for i, m in enumerate(mk.itertuples(index=False), 1):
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
            # last trade price in the candle (may be stale)
            last = fnum((c.get("price") or {}).get("close_dollars")) if c else None
            # volume in the hour ending at anchor and cumulative volume before anchor
            hv = fnum(c.get("volume_fp", c.get("volume"))) if c else None
            cumv = sum((fnum(x.get("volume_fp", x.get("volume"))) or 0.0) for t, x in by_end.items() if t <= a_ts)
            recs.append({
                "ticker": m.ticker, "climate_date": m.climate_date, "city_code": m.city_code, "station_id": m.station_id,
                "tz": m.tz, "rule_station": m.rule_station, "tier": m.tier, "local_hour": hr, "y": m.y,
                "anchor_utc": anchor.astimezone(UTC), "open_utc": op, "close_utc": cl,
                "expiration_value": m.expiration_value, "volume_total": fnum(m.volume_fp),
                "closed_before_anchor": cl <= anchor, "opened_after_anchor": op >= anchor,
                "has_candles": cs is not None, "yes_bid": bid, "yes_ask": ask, "last_trade": last,
                "hour_volume": hv, "cum_volume_to_anchor": cumv,
            })
        if i % 250 == 0:
            print(f"  {i}/{len(mk)} markets, calls={CALLS}, {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(recs)
    df["two_sided"] = df["yes_bid"].notna() & df["yes_ask"].notna() & (df["yes_ask"] > 0) & (df["yes_ask"] < 1)
    df["spread"] = df["yes_ask"] - df["yes_bid"]
    df["mid"] = (df["yes_ask"] + df["yes_bid"]) / 2
    df["tradable"] = (~df["closed_before_anchor"]) & (~df["opened_after_anchor"]) & df["two_sided"]
    df["pinned_hi"] = df["mid"] >= 0.95
    df["pinned_lo"] = df["mid"] <= 0.05
    df["contested_20_80"] = df["tradable"] & (df["mid"] >= 0.20) & (df["mid"] <= 0.80)
    df["band_10_90"] = df["tradable"] & (df["mid"] >= 0.10) & (df["mid"] <= 0.90)
    df["band_05_95"] = df["tradable"] & (df["mid"] > 0.05) & (df["mid"] < 0.95)

    wn = pd.read_parquet(WN)
    wn["climate_date"] = pd.to_datetime(wn["climate_date"]).dt.date
    df = df.merge(wn, on=["climate_date", "station_id"], how="left")
    df.to_parquet(OUT, index=False)

    summ = {"listed_markets_le_cap": int(n_listed), "settled_binary_markets": int(len(mk)),
            "scalar_excluded": n_scalar, "rows": int(len(df)), "api_calls": CALLS,
            "date_range": [str(df.climate_date.min()), str(df.climate_date.max())],
            "stations": int(df.station_id.nunique()), "wn_missing_rows": int(df["d0_day_mean_in"].isna().sum())}
    for hr in (6, 10):
        g = df[df.local_hour == hr]
        summ[f"h{hr:02d}"] = {
            "rows": int(len(g)), "closed_before_anchor": int(g.closed_before_anchor.sum()),
            "no_two_sided_quote": int((~g.two_sided).sum()), "tradable": int(g.tradable.sum()),
            "tradable_pinned_ge95": int((g.tradable & g.pinned_hi).sum()),
            "tradable_pinned_le05": int((g.tradable & g.pinned_lo).sum()),
            "contested_20_80": int(g.contested_20_80.sum()), "band_10_90": int(g.band_10_90.sum()),
            "band_05_95": int(g.band_05_95.sum()),
            "yes_rate_all": round(float(g.y.mean()), 4),
            "yes_rate_contested": round(float(g[g.contested_20_80].y.mean()), 4) if g.contested_20_80.any() else None,
            "median_spread_c_contested": round(float(g[g.contested_20_80].spread.median() * 100), 2) if g.contested_20_80.any() else None,
        }
    SUMM.write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()

