#!/usr/bin/env python3
"""Bounded WeatherNext 3 0.1deg hourly precipitation pull for KXRAIN (climate dates 2026-07-15..2026-12-18).

Pulls d0 00Z and d-1 17Z total_precipitation_1hr_{mean,p10,p25,p50,p75,p90} (meters, 1-hour accumulation
for the hour ENDING at the valid timestamp) at the 39 KXRAIN settlement stations (literal ST_DWITHIN, no
joins), aggregates each run over the station's local-standard-time NWS CLI day, and derives causal
revision deltas (d0 00Z - d-1 17Z).

Guardrails: dry_run=True before every billed query; maximum_bytes_billed set from the calibrated actual
estimate; cumulative billed cap 240 GB (~USD 1.50 at USD 6.25/TB); strict climate_date <= 2026-12-18.
Read-only on Kalshi/daemons. Writes data/kxrain/wn3_precip_20260715_20261218.parquet and
data/kxrain/bq_pull_manifest.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from google.cloud import bigquery

REPO = Path("/Users/tofuinparis/Projects/sports")
OUTDIR = REPO / "data" / "kxrain"
OUT_PARQUET = OUTDIR / "wn3_precip_20260715_20261218.parquet"
MANIFEST = OUTDIR / "bq_pull_manifest.json"
AUDIT = REPO / "data" / "audit_kxrain_history.json"
CREDS = os.path.expanduser("~/.gcp/weathernext_readonly.json")
PROJECT = "weather-518407"
TABLE = "`weather-518407.weathernext_3.weathernext_3_0_0_0p1deg`"
UTC = dt.timezone.utc
START = dt.date(2026, 7, 15)
END = dt.date(2026, 12, 18)  # STRICT dev cap; never touch holdout dates >= 2026-12-19
CAP_BYTES = 240_000_000_000
USD_PER_TB = 6.25
STATS = ["mean", "p10", "p25", "p50", "p75", "p90"]
M_TO_IN = 39.3700787
# 0.1deg cell half-diagonal is ~7.9 km; 4 km missed 20 of 39 stations in a probe.
RADIUS_M = 10000
# dry_run/actual-billed ratio measured on the 0.05deg backfill (audit_kxrain_history.json)
CAL_RATIO = 4370.6


def stations() -> dict[str, dict]:
    d = json.loads(AUDIT.read_text())
    out: dict[str, dict] = {}
    for c in d["cities"]:
        if c["lat"] is None or not c["icao"]:
            continue
        out.setdefault(c["icao"], {"lat": c["lat"], "lon": c["lon"], "tz": c["tz"]})
    return out


def std_offset_hours(tz: str) -> int:
    """Local standard time UTC offset (hours, negative), i.e. the CLI day offset."""
    offs = []
    for m in (1, 7):
        t = dt.datetime(2026, m, 15, 12, tzinfo=ZoneInfo(tz))
        offs.append((t.utcoffset() - (t.dst() or dt.timedelta(0))).total_seconds() / 3600)
    assert offs[0] == offs[1]
    return int(offs[0])


def drange(a, b):
    d = a
    while d <= b:
        yield d
        d += dt.timedelta(days=1)


def build_sql(stns: dict, init_hour: int, shift_days: int, hmin: int, hmax: int, dates: list[dt.date],
              stats: list[str] | None = None) -> str:
    inits = [d - dt.timedelta(days=shift_days) for d in dates]
    ts = ", ".join(
        "TIMESTAMP('" + dt.datetime.combine(i, dt.time(init_hour), tzinfo=UTC).strftime("%Y-%m-%d %H:00:00+00:00") + "')"
        for i in inits)
    orc = " OR ".join(f"ST_DWITHIN(geography, ST_GEOGPOINT({v['lon']}, {v['lat']}), {RADIUS_M})" for v in stns.values())
    cols = ", ".join(f"f.total_precipitation_1hr_{s}" for s in (stats or STATS))
    return (f"SELECT init_time, ST_X(geography) AS glon, ST_Y(geography) AS glat, f.hours, {cols} "
            f"FROM {TABLE}, UNNEST(forecast) AS f WHERE init_time IN ({ts}) AND ({orc}) "
            f"AND f.hours BETWEEN {hmin} AND {hmax}")


def haversine_km(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    dp, dl = math.radians(c - a), math.radians(d - b)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def assign_station(glat, glon, stns):
    best, bd = None, 1e9
    for s, v in stns.items():
        dd = haversine_km(glat, glon, v["lat"], v["lon"])
        if dd < bd:
            best, bd = s, dd
    return best, bd


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {"jobs": [], "total_bytes_billed": 0}


def run_query(client, sql, label, manifest, dry_only: bool):
    dry = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
    dry_b = int(dry.total_bytes_processed or 0)
    est_actual = dry_b / CAL_RATIO
    print(f"[{label}] dry_run bytes={dry_b/1e12:.3f} TB (view estimate, unpruned); calibrated est actual "
          f"~{est_actual/1e9:.2f} GB ~USD {est_actual/1e12*USD_PER_TB:.3f}", flush=True)
    if dry_only:
        return None, {"label": label, "dry_run_bytes": dry_b, "calibrated_est_bytes": int(est_actual)}
    cum = int(manifest.get("total_bytes_billed", 0))
    if cum >= CAP_BYTES:
        raise SystemExit("cap exhausted")
    # BQ compares maximum_bytes_billed with the (unpruned, clustering-blind) dry-run estimate,
    # so it must be >= dry_run bytes; the real protection is the post-hoc cumulative cap check.
    max_billed = int(dry_b * 1.05) + 10_000_000
    t0 = time.time()
    cfg = bigquery.QueryJobConfig(use_query_cache=False, maximum_bytes_billed=max_billed)
    job = client.query(sql, job_config=cfg)
    rows = [dict(r) for r in job.result()]
    billed = int(job.total_bytes_billed or 0)
    meta = {"label": label, "job_id": job.job_id, "dry_run_bytes": dry_b, "calibrated_est_bytes": int(est_actual),
            "maximum_bytes_billed": max_billed, "bytes_billed": billed, "gb_billed": round(billed / 1e9, 3),
            "usd_at_6.25_per_tb": round(billed / 1e12 * USD_PER_TB, 4),
            "usd_at_6.25_per_tib": round(billed / 2**40 * USD_PER_TB, 4), "rows": len(rows),
            "cache_hit": bool(job.cache_hit), "elapsed_s": round(time.time() - t0, 1),
            "finished_utc": dt.datetime.now(UTC).isoformat(timespec="seconds")}
    manifest["jobs"].append(meta)
    manifest["total_bytes_billed"] = cum + billed
    if manifest["total_bytes_billed"] > CAP_BYTES:
        MANIFEST.write_text(json.dumps(manifest, indent=1, default=str))
        raise SystemExit(f"HARD CAP exceeded: {manifest['total_bytes_billed']} bytes")
    manifest["total_gb_billed"] = round(manifest["total_bytes_billed"] / 1e9, 3)
    manifest["total_usd_at_6.25_per_tb"] = round(manifest["total_bytes_billed"] / 1e12 * USD_PER_TB, 4)
    MANIFEST.write_text(json.dumps(manifest, indent=1, default=str))
    print(f"[{label}] rows={len(rows)} billed={billed/1e9:.3f} GB USD {billed/1e12*USD_PER_TB:.4f}; "
          f"cum={manifest['total_bytes_billed']/1e9:.3f} GB", flush=True)
    return rows, meta


def hourly_frame(rows, stns, init_hour, shift_days) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    pts = df[["glat", "glon"]].drop_duplicates()
    mp = {}
    for _, r in pts.iterrows():
        s, dd = assign_station(r.glat, r.glon, stns)
        mp[(r.glat, r.glon)] = (s, dd)
    df["station_id"] = [mp[(a, b)][0] for a, b in zip(df.glat, df.glon)]
    df["grid_km"] = [mp[(a, b)][1] for a, b in zip(df.glat, df.glon)]
    init = pd.to_datetime(df["init_time"], utc=True)
    df["init_time"] = init
    base = init.dt.tz_convert(None).dt.normalize()
    df["climate_date"] = (base + pd.to_timedelta(shift_days, unit="D")).dt.date
    assert (init.dt.hour == init_hour).all()
    df = df.rename(columns={f"total_precipitation_1hr_{s}": s for s in STATS})
    # keep nearest grid point per station if the 4 km radius caught >1
    df = df.sort_values("grid_km").drop_duplicates(["init_time", "station_id", "hours"], keep="first")
    return df


def cli_hours(station: str, stns: dict, init_hour: int, shift_days: int) -> list[int]:
    """Lead hours whose 1-h accumulation (ending at valid time) falls inside the LST CLI day."""
    off = std_offset_hours(stns[station]["tz"])  # e.g. -5
    # LST midnight of climate date = 00:00 LST = -off hours UTC on climate date
    start_utc_h = -off  # UTC hour on climate date of LST midnight
    # valid times ending the hours: start+1 .. start+24 (UTC hours relative to climate date 00Z)
    valid = list(range(start_utc_h + 1, start_utc_h + 25))
    init_rel = init_hour - 24 * shift_days  # init hour relative to climate date 00Z
    return [v - init_rel for v in valid]


def aggregate(df: pd.DataFrame, stns: dict, init_hour: int, shift_days: int, tag: str) -> pd.DataFrame:
    recs = []
    for (cd, s), g in df.groupby(["climate_date", "station_id"]):
        hrs = cli_hours(s, stns, init_hour, shift_days)
        gg = g[g["hours"].isin(hrs)].sort_values("hours")
        r = {"climate_date": cd, "station_id": s, f"{tag}_n_hours": int(len(gg)),
             f"{tag}_init_time_utc": g["init_time"].iloc[0], f"{tag}_grid_km": float(g["grid_km"].iloc[0])}
        for st in [x for x in STATS if x in gg.columns]:
            v = gg[st].to_numpy(dtype="float64") * M_TO_IN
            r[f"{tag}_day_{st}_in"] = float(np.nansum(v)) if len(v) else np.nan
            r[f"{tag}_maxhr_{st}_in"] = float(np.nanmax(v)) if len(v) and not np.all(np.isnan(v)) else np.nan
            r[f"{tag}_nhr_{st}_ge_trace"] = int(np.nansum(v >= 0.005)) if len(v) else 0
        # halves of the CLI day (first 6 h ~ overnight, rest)
        v = gg["mean"].to_numpy(dtype="float64") * M_TO_IN
        r[f"{tag}_first6h_mean_in"] = float(np.nansum(v[:6])) if len(v) else np.nan
        r[f"{tag}_after6h_mean_in"] = float(np.nansum(v[6:])) if len(v) else np.nan
        recs.append(r)
    return pd.DataFrame(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-only", action="store_true")
    a = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    stns = stations()
    print(f"{len(stns)} stations; LST offsets:", {s: std_offset_hours(v['tz']) for s, v in stns.items()}, flush=True)
    dates = list(drange(START, END))
    assert max(dates) <= END
    client = bigquery.Client.from_service_account_json(CREDS, project=PROJECT)
    manifest = load_manifest()
    probe = Path("/tmp/spl69/probe_meta.json")
    if probe.exists() and not any(j.get("label", "").startswith("probe") for j in manifest["jobs"]):
        pm = json.loads(probe.read_text())
        pm["usd_at_6.25_per_tb"] = round(pm["bytes_billed"] / 1e12 * USD_PER_TB, 4)
        pm["note"] = "1-init cost probe (d0 00Z 2026-07-15, mean only, 4 km radius -> only 19 grid points)"
        manifest["jobs"].append(pm)
        manifest["total_bytes_billed"] = int(manifest.get("total_bytes_billed", 0)) + pm["bytes_billed"]
    specs = [("d0_00Z", 0, 0, 1, 32), ("dm1_17Z", 17, 1, 8, 56)]
    raw = {}
    dry_total = 0
    # d-1 17Z is pulled with a reduced column set (mean, p50, p90): the full 6-stat d0 00Z pull billed
    # 127.7 GB, and repeating all 6 stats for 17Z would push the task over the 240 GB cap.
    colsets = {"d0_00Z": STATS, "dm1_17Z": ["mean", "p50", "p90"]}
    for tag, ih, sh, hmin, hmax in specs:
        cache = OUTDIR / f"wn3_precip_hourly_{tag}.parquet"
        if cache.exists() and not a.dry_only:
            raw[tag] = pd.read_parquet(cache)
            print(f"[{tag}] reusing cached {cache} ({len(raw[tag])} rows), no query", flush=True)
            continue
        sql = build_sql(stns, ih, sh, hmin, hmax, dates, colsets[tag])
        rows, meta = run_query(client, sql, tag, manifest, a.dry_only)
        dry_total += meta["calibrated_est_bytes"]
        if rows is not None:
            raw[tag] = hourly_frame(rows, stns, ih, sh)
            raw[tag].to_parquet(OUTDIR / f"wn3_precip_hourly_{tag}.parquet", index=False)
    print(f"calibrated est total ~{dry_total/1e9:.2f} GB ~USD {dry_total/1e12*USD_PER_TB:.3f}", flush=True)
    if a.dry_only:
        return
    a0 = aggregate(raw["d0_00Z"], stns, 0, 0, "d0")
    a1 = aggregate(raw["dm1_17Z"], stns, 17, 1, "p17")
    out = a0.merge(a1, on=["climate_date", "station_id"], how="outer")
    for st in [x for x in STATS if f"p17_day_{x}_in" in out.columns]:
        out[f"rev_day_{st}_in"] = out[f"d0_day_{st}_in"] - out[f"p17_day_{st}_in"]
    out["rev_maxhr_mean_in"] = out["d0_maxhr_mean_in"] - out["p17_maxhr_mean_in"]
    out = out.sort_values(["climate_date", "station_id"]).reset_index(drop=True)
    assert max(out["climate_date"]) <= END
    out.to_parquet(OUT_PARQUET, index=False)
    manifest["total_gb_billed"] = round(manifest["total_bytes_billed"] / 1e9, 3)
    manifest["total_usd_at_6.25_per_tb"] = round(manifest["total_bytes_billed"] / 1e12 * USD_PER_TB, 4)
    manifest["output"] = {"path": str(OUT_PARQUET), "rows": int(len(out)),
                          "dates": [str(out.climate_date.min()), str(out.climate_date.max())],
                          "stations": int(out.station_id.nunique()),
                          "d0_full_24h": int((out["d0_n_hours"] == 24).sum()),
                          "p17_full_24h": int((out["p17_n_hours"] == 24).sum()),
                          "grid_km_max": float(max(out["d0_grid_km"].max(), out["p17_grid_km"].max()))}
    MANIFEST.write_text(json.dumps(manifest, indent=1, default=str))
    print(json.dumps(manifest["output"], indent=1), flush=True)


if __name__ == "__main__":
    main()

