#!/usr/bin/env python3
"""Clustered WeatherNext 3 0.05deg d-1 (17Z) backfill for the 24 KXHIGH stations.

Uses ONLY literal OR of ST_DWITHIN(geography, ST_GEOGPOINT(lon, lat), 4000) predicates
(ZERO JOINs) and queries only the active stations present in each month of the unified dataset.
Hard-stops if cumulative total_bytes_billed exceeds HARD_STOP_BYTES (750 GB).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from google.cloud import bigquery

PT_ROOT = Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146")
OOS17_DIR = Path("/Users/tofuinparis/.t3/worktrees/sports/spatial-oos-17-cities-8a784f356ea3f0ee/data/spatial_oos17")
REPO_ROOT = Path("/Users/tofuinparis/Projects/sports")
OUT_PARQUET = REPO_ROOT / "data" / "wn3_24stn_d1.parquet"
OUT_META = REPO_ROOT / "data" / "wn3_24stn_d1_meta.json"

sys.path.insert(0, str(PT_ROOT / "src"))
from sports.v11.stations import (
    STATION_DESCRIPTORS,
    STATION_DESCRIPTORS_SPATIAL_OOS,
    STATION_DESCRIPTORS_SPATIAL_OOS17,
)

ALL_STNS = {}
for _d in (STATION_DESCRIPTORS, STATION_DESCRIPTORS_SPATIAL_OOS, STATION_DESCRIPTORS_SPATIAL_OOS17):
    ALL_STNS.update(_d)

# NWS CLI climate days are defined on Local Standard Time (LST) year-round:
LST_OFFSET_H = {
    # Eastern (UTC-5)
    "KATL": -5, "KBOS": -5, "KDCA": -5, "KEWR": -5, "KMIA": -5,
    "KNYC": -5, "KPHL": -5, "KSDF": -5, "KTTN": -5,
    # Central (UTC-6)
    "KAUS": -6, "KDFW": -6, "KHOU": -6, "KMDW": -6, "KMSP": -6,
    "KMSY": -6, "KOKC": -6, "KSAT": -6,
    # Mountain (UTC-7)
    "KDEN": -7, "KPHX": -7,
    # Pacific (UTC-8)
    "KLAS": -8, "KLAX": -8, "KSAN": -8, "KSEA": -8, "KSFO": -8,
}

assert set(LST_OFFSET_H.keys()) == set(ALL_STNS.keys()), "LST offset mismatch!"

CREDS = os.path.expanduser("~/.gcp/weathernext_readonly.json")
PROJECT = "weather-518407"
TABLE = "weather-518407.weathernext_3.weathernext_3_0_0_0p05deg"
HARD_STOP_BYTES = 750_000_000_000  # 750 GB hard cap
LAG_FLOOR_HOURS = 8.5


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def k_to_f(k: np.ndarray) -> np.ndarray:
    return (k - 273.15) * 9.0 / 5.0 + 32.0


def load_active_station_dates(start_date: dt.date, end_date: dt.date) -> dict[dt.date, list[str]]:
    stores = [
        PT_ROOT / "data/placetime/dev5/frame.parquet",
        PT_ROOT / "data/placetime/p13/frame.parquet",
        PT_ROOT / "data/placetime/phllax/frame.parquet",
        OOS17_DIR / "frame_oos17.parquet",
    ]
    dfs = [pd.read_parquet(p, columns=["station_id", "climate_date"]) for p in stores]
    F = pd.concat(dfs, ignore_index=True)
    F["climate_date"] = pd.to_datetime(F["climate_date"]).dt.date
    F = F[(F["climate_date"] >= start_date) & (F["climate_date"] <= end_date)].drop_duplicates()
    by_date: dict[dt.date, list[str]] = {}
    for d, g in F.groupby("climate_date"):
        by_date[d] = sorted(g["station_id"].unique().tolist())
    return by_date


def group_batches(by_date: dict[dt.date, list[str]], max_days: int = 20) -> list[tuple[list[dt.date], list[str]]]:
    """Group consecutive dates sharing the same station set into batches of <= max_days."""
    dates = sorted(by_date.keys())
    batches = []
    cur_dates: list[dt.date] = []
    cur_stns: tuple[str, ...] | None = None
    for d in dates:
        stns = tuple(by_date[d])
        if cur_stns is not None and (stns != cur_stns or len(cur_dates) >= max_days):
            batches.append((cur_dates, list(cur_stns)))
            cur_dates = []
        cur_dates.append(d)
        cur_stns = stns
    if cur_dates and cur_stns is not None:
        batches.append((cur_dates, list(cur_stns)))
    return batches


def process_batch_rows(rows: list, init_to_cdate: dict[dt.datetime, dt.date], stns: list[str]) -> list[dict]:
    if not rows:
        return []
    df = pd.DataFrame(rows)
    out = []
    for init_ts, g_init in df.groupby("init_time"):
        cdate = init_to_cdate[init_ts]
        # Unique grid cells in this partition
        cells = g_init[["glat", "glon"]].drop_duplicates().to_records(index=False)
        for stn in stns:
            slat, slon = float(ALL_STNS[stn]["lat"]), float(ALL_STNS[stn]["lon"])
            best_cell = None
            best_dist = 1e9
            for glat, glon in cells:
                dist = haversine_km(slat, slon, float(glat), float(glon))
                if dist < best_dist:
                    best_dist = dist
                    best_cell = (glat, glon)
            if best_cell is None or best_dist > 6.0:
                continue
            sub = g_init[(g_init["glat"] == best_cell[0]) & (g_init["glon"] == best_cell[1])].copy()
            # Filter to exact LST climate_date 00:00..23:59
            lst_off = LST_OFFSET_H[stn]
            valid_utc = init_ts + pd.to_timedelta(sub["hours"].astype(int), unit="h")
            valid_lst = valid_utc + pd.to_timedelta(lst_off, unit="h")
            sub["lst_date"] = valid_lst.dt.date
            sub["lst_hour"] = valid_lst.dt.hour
            day_sub = sub[sub["lst_date"] == cdate]
            if len(day_sub) < 18:
                continue
            t_mean_f = k_to_f(day_sub["t_mean"].to_numpy(dtype="float64"))
            t_p10_f = k_to_f(day_sub["t_p10"].to_numpy(dtype="float64"))
            t_p90_f = k_to_f(day_sub["t_p90"].to_numpy(dtype="float64"))
            lst_h = day_sub["lst_hour"].to_numpy(dtype="int64")

            pk_idx = int(np.argmax(t_mean_f))
            tmax_mean = float(t_mean_f[pk_idx])
            tmax_p10 = float(np.max(t_p10_f))
            tmax_p90 = float(np.max(t_p90_f))
            tmin_mean = float(np.min(t_mean_f))
            out.append({
                "station_id": stn,
                "climate_date": cdate,
                "wn3_init_time_utc": init_ts,
                "wn3_available_utc": init_ts + dt.timedelta(hours=LAG_FLOOR_HOURS),
                "wn3_grid_dist_km": round(best_dist, 3),
                "wn3_n_hours": int(len(day_sub)),
                "wn3_tmax_mean_f": tmax_mean,
                "wn3_tmax_p10_f": tmax_p10,
                "wn3_tmax_p90_f": tmax_p90,
                "wn3_tmax_spread_f": tmax_p90 - tmax_p10,
                "wn3_tmax_upper_skew_f": tmax_p90 - tmax_mean,
                "wn3_tmax_lower_skew_f": tmax_mean - tmax_p10,
                "wn3_t_peak_spread_f": float(t_p90_f[pk_idx] - t_p10_f[pk_idx]),
                "wn3_tmin_mean_f": tmin_mean,
                "wn3_dtr_f": tmax_mean - tmin_mean,
                "wn3_peak_hour_lst": int(lst_h[pk_idx]),
            })
    return out


def run_batches(client: bigquery.Client, batches: list[tuple[list[dt.date], list[str]]], init_hour: int, cum_billed: int, all_records: list[dict], job_log: list[dict]) -> int:
    BT = chr(96)
    QT = f"{BT}{TABLE}{BT}"
    for idx, (dates, stns) in enumerate(batches, 1):
        if cum_billed >= HARD_STOP_BYTES:
            print(f"HARD STOP reached: cum_billed={cum_billed/1e9:.2f} GB >= {HARD_STOP_BYTES/1e9:.0f} GB", flush=True)
            break
        init_to_cdate = {}
        ts_literals = []
        for d in dates:
            init_dt = dt.datetime.combine(d - dt.timedelta(days=1), dt.time(init_hour, 0), tzinfo=dt.timezone.utc)
            init_to_cdate[init_dt] = d
            ts_literals.append(f"TIMESTAMP('{init_dt.strftime('%Y-%m-%d %H:00:00+00:00')}')")
        or_clause = " OR ".join(
            f"ST_DWITHIN(geography, ST_GEOGPOINT({ALL_STNS[s]['lon']}, {ALL_STNS[s]['lat']}), 4000)"
            for s in stns
        )
        # Compute hours range for init_hour to cover UTC-5..UTC-8 00:00..23:00 LST on D
        # For 17Z: D 05Z = +12h, D+1 07Z = +38h -> hours 11..40
        # For 15Z: D 05Z = +14h, D+1 07Z = +40h -> hours 13..42
        h_min = 24 - init_hour + 4
        h_max = 24 - init_hour + 33
        sql = f"""
        SELECT
          init_time,
          ST_X(geography) AS glon,
          ST_Y(geography) AS glat,
          f.hours,
          f.station_head_temperature_2m_mean AS t_mean,
          f.station_head_temperature_2m_p10 AS t_p10,
          f.station_head_temperature_2m_p90 AS t_p90
        FROM {QT}, UNNEST(forecast) AS f
        WHERE init_time IN ({", ".join(ts_literals)})
          AND ({or_clause})
          AND f.hours BETWEEN {h_min} AND {h_max}
        """
        j_dry = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
        dry_est = int(j_dry.total_bytes_processed or 0)
        t0 = time.time()
        cfg = bigquery.QueryJobConfig(
            use_query_cache=False,
            maximum_bytes_billed=int(dry_est * 1.1) + 100_000_000,
        )
        job = client.query(sql, job_config=cfg)
        rows = [dict(r) for r in job.result()]
        billed = int(job.total_bytes_billed or 0)
        cum_billed += billed
        recs = process_batch_rows(rows, init_to_cdate, stns)
        all_records.extend(recs)
        job_log.append({
            "batch": idx,
            "init_hour": init_hour,
            "date_start": dates[0].isoformat(),
            "date_end": dates[-1].isoformat(),
            "n_dates": len(dates),
            "n_stns": len(stns),
            "rows_raw": len(rows),
            "station_days_out": len(recs),
            "bytes_billed": billed,
            "cum_bytes_billed": cum_billed,
            "elapsed_s": round(time.time() - t0, 1),
        })
        print(
            f"[batch {idx:02d}/{len(batches):02d} {init_hour:02d}Z] {dates[0]}..{dates[-1]} "
            f"({len(dates):2d}d x {len(stns):2d}stn) -> {len(recs):4d} sd | "
            f"billed={billed/1e9:5.2f} GB | cum={cum_billed/1e9:6.2f} GB (USD {cum_billed/1e12*6.25:.2f}) | {time.time()-t0:.1f}s",
            flush=True,
        )
    return cum_billed


def main() -> None:
    client = bigquery.Client.from_service_account_json(CREDS, project=PROJECT)
    all_records: list[dict] = []
    job_log: list[dict] = []
    cum_billed = 0

    # Phase 1: Full 2026 (2026-01-01 .. 2026-12-18) using 17Z interim init (48h)
    by_date_2026 = load_active_station_dates(dt.date(2026, 1, 1), dt.date(2026, 12, 18))
    batches_2026 = group_batches(by_date_2026, max_days=20)
    print(f"=== PHASE 1: 2026 BACKFILL ({len(by_date_2026)} dates, {len(batches_2026)} batches, 17Z) ===", flush=True)
    cum_billed = run_batches(client, batches_2026, init_hour=17, cum_billed=cum_billed, all_records=all_records, job_log=job_log)

    # Check if any 2026 dates had missing 17Z partitions -> fallback to 18Z
    got_2026 = set((r["station_id"], r["climate_date"]) for r in all_records)
    missing_by_date: dict[dt.date, list[str]] = {}
    for d, stns in by_date_2026.items():
        miss = [s for s in stns if (s, d) not in got_2026]
        if miss:
            missing_by_date[d] = miss
    if missing_by_date and cum_billed < HARD_STOP_BYTES - 20_000_000_000:
        print(f"=== PHASE 1b: FALLBACK 18Z FOR {len(missing_by_date)} MISSING 2026 DATES ===", flush=True)
        fb_batches = group_batches(missing_by_date, max_days=20)
        cum_billed = run_batches(client, fb_batches, init_hour=18, cum_billed=cum_billed, all_records=all_records, job_log=job_log)

    # Phase 2: If cum_billed <= 600 GB, also backfill 2025 dev5 (5 stations only, ~110 GB) using 15Z interim init
    if cum_billed <= 600_000_000_000:
        by_date_2025 = load_active_station_dates(dt.date(2025, 5, 16), dt.date(2025, 12, 31))
        batches_2025 = group_batches(by_date_2025, max_days=30)
        print(f"=== PHASE 2: 2025 dev5 BACKFILL ({len(by_date_2025)} dates, {len(batches_2025)} batches, 15Z) ===", flush=True)
        cum_billed = run_batches(client, batches_2025, init_hour=15, cum_billed=cum_billed, all_records=all_records, job_log=job_log)
    else:
        print(f"Skipping 2025 dev5 backfill to stay safely under 750 GB cap (cum_billed={cum_billed/1e9:.2f} GB)", flush=True)

    df_out = pd.DataFrame(all_records)
    if not df_out.empty:
        df_out = df_out.drop_duplicates(subset=["station_id", "climate_date"], keep="first")
        df_out = df_out.sort_values(["climate_date", "station_id"]).reset_index(drop=True)
        df_out.to_parquet(OUT_PARQUET, index=False)

    meta = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_station_days": len(df_out),
        "n_stations": int(df_out["station_id"].nunique()) if not df_out.empty else 0,
        "date_min": str(df_out["climate_date"].min()) if not df_out.empty else None,
        "date_max": str(df_out["climate_date"].max()) if not df_out.empty else None,
        "total_bytes_billed": cum_billed,
        "total_gb_billed": round(cum_billed / 1e9, 3),
        "est_usd_cost": round(cum_billed / 1e12 * 6.25, 4),
        "lag_floor_hours": LAG_FLOOR_HOURS,
        "jobs": job_log,
    }
    OUT_META.write_text(json.dumps(meta, indent=2))
    print(f"\nSAVED {OUT_PARQUET}: {len(df_out):,} station-days ({meta['date_min']}..{meta['date_max']}) | total_billed={meta['total_gb_billed']:.2f} GB (USD {meta['est_usd_cost']:.2f})", flush=True)


if __name__ == "__main__":
    main()

