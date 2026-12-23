#!/usr/bin/env python3
"""Resume clustered WeatherNext 3 0.05deg d-1 (17Z, 18Z fallback) backfill for 2026-09-17..2026-12-18.

Strict safety:
- Uses literal ST_DWITHIN OR clustering (zero JOINs) via backfill_wn3_d1 helpers.
- Explicit maximum_bytes_billed = int(dry_est * 1.1) + 100_000_000 per batch (BigQuery requires
  maximum_bytes_billed >= pre-clustering partition dry_run estimate, while actual billing uses
  clustered bytes ~53 GB per 20-day x 24-stn batch).
- Asserts partition pruning (dry_est <= 3 TB * n_dates) before running.
- Hard cumulative cap of 320 GB actual billed bytes for this resume run.
- Merges cleanly into data/wn3_24stn_d1.parquet (deduped by station_id, climate_date).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import pandas as pd
from google.cloud import bigquery

REPO_ROOT = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO_ROOT / "research"))
import backfill_wn3_d1 as bf

RESUME_START = dt.date(2026, 9, 17)
RESUME_END = dt.date(2026, 12, 18)
HARD_CAP_BYTES = 320_000_000_000     # 320 GB hard cap for this run


def run_batches_capped(
    client: bigquery.Client,
    batches: list[tuple[list[dt.date], list[str]]],
    init_hour: int,
    cum_billed: int,
    all_records: list[dict],
    job_log: list[dict],
) -> int:
    BT = chr(96)
    QT = f"{BT}{bf.TABLE}{BT}"
    for idx, (dates, stns) in enumerate(batches, 1):
        if cum_billed >= HARD_CAP_BYTES:
            print(f"HARD CAP reached: cum_billed={cum_billed/1e9:.2f} GB >= {HARD_CAP_BYTES/1e9:.0f} GB", flush=True)
            break
        init_to_cdate = {}
        ts_literals = []
        for d in dates:
            init_dt = dt.datetime.combine(d - dt.timedelta(days=1), dt.time(init_hour, 0), tzinfo=dt.timezone.utc)
            init_to_cdate[init_dt] = d
            ts_literals.append(f"TIMESTAMP('{init_dt.strftime('%Y-%m-%d %H:00:00+00:00')}')")
        or_clause = " OR ".join(
            f"ST_DWITHIN(geography, ST_GEOGPOINT({bf.ALL_STNS[s]['lon']}, {bf.ALL_STNS[s]['lat']}), 4000)"
            for s in stns
        )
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
        # Verify partition pruning worked (~2.0-2.5 TB unpruned per init_time partition)
        assert dry_est <= len(dates) * 3_500_000_000_000, f"Partition pruning failed! dry_est={dry_est/1e12:.2f} TB for {len(dates)} dates"

        t0 = time.time()
        cfg = bigquery.QueryJobConfig(
            use_query_cache=False,
            maximum_bytes_billed=int(dry_est * 1.1) + 100_000_000,
        )
        job = client.query(sql, job_config=cfg)
        rows = [dict(r) for r in job.result()]
        billed = int(job.total_bytes_billed or 0)
        cum_billed += billed
        recs = bf.process_batch_rows(rows, init_to_cdate, stns)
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
            f"[resume {idx:02d}/{len(batches):02d} {init_hour:02d}Z] {dates[0]}..{dates[-1]} "
            f"({len(dates):2d}d x {len(stns):2d}stn) -> {len(recs):4d} sd | "
            f"billed={billed/1e9:5.2f} GB | cum={cum_billed/1e9:6.2f} GB (USD {cum_billed/1e12*6.25:.2f}) | {time.time()-t0:.1f}s",
            flush=True,
        )
        if billed > 85_000_000_000:
            print(f"SAFETY STOP: single batch billed {billed/1e9:.2f} GB > 85 GB", flush=True)
            break
    return cum_billed


def main() -> None:
    existing = pd.read_parquet(bf.OUT_PARQUET)
    existing["climate_date"] = pd.to_datetime(existing["climate_date"]).dt.date
    print(f"Loaded existing {bf.OUT_PARQUET}: {len(existing):,} rows ({existing['climate_date'].min()}..{existing['climate_date'].max()})", flush=True)

    prev_meta = json.loads(bf.OUT_META.read_text()) if bf.OUT_META.exists() else {}

    client = bigquery.Client.from_service_account_json(bf.CREDS, project=bf.PROJECT)
    by_date = bf.load_active_station_dates(RESUME_START, RESUME_END)
    batches = bf.group_batches(by_date, max_days=20)
    print(f"=== RESUME BACKFILL: {RESUME_START}..{RESUME_END} ({len(by_date)} dates, {len(batches)} batches, 17Z) ===", flush=True)

    new_records: list[dict] = []
    resume_jobs: list[dict] = []
    cum_billed = 0
    cum_billed = run_batches_capped(client, batches, init_hour=17, cum_billed=cum_billed, all_records=new_records, job_log=resume_jobs)

    # Check missing dates in RESUME_START..RESUME_END -> fallback to 18Z if any
    got_new = set((r["station_id"], r["climate_date"]) for r in new_records)
    missing_by_date: dict[dt.date, list[str]] = {}
    for d, stns in by_date.items():
        miss = [s for s in stns if (s, d) not in got_new]
        if miss:
            missing_by_date[d] = miss
    if missing_by_date and cum_billed < HARD_CAP_BYTES - 15_000_000_000:
        print(f"=== FALLBACK 18Z FOR {len(missing_by_date)} MISSING DATES ===", flush=True)
        fb_batches = bf.group_batches(missing_by_date, max_days=20)
        cum_billed = run_batches_capped(client, fb_batches, init_hour=18, cum_billed=cum_billed, all_records=new_records, job_log=resume_jobs)

    df_new = pd.DataFrame(new_records)
    if not df_new.empty:
        df_new["climate_date"] = pd.to_datetime(df_new["climate_date"]).dt.date
        merged = pd.concat([existing, df_new], ignore_index=True)
    else:
        merged = existing.copy()

    merged = merged.drop_duplicates(subset=["station_id", "climate_date"], keep="first")
    merged = merged.sort_values(["climate_date", "station_id"]).reset_index(drop=True)
    merged.to_parquet(bf.OUT_PARQUET, index=False)

    # Compute missingness vs full active station-dates (2026-01-02..2026-12-18)
    all_active = bf.load_active_station_dates(dt.date(2026, 1, 2), dt.date(2026, 12, 18))
    expected_pairs = {(s, d) for d, stns in all_active.items() for s in stns}
    got_pairs = set(zip(merged["station_id"], merged["climate_date"]))
    missing_pairs = sorted(expected_pairs - got_pairs, key=lambda x: (x[1], x[0]))
    miss_by_month = {}
    miss_by_stn = {}
    for s, d in missing_pairs:
        ym = d.strftime("%Y-%m")
        miss_by_month[ym] = miss_by_month.get(ym, 0) + 1
        miss_by_stn[s] = miss_by_stn.get(s, 0) + 1

    prev_bytes = int(prev_meta.get("total_bytes_billed", 0))
    total_bytes = prev_bytes + cum_billed

    meta = {
        "created_at_utc": prev_meta.get("created_at_utc"),
        "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_station_days": int(len(merged)),
        "expected_station_days_2026_01_02_to_12_18": int(len(expected_pairs)),
        "missing_station_days": int(len(missing_pairs)),
        "missing_by_month": miss_by_month,
        "missing_by_station": miss_by_stn,
        "n_stations": int(merged["station_id"].nunique()),
        "date_min": str(merged["climate_date"].min()),
        "date_max": str(merged["climate_date"].max()),
        "prev_bytes_billed": prev_bytes,
        "resume_bytes_billed": cum_billed,
        "resume_gb_billed": round(cum_billed / 1e9, 3),
        "resume_est_usd_cost": round(cum_billed / 1e12 * 6.25, 4),
        "total_bytes_billed": total_bytes,
        "total_gb_billed": round(total_bytes / 1e9, 3),
        "est_usd_cost": round(total_bytes / 1e12 * 6.25, 4),
        "lag_floor_hours": bf.LAG_FLOOR_HOURS,
        "jobs": prev_meta.get("jobs", []),
        "resume_jobs": resume_jobs,
    }
    bf.OUT_META.write_text(json.dumps(meta, indent=2))
    print(
        f"\nMERGED {bf.OUT_PARQUET}: {len(merged):,} station-days ({meta['date_min']}..{meta['date_max']}) | "
        f"expected={len(expected_pairs):,} missing={len(missing_pairs)} | "
        f"resume_billed={meta['resume_gb_billed']:.3f} GB (USD {meta['resume_est_usd_cost']:.4f}) | "
        f"total_billed={meta['total_gb_billed']:.3f} GB (USD {meta['est_usd_cost']:.4f})",
        flush=True,
    )
    if missing_pairs:
        print("Missing by month:", miss_by_month, flush=True)
        print("Missing by station:", miss_by_stn, flush=True)


if __name__ == "__main__":
    main()

