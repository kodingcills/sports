#!/usr/bin/env python3
"""Clustered WeatherNext 3 0.05deg same-day d0 (00Z + 06Z) backfill for Fall/Winter (2026-09-17..2026-12-18).

Strict safety:
- Reuses literal ST_DWITHIN(..., 4000) OR clustering (zero JOINs) from backfill_wn3_d1.
- Runs a 1-day canary (2026-09-17) for 00Z and 06Z FIRST, asserting <= 5.0 GB billed per 1-day query.
- Explicit maximum_bytes_billed = int(dry_est * 1.1) + 100_000_000 per batch + partition pruning assert.
- Hard cumulative actual-billed cap of 480 GB (~USD 3.00 at USD 6.25/TB) across both 00Z and 06Z (including canary).
- Writes data/wn3_24stn_d0_fall.parquet and data/wn3_24stn_d0_fall_meta.json.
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

START_DATE = dt.date(2026, 9, 17)
END_DATE = dt.date(2026, 12, 18)
HARD_CAP_BYTES = 480_000_000_000  # 480 GB (~USD 3.00 at USD 6.25/TB)
CANARY_MAX_BYTES = 5_000_000_000  # 5 GB max per 1-day canary query

OUT_PARQUET = REPO_ROOT / "data" / "wn3_24stn_d0_fall.parquet"
OUT_META = REPO_ROOT / "data" / "wn3_24stn_d0_fall_meta.json"


def query_d0_batch(
    client: bigquery.Client,
    dates: list[dt.date],
    stns: list[str],
    init_hour: int,
    label: str,
) -> tuple[list[dict], dict]:
    BT = chr(96)
    QT = f"{BT}{bf.TABLE}{BT}"
    init_to_cdate: dict[dt.datetime, dt.date] = {}
    ts_literals: list[str] = []
    for d in dates:
        init_dt = dt.datetime.combine(d, dt.time(init_hour, 0), tzinfo=dt.timezone.utc)
        init_to_cdate[init_dt] = d
        ts_literals.append(f"TIMESTAMP('{init_dt.strftime('%Y-%m-%d %H:00:00+00:00')}')")

    or_clause = " OR ".join(
        f"ST_DWITHIN(geography, ST_GEOGPOINT({bf.ALL_STNS[s]['lon']}, {bf.ALL_STNS[s]['lat']}), 4000)"
        for s in stns
    )
    # Same-day d0 hours covering UTC-5 (05Z..D+1 04Z) through UTC-8 (08Z..D+1 07Z)
    if init_hour == 0:
        h_min, h_max = 4, 32
    elif init_hour == 6:
        h_min, h_max = 0, 26
    else:
        raise ValueError(f"Unsupported d0 init_hour: {init_hour}")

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
    assert dry_est <= len(dates) * 3_500_000_000_000, (
        f"Partition pruning failed! dry_est={dry_est/1e12:.2f} TB for {len(dates)} dates"
    )

    t0 = time.time()
    cfg = bigquery.QueryJobConfig(
        use_query_cache=False,
        maximum_bytes_billed=int(dry_est * 1.1) + 100_000_000,
    )
    job = client.query(sql, job_config=cfg)
    rows = [dict(r) for r in job.result()]
    billed = int(job.total_bytes_billed or 0)
    recs = bf.process_batch_rows(rows, init_to_cdate, stns)
    for r in recs:
        r["wn3_init_hour"] = init_hour

    meta = {
        "label": label,
        "init_hour": init_hour,
        "date_start": dates[0].isoformat(),
        "date_end": dates[-1].isoformat(),
        "n_dates": len(dates),
        "n_stns": len(stns),
        "rows_raw": len(rows),
        "station_days_out": len(recs),
        "dry_est_bytes": dry_est,
        "bytes_billed": billed,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return recs, meta


def main() -> None:
    t_start = time.time()
    client = bigquery.Client.from_service_account_json(bf.CREDS, project=bf.PROJECT)

    by_date = bf.load_active_station_dates(START_DATE, END_DATE)
    all_dates = sorted(by_date.keys())
    print(f"Loaded {len(all_dates)} Fall/Winter dates ({all_dates[0]}..{all_dates[-1]})", flush=True)

    all_records: list[dict] = []
    job_log: list[dict] = []
    cum_billed = 0

    # --- STEP 1: 1-day canary for both 00Z and 06Z ---
    canary_date = all_dates[0]
    canary_stns = by_date[canary_date]
    print(f"Running 1-day canary on {canary_date} ({len(canary_stns)} stations) for 00Z and 06Z...", flush=True)
    for init_hour in (0, 6):
        recs, meta = query_d0_batch(client, [canary_date], canary_stns, init_hour, f"canary_{init_hour:02d}Z")
        cum_billed += meta["bytes_billed"]
        meta["cum_bytes_billed"] = cum_billed
        job_log.append(meta)
        all_records.extend(recs)
        n_hrs = sorted({r["wn3_n_hours"] for r in recs}) if recs else []
        print(
            f"[canary {init_hour:02d}Z] {canary_date} -> {len(recs)}/{len(canary_stns)} stns, "
            f"n_hours={n_hrs}, billed={meta['bytes_billed']/1e9:.2f} GB | "
            f"cum={cum_billed/1e9:.2f} GB (USD {cum_billed/1e12*6.25:.3f}) | {meta['elapsed_s']}s",
            flush=True,
        )
        assert meta["bytes_billed"] <= CANARY_MAX_BYTES, (
            f"Canary {init_hour:02d}Z exceeded 5 GB ({meta['bytes_billed']/1e9:.2f} GB)! Aborting."
        )
        assert len(recs) == len(canary_stns), (
            f"Canary {init_hour:02d}Z missing stations: got {len(recs)}/{len(canary_stns)}"
        )

    est_total_gb = (cum_billed / 1e9) * len(all_dates)
    print(
        f"Canary PASSED! Projected 93-day total for 00Z+06Z: ~{est_total_gb:.1f} GB "
        f"(~USD {est_total_gb/1000*6.25:.2f}) vs hard cap {HARD_CAP_BYTES/1e9:.0f} GB.",
        flush=True,
    )

    # --- STEP 2: Remaining 92 dates in batches of <=20 days for 00Z then 06Z ---
    rem_by_date = {d: by_date[d] for d in all_dates[1:]}
    batches = bf.group_batches(rem_by_date, max_days=20)
    print(f"Remaining {len(rem_by_date)} dates grouped into {len(batches)} batches per cycle.", flush=True)

    stopped_by_cap = False
    for init_hour in (0, 6):
        for idx, (dates, stns) in enumerate(batches, 1):
            if cum_billed >= HARD_CAP_BYTES:
                print(
                    f"HARD CAP reached before {init_hour:02d}Z batch {idx}: "
                    f"cum={cum_billed/1e9:.2f} GB >= {HARD_CAP_BYTES/1e9:.0f} GB",
                    flush=True,
                )
                stopped_by_cap = True
                break
            recs, meta = query_d0_batch(
                client, dates, stns, init_hour, f"b{idx:02d}_{init_hour:02d}Z"
            )
            cum_billed += meta["bytes_billed"]
            meta["cum_bytes_billed"] = cum_billed
            job_log.append(meta)
            all_records.extend(recs)
            print(
                f"[{init_hour:02d}Z {idx:02d}/{len(batches):02d}] {dates[0]}..{dates[-1]} "
                f"({len(dates):2d}d x {len(stns):2d}stn) -> {len(recs):4d} sd | "
                f"billed={meta['bytes_billed']/1e9:5.2f} GB | "
                f"cum={cum_billed/1e9:6.2f} GB (USD {cum_billed/1e12*6.25:.2f}) | {meta['elapsed_s']}s",
                flush=True,
            )
        if stopped_by_cap:
            break

    # --- STEP 3: Save & verify coverage ---
    df = pd.DataFrame(all_records)
    df = df.drop_duplicates(subset=["station_id", "climate_date", "wn3_init_hour"], keep="first")
    df = df.sort_values(["climate_date", "station_id", "wn3_init_hour"]).reset_index(drop=True)
    df.to_parquet(OUT_PARQUET, index=False)

    expected_sd = sum(len(v) for v in by_date.values())
    cov = {}
    for ih in (0, 6):
        sub = df[df["wn3_init_hour"] == ih]
        cov[f"{ih:02d}Z"] = {
            "station_days": int(len(sub)),
            "expected": int(expected_sd),
            "missing": int(expected_sd - len(sub)),
            "min_n_hours": int(sub["wn3_n_hours"].min()) if len(sub) else None,
            "max_n_hours": int(sub["wn3_n_hours"].max()) if len(sub) else None,
            "date_min": str(sub["climate_date"].min()) if len(sub) else None,
            "date_max": str(sub["climate_date"].max()) if len(sub) else None,
        }

    meta_out = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "date_range": [START_DATE.isoformat(), END_DATE.isoformat()],
        "n_dates": len(all_dates),
        "hard_cap_gb": HARD_CAP_BYTES / 1e9,
        "stopped_by_cap": stopped_by_cap,
        "total_bytes_billed": cum_billed,
        "total_gb_billed": round(cum_billed / 1e9, 3),
        "est_usd_cost": round(cum_billed / 1e12 * 6.25, 4),
        "elapsed_s": round(time.time() - t_start, 1),
        "coverage": cov,
        "jobs": job_log,
    }
    OUT_META.write_text(json.dumps(meta_out, indent=2))
    print(
        f"DONE in {time.time()-t_start:.1f}s | saved {len(df)} rows to {OUT_PARQUET} | "
        f"total billed = {cum_billed/1e9:.2f} GB (USD {cum_billed/1e12*6.25:.2f})",
        flush=True,
    )
    print("Coverage:", json.dumps(cov, indent=2), flush=True)


if __name__ == "__main__":
    main()

