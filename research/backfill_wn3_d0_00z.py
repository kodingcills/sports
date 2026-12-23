#!/usr/bin/env python3
"""Clustered WeatherNext 3 0.05deg full-year same-day d0 00Z backfill (2026-01-02..2026-12-18).

- Pulls 00Z ONLY for remaining 2026 dates (2026-01-02..2026-09-16).
- Merges with 00Z rows already on disk in data/wn3_24stn_d0_fall.parquet (2026-09-17..2026-12-18).
- Resumable per-batch checkpoints in data/wn3_24stn_d0_00z_ckpt.{parquet,json}.
- Hard cumulative actual-billed cap: 650 GB (~USD 4.06 at USD 6.25/TB).
- Strict causal lag verification against full-year snapshots (min(as_of_ts - init_time) >= +8.5h).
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
import backfill_wn3_d0_fall as bfall

START_DATE = dt.date(2026, 1, 2)
PULL_END_DATE = dt.date(2026, 9, 16)
FULL_END_DATE = dt.date(2026, 12, 18)
HARD_CAP_BYTES = 650_000_000_000  # 650 GB (~USD 4.06 at USD 6.25/TB)

FALL_PARQUET = REPO_ROOT / "data" / "wn3_24stn_d0_fall.parquet"
D1_PARQUET = REPO_ROOT / "data" / "wn3_24stn_d1.parquet"
PREDS_PARQUET = REPO_ROOT / "data" / "step2b_full_year_preds.parquet"

CKPT_PARQUET = REPO_ROOT / "data" / "wn3_24stn_d0_00z_ckpt.parquet"
CKPT_META = REPO_ROOT / "data" / "wn3_24stn_d0_00z_ckpt.json"

OUT_PARQUET = REPO_ROOT / "data" / "wn3_24stn_d0_00z.parquet"
OUT_META = REPO_ROOT / "data" / "wn3_24stn_d0_00z_meta.json"


def load_checkpoint() -> tuple[list[dict], list[dict], int]:
    if CKPT_PARQUET.exists() and CKPT_META.exists():
        meta = json.loads(CKPT_META.read_text())
        df = pd.read_parquet(CKPT_PARQUET)
        return df.to_dict("records"), meta.get("jobs", []), int(meta.get("total_bytes_billed", 0))
    return [], [], 0


def save_checkpoint(records: list[dict], jobs: list[dict], cum_billed: int) -> None:
    if records:
        pd.DataFrame(records).to_parquet(CKPT_PARQUET, index=False)
    CKPT_META.write_text(
        json.dumps(
            {
                "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "total_bytes_billed": cum_billed,
                "total_gb_billed": round(cum_billed / 1e9, 3),
                "jobs": jobs,
            },
            indent=2,
        )
    )


def main() -> None:
    t_start = time.time()
    client = bigquery.Client.from_service_account_json(bf.CREDS, project=bf.PROJECT)

    by_date_pull = bf.load_active_station_dates(START_DATE, PULL_END_DATE)
    batches = bf.group_batches(by_date_pull, max_days=25)
    print(
        f"Target pull: {len(by_date_pull)} dates ({START_DATE}..{PULL_END_DATE}), "
        f"{sum(len(v) for v in by_date_pull.values())} station-days across {len(batches)} batches (00Z ONLY).",
        flush=True,
    )

    all_records, job_log, cum_billed = load_checkpoint()
    done_labels = {j["label"] for j in job_log}
    if done_labels:
        print(
            f"Resuming from checkpoint: {len(done_labels)}/{len(batches)} batches done, "
            f"cum_billed={cum_billed/1e9:.2f} GB, records={len(all_records)}",
            flush=True,
        )

    stopped_by_cap = False
    for idx, (dates, stns) in enumerate(batches, 1):
        label = f"b{idx:02d}_00Z"
        if label in done_labels:
            continue
        if cum_billed >= HARD_CAP_BYTES:
            print(
                f"HARD CAP reached before {label}: cum={cum_billed/1e9:.2f} GB >= {HARD_CAP_BYTES/1e9:.0f} GB",
                flush=True,
            )
            stopped_by_cap = True
            break

        recs, meta = bfall.query_d0_batch(client, dates, stns, init_hour=0, label=label)
        cum_billed += meta["bytes_billed"]
        meta["cum_bytes_billed"] = cum_billed
        job_log.append(meta)
        all_records.extend(recs)
        save_checkpoint(all_records, job_log, cum_billed)
        print(
            f"[00Z {idx:02d}/{len(batches):02d}] {dates[0]}..{dates[-1]} "
            f"({len(dates):2d}d x {len(stns):2d}stn) -> {len(recs):4d} sd | "
            f"billed={meta['bytes_billed']/1e9:5.2f} GB | "
            f"cum={cum_billed/1e9:6.2f} GB (USD {cum_billed/1e12*6.25:.2f}) | {meta['elapsed_s']}s",
            flush=True,
        )

    if stopped_by_cap:
        raise RuntimeError(f"Stopped by hard cap at {cum_billed/1e9:.2f} GB")

    # Merge with 00Z rows from wn3_24stn_d0_fall.parquet
    df_pull = pd.DataFrame(all_records)
    df_fall = pd.read_parquet(FALL_PARQUET)
    df_fall_00z = df_fall[df_fall["wn3_init_hour"] == 0].copy()
    print(
        f"Merging pulled {len(df_pull)} rows (Jan-Sep16) + existing fall 00Z {len(df_fall_00z)} rows (Sep17-Dec18)...",
        flush=True,
    )

    df = pd.concat([df_pull, df_fall_00z], ignore_index=True)
    df = df.drop_duplicates(subset=["climate_date", "station_id"], keep="first")
    df = df.sort_values(["climate_date", "station_id"]).reset_index(drop=True)

    # Verify schema parity against d1 + fall
    d1_cols = list(pd.read_parquet(D1_PARQUET).columns)
    expected_cols = d1_cols + ["wn3_init_hour"]
    assert list(df.columns) == expected_cols, f"Schema mismatch: {list(df.columns)} vs {expected_cols}"
    assert (df["wn3_init_hour"] == 0).all(), "Non-00Z rows found!"

    # Verify coverage against active station-dates for full year 2026-01-02..2026-12-18
    by_date_full = bf.load_active_station_dates(START_DATE, FULL_END_DATE)
    expected_pairs = {(d, s) for d, stns in by_date_full.items() for s in stns}
    actual_pairs = set(zip(df["climate_date"], df["station_id"]))
    missing_pairs = sorted(expected_pairs - actual_pairs)
    extra_pairs = sorted(actual_pairs - expected_pairs)
    print(
        f"Coverage: {len(actual_pairs)}/{len(expected_pairs)} station-days "
        f"(missing={len(missing_pairs)}, extra={len(extra_pairs)})",
        flush=True,
    )
    if missing_pairs:
        print(f"MISSING sample (first 10): {missing_pairs[:10]}", flush=True)

    # Verify strict causal lag floor across full-year snapshots (06h/10h/14h/17h including DST/EDT)
    preds = pd.read_parquet(PREDS_PARQUET, columns=["climate_date", "station_id", "local_hour", "as_of_ts"])
    m = preds.merge(
        df[["climate_date", "station_id", "wn3_init_time_utc"]],
        on=["climate_date", "station_id"],
        how="left",
    )
    missing_join = int(m["wn3_init_time_utc"].isna().sum())
    as_of_utc = pd.to_datetime(m["as_of_ts"], utc=True)
    init_utc = pd.to_datetime(m["wn3_init_time_utc"], utc=True)
    lag_h = (as_of_utc - init_utc).dt.total_seconds() / 3600.0
    min_lag_by_hr = {
        int(hr): round(float(lag_h[m["local_hour"] == hr].min()), 3)
        for hr in sorted(m["local_hour"].unique())
    }
    min_lag_all = float(lag_h.min())
    print(
        f"Causal lag check on {len(m)} full-year snapshots: missing_join={missing_join}, "
        f"min_lag_all={min_lag_all:.3f}h, by_hour={min_lag_by_hr}",
        flush=True,
    )
    assert missing_join == 0, f"Missing WN3 00Z join on {missing_join} snapshot rows!"
    assert min_lag_all >= 8.5, f"Causal lag violation: min_lag={min_lag_all:.3f}h < 8.5h!"

    # Save final artifacts
    df.to_parquet(OUT_PARQUET, index=False)
    meta_out = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "date_range": [START_DATE.isoformat(), FULL_END_DATE.isoformat()],
        "pulled_range": [START_DATE.isoformat(), PULL_END_DATE.isoformat()],
        "merged_from_fall_range": ["2026-09-17", FULL_END_DATE.isoformat()],
        "init_hour_utc": 0,
        "hard_cap_gb": HARD_CAP_BYTES / 1e9,
        "stopped_by_cap": stopped_by_cap,
        "pull_bytes_billed": cum_billed,
        "pull_gb_billed": round(cum_billed / 1e9, 3),
        "pull_est_usd_cost": round(cum_billed / 1e12 * 6.25, 4),
        "elapsed_s": round(time.time() - t_start, 1),
        "n_rows_total": int(len(df)),
        "n_dates_total": int(df["climate_date"].nunique()),
        "n_stations_total": int(df["station_id"].nunique()),
        "expected_station_days": int(len(expected_pairs)),
        "missing_station_days": int(len(missing_pairs)),
        "missing_pairs_sample": [[str(d), s] for d, s in missing_pairs[:20]],
        "min_n_hours": int(df["wn3_n_hours"].min()),
        "max_n_hours": int(df["wn3_n_hours"].max()),
        "causal_lag_check": {
            "n_snapshots": int(len(m)),
            "missing_join": missing_join,
            "min_lag_all_h": round(min_lag_all, 3),
            "min_lag_by_hour_h": min_lag_by_hr,
        },
        "jobs": job_log,
    }
    OUT_META.write_text(json.dumps(meta_out, indent=2))
    # Clean up temporary checkpoints
    CKPT_PARQUET.unlink(missing_ok=True)
    CKPT_META.unlink(missing_ok=True)
    print(
        f"DONE in {time.time()-t_start:.1f}s | saved {len(df)} rows to {OUT_PARQUET} | "
        f"pull billed = {cum_billed/1e9:.2f} GB (USD {cum_billed/1e12*6.25:.2f})",
        flush=True,
    )


if __name__ == "__main__":
    main()

