# 00Z WeatherNext 3 arrival-time logger (dry run only, $0)

Started Fri Dec 25, 2026, 13:03 ET, to capture when the **Dec 26 00Z** WeatherNext 3 run actually
shows up in BigQuery. The dev backtests assumed init + 8.5h (08:30 UTC = 03:30 ET). The only earlier
00Z data point is an upper bound: Dec 23 00Z was already present at 08:04:53 UTC (init + 8.08h).

## What it does

- Script: research/wn3_00z_lag_logger.py (standalone; src/ untouched).
- Probes only init_time = 00:00:00 UTC, for the current UTC day and the next UTC day, on
  weather-518407.weathernext_3.weathernext_3_0_0_0p05deg (authorized view), with
  QueryJobConfig(dry_run=True, use_query_cache=False). A dry run is validated and never executed.
  dry_run_bytes_processed > 0 means the 00Z partition is present; 0 means it is not there yet.
- Safety: if a job ever comes back with dry_run not True, or with total_bytes_billed > 0, the logger
  writes a fatal line and exits instead of continuing.
- Cadence: every 60 s from 00:00Z to 13:00Z, every 600 s otherwise. The slow-window sleep is cut
  short at 00:00Z so the fast window starts on time. On errors the sleep doubles per consecutive
  failure, capped at 300 s. Each probe has a 30 s client timeout and no automatic retries.
- Lock: data/wn3_lag_log/wn3_00z.lock (flock). A second instance exits with code 3.

## Outputs (data/wn3_lag_log/, not committed)

- wn3_00z_live.jsonl: one line per state change (first observation, absent to present, error start
  or clear) plus a heartbeat every 15 min. About 0.8 KB per heartbeat, so well under 100 KB/day.
- status_00z.json: latest poll, with a targets list. Each target has poll_utc, init_time_utc,
  present, dry_run_bytes_processed, query_latency_ms, bytes_billed, first_seen_utc, pub_lag_min
  (first_seen minus init), after_06h_et (first_seen later than init date 11:00Z, i.e. 06:00 EST),
  and first_seen_is_upper_bound.
- state_00z.json: first_seen per 00Z init, kept across restarts.
- wn3_00z_runner.log: stdout/stderr.

first_seen_utc is the time of the first poll that saw the partition, so the true arrival is
somewhere in the poll interval before it (up to 60 s in the fast window). If the logger never saw
the partition absent (for example Dec 25 00Z, already present at startup), first_seen is only an
upper bound and first_seen_is_upper_bound is true.

## Verification at start

One-shot test (--once --init 2026-12-25 --init 2026-12-26), 13:03 ET:
- Dec 25 00Z: present, dry-run estimate 1,037,088,000 bytes, query 1689.7 ms.
- Dec 26 00Z: not present, dry-run estimate 0 bytes, query 656.5 ms.
- Direct check of the job objects: dry_run=True, job_id=None (no job created), total_bytes_billed=0
  for both.

Background process PID 15325. status_00z.json updated, 0 errors, bytes_billed_total 0. A duplicate
launch exited with code 3.

## Commands

    .venv/bin/python research/wn3_00z_lag_logger.py --once --init 2026-12-26
    nohup nice -n 15 .venv/bin/python research/wn3_00z_lag_logger.py > data/wn3_lag_log/wn3_00z_runner.log 2>&1 &
    kill $(cat data/wn3_lag_log/wn3_00z.lock)   # stop

Caveat: the logger is a plain nohup process, not a launchd job, so it will not restart after a
reboot or crash. Check status_00z.json poll_utc before the 9:30 AM ET holdout scoring.
