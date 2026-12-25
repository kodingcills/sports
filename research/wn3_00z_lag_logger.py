#!/usr/bin/env python3
"""00Z-only WeatherNext 3 BigQuery arrival-time logger (dry_run=True only, 0 bytes billed).

Probes only the 00Z init_time partitions of
weather-518407.weathernext_3.weathernext_3_0_0_0p05deg (an authorized VIEW) with a
BigQuery DRY RUN of
  SELECT 1 FROM BQTABLE WHERE init_time = TIMESTAMP('<date> 00:00:00+00:00')
A dry run is validated but never executed, so it bills 0 bytes. For this view,
total_bytes_processed == 0 means the 00Z partition is not there yet; > 0 means it landed.

Targets per poll: the current UTC day's 00Z and the next UTC day's 00Z (so the upcoming
00Z run is watched before the UTC date rolls over). Only 00Z is ever probed.

Cadence: every 60 s while 00:00Z <= now < 13:00Z, every 600 s otherwise. On errors the
sleep backs off exponentially (x2 per consecutive failure) up to 300 s, never a tight loop.
Each probe has a hard client timeout.

Outputs (data/wn3_lag_log/):
  wn3_00z_live.jsonl   one line per state change (absent->present, error start/clear) plus a
                       heartbeat every 15 min
  status_00z.json      latest poll: per-target poll_utc, init_time_utc, present,
                       dry_run_bytes_processed, query_latency_ms, first_seen_utc,
                       pub_lag_min, after_06h_et, bytes_billed
  state_00z.json       persisted first_seen per 00Z init (survives restarts)
  wn3_00z.lock         flock; a second instance exits immediately

Usage:
  python research/wn3_00z_lag_logger.py            # run forever
  python research/wn3_00z_lag_logger.py --once     # one poll, print JSON, exit
  python research/wn3_00z_lag_logger.py --once --init 2026-12-25 --init 2026-12-26
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import signal
import sys
import time

PROJECT = "weather-518407"
TABLE = "weather-518407.weathernext_3.weathernext_3_0_0_0p05deg"
CREDS = os.path.expanduser("~/.gcp/weathernext_readonly.json")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(os.environ.get("SPORTS_DATA_DIR", os.path.join(ROOT, "data")), "wn3_lag_log")
LOG_PATH = os.path.join(OUT_DIR, "wn3_00z_live.jsonl")
STATUS_PATH = os.path.join(OUT_DIR, "status_00z.json")
STATE_PATH = os.path.join(OUT_DIR, "state_00z.json")
LOCK_PATH = os.path.join(OUT_DIR, "wn3_00z.lock")

UTC = dt.timezone.utc
FAST_POLL_S = 60
SLOW_POLL_S = 600
FAST_WINDOW_END_H = 13
BACKOFF_MAX_S = 300
HEARTBEAT_S = 900
QUERY_TIMEOUT_S = 30

_stop = False


def utcnow() -> dt.datetime:
    return dt.datetime.now(UTC)


def iso(t):
    return None if t is None else t.astimezone(UTC).isoformat(timespec="seconds")


def parse(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s).astimezone(UTC)


def log(msg: str) -> None:
    print(f"{iso(utcnow())} {msg}", flush=True)


def atomic_write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


def append_jsonl(path: str, obj) -> None:
    with open(path, "a") as fh:
        fh.write(json.dumps(obj, sort_keys=True) + "\n")


def load_json(path: str) -> dict:
    try:
        with open(path) as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def targets_for(now: dt.datetime) -> list:
    d0 = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return [d0, d0 + dt.timedelta(days=1)]


def base_interval(now: dt.datetime) -> int:
    return FAST_POLL_S if now.astimezone(UTC).hour < FAST_WINDOW_END_H else SLOW_POLL_S


class DryRunViolation(RuntimeError):
    pass


class Prober:
    def __init__(self) -> None:
        from google.cloud import bigquery

        self.bq = bigquery
        self.client = bigquery.Client.from_service_account_json(CREDS, project=PROJECT)
    def probe(self, init: dt.datetime) -> dict:
        h = init.astimezone(UTC).strftime("%Y-%m-%d 00:00:00+00:00")
        sql = "SELECT 1 FROM " + chr(96) + TABLE + chr(96) + f" WHERE init_time = TIMESTAMP('{h}')"
        cfg = self.bq.QueryJobConfig(dry_run=True, use_query_cache=False)
        t0 = time.monotonic()
        job = self.client.query(sql, job_config=cfg, timeout=QUERY_TIMEOUT_S,
                                retry=None, job_retry=None)
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        # Safety: refuse to trust anything that was not a dry run or that billed bytes.
        if not getattr(job, "dry_run", False):
            raise DryRunViolation("job.dry_run is not True")
        billed = getattr(job, "total_bytes_billed", None)
        if billed not in (None, 0):
            raise DryRunViolation(f"nonzero bytes billed: {billed}")
        est = int(job.total_bytes_processed or 0)
        return {
            "present": est > 0,
            "dry_run_bytes_processed": est,
            "query_latency_ms": latency_ms,
            "bytes_billed": 0 if billed is None else int(billed),
            "dry_run": True,
        }


def describe(init: dt.datetime, res: dict, st: dict, poll: dt.datetime) -> dict:
    key = iso(init)
    rec = st.setdefault(key, {})
    if res["present"] and "first_seen_utc" not in rec:
        rec["first_seen_utc"] = iso(poll)
        # If this logger never observed the partition absent, first_seen is only an upper bound.
        rec["first_seen_is_upper_bound"] = not rec.get("observed_absent", False)
    if not res["present"]:
        rec["observed_absent"] = True
    rec["last_present"] = res["present"]
    fs = parse(rec["first_seen_utc"]) if rec.get("first_seen_utc") else None
    cutoff = init + dt.timedelta(hours=11)  # 06:00 EST
    return {
        "poll_utc": iso(poll),
        "init_time_utc": key,
        "present": res["present"],
        "dry_run_bytes_processed": res["dry_run_bytes_processed"],
        "query_latency_ms": res["query_latency_ms"],
        "bytes_billed": res["bytes_billed"],
        "first_seen_utc": iso(fs),
        "first_seen_is_upper_bound": rec.get("first_seen_is_upper_bound"),
        "pub_lag_min": round((fs - init).total_seconds() / 60.0, 2) if fs else None,
        "after_06h_et": (fs > cutoff) if fs else None,
        "cutoff_06h_et_utc": iso(cutoff),
    }


def run_poll(prober: Prober, inits: list, st: dict) -> tuple:
    rows, errors = [], []
    for init in inits:
        try:
            res = prober.probe(init)
            rows.append(describe(init, res, st, utcnow()))
        except DryRunViolation:
            raise
        except Exception as e:  # transient: record and let the loop back off
            errors.append({"init_time_utc": iso(init), "error": f"{type(e).__name__}: {str(e)[:300]}"})
    return rows, errors


def acquire_lock():
    fh = open(LOCK_PATH, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.seek(0)
        other = fh.read().strip()
        print(f"another wn3_00z_lag_logger holds {LOCK_PATH} (pid {other or '?'}); exiting", file=sys.stderr)
        sys.exit(3)
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def _sig(signum, frame) -> None:
    global _stop
    _stop = True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="00Z-only WN3 arrival logger (dry_run only, $0)")
    ap.add_argument("--once", action="store_true", help="single poll, print JSON, exit")
    ap.add_argument("--init", action="append", default=[], help="YYYY-MM-DD 00Z date to probe (repeatable)")
    a = ap.parse_args(argv)
    os.makedirs(OUT_DIR, exist_ok=True)
    fixed = [dt.datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=UTC) for s in a.init] or None

    if a.once:
        # Read-only one-shot: does not touch state_00z.json or status_00z.json.
        prober = Prober()
        rows, errors = run_poll(prober, fixed or targets_for(utcnow()), {})
        print(json.dumps({"rows": rows, "errors": errors}, indent=1, sort_keys=True))
        return 1 if errors else 0

    lock = acquire_lock()  # noqa: F841 (held for process lifetime)
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    pid = os.getpid()
    started = utcnow()
    log(f"wn3_00z_lag_logger start pid={pid} dry_run=True use_query_cache=False")
    st = load_json(STATE_PATH)
    prober = None
    polls = errors_total = consec_err = 0
    billed_total = 0
    last_present: dict = {}
    last_err_sig = None
    last_heartbeat = 0.0
    last_rows: list = []

    while not _stop:
        now = utcnow()
        interval = base_interval(now)
        rows, errors = [], []
        try:
            if prober is None:
                prober = Prober()
            rows, errors = run_poll(prober, fixed or targets_for(now), st)
        except DryRunViolation as e:
            log(f"FATAL dry-run safety violation: {e}; stopping")
            append_jsonl(LOG_PATH, {"event": "fatal_dry_run_violation", "poll_utc": iso(utcnow()), "error": str(e)})
            return 2
        except Exception as e:
            prober = None
            errors = [{"init_time_utc": None, "error": f"{type(e).__name__}: {str(e)[:300]}"}]
        polls += 1
        poll_t = utcnow()

        events = []
        for r in rows:
            k = r["init_time_utc"]
            billed_total += r["bytes_billed"]
            prev = last_present.get(k)
            if prev is None or prev != r["present"]:
                events.append({"event": "state_change" if prev is not None else "first_observation", **r})
            last_present[k] = r["present"]
        if rows:
            last_rows = rows
        err_sig = "; ".join(e["error"] for e in errors) if errors else None
        if err_sig and err_sig != last_err_sig:
            events.append({"event": "error_start", "poll_utc": iso(poll_t), "errors": errors})
            log(f"poll error: {err_sig}")
        if not err_sig and last_err_sig:
            events.append({"event": "error_clear", "poll_utc": iso(poll_t)})
            log("poll errors cleared")
        last_err_sig = err_sig
        if errors:
            errors_total += 1
            consec_err += 1
        else:
            consec_err = 0

        if polls == 1 or time.monotonic() - last_heartbeat >= HEARTBEAT_S:
            events.append({"event": "heartbeat", "poll_utc": iso(poll_t), "polls": polls,
                           "errors_total": errors_total, "targets": rows or last_rows})
            last_heartbeat = time.monotonic()
        for ev in events:
            append_jsonl(LOG_PATH, ev)
            if ev["event"] in ("state_change", "first_observation"):
                log(f"{ev['event']} init={ev['init_time_utc']} present={ev['present']} "
                    f"est_bytes={ev['dry_run_bytes_processed']} first_seen={ev['first_seen_utc']} "
                    f"lag_min={ev['pub_lag_min']} billed={ev['bytes_billed']}")

        if consec_err:
            sleep_s = min(BACKOFF_MAX_S, interval * (2 ** min(consec_err, 10)))
        else:
            sleep_s = interval
        try:
            atomic_write_json(STATE_PATH, st)
            atomic_write_json(STATUS_PATH, {
                "pid": pid,
                "started_utc": iso(started),
                "poll_utc": iso(poll_t),
                "polls": polls,
                "errors_total": errors_total,
                "consecutive_errors": consec_err,
                "last_errors": errors,
                "poll_interval_s": interval,
                "next_sleep_s": sleep_s,
                "bytes_billed_total": billed_total,
                "dry_run_only": True,
                "targets": rows if rows else last_rows,
            })
        except Exception as e:
            log(f"write failed: {e!r}")

        # Don't oversleep past the 00:00Z switch into the fast window.
        nxt = poll_t + dt.timedelta(seconds=sleep_s)
        if interval == SLOW_POLL_S and not consec_err:
            midnight = (poll_t + dt.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            if poll_t < midnight < nxt:
                sleep_s = max(1, int((midnight - poll_t).total_seconds()))
        end = time.monotonic() + sleep_s
        while not _stop and time.monotonic() < end:
            time.sleep(min(1.0, max(0.0, end - time.monotonic())))

    log(f"wn3_00z_lag_logger stopped pid={pid} polls={polls} errors={errors_total} billed={billed_total}")
    append_jsonl(LOG_PATH, {"event": "stopped", "poll_utc": iso(utcnow()), "pid": pid})
    return 0


if __name__ == "__main__":
    sys.exit(main())
