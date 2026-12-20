"""Ingest the 17 unseen cities into isolated storage with the frozen research ingest code.

    python -m sports.spatial17.ingest m1   # Kalshi markets + hourly candles, IEM obs / CLI / DSM, NODD HRRR / NBM / GEFS
    python -m sports.spatial17.ingest m3   # IEM MOS guidance, AIGFS, Kalshi 1-minute candles, decision snapshots

Every stage runs inside ``unlock.scope17()`` and writes only under ``config.OOS_DIR`` (store ``sports_oos17.duckdb``,
HTTP cache ``cache/``). Weather sources cover climate dates 2026-07-15 .. 2026-12-18 (the 30-day station descriptors
need the month before the first scored date); Kalshi markets and candles cover 2026-08-21 .. 2026-12-18 only.

Shared-IP safety (the two live shadow daemons poll Kalshi from this machine): the Kalshi candle reader is paced by
``SPORTS_KALSHI_CANDLE_RATE`` (this run: 2.0 calls/s = 100 of the bucket's ~200 units/s) and stops for the refill
time whenever Kalshi reports fewer than ``SPORTS_KALSHI_BUCKET_FLOOR`` remaining units (this run: 300 of 600). A
monitor thread logs the daemons' heartbeat ``rate_limited`` counters (read-only file reads) every 5 minutes. Raw
GRIB / gzip bytes never touch the disk; a watchdog stops the process below 5 GiB free.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time

from sports.spatial import unlock

from . import config as C

RUN_ENV = {"SPORTS_KALSHI_CANDLE_RATE": "2.0", "SPORTS_KALSHI_BUCKET_FLOOR": "300"}


def _watchdog(period_s: float = 20.0) -> None:
    def run():
        while True:
            f = C.free_gib()
            if f < C.MIN_FREE_GIB:
                print(f"DISK WATCHDOG: {f:.2f} GiB free < {C.MIN_FREE_GIB} GiB, aborting", flush=True)
                os._exit(3)
            time.sleep(period_s)

    threading.Thread(target=run, daemon=True).start()


def daemon_heartbeats() -> dict:
    """Read-only snapshot of the two live daemons' heartbeat files (never their stores, never a signal)."""
    out = {}
    for name, rel in (("baseline", "shadow_l2/heartbeat.json"), ("challenger", "shadow_l2_m3_compA/heartbeat.json")):
        p = C.ROOT_DATA / rel
        try:
            h = json.loads(p.read_text())
            out[name] = {k: h.get(k) for k in ("ts", "pid", "cycle", "requests", "rate_limited", "errors", "status")}
        except (OSError, ValueError) as e:
            out[name] = {"unreadable": type(e).__name__}
    return out


def _monitor(path, period_s: float = 300.0) -> None:
    def run():
        while True:
            rec = {"ts": C.stamp(), "free_gib": round(C.free_gib(), 2), **daemon_heartbeats()}
            with open(path, "a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
            time.sleep(period_s)

    threading.Thread(target=run, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.spatial17.ingest")
    p.add_argument("stage", choices=["m1", "m3"])
    a = p.parse_args(argv)
    for k, v in RUN_ENV.items():
        os.environ.setdefault(k, v)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    C.OOS_DIR.mkdir(parents=True, exist_ok=True)
    C.OOS_LOGS.mkdir(parents=True, exist_ok=True)
    C.frozen()
    free0 = C.assert_disk(f"before {a.stage}")
    _watchdog()
    _monitor(C.OOS_LOGS / f"daemons_during_{a.stage}.jsonl")
    t0 = time.time()
    log(f"[{a.stage}] start {C.stamp()} free {free0:.2f} GiB env {RUN_ENV}")
    with unlock.scope17():
        if a.stage == "m1":
            from sports.ingest.cities import resolve_cities
            from sports.ingest.pipeline import KALSHI_CANDLE_RATE, run_ingest

            assert KALSHI_CANDLE_RATE <= float(os.environ["SPORTS_KALSHI_CANDLE_RATE"])
            cities = resolve_cities(list(C.SERIES))
            assert sorted(c.station_id for c in cities) == sorted(C.STATIONS)
            assert {c.series_ticker: c.station_id for c in cities} == C.SERIES_STATION
            res = run_ingest(cities, C.WEATHER_START, C.SCORE_END, C.OOS_DB, cache_dir=C.OOS_CACHE,
                             kalshi_start=C.SCORE_START)
        else:
            from sports.ingest.m3 import run_m3_ingest

            res = run_m3_ingest(C.OOS_DB, cache_dir=C.OOS_CACHE)
    free1 = C.free_gib()
    res = {"stage": a.stage, "finished": C.stamp(), "seconds": round(time.time() - t0, 1),
           "free_gib_before": round(free0, 2), "free_gib_after": round(free1, 2), "daemons": daemon_heartbeats(),
           "result": res}
    (C.OOS_LOGS / f"ingest_{a.stage}.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + "\n")
    log(json.dumps(res, indent=1, sort_keys=True, default=str)[:6000])
    log(f"[{a.stage}] done {time.time() - t0:.0f}s free {free1:.2f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
