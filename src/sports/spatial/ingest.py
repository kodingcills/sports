"""Ingest KPHL / KXHIGHPHIL and KLAX / KXHIGHLAX into isolated storage, with the development ingest code unchanged.

    python -m sports.spatial.ingest m1      # Kalshi markets + hourly candles, IEM obs / CLI / DSM, NODD HRRR / NBM / GEFS
    python -m sports.spatial.ingest m3      # IEM MOS guidance, AIGFS, Kalshi 1-minute candles, snapshots / spines
    python -m sports.spatial.ingest lamp    # NOAA MDL hourly LAMP archive (streamed in memory)
    python -m sports.spatial.ingest ifs     # ECMWF IFS 00Z / 12Z byte ranges (Google Cloud mirror, in memory)

Every stage runs inside ``unlock.scope()`` and writes only under ``config.OOS_DIR`` (store ``sports_oos.duckdb``,
HTTP cache ``cache/``, side stores ``v12_*_oos.duckdb``). The slice is climate dates 2024-12-19 .. 2026-08-20 (the
development frame's span, so the 30-day station features are built exactly as for the development stations); the
store filter of the frame builder drops every row available after 2026-08-21 04:00 UTC or dated after 2026-08-20
before anything is featurised. Raw GRIB / gzip bytes never touch the disk (the NODD reader caches only the point
values, the LAMP / IFS readers keep nothing). A watchdog stops the process if free space on /System/Volumes/Data
falls below 5 GiB. Kalshi is read with GET requests only; no order endpoint exists in this code.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time

from . import config as C
from . import unlock


def _watchdog(period_s: float = 20.0) -> None:
    def run():
        while True:
            f = C.free_gib()
            if f < C.MIN_FREE_GIB:
                print(f"DISK WATCHDOG: {f:.2f} GiB free < {C.MIN_FREE_GIB} GiB, aborting", flush=True)
                os._exit(3)
            time.sleep(period_s)

    threading.Thread(target=run, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.spatial.ingest")
    p.add_argument("stage", choices=["m1", "m3", "lamp", "ifs"])
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    C.OOS_DIR.mkdir(parents=True, exist_ok=True)
    C.OOS_LOGS.mkdir(parents=True, exist_ok=True)
    C.frozen()
    free0 = C.assert_disk(f"before {a.stage}")
    _watchdog()
    t0 = time.time()
    log(f"[{a.stage}] start {C.stamp()} free {free0:.2f} GiB")
    with unlock.scope():
        if a.stage == "m1":
            from sports.ingest.cities import resolve_cities
            from sports.ingest.pipeline import run_ingest

            cities = resolve_cities(list(C.CITY_NAMES))
            assert sorted(c.station_id for c in cities) == sorted(C.STATIONS)
            res = run_ingest(cities, C.INGEST_START, C.SCORE_END, C.OOS_DB, cache_dir=C.OOS_CACHE)
        elif a.stage == "m3":
            from sports.ingest.m3 import run_m3_ingest

            res = run_m3_ingest(C.OOS_DB, cache_dir=C.OOS_CACHE)
        elif a.stage == "lamp":
            from sports.v12 import ingest as I

            os.environ.setdefault("OMP_NUM_THREADS", "2")
            res = I.ingest_lamp(store=C.OOS_LAMP, start=I.guard.DATA_FIRST, end=C.SCORE_END, workers=2, log=log,
                                stations=C.STATIONS)
        else:
            from sports.v12 import ingest as I

            os.environ.setdefault("OMP_NUM_THREADS", "2")
            res = I.ingest_ifs(store=C.OOS_IFS, start=I.guard.DATA_FIRST, end=C.SCORE_END, workers=10, log=log,
                               stations=C.STATIONS)
    free1 = C.free_gib()
    res = {"stage": a.stage, "started": C.stamp(), "seconds": round(time.time() - t0, 1),
           "free_gib_before": round(free0, 2), "free_gib_after": round(free1, 2), "result": res}
    (C.OOS_LOGS / f"ingest_{a.stage}.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + "\n")
    log(json.dumps(res, indent=1, sort_keys=True, default=str)[:6000])
    log(f"[{a.stage}] done {time.time() - t0:.0f}s free {free1:.2f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
