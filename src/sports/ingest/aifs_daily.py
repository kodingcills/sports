"""ECMWF Open Data AIFS daily logger (Milestone 3): live capture of 2 m temperature at the 5 stations.

    python -m sports.ingest.aifs_daily --db data/aifs.duckdb [--date 2026-12-19] [--cycle 0]

ECMWF publishes the AIFS single-model forecast openly (CC-BY-4.0, no key) at
``https://data.ecmwf.int/forecasts/YYYYMMDD/HHz/aifs-single/0p25/oper/YYYYMMDDHH0000-{step}h-oper-fc.grib2``
with a JSON-lines ``.index`` per file (``param``, ``levtype``, ``_offset``, ``_length``). The archive
keeps only the last few days, so history cannot be backfilled: this logger is meant to run daily
(cron / launchd) and build the point-in-time AIFS record going forward.

For each requested cycle and step (default 0..54 h every 6 h) it reads the index, fetches only the
``2t`` (``levtype = sfc``) message with an HTTP Range request (206 required), decodes it with eccodes
and stores the nearest-grid-point value per station in ``aifs_point_forecasts``. Point-in-time stamp:
``available_at_ts = first_seen_ts`` = the UTC time this logger had the bytes (a measured live arrival,
never the cycle time). Rows are keyed by (init, step, station); re-runs keep the first sighting.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

import duckdb

from .cities import CITIES, City
from .http import CachedClient, HttpError
from .noaa import _ECCODES_LOCK, GridIndex

log = logging.getLogger("sports.ingest.aifs_daily")
UTC = dt.timezone.utc
BASE = "https://data.ecmwf.int/forecasts"
MODEL = "aifs-single"
DEFAULT_STEPS = tuple(range(0, 55, 6))
DDL = """CREATE TABLE IF NOT EXISTS aifs_point_forecasts (
    init_ts TIMESTAMP NOT NULL, step_h INTEGER NOT NULL, valid_ts TIMESTAMP NOT NULL, station_id VARCHAR NOT NULL,
    param VARCHAR NOT NULL, value_k DOUBLE NOT NULL, url VARCHAR NOT NULL, byte_range VARCHAR NOT NULL,
    first_seen_ts TIMESTAMP NOT NULL, available_at_ts TIMESTAMP NOT NULL,
    CHECK (valid_ts = init_ts + to_hours(step_h)), CHECK (available_at_ts = first_seen_ts),
    PRIMARY KEY (init_ts, step_h, station_id, param))"""


def file_url(init: dt.datetime, step: int, model: str = MODEL) -> str:
    return (f"{BASE}/{init:%Y%m%d}/{init:%H}z/{model}/0p25/oper/"
            f"{init:%Y%m%d%H}0000-{step}h-oper-fc.grib2")


def parse_index(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def select_2t(entries: list[dict]) -> dict:
    hits = [e for e in entries if e.get("param") == "2t" and e.get("levtype") == "sfc"]
    if len(hits) != 1:
        raise LookupError(f"expected one 2t/sfc message, found {len(hits)}")
    return hits[0]


def decode_points(blob: bytes, grid: GridIndex, stations: list[str]) -> dict[str, float]:
    import eccodes

    with _ECCODES_LOCK:
        gid = eccodes.codes_new_from_message(blob)
        try:
            pts = grid.lookup(gid)
            vals = eccodes.codes_get_values(gid)
            return {s: float(vals[pts[s]["index"]]) for s in stations}
        finally:
            eccodes.codes_release(gid)


def log_cycle(con: duckdb.DuckDBPyConnection, client: CachedClient, init: dt.datetime, cities: list[City],
              steps=DEFAULT_STEPS, now=None) -> dict:
    con.execute(DDL)
    grid = GridIndex(cities, client.cache_path("aifs"))
    stations = [c.station_id for c in cities]
    st = {"init": init.isoformat(), "steps_ok": 0, "steps_missing": 0, "rows_new": 0}
    for step in steps:
        url = file_url(init, step)
        try:
            idx = client.fetch(url[:-len(".grib2")] + ".index", allow_status=(404, 403))
        except HttpError as e:
            log.warning("index %s: %s", url, e)
            st["steps_missing"] += 1
            continue
        if idx.status_code != 200:
            st["steps_missing"] += 1
            continue
        e = select_2t(parse_index(idx.text))
        a, n = int(e["_offset"]), int(e["_length"])
        rng = f"bytes={a}-{a + n - 1}"
        r = client.fetch(url, headers={"Range": rng})
        if r.status_code != 206:
            raise HttpError(url, r.status_code, b"expected 206 Partial Content")
        seen = (now() if now else dt.datetime.now(UTC)).replace(tzinfo=None, microsecond=0)
        vals = decode_points(r.content, grid, stations)
        valid = init + dt.timedelta(hours=step)
        before = con.execute("SELECT count(*) FROM aifs_point_forecasts").fetchone()[0]
        con.executemany("INSERT OR IGNORE INTO aifs_point_forecasts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [(init.replace(tzinfo=None), step, valid.replace(tzinfo=None), s, "2t", v, url, rng, seen, seen)
                         for s, v in vals.items()])
        st["rows_new"] += con.execute("SELECT count(*) FROM aifs_point_forecasts").fetchone()[0] - before
        st["steps_ok"] += 1
    return st


def latest_cycle(now: dt.datetime) -> dt.datetime:
    """Newest 00/06/12/18Z cycle at least 7 h old (AIFS open data usually lands 5-7 h after init)."""
    t = now - dt.timedelta(hours=7)
    return t.replace(hour=t.hour - t.hour % 6, minute=0, second=0, microsecond=0)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.ingest.aifs_daily", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default="data/aifs.duckdb")
    p.add_argument("--date", type=dt.date.fromisoformat, default=None, help="cycle date (default: latest)")
    p.add_argument("--cycle", type=int, choices=(0, 6, 12, 18), default=None)
    p.add_argument("--steps", type=int, nargs="+", default=list(DEFAULT_STEPS))
    p.add_argument("--cache-dir", default=None, help="grid-index cache (default: <db dir>/cache)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    now = dt.datetime.now(UTC)
    init = latest_cycle(now)
    if a.date is not None:
        init = dt.datetime.combine(a.date, dt.time(a.cycle or 0), tzinfo=UTC)
    db = Path(a.db)
    db.parent.mkdir(parents=True, exist_ok=True)
    client = CachedClient(Path(a.cache_dir) if a.cache_dir else db.parent / "cache", per_second=5.0)
    con = duckdb.connect(str(db))
    try:
        st = log_cycle(con, client, init, list(CITIES.values()), tuple(a.steps))
    finally:
        con.close()
    print(json.dumps(st, indent=1))
    return 0 if st["steps_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
