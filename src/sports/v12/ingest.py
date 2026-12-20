"""Challenger v1.2 ingestion: NOAA MDL hourly GFS LAMP archive and ECMWF IFS 0.25 deg open data (00Z / 12Z).

Both write compact point tables for the five development stations to git-ignored side stores in this
checkout (``data/v12_lamp.duckdb``, ``data/v12_ifs.duckdb``). Raw bytes are never written to disk: every
``.gz`` month file and every GRIB message is downloaded into memory, reduced to the five stations and
dropped. ``data/sports.duckdb`` is never opened here.

LAMP (verified 2026-12-20): ``https://lamp.mdl.nws.noaa.gov/lamp/Data/archives/lmp_lavtxt.<YYYYMM>.<HHMM>z.gz``,
one file per cycle and month holding every station's text bulletin of that cycle. Only the cycles that can
be the newest or the second-newest bulletin at a fixed-clock decision are fetched: decisions fall on UTC
hours 10..23 and 00 (06/10/14/17 local civil time at the five stations), so cycles ``HH:30Z`` for HH in
08..23 (``LAMP_CYCLES``). Each bulletin header (``KNYC   GFS LAMP GUIDANCE   7/01/2025  1230 UTC``) is
matched only for the five station ids; every other station is skipped unparsed. A bulletin dated before
``DATA_FIRST`` or after ``DEV_END`` (the August 2026 file also holds 21-31 August) is dropped at the header.
Kept per station, cycle and valid hour: TMP, DPT (F), CLD (CL/FW/SC/BK/OV), CIG category (1..8); the
bulletin's missing-value sentinel 999 becomes NULL (``clean_lamp_store`` applies the same rule to a store
written before the rule existed).
``available_at_ts = cycle + 10 min`` (``guard.LAMP_LAG_S``; the bulletin is on the server at HH:36Z).

IFS (verified 2026-12-20): objects ``<YYYYMMDD>/<CC>z/ifs/0p25/oper/<YYYYMMDD><CC>0000-<S>h-oper-fc.{index,grib2}``.
The AWS bucket ``ecmwf-forecasts`` answered HTTP 503 SlowDown to every request at <= 0.5 req/s on
2026-12-20, so the Google Cloud public mirror of the same objects (``storage.googleapis.com/ecmwf-open-data``)
is read instead; its ``.index`` files are byte-identical to the AWS ones (checked) and ``verify_mirror``
compares GRIB message bytes when AWS answers. Per cycle only the daytime 3-hour maxima ``mx2t3`` whose
windows cover 15Z..24Z of the target day, plus ``2t`` / ``2d`` at the 21Z step, are range-fetched
(``IFS_STEPS``); the 12Z cycle of D also serves D+1 (except for D = ``DEV_END``). Nearest grid point to each
station. ``available_at_ts`` = 08:45Z (00Z) / 19:45Z (12Z) of the cycle date (``guard.IFS_LAG_S``).
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import gzip
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from sports.ingest.cities import CITIES, SPATIAL_OOS_CITIES

from . import guard

REPO = Path(__file__).resolve().parents[3]
V12_DATA = REPO / "data"
V12_CACHE = V12_DATA / "v12_cache"
LAMP_STORE = V12_DATA / "v12_lamp.duckdb"
IFS_STORE = V12_DATA / "v12_ifs.duckdb"
UA = "sports-benchmark/0.1 (research; python-urllib)"

LAMP_URL = "https://lamp.mdl.nws.noaa.gov/lamp/Data/archives/lmp_lavtxt.{ym}.{hh:02d}30z.gz"
LAMP_CYCLES = tuple(range(8, 24))
LAMP_FIELDS = ("TMP", "DPT", "CLD", "CIG")
CLD_FRAC = {"CL": 0.0, "FW": 0.1875, "SC": 0.4375, "BK": 0.75, "OV": 1.0}

IFS_BASE = "https://storage.googleapis.com/ecmwf-open-data"
IFS_AWS = "https://ecmwf-forecasts.s3.amazonaws.com"
# cycle hour -> list of (step, target-day offset, params)
IFS_STEPS = {
    0: [(18, 0, ("mx2t3",)), (21, 0, ("mx2t3", "2t", "2d")), (24, 0, ("mx2t3",))],
    12: [(6, 0, ("mx2t3",)), (9, 0, ("mx2t3", "2t", "2d")), (12, 0, ("mx2t3",)),
         (30, 1, ("mx2t3",)), (33, 1, ("mx2t3", "2t", "2d")), (36, 1, ("mx2t3",))],
}

LAMP_DDL = """CREATE TABLE IF NOT EXISTS lamp_hourly (
    station_id VARCHAR NOT NULL, cycle_ts TIMESTAMP NOT NULL, valid_ts TIMESTAMP NOT NULL,
    tmp_f DOUBLE, dpt_f DOUBLE, cld_frac DOUBLE, cig_cat DOUBLE, available_at_ts TIMESTAMP NOT NULL)"""
LAMP_DONE_DDL = "CREATE TABLE IF NOT EXISTS lamp_files (url VARCHAR PRIMARY KEY, status VARCHAR, bulletins INTEGER, bytes BIGINT, seconds DOUBLE)"
IFS_DDL = """CREATE TABLE IF NOT EXISTS ifs_point (
    station_id VARCHAR NOT NULL, init_ts TIMESTAMP NOT NULL, cycle_hour INTEGER NOT NULL, step INTEGER NOT NULL,
    valid_ts TIMESTAMP NOT NULL, target_date DATE NOT NULL, param VARCHAR NOT NULL, value_k DOUBLE,
    grid_lat DOUBLE, grid_lon DOUBLE, available_at_ts TIMESTAMP NOT NULL)"""
IFS_DONE_DDL = "CREATE TABLE IF NOT EXISTS ifs_cycles (init_ts TIMESTAMP PRIMARY KEY, status VARCHAR, messages INTEGER, bytes BIGINT, missing VARCHAR)"


def dev_cities():
    out = [c for c in CITIES.values() if guard.station_allowed(c.station_id)]
    assert sorted(c.station_id for c in out) == sorted(guard.DEV_STATIONS)
    return out


def cities_for(stations: tuple[str, ...] = guard.DEV_STATIONS):
    """The cities of ``stations`` (default: the five development stations), each passed through the guard."""
    if tuple(stations) == guard.DEV_STATIONS:
        return dev_cities()
    pool = list(CITIES.values()) + (list(SPATIAL_OOS_CITIES.values()) if guard.unlock.active("phl_lax") else [])
    out = [c for c in pool if c.station_id in stations]
    assert sorted(c.station_id for c in out) == sorted(stations)
    for c in out:
        guard.assert_station(c.station_id)
    return out


# --------------------------------------------------------------------------
# HTTP (in memory, retries with exponential backoff + jitter)
# --------------------------------------------------------------------------
class Fetcher:
    def __init__(self, per_second: float, retries: int = 6, timeout: float = 120.0):
        self.min_gap = 1.0 / per_second
        self.retries, self.timeout = retries, timeout
        self._lock = threading.Lock()
        self._next = 0.0
        self.stats = {"requests": 0, "retries": 0, "bytes": 0, "http_errors": {}}

    def _pace(self):
        with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + self.min_gap
        if wait > 0:
            time.sleep(wait)

    def get(self, url: str, rng: tuple[int, int] | None = None) -> bytes | None:
        """Body bytes, or None on HTTP 404 (absent object). Other failures retry, then raise."""
        for k in range(self.retries + 1):
            self._pace()
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            if rng is not None:
                req.add_header("Range", f"bytes={rng[0]}-{rng[0] + rng[1] - 1}")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    b = r.read()
                with self._lock:
                    self.stats["requests"] += 1
                    self.stats["bytes"] += len(b)
                if rng is not None and len(b) != rng[1]:
                    raise IOError(f"short range read {len(b)} != {rng[1]}")
                return b
            except urllib.error.HTTPError as e:
                with self._lock:
                    self.stats["http_errors"][str(e.code)] = self.stats["http_errors"].get(str(e.code), 0) + 1
                if e.code == 404:
                    return None
                err = e
            except (urllib.error.URLError, TimeoutError, IOError, ConnectionError) as e:
                err = e
            with self._lock:
                self.stats["retries"] += 1
            time.sleep(min(60.0, 1.5 * 2 ** k) * (0.5 + random.random()))
        raise RuntimeError(f"giving up on {url}: {err}")


# --------------------------------------------------------------------------
# LAMP
# --------------------------------------------------------------------------
def _hdr_re(stations: tuple[str, ...]) -> re.Pattern:
    return re.compile(rb"^ (" + "|".join(stations).encode() + rb") +GFS LAMP GUIDANCE +(\d{1,2})/(\d{1,2})/(\d{4}) +(\d{4}) UTC",
                      re.M)


_STN_RE = "|".join(guard.DEV_STATIONS)
_HDR = _hdr_re(guard.DEV_STATIONS)
_NEXT = re.compile(rb"GFS LAMP GUIDANCE")


def months(start: dt.date, end: dt.date) -> list[str]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append(f"{y}{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


LAMP_MISSING = 999.0  # bulletin sentinel for a missing value (seen in TMP)


def _num(x: str) -> float:
    try:
        v = float(x)
    except ValueError:
        return np.nan
    return np.nan if abs(v) >= LAMP_MISSING else v


def _cells(line: str, n: int) -> list[str]:
    return [line[5 + 3 * i: 8 + 3 * i].strip() for i in range(n)]


def parse_lamp(text: bytes, stations: tuple[str, ...] = guard.DEV_STATIONS) -> list[dict]:
    """Rows of ``stations`` (default: the five development stations) from one LAMP archive file (other stations
    never parsed)."""
    rows: list[dict] = []
    hdr = _HDR if tuple(stations) == guard.DEV_STATIONS else _hdr_re(tuple(stations))
    for m in hdr.finditer(text):
        st = m.group(1).decode()
        mo, dd, yy, hhmm = int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5).decode()
        day = dt.date(yy, mo, dd)
        if not guard.date_ordinal_allowed(day.toordinal()):
            continue  # outside the development window: dropped before the block is read
        guard.assert_station(st)
        cyc = dt.datetime(yy, mo, dd, int(hhmm[:2]), int(hhmm[2:]))
        nx = _NEXT.search(text, m.end())
        block = text[m.end(): nx.start() if nx else len(text)].decode("ascii", "replace").splitlines()
        lines = {ln[1:4]: ln for ln in block if len(ln) > 5 and ln[0] == " " and ln[1:4].strip()}
        if "UTC" not in lines or "TMP" not in lines:
            continue
        hours = _cells(lines["UTC"], 25)
        n = sum(1 for h in hours if h)
        base = cyc.replace(minute=0)
        vals = {f: _cells(lines[f], n) if f in lines else [""] * n for f in LAMP_FIELDS}
        for i in range(n):
            v = base + dt.timedelta(hours=i + 1)
            if int(hours[i]) != v.hour:
                raise ValueError(f"{st} {cyc}: UTC column {i} = {hours[i]} != {v.hour}")


            rows.append({"station_id": st, "cycle_ts": cyc, "valid_ts": v, "tmp_f": _num(vals["TMP"][i]),
                         "dpt_f": _num(vals["DPT"][i]), "cld_frac": CLD_FRAC.get(vals["CLD"][i], np.nan),
                         "cig_cat": _num(vals["CIG"][i]),
                         "available_at_ts": cyc + dt.timedelta(seconds=guard.LAMP_LAG_S)})
    return rows


def clean_lamp_store(store: Path = LAMP_STORE) -> dict:
    """Apply the 999 missing-value rule of ``_num`` to an existing store (idempotent)."""
    con = duckdb.connect(str(guard.assert_path(store)))
    n = {}
    for c in ("tmp_f", "dpt_f", "cig_cat"):
        n[c] = int(con.execute(f"SELECT count(*) FROM lamp_hourly WHERE abs({c}) >= ?", [LAMP_MISSING]).fetchone()[0])
        con.execute(f"UPDATE lamp_hourly SET {c} = NULL WHERE abs({c}) >= ?", [LAMP_MISSING])
    con.close()
    return n


def ingest_lamp(store: Path = LAMP_STORE, start: dt.date = guard.DATA_FIRST, end: dt.date = guard.DEV_END,
                workers: int = 2, log=print, stations: tuple[str, ...] = guard.DEV_STATIONS) -> dict:
    for st in stations:
        guard.assert_station(st)
    guard.assert_date(start, "LAMP start")
    guard.assert_date(end, "LAMP end")
    store.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(guard.assert_path(store)))
    con.execute(LAMP_DDL)
    con.execute(LAMP_DONE_DDL)
    done = {r[0] for r in con.execute("SELECT url FROM lamp_files WHERE status IN ('ok', 'absent')").fetchall()}
    jobs = [LAMP_URL.format(ym=ym, hh=hh) for ym in months(start, end) for hh in LAMP_CYCLES]
    todo = [u for u in jobs if u not in done]
    fe = Fetcher(per_second=2.0)
    t0 = time.time()
    lock = threading.Lock()

    def one(url: str):
        t = time.time()
        gz = fe.get(url)
        if gz is None:
            return url, None, 0, time.time() - t
        raw = gzip.decompress(gz)
        nbytes = len(gz)
        del gz
        rows = parse_lamp(raw, stations)
        del raw
        return url, rows, nbytes, time.time() - t

    with cf.ThreadPoolExecutor(workers) as ex:
        for i, (url, rows, nb, sec) in enumerate(ex.map(one, todo)):
            with lock:
                if rows is None:
                    con.execute("INSERT OR REPLACE INTO lamp_files VALUES (?, 'absent', 0, 0, ?)", [url, sec])
                else:
                    df = pd.DataFrame(rows)
                    if len(df):
                        df = df[(df["cycle_ts"].dt.date >= start) & (df["cycle_ts"].dt.date <= end)]
                        guard.assert_source_frame(df, "lamp rows", "cycle_ts")
                        con.register("_l", df)
                        con.execute("INSERT INTO lamp_hourly SELECT station_id, cycle_ts, valid_ts, tmp_f, dpt_f, "
                                    "cld_frac, cig_cat, available_at_ts FROM _l")
                        con.unregister("_l")
                    nbul = int(df[["station_id", "cycle_ts"]].drop_duplicates().shape[0]) if len(df) else 0
                    con.execute("INSERT OR REPLACE INTO lamp_files VALUES (?, 'ok', ?, ?, ?)", [url, nbul, nb, sec])
            if i % 20 == 0 or i == len(todo) - 1:
                log(f"LAMP {i + 1}/{len(todo)} {url.rsplit('/', 1)[1]} {time.time() - t0:.0f}s {fe.stats}")
    out = lamp_coverage(con, start, end)
    out.update({"files_requested": len(jobs), "files_fetched_this_run": len(todo), "http": fe.stats,
                "seconds": round(time.time() - t0, 1)})
    con.close()
    return out


def lamp_coverage(con, start: dt.date, end: dt.date) -> dict:
    st = con.execute("""SELECT status, count(*), sum(bytes) FROM lamp_files GROUP BY 1""").fetchall()
    per = con.execute("""SELECT station_id, count(DISTINCT cycle_ts), count(*), min(cycle_ts), max(cycle_ts)
                         FROM lamp_hourly GROUP BY 1 ORDER BY 1""").fetchall()
    days = (end - start).days + 1
    expected = days * len(LAMP_CYCLES)
    miss = con.execute("""
        WITH c AS (SELECT DISTINCT cycle_ts FROM lamp_hourly),
             g AS (SELECT unnest(generate_series(?::TIMESTAMP, ?::TIMESTAMP, INTERVAL 1 HOUR)) AS t)
        SELECT g.t + INTERVAL 30 MINUTE AS cyc FROM g LEFT JOIN c ON c.cycle_ts = g.t + INTERVAL 30 MINUTE
        WHERE hour(g.t) BETWEEN ? AND ? AND c.cycle_ts IS NULL ORDER BY 1""",
                       [dt.datetime.combine(start, dt.time(0)), dt.datetime.combine(end, dt.time(23)),
                        min(LAMP_CYCLES), max(LAMP_CYCLES)]).fetchall()
    stn_miss = con.execute("""
        WITH c AS (SELECT DISTINCT cycle_ts FROM lamp_hourly), s AS (SELECT DISTINCT station_id FROM lamp_hourly)
        SELECT s.station_id, count(*) FROM c CROSS JOIN s
        LEFT JOIN (SELECT DISTINCT station_id, cycle_ts FROM lamp_hourly) h USING (station_id, cycle_ts)
        WHERE h.cycle_ts IS NULL GROUP BY 1 ORDER BY 1""").fetchall()
    return {"files": {s: {"n": n, "bytes": int(b or 0)} for s, n, b in st},
            "stations": {s: {"cycles": a, "rows": b, "first": str(c), "last": str(d)} for s, a, b, c, d in per},
            "expected_cycles": expected, "missing_cycles": len(miss),
            "missing_cycle_list": [str(m[0]) for m in miss[:200]],
            "station_cycle_gaps": {s: n for s, n in stn_miss}}


# --------------------------------------------------------------------------
# IFS
# --------------------------------------------------------------------------
class Grid:
    """Nearest 0.25 deg grid index of each development station (checked against eccodes on the first field)."""

    def __init__(self, stations: tuple[str, ...] = guard.DEV_STATIONS):
        self.stations = tuple(stations)
        self.idx: dict[str, int] | None = None
        self.latlon: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def ensure(self, gid) -> dict[str, int]:
        import eccodes as ec

        with self._lock:
            if self.idx is not None:
                return self.idx
            ni, nj = ec.codes_get(gid, "Ni"), ec.codes_get(gid, "Nj")
            la0, lo0 = ec.codes_get(gid, "latitudeOfFirstGridPointInDegrees"), ec.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
            di, dj = ec.codes_get(gid, "iDirectionIncrementInDegrees"), ec.codes_get(gid, "jDirectionIncrementInDegrees")
            idx = {}
            for c in cities_for(self.stations):
                j = int(round((la0 - c.lat) / dj))
                i = int(round(((c.lon - lo0) % 360.0) / di)) % ni
                k = j * ni + i
                near = ec.codes_grib_find_nearest(gid, c.lat, c.lon)[0]
                if int(near["index"]) != k:
                    raise ValueError(f"grid index mismatch {c.station_id}: {k} vs eccodes {near['index']}")
                idx[c.station_id] = k
                self.latlon[c.station_id] = (float(near["lat"]), float(near["lon"]))
            assert nj * ni > max(idx.values())
            self.idx = idx
            return idx


def ifs_key(day: dt.date, cyc: int, step: int, ext: str) -> str:
    return f"{day:%Y%m%d}/{cyc:02d}z/ifs/0p25/oper/{day:%Y%m%d}{cyc:02d}0000-{step}h-oper-fc.{ext}"


def ifs_jobs(start: dt.date, end: dt.date) -> list[tuple[dt.date, int]]:
    out = []
    d = start
    while d <= end:
        for cyc in (0, 12):
            if d == guard.DATA_FIRST and cyc == 0:
                continue  # only the 12Z of the day before the first climate date is needed
            out.append((d, cyc))
        d += dt.timedelta(days=1)
    return out


def decode_points(msg: bytes, grid: Grid) -> dict[str, float]:
    import eccodes as ec

    gid = ec.codes_new_from_message(msg)
    try:
        idx = grid.ensure(gid)
        vals = ec.codes_get_values(gid)
        return {s: float(vals[k]) for s, k in idx.items()}
    finally:
        ec.codes_release(gid)


def fetch_ifs_cycle(day: dt.date, cyc: int, fe: Fetcher, grid: Grid, base: str = IFS_BASE) -> tuple[list[dict], dict]:
    guard.assert_date(day, "IFS cycle date")
    init = dt.datetime.combine(day, dt.time(cyc))
    avail = init + dt.timedelta(seconds=guard.IFS_LAG_S[cyc])
    rows, info = [], {"messages": 0, "bytes": 0, "missing": []}
    for step, off, params in IFS_STEPS[cyc]:
        target = day + dt.timedelta(days=off)
        if target > guard.DEV_END:
            continue  # never fetch a forecast for a target day after the development end
        idx = fe.get(f"{base}/{ifs_key(day, cyc, step, 'index')}")
        if idx is None:
            info["missing"].append(f"{step}h:index")
            continue
        ent = {}
        for line in idx.decode().splitlines():
            j = json.loads(line)
            if j.get("levtype") == "sfc" and j.get("param") in params and str(j.get("step")) == str(step):
                ent[j["param"]] = (int(j["_offset"]), int(j["_length"]))
        for p in params:
            if p not in ent:
                info["missing"].append(f"{step}h:{p}")
                continue
            msg = fe.get(f"{base}/{ifs_key(day, cyc, step, 'grib2')}", ent[p])
            if msg is None:
                info["missing"].append(f"{step}h:{p}:grib")
                continue
            info["messages"] += 1
            info["bytes"] += len(msg)
            pts = decode_points(msg, grid)
            del msg
            for st, v in pts.items():
                la, lo = grid.latlon[st]
                rows.append({"station_id": st, "init_ts": init, "cycle_hour": cyc, "step": step,
                             "valid_ts": init + dt.timedelta(hours=step), "target_date": target, "param": p,
                             "value_k": v, "grid_lat": la, "grid_lon": lo, "available_at_ts": avail})
    return rows, info


def ingest_ifs(store: Path = IFS_STORE, start: dt.date = guard.DATA_FIRST, end: dt.date = guard.DEV_END,
               workers: int = 10, per_second: float = 25.0, log=print,
               stations: tuple[str, ...] = guard.DEV_STATIONS) -> dict:
    for st in stations:
        guard.assert_station(st)
    guard.assert_date(start, "IFS start")
    guard.assert_date(end, "IFS end")
    store.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(guard.assert_path(store)))
    con.execute(IFS_DDL)
    con.execute(IFS_DONE_DDL)
    done = {pd.Timestamp(r[0]).to_pydatetime() for r in con.execute("SELECT init_ts FROM ifs_cycles WHERE status = 'ok'").fetchall()}
    jobs = [j for j in ifs_jobs(start, end) if dt.datetime.combine(j[0], dt.time(j[1])) not in done]
    fe = Fetcher(per_second=per_second)
    grid = Grid(stations)
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_ifs_cycle, d, c, fe, grid): (d, c) for d, c in jobs}
        for i, fu in enumerate(cf.as_completed(futs)):
            d, c = futs[fu]
            rows, info = fu.result()
            init = dt.datetime.combine(d, dt.time(c))
            if rows:
                df = pd.DataFrame(rows)
                guard.assert_source_frame(df, "ifs rows", "target_date")
                con.register("_r", df)
                con.execute("INSERT INTO ifs_point SELECT station_id, init_ts, cycle_hour, step, valid_ts, target_date, "
                            "param, value_k, grid_lat, grid_lon, available_at_ts FROM _r")
                con.unregister("_r")
            con.execute("INSERT OR REPLACE INTO ifs_cycles VALUES (?, ?, ?, ?, ?)",
                        [init, "ok", info["messages"], info["bytes"], ",".join(info["missing"])])
            if i % 50 == 0 or i == len(jobs) - 1:
                log(f"IFS {i + 1}/{len(jobs)} {init} {time.time() - t0:.0f}s {fe.stats}")
    out = ifs_coverage(con)
    out.update({"cycles_fetched_this_run": len(jobs), "http": fe.stats, "grid": grid.latlon,
                "seconds": round(time.time() - t0, 1), "source": IFS_BASE})
    con.close()
    return out


def ifs_coverage(con) -> dict:
    cyc = con.execute("SELECT count(*), sum(messages), sum(bytes) FROM ifs_cycles").fetchone()
    miss = con.execute("SELECT init_ts, missing FROM ifs_cycles WHERE missing <> '' ORDER BY 1").fetchall()
    per = con.execute("""SELECT param, count(DISTINCT init_ts), count(*) FROM ifs_point GROUP BY 1 ORDER BY 1""").fetchall()
    rng = con.execute("SELECT min(init_ts), max(init_ts), min(target_date), max(target_date) FROM ifs_point").fetchone()
    return {"cycles": int(cyc[0]), "messages": int(cyc[1] or 0), "bytes": int(cyc[2] or 0),
            "cycles_with_missing": len(miss), "missing": [f"{a}: {b}" for a, b in miss[:100]],
            "params": {p: {"cycles": a, "rows": b} for p, a, b in per},
            "init_range": [str(rng[0]), str(rng[1])], "target_range": [str(rng[2]), str(rng[3])]}


def verify_mirror(n: int = 6, seed: int = 20261220) -> dict:
    """Compare GRIB message bytes of the Google Cloud mirror with the AWS bucket on ``n`` random messages."""
    import hashlib

    rng = random.Random(seed)
    fe = Fetcher(per_second=0.5, retries=2)
    out = []
    jobs = ifs_jobs(guard.DATA_START, guard.DEV_END)
    for d, c in rng.sample(jobs, n):
        step = IFS_STEPS[c][1][0]
        try:
            ia = fe.get(f"{IFS_AWS}/{ifs_key(d, c, step, 'index')}")
            ig = Fetcher(per_second=5).get(f"{IFS_BASE}/{ifs_key(d, c, step, 'index')}")
        except RuntimeError as e:
            out.append({"key": ifs_key(d, c, step, "index"), "aws": f"unavailable ({e})"[:120]})
            continue
        r = {"key": ifs_key(d, c, step, "index"), "index_identical": ia == ig}
        j = next(json.loads(x) for x in ig.decode().splitlines() if json.loads(x).get("param") == "mx2t3")
        try:
            ma = fe.get(f"{IFS_AWS}/{ifs_key(d, c, step, 'grib2')}", (j["_offset"], j["_length"]))
            mg = Fetcher(per_second=5).get(f"{IFS_BASE}/{ifs_key(d, c, step, 'grib2')}", (j["_offset"], j["_length"]))
            r["mx2t3_md5_aws"] = hashlib.md5(ma).hexdigest()
            r["mx2t3_md5_gcs"] = hashlib.md5(mg).hexdigest()
            r["grib_identical"] = ma == mg
        except RuntimeError as e:
            r["grib"] = f"aws unavailable ({e})"[:120]
        out.append(r)
    return {"checks": out, "http_aws": fe.stats}


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m sports.v12.ingest")
    p.add_argument("what", choices=["lamp", "ifs", "verify", "clean-lamp"])
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    V12_CACHE.mkdir(parents=True, exist_ok=True)
    if a.what == "lamp":
        res = ingest_lamp(workers=a.workers or 2, log=log)
    elif a.what == "ifs":
        res = ingest_ifs(workers=a.workers or 10, log=log)
    elif a.what == "clean-lamp":
        res = clean_lamp_store()
    else:
        res = verify_mirror()
    log(json.dumps(res, indent=1, default=str)[:4000])
    (V12_CACHE / f"ingest_{a.what}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
