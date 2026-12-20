"""Challenger v1.1 ingestion: NWS Area Forecast Discussions (IEM AFOS) and NBM quantile-mapped TMAX percentiles.

Both write to the git-ignored side store ``data/v11_features.duckdb`` (never to ``data/sports.duckdb``,
which is only ever opened read-only) and cache raw responses under ``data/v11_cache/``. Every request
is bounded by ``guard`` to development dates and development stations / offices.

AFD (verified 2026-12-19, see reports/challenger-v1-1-dev.md):
    ``https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py?pil=AFD<WFO>&fmt=zip&limit=9999&order=asc
    &sdate=<YYYY-MM-DD>T00:00Z&edate=<YYYY-MM-DD>T00:00Z`` -- one zip entry per product, file name
    ``AFD<WFO>_<YYYYMMDDHHMM>.txt`` (the IEM ``entered`` time, equal to the WMO header DDHHMM on every
    sampled product). Offices: OKX (KNYC), LOT (KMDW), MFL (KMIA), EWX (KAUS), BOU (KDEN).
    ``issued_utc`` = WMO header DDHHMM anchored to the file-name time (``iem.issuance_ts``);
    ``available_at_ts = issued_utc + AFD_LAG`` (15 min: the WMO header is stamped when the product is
    composed, transmission over NWWS / NOAAPort follows within minutes; no first-seen arrival times
    exist for the archive, so a conservative margin is used). IEM asks for spaced requests (0.25 req/s).

NBM qmd (NODD ``noaa-nbm-grib2-pds``):
    ``blend.<YYYYMMDD>/<CC>/qmd/blend.t<CC>z.qmd.f<FFF>.co.grib2`` (+ ``.idx``). The daytime-maximum
    window ends 06Z on D+1 for every cycle of D: 00Z f030 ``12-30 hour max fcst``, 06Z f024
    ``6-24 hour max fcst``, 12Z f018 ``0-18 hour max fcst``; 99 percentile levels per window
    (``TMP:2 m above ground:<w> hour max fcst:<q>% level``). Pulled: q = 10, 25, 50, 75, 90 for the
    five development stations (nearest grid point, NBM alternative row scanning handled as in
    ``ingest.noaa``). ``available_at_ts = init_ts + PUBLISH_LAG_SECONDS['NBM_QMD']`` (31,446 s =
    p99 + 10 min of the probe-2 recent-window lag; S3 LastModified is never used for history).
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import email.utils
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import duckdb
import pandas as pd

from sports.contracts.schemas import PUBLISH_LAG_SECONDS
from sports.ingest import iem
from sports.ingest.cities import CITIES
from sports.ingest.http import CachedClient, HttpError, _atomic_write
from sports.ingest.noaa import NBM_BUCKET, GridIndex, parse_idx

from . import guard

UTC = dt.timezone.utc
REPO = Path(__file__).resolve().parents[3]
V11_DATA = REPO / "data"
V11_CACHE = V11_DATA / "v11_cache"
V11_STORE = V11_DATA / "v11_features.duckdb"
AFD_LAG = dt.timedelta(minutes=15)
AFD_FIRST_DAY = dt.date(2024, 12, 17)  # two days before the store's first climate date
QMD_LEVELS = (10, 25, 50, 75, 90)
QMD_CYCLES = {0: (12, 30), 6: (6, 24), 12: (0, 18)}  # cycle hour -> (window start h, window end h = fxx)
LEVEL_2M = "2 m above ground"
IEM_RATE = 0.25
_LOCK = threading.Lock()

AFD_DDL = """CREATE TABLE IF NOT EXISTS afd_products (
    wfo VARCHAR NOT NULL, pil VARCHAR NOT NULL, product_name VARCHAR NOT NULL, issued_utc TIMESTAMP NOT NULL,
    wmo_header VARCHAR, bbb VARCHAR, raw_text VARCHAR NOT NULL, raw_text_sha256 VARCHAR NOT NULL,
    available_at_ts TIMESTAMP NOT NULL)"""
QMD_DDL = """CREATE TABLE IF NOT EXISTS nbm_qmd (
    source VARCHAR, member VARCHAR, station_id VARCHAR, init_ts TIMESTAMP, fxx INTEGER, valid_ts TIMESTAMP,
    var VARCHAR, level VARCHAR, quantile DOUBLE, value DOUBLE, s3_key VARCHAR, s3_last_modified_ts TIMESTAMP,
    publish_lag_s INTEGER, available_at_ts TIMESTAMP)"""


def dev_cities():
    out = [c for c in CITIES.values() if c.station_id in guard.DEV_STATIONS]
    for c in out:
        guard.assert_station(c.station_id)
    return out


# --------------------------------------------------------------------------
# AFD
# --------------------------------------------------------------------------
def parse_afd(name: str, text: str, wfo: str) -> dict:
    issued, hdr, bbb = iem.issuance_ts(name, text)
    body = text.replace("\r", "")
    return {"wfo": wfo, "pil": f"AFD{wfo}", "product_name": name.rsplit("/", 1)[-1],
            "issued_utc": issued.replace(tzinfo=None), "wmo_header": hdr, "bbb": bbb, "raw_text": body,
            "raw_text_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "available_at_ts": (issued + AFD_LAG).replace(tzinfo=None)}


def ingest_afd(store: Path = V11_STORE, start: dt.date = AFD_FIRST_DAY, end: dt.date = guard.DEV_END,
               log=print) -> dict:
    guard.assert_dev_range(start, end, "AFD request")
    client = CachedClient(V11_CACHE, per_second=IEM_RATE, timeout=300.0)
    hi_excl = end + dt.timedelta(days=1)  # products up to 2026-08-21 00:00Z (last snapshot 2026-08-20 23:00Z)
    rows, stats = [], {}
    for st in guard.DEV_STATIONS:
        wfo = guard.assert_wfo(guard.DEV_WFO[st])
        prods = iem.afos_products(client, f"AFD{wfo}", start, hi_excl)
        parsed = [parse_afd(n, t, wfo) for n, t in prods]
        df = pd.DataFrame(parsed)
        df = df[df["issued_utc"] < pd.Timestamp(hi_excl)]
        df = df.drop_duplicates(["wfo", "issued_utc", "raw_text_sha256"])
        guard.assert_frame_ts(df, "available_at_ts", f"AFD{wfo}")
        stats[wfo] = {"products": int(len(df)), "first": str(df["issued_utc"].min()),
                      "last": str(df["issued_utc"].max()),
                      "median_gap_h": float(df["issued_utc"].sort_values().diff().dt.total_seconds().median() / 3600)}
        rows.append(df)
        log(f"AFD{wfo}: {stats[wfo]}")
    allr = pd.concat(rows, ignore_index=True)
    store.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(guard.assert_path(store)))
    con.execute(AFD_DDL)
    con.execute("DELETE FROM afd_products")
    con.register("_a", allr)
    con.execute("INSERT INTO afd_products SELECT wfo, pil, product_name, issued_utc, wmo_header, bbb, raw_text, "
                "raw_text_sha256, available_at_ts FROM _a")
    con.close()
    stats["client"] = dict(client.stats)
    return stats


# --------------------------------------------------------------------------
# NBM qmd percentiles
# --------------------------------------------------------------------------
def qmd_key(day: dt.date, cyc: int) -> tuple[str, int, str]:
    a, fxx = QMD_CYCLES[cyc]
    key = f"blend.{day:%Y%m%d}/{cyc:02d}/qmd/blend.t{cyc:02d}z.qmd.f{fxx:03d}.co.grib2"
    return key, fxx, f"{a}-{fxx} hour max fcst"


def _extract_qmd(job: tuple[str, int]) -> dict:
    """One (day, cycle) file: five percentile messages by separate byte ranges; cached as JSON."""
    import eccodes

    day = dt.date.fromisoformat(job[0])
    cyc = job[1]
    guard.assert_dev_date(day, "NBM qmd cycle date")
    key, fxx, window = qmd_key(day, cyc)
    cache = V11_CACHE / "nbm_qmd" / f"{day:%Y%m%d}" / f"{cyc:02d}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    client = CachedClient(V11_CACHE, per_second=20.0, timeout=120.0, pool=8)
    cities = dev_cities()
    stations = [c.station_id for c in cities]
    url = f"{NBM_BUCKET}/{key}"
    idx = client.get(f"nbm_qmd_idx/{key}.idx", url + ".idx", allow_status=(403, 404)).decode()
    if not idx:
        d = {"missing": True, "s3_key": key}
        _atomic_write(cache, json.dumps(d).encode())
        return d
    recs = parse_idx(idx)
    grid = GridIndex(cities, V11_CACHE / "nbm_qmd_grid")
    values, lm = {}, None
    for q in QMD_LEVELS:
        hit = [r for r in recs if r["var"] == "TMP" and r["level"] == LEVEL_2M and r["fcst"] == window
               and r["tail"] == f"{q}% level"]
        if len(hit) != 1:
            raise LookupError(f"{key}: expected one {window} {q}% message, found {len(hit)}")
        r0 = hit[0]
        rng = f"bytes={r0['start']}-{'' if r0['end'] is None else r0['end']}"
        resp = client.fetch(url, headers={"Range": rng})
        if resp.status_code != 206:
            raise HttpError(url, resp.status_code, b"expected 206")
        lm = resp.headers.get("Last-Modified") or lm
        gid = eccodes.codes_new_from_message(resp.content)
        try:
            if int(eccodes.codes_get(gid, "alternativeRowScanning")):
                eccodes.codes_set(gid, "swapScanningAlternativeRows", 1)
            pts = grid.lookup(gid)
            vals = eccodes.codes_get_values(gid)
            values[str(q)] = {s: float(vals[pts[s]["index"]]) for s in stations}
        finally:
            eccodes.codes_release(gid)
    d = {"s3_key": key, "fxx": fxx, "window": window, "values": values,
         "last_modified": email.utils.parsedate_to_datetime(lm).astimezone(UTC).isoformat() if lm else None}
    _atomic_write(cache, json.dumps(d, sort_keys=True).encode())
    return d


def qmd_rows(day: dt.date, cyc: int, d: dict) -> list[dict]:
    if d.get("missing"):
        return []
    init = dt.datetime.combine(day, dt.time(cyc))
    lm = pd.Timestamp(d["last_modified"]).tz_convert("UTC").tz_localize(None) if d.get("last_modified") else None
    lag = PUBLISH_LAG_SECONDS["NBM_QMD"]
    out = []
    for q, by in d["values"].items():
        for s, v in by.items():
            out.append({"source": "NBM_QMD", "member": "det", "station_id": guard.assert_station(s), "init_ts": init,
                        "fxx": int(d["fxx"]), "valid_ts": init + dt.timedelta(hours=int(d["fxx"])), "var": "TMAX",
                        "level": LEVEL_2M, "quantile": int(q) / 100.0, "value": v, "s3_key": d["s3_key"],
                        "s3_last_modified_ts": lm, "publish_lag_s": lag,
                        "available_at_ts": init + dt.timedelta(seconds=lag)})
    return out


def ingest_qmd(store: Path = V11_STORE, start: dt.date = guard.DATA_START, end: dt.date = guard.DEV_END,
               workers: int = 3, log=print) -> dict:
    guard.assert_dev_range(start, end, "NBM qmd request")
    days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    jobs = [(d.isoformat(), c) for d in days for c in QMD_CYCLES]
    t0 = time.time()
    results: dict[tuple, dict] = {}
    with cf.ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_extract_qmd, j): j for j in jobs}
        for i, fu in enumerate(cf.as_completed(futs)):
            results[futs[fu]] = fu.result()
            if (i + 1) % 100 == 0:
                log(f"qmd {i + 1}/{len(jobs)} files, {time.time() - t0:.0f}s")
    rows = [r for (d, c), v in sorted(results.items()) for r in qmd_rows(dt.date.fromisoformat(d), c, v)]
    df = pd.DataFrame(rows)
    guard.assert_frame_ts(df, "available_at_ts", "nbm_qmd")
    con = duckdb.connect(str(guard.assert_path(store)))
    con.execute(QMD_DDL)
    con.execute("DELETE FROM nbm_qmd")
    con.register("_q", df)
    con.execute("INSERT INTO nbm_qmd SELECT * FROM _q")
    con.close()
    missing = sorted(v["s3_key"] for v in results.values() if v.get("missing"))
    return {"files": len(jobs), "missing_files": len(missing), "missing_keys": missing[:20], "rows": int(len(df)),
            "first_init": str(df["init_ts"].min()), "last_init": str(df["init_ts"].max()),
            "seconds": round(time.time() - t0, 1)}


def load_side_tables(dev: duckdb.DuckDBPyConnection, store: Path = V11_STORE) -> dict:
    """Copy the v1.1 side tables into an in-memory development store (guarded).

    ``afd_products`` becomes a point-in-time table of its own; NBM qmd rows join ``nwp_point_forecasts``
    (source ``NBM_QMD``), so both are covered by the G1 future perturbation."""
    side = duckdb.connect(str(guard.assert_path(store)), read_only=True)
    tabs = {r[0] for r in side.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    cut = guard.DEV_DATA_CUTOFF.replace(tzinfo=None)
    out = {}
    if "afd_products" in tabs:
        a = side.execute("SELECT * FROM afd_products WHERE available_at_ts <= ? ORDER BY wfo, issued_utc",
                         [cut]).df()
        dev.execute(AFD_DDL)
        dev.register("_a", a)
        dev.execute("INSERT INTO afd_products SELECT * FROM _a")
        dev.unregister("_a")
        out["afd_products"] = int(len(a))
    if "nbm_qmd" in tabs:
        q = side.execute("SELECT * FROM nbm_qmd WHERE available_at_ts <= ?", [cut]).df()
        cols = [r[0] for r in dev.execute("DESCRIBE nwp_point_forecasts").fetchall()]
        dev.register("_q", q)
        dev.execute(f"INSERT INTO nwp_point_forecasts ({', '.join(cols)}) SELECT {', '.join(cols)} FROM _q")
        dev.unregister("_q")
        out["nbm_qmd_rows"] = int(len(q))
    side.close()
    guard.assert_dev_store(dev)
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m sports.v11.ingest")
    p.add_argument("what", choices=["afd", "qmd"])
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    res = ingest_afd(log=log) if a.what == "afd" else ingest_qmd(workers=a.workers, log=log)
    log(json.dumps(res, indent=1, default=str))
    (V11_CACHE / f"ingest_{a.what}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
