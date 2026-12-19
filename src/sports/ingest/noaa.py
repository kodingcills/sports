"""NWP point forecasts from NOAA NODD (anonymous S3) by .idx byte-range subsetting.

Pull per climate date D (all five cities share each message):

HRRR (``noaa-hrrr-bdp-pds``, ``hrrr.YYYYMMDD/conus/hrrr.tCCz.wrfsfcfFF.grib2``)
    ``TMP:2 m above ground`` at valid hours 15Z..23Z on D and 00Z on D+1
    (10 hours spanning 08-19 local standard time across ET/CT/MT), from the
    3-hourly cycles 00Z, 03Z, ..., 21Z on D (Milestone 2; Milestone 1 pulled
    06Z/12Z/18Z only). With the 107.8-min publish lag the latest available
    cycle at a decision time is at most 4 h 48 min old, and the cycle 6 h
    before it is always pulled too, so the cycle-to-cycle jump (latest minus
    the 6-h-earlier cycle) is defined at every decision time. Off-synoptic
    cycles (03Z/09Z/15Z/21Z) run to f18 only, so 03Z covers valid hours up to
    21Z. DPT / wind / cloud are not pulled: in the HRRR .idx they are separate
    non-adjacent messages (another 1.2-2.4 MB each).

GEFS 0.25 deg (``noaa-gefs-pds``, ``gefs.YYYYMMDD/CC/atmos/pgrb2sp25/ge{avg,spr}.tCCz.pgrb2s.0p25.fFFF``)
    ``TMAX:2 m above ground`` 6-h max windows ending 18Z on D and 00Z on D+1,
    from the ensemble-mean file (``geavg``, member ``mean``) and the ensemble
    std-dev file (``gespr``, member ``spread``); cycles D-1 18Z, D 00Z, 06Z
    and 12Z. Quantiles/skewness would need all 31 member files and are not
    pulled.

NBM core (``noaa-nbm-grib2-pds``, ``blend.YYYYMMDD/CC/core/blend.tCCz.core.fFFF.co.grib2``)
    ``TMAX:2 m above ground`` (12-h max ending 00Z on D+1, i.e. 12Z-00Z) and
    the adjacent ``TMAX ... ens std dev`` message (one contiguous range,
    ~4 MB): the NBM's own mean + spread. Cycles D-1 12Z (f036), D 00Z (f024),
    D 06Z (f018), D 12Z (f012). Complements GEFS: NBM ships its own calibrated
    spread in one message.

Every row gets ``available_at_ts = init_ts + PUBLISH_LAG_SECONDS[source]``
(probe-2 p99 + 10 min); the S3 ``Last-Modified`` of the range response is kept
in ``s3_last_modified_ts`` for audit only. Values are stored in GRIB units
(Kelvin). Point values are the nearest grid point to each station, found once
per grid with eccodes ``codes_grib_find_nearest`` and then read by index.

Caching: every .idx and every extracted message (five point values + audit
fields) is cached under ``data/cache/nwp``; raw GRIB bytes are discarded after
extraction, so a re-run touches no network and no GRIB decoder.
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import email.utils
import json
import logging
import threading
from dataclasses import dataclass

from sports.contracts.schemas import PUBLISH_LAG_SECONDS, NwpPointForecast, nwp_available_at

from .cities import City
from .http import CachedClient, HttpError, _atomic_write

log = logging.getLogger(__name__)
UTC = dt.timezone.utc
LEVEL_2M = "2 m above ground"

HRRR_BUCKET = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
NBM_BUCKET = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
GEFS_BUCKET = "https://noaa-gefs-pds.s3.amazonaws.com"
AIGFS_BUCKET = "https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com"
# Milestone 3: NOAA AIGFS (``aigfs.YYYYMMDD/CC/model/atmos/grib2/aigfs.tCCz.sfc.fFFF.grib2``), 6-hourly
# TMP:2 m. Archive on S3 from 2026-04-16 (probe 2: 242 day prefixes to 2026-12-18; probe 4). With the
# probe-2 publish lag (init + 1383.3 min) the D-1 cycles are the newest usable on climate date D, so the
# pulled cycles are D-2 18Z and D-1 00/06/12/18Z, at valid 18Z on D and 00Z on D+1 (the two 6-hourly
# steps bracketing the afternoon maximum). Days before the archive starts are not requested: their AIGFS
# features are NaN with an explicit availability indicator (features.guidance).
AIGFS_FIRST_INIT_DAY = dt.date(2026, 4, 16)
AIGFS_CYCLES = ((-2, 18), (-1, 0), (-1, 6), (-1, 12), (-1, 18))
AIGFS_VALID_ENDS_H = (18, 24)
HRRR_CYCLES = (0, 3, 6, 9, 12, 15, 18, 21)
HRRR_MAX_FXX = {0: 48, 6: 48, 12: 48, 18: 48}  # synoptic cycles; every other cycle runs to f18
HRRR_VALID_HOURS = tuple(range(15, 25))  # 15Z..23Z on D and 24 == 00Z on D+1
NBM_CYCLES = ((-1, 12), (0, 0), (0, 6), (0, 12))  # (day offset from D, cycle hour)
GEFS_CYCLES = ((-1, 18), (0, 0), (0, 6), (0, 12))
GEFS_WINDOW_ENDS_H = (18, 24)  # 6-h TMAX windows ending 18Z on D and 00Z on D+1
GEFS_FILES = (("geavg", "mean", "ens mean"), ("gespr", "spread", "ens std dev"))
_ECCODES_LOCK = threading.Lock()  # downloads run in parallel; GRIB decoding is serialised
# Extraction version 2 (Milestone 2): NBM core GRIB2 uses alternative (boustrophedon) row scanning
# (scanningMode 80, alternativeRowScanning = 1): every odd grid row is stored right-to-left, while the
# lat/lon iterator used by codes_grib_find_nearest assumes standard order. Version 1 therefore read
# stations on odd rows from a mirrored column (KMDW, row 857: NBM TMAX MAE 6-15 F vs the CLI; every
# other city is on an even row). Version 2 sets swapScanningAlternativeRows = 1 before reading values.
# HRRR (scanningMode 64) and GEFS (0) do not use alternative rows. Cached messages of the sources below
# written by version 1 are re-extracted.
EXTRACT_VERSION = 2
REEXTRACT_V1_SOURCES = frozenset({"NBM_CORE"})


@dataclass(frozen=True)
class MessageSpec:
    source: str  # HRRR | NBM_CORE | GEFS
    init_ts: dt.datetime
    fxx: int
    url: str
    s3_key: str
    # (var stored, idx var, idx level, idx tail selector); tail "" = deterministic message
    wanted: tuple[tuple[str, str, str, str], ...]
    member: str = "det"  # "det", or GEFS "mean" / "spread"

    @property
    def cache_key(self) -> str:
        src = self.source if self.member == "det" else f"{self.source}_{self.member}"
        return f"nwp/{src}/{self.init_ts:%Y%m%d}/{self.init_ts:%H}/f{self.fxx:03d}.json"


def hrrr_specs(day: dt.date) -> list[MessageSpec]:
    out = []
    for cyc in HRRR_CYCLES:
        init = dt.datetime.combine(day, dt.time(cyc), tzinfo=UTC)
        for vh in HRRR_VALID_HOURS:
            fxx = vh - cyc
            if not 0 <= fxx <= HRRR_MAX_FXX.get(cyc, 18):
                continue
            key = f"hrrr.{init:%Y%m%d}/conus/hrrr.t{cyc:02d}z.wrfsfcf{fxx:02d}.grib2"
            out.append(MessageSpec("HRRR", init, fxx, f"{HRRR_BUCKET}/{key}", key,
                                   (("TMP", "TMP", LEVEL_2M, ""),)))
    return out


def nbm_specs(day: dt.date) -> list[MessageSpec]:
    out = []
    end = dt.datetime.combine(day + dt.timedelta(days=1), dt.time(0), tzinfo=UTC)
    for doff, cyc in NBM_CYCLES:
        init = dt.datetime.combine(day + dt.timedelta(days=doff), dt.time(cyc), tzinfo=UTC)
        fxx = int((end - init).total_seconds() // 3600)
        key = f"blend.{init:%Y%m%d}/{cyc:02d}/core/blend.t{cyc:02d}z.core.f{fxx:03d}.co.grib2"
        out.append(MessageSpec("NBM_CORE", init, fxx, f"{NBM_BUCKET}/{key}", key,
                               (("TMAX", "TMAX", LEVEL_2M, ""),
                                ("TMAX_ENS_STD_DEV", "TMAX", LEVEL_2M, "ens std dev"))))
    return out


def gefs_specs(day: dt.date) -> list[MessageSpec]:
    out = []
    for doff, cyc in GEFS_CYCLES:
        init = dt.datetime.combine(day + dt.timedelta(days=doff), dt.time(cyc), tzinfo=UTC)
        for end_h in GEFS_WINDOW_ENDS_H:
            end = dt.datetime.combine(day, dt.time(0), tzinfo=UTC) + dt.timedelta(hours=end_h)
            fxx = int((end - init).total_seconds() // 3600)
            for prefix, member, tail in GEFS_FILES:
                key = f"gefs.{init:%Y%m%d}/{cyc:02d}/atmos/pgrb2sp25/{prefix}.t{cyc:02d}z.pgrb2s.0p25.f{fxx:03d}"
                out.append(MessageSpec("GEFS", init, fxx, f"{GEFS_BUCKET}/{key}", key,
                                       (("TMAX", "TMAX", LEVEL_2M, tail),), member=member))
    return out


def aigfs_specs(day: dt.date) -> list[MessageSpec]:
    out = []
    for doff, cyc in AIGFS_CYCLES:
        init = dt.datetime.combine(day + dt.timedelta(days=doff), dt.time(cyc), tzinfo=UTC)
        if init.date() < AIGFS_FIRST_INIT_DAY:
            continue
        for end_h in AIGFS_VALID_ENDS_H:
            valid = dt.datetime.combine(day, dt.time(0), tzinfo=UTC) + dt.timedelta(hours=end_h)
            fxx = int((valid - init).total_seconds() // 3600)
            key = f"aigfs.{init:%Y%m%d}/{cyc:02d}/model/atmos/grib2/aigfs.t{cyc:02d}z.sfc.f{fxx:03d}.grib2"
            out.append(MessageSpec("AIGFS", init, fxx, f"{AIGFS_BUCKET}/{key}", key,
                                   (("TMP", "TMP", LEVEL_2M, ""),)))
    return out


def parse_idx(text: str) -> list[dict]:
    recs = []
    for line in text.splitlines():
        if not line.strip():
            continue
        p = line.split(":")
        recs.append({"n": int(p[0]), "start": int(p[1]), "var": p[3], "level": p[4], "fcst": p[5],
                     "tail": ":".join(p[6:]).strip(":")})
    for i, r in enumerate(recs):
        r["end"] = recs[i + 1]["start"] - 1 if i + 1 < len(recs) else None
    return recs


def select_messages(recs: list[dict], wanted) -> list[tuple[str, dict]]:
    out = []
    for name, var, level, tail in wanted:
        hits = [r for r in recs if r["var"] == var and r["level"] == level and r["tail"] == tail]
        if len(hits) != 1:
            raise LookupError(f"expected one {var}:{level}:{tail!r} message, found {len(hits)}")
        out.append((name, hits[0]))
    return out


class GridIndex:
    """Nearest-grid-point index per (grid signature, station), computed once."""

    def __init__(self, cities: list[City], cache_dir):
        self.cities = cities
        self.cache_dir = cache_dir
        self._lock = threading.Lock()
        self._mem: dict[str, dict[str, dict]] = {}

    @staticmethod
    def signature(gid) -> str:
        import eccodes

        keys = ["gridType", "Ni", "Nj", "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees"]
        vals = []
        for k in keys:
            try:
                vals.append(str(eccodes.codes_get(gid, k)))
            except Exception:
                vals.append("?")
        return "_".join(vals).replace("/", "-")

    def lookup(self, gid) -> dict[str, dict]:
        import eccodes

        sig = self.signature(gid)
        with self._lock:
            if sig in self._mem:
                return self._mem[sig]
            path = self.cache_dir / f"grid_{sig}.json"
            if path.exists():
                d = json.loads(path.read_text())
            else:
                d = {}
                for c in self.cities:
                    n = eccodes.codes_grib_find_nearest(gid, c.lat, c.lon)[0]
                    d[c.station_id] = {"index": int(n["index"]), "lat": float(n["lat"]), "lon": float(n["lon"]),
                                       "distance_km": float(n["distance"])}
                _atomic_write(path, json.dumps(d, sort_keys=True).encode())
            missing = [c.station_id for c in self.cities if c.station_id not in d]
            if missing:
                for c in self.cities:
                    if c.station_id in missing:
                        n = eccodes.codes_grib_find_nearest(gid, c.lat, c.lon)[0]
                        d[c.station_id] = {"index": int(n["index"]), "lat": float(n["lat"]),
                                           "lon": float(n["lon"]), "distance_km": float(n["distance"])}
                _atomic_write(path, json.dumps(d, sort_keys=True).encode())
            self._mem[sig] = d
            return d


def extract_message(client: CachedClient, spec: MessageSpec, grid: GridIndex, stations: list[str]) -> dict | None:
    """Point values for one forecast file (cached). None when the file is absent on S3."""
    path = client.cache_path(spec.cache_key)
    if path.exists() and not client.refresh:
        d = json.loads(path.read_text())
        stale = spec.source in REEXTRACT_V1_SOURCES and d.get("extract_version", 1) < EXTRACT_VERSION
        if d.get("missing") or (not stale and all(s in d["values"][n] for n, *_ in spec.wanted for s in stations)):
            client._bump("cache_hits")
            return None if d.get("missing") else d
    import eccodes

    idx_text = client.get(f"nwp_idx/{spec.s3_key}.idx", spec.url + ".idx", allow_status=(404, 403)).decode()
    if not idx_text:
        _atomic_write(path, json.dumps({"missing": True, "s3_key": spec.s3_key}).encode())
        return None
    sel = select_messages(parse_idx(idx_text), spec.wanted)
    starts = [r["start"] for _, r in sel]
    ends = [r["end"] for _, r in sel]
    lo, hi = min(starts), (None if any(e is None for e in ends) else max(ends))
    contiguous = all(sel[i + 1][1]["start"] == sel[i][1]["end"] + 1 for i in range(len(sel) - 1))
    if not contiguous:
        raise ValueError(f"{spec.s3_key}: wanted messages are not adjacent; refusing a wasteful range")
    rng = f"bytes={lo}-{'' if hi is None else hi}"
    r = client.fetch(spec.url, headers={"Range": rng})
    if r.status_code != 206:
        raise HttpError(spec.url, r.status_code, b"expected 206 Partial Content")
    blob = r.content
    lm = r.headers.get("Last-Modified")
    last_mod = email.utils.parsedate_to_datetime(lm).astimezone(UTC).isoformat() if lm else None
    values: dict[str, dict[str, float]] = {}
    for name, rec in sel:
        a = rec["start"] - lo
        b = (rec["end"] - lo + 1) if rec["end"] is not None else len(blob)
        with _ECCODES_LOCK:
            gid = eccodes.codes_new_from_message(blob[a:b])
            try:
                alt_rows = int(eccodes.codes_get(gid, "alternativeRowScanning"))
                if alt_rows:
                    eccodes.codes_set(gid, "swapScanningAlternativeRows", 1)  # standard order for values
                pts = grid.lookup(gid)
                vals = eccodes.codes_get_values(gid)
                short = eccodes.codes_get(gid, "shortName")
                values[name] = {s: float(vals[pts[s]["index"]]) for s in stations}
                values[name]["_shortName"] = short
            finally:
                eccodes.codes_release(gid)
    d = {"s3_key": spec.s3_key, "range": rng, "bytes": len(blob), "last_modified": last_mod, "values": values,
         "extract_version": EXTRACT_VERSION,
         "idx_lines": [f"{rec['n']}:{rec['start']}:{rec['var']}:{rec['level']}:{rec['fcst']}:{rec['tail']}"
                       for _, rec in sel]}
    _atomic_write(path, json.dumps(d, sort_keys=True).encode())
    return d


def rows_from_message(spec: MessageSpec, d: dict, stations: list[str]) -> list[NwpPointForecast]:
    lm = dt.datetime.fromisoformat(d["last_modified"]) if d.get("last_modified") else None
    out = []
    for name, *_ in spec.wanted:
        for s in stations:
            out.append(NwpPointForecast(
                source=spec.source, member=spec.member, station_id=s, init_ts=spec.init_ts, fxx=spec.fxx,
                valid_ts=spec.init_ts + dt.timedelta(hours=spec.fxx), var=name, level=LEVEL_2M, quantile=None,
                value=d["values"][name][s], s3_key=spec.s3_key, s3_last_modified_ts=lm,
                publish_lag_s=PUBLISH_LAG_SECONDS[spec.source],
                available_at_ts=nwp_available_at(spec.source, spec.init_ts),
            ))
    return out


SPEC_BUILDERS = {"HRRR": hrrr_specs, "NBM_CORE": nbm_specs, "GEFS": gefs_specs, "AIGFS": aigfs_specs}


def collect_nwp(
    client: CachedClient, cities: list[City], days: list[dt.date], workers: int = 32,
    sources: tuple[str, ...] = ("HRRR", "NBM_CORE", "GEFS"),
) -> tuple[list[NwpPointForecast], dict]:
    specs: dict[str, MessageSpec] = {}
    for d in days:
        for s in [x for src in sources for x in SPEC_BUILDERS[src](d)]:
            specs.setdefault(s.cache_key, s)  # NBM D-1 12Z etc. are shared between days
    grid = GridIndex(cities, client.cache_path("nwp"))
    stations = [c.station_id for c in cities]
    rows: list[NwpPointForecast] = []
    stats = {"messages_planned": len(specs), "messages_ok": 0, "messages_missing": 0, "range_bytes": 0,
             "by_source": {}}
    ordered = [specs[k] for k in sorted(specs)]
    with cf.ThreadPoolExecutor(workers) as ex:
        for spec, d in zip(ordered, ex.map(lambda s: extract_message(client, s, grid, stations), ordered)):
            if d is None:
                stats["messages_missing"] += 1
                stats.setdefault("missing_keys", []).append(spec.s3_key)
                continue
            stats["messages_ok"] += 1
            stats["range_bytes"] += int(d.get("bytes", 0))
            k = spec.source if spec.member == "det" else f"{spec.source}_{spec.member}"
            stats["by_source"][k] = stats["by_source"].get(k, 0) + 1
            rows += rows_from_message(spec, d, stations)
    return rows, stats
