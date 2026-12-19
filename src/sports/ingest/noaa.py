"""NWP point forecasts from NOAA NODD (anonymous S3) by .idx byte-range subsetting.

Milestone-1 pull (per climate date D, all five cities share each message):

HRRR (``noaa-hrrr-bdp-pds``, ``hrrr.YYYYMMDD/conus/hrrr.tCCz.wrfsfcfFF.grib2``)
    ``TMP:2 m above ground`` at valid hours 15Z..23Z on D and 00Z on D+1
    (10 hours spanning 08-19 local standard time across ET/CT/MT), from
    cycles 06Z (f09-f18), 12Z (f03-f12) and 18Z on D (f00-f06; valid 18Z-00Z
    only). 00Z is not pulled: with the 107.8-min publish lag it is never the
    latest available HRRR cycle at any decision time (the earliest, 06:00
    local, is >= 10Z, when 06Z is already available). DPT / wind / cloud are
    not pulled: in the HRRR .idx they are separate non-adjacent messages
    (another 1.2-2.4 MB each), so they are not "free" in the same range.

NBM core (``noaa-nbm-grib2-pds``, ``blend.YYYYMMDD/CC/core/blend.tCCz.core.fFFF.co.grib2``)
    ``TMAX:2 m above ground`` (12-h max ending 00Z on D+1, i.e. 12Z-00Z) and
    the adjacent ``TMAX ... ens std dev`` message (one contiguous range,
    ~4 MB): the NBM's own mean + spread. Cycles D-1 12Z (f036), D 00Z (f024),
    D 06Z (f018), D 12Z (f012). Chosen over GEFS: GEFS needs 31 member
    messages per lead for a spread; NBM ships the spread in one message.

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
HRRR_CYCLES = (6, 12, 18)
HRRR_VALID_HOURS = tuple(range(15, 25))  # 15Z..23Z on D and 24 == 00Z on D+1
NBM_CYCLES = ((-1, 12), (0, 0), (0, 6), (0, 12))  # (day offset from D, cycle hour)
_ECCODES_LOCK = threading.Lock()  # downloads run in parallel; GRIB decoding is serialised


@dataclass(frozen=True)
class MessageSpec:
    source: str  # HRRR | NBM_CORE
    init_ts: dt.datetime
    fxx: int
    url: str
    s3_key: str
    # (var stored, idx var, idx level, idx tail selector); tail "" = deterministic message
    wanted: tuple[tuple[str, str, str, str], ...]

    @property
    def cache_key(self) -> str:
        return f"nwp/{self.source}/{self.init_ts:%Y%m%d}/{self.init_ts:%H}/f{self.fxx:03d}.json"


def hrrr_specs(day: dt.date) -> list[MessageSpec]:
    out = []
    for cyc in HRRR_CYCLES:
        init = dt.datetime.combine(day, dt.time(cyc), tzinfo=UTC)
        for vh in HRRR_VALID_HOURS:
            fxx = vh - cyc
            if not 0 <= fxx <= 48:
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
        if all(s in d["values"][n] for n, *_ in spec.wanted for s in stations) or d.get("missing"):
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
                pts = grid.lookup(gid)
                vals = eccodes.codes_get_values(gid)
                short = eccodes.codes_get(gid, "shortName")
                values[name] = {s: float(vals[pts[s]["index"]]) for s in stations}
                values[name]["_shortName"] = short
            finally:
                eccodes.codes_release(gid)
    d = {"s3_key": spec.s3_key, "range": rng, "bytes": len(blob), "last_modified": last_mod, "values": values,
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
                source=spec.source, member="det", station_id=s, init_ts=spec.init_ts, fxx=spec.fxx,
                valid_ts=spec.init_ts + dt.timedelta(hours=spec.fxx), var=name, level=LEVEL_2M, quantile=None,
                value=d["values"][name][s], s3_key=spec.s3_key, s3_last_modified_ts=lm,
                publish_lag_s=PUBLISH_LAG_SECONDS[spec.source],
                available_at_ts=nwp_available_at(spec.source, spec.init_ts),
            ))
    return out


def collect_nwp(
    client: CachedClient, cities: list[City], days: list[dt.date], workers: int = 16
) -> tuple[list[NwpPointForecast], dict]:
    specs: dict[str, MessageSpec] = {}
    for d in days:
        for s in hrrr_specs(d) + nbm_specs(d):
            specs.setdefault(s.cache_key, s)  # NBM D-1 12Z etc. are shared between days
    grid = GridIndex(cities, client.cache_path("nwp"))
    stations = [c.station_id for c in cities]
    rows: list[NwpPointForecast] = []
    stats = {"messages_planned": len(specs), "messages_ok": 0, "messages_missing": 0, "range_bytes": 0}
    ordered = [specs[k] for k in sorted(specs)]
    with cf.ThreadPoolExecutor(workers) as ex:
        for spec, d in zip(ordered, ex.map(lambda s: extract_message(client, s, grid, stations), ordered)):
            if d is None:
                stats["messages_missing"] += 1
                stats.setdefault("missing_keys", []).append(spec.s3_key)
                continue
            stats["messages_ok"] += 1
            stats["range_bytes"] += int(d.get("bytes", 0))
            rows += rows_from_message(spec, d, stations)
    return rows, stats
