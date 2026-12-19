"""Free station guidance from the IEM MOS archive (Milestone 3): LAMP, GFS MOS, NBS, NBE.

Source: ``https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py`` (anonymous CSV, one request per
station, model and calendar quarter; IEM throttles, so requests are paced). The archive holds these
runtimes (checked 2025-06-10 and 2025 Q2, probe 4):

========  ===========================  =========================================================
model     IEM runtimes (UTC)           kept here
========  ===========================  =========================================================
LAV       00, 06, 12, 18               ``TMP`` (hourly, whole F) at valid hours 12Z..03Z
GFS       00, 06, 12, 18               ``TMAX`` = ``n_x`` in the 00Z column (daytime max of the
                                       previous climate date) and ``TMP`` (3-hourly) at 12Z..03Z
NBS       01, 07, 13, 19               ``TMAX`` = ``txn`` and ``TMAX_SD`` = ``xnd`` in the 00Z
                                       column, ``TMP`` at 12Z..03Z
NBE       01, 07, 13, 19               ``TMAX`` / ``TMAX_SD`` in the 00Z column
========  ===========================  =========================================================

IEM labels the LAMP bulletin issued at HH:30 with ``runtime = HH:00`` (checked against the NOMADS
``lmp.t1230z`` text, probe 4), so every lag is measured from the IEM runtime. Rows go to
``nwp_point_forecasts`` (sources ``LAMP``, ``GFS_MOS``, ``NBS``, ``NBE``) with ``init_ts = runtime``,
``valid_ts = ftime``, values converted from whole F to Kelvin (spreads: F deltas x 5/9), and
``available_at_ts = init_ts + PUBLISH_LAG_SECONDS[source]`` (probe 4; GFS MOS is a conservative
bound). Being in a point-in-time table, every guidance row is covered by the G1 perturbation proof.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import logging

from sports.contracts.schemas import PUBLISH_LAG_SECONDS, NwpPointForecast, nwp_available_at

from .cities import City
from .http import CachedClient
from .iem import IEM, quarter_chunks

log = logging.getLogger(__name__)
UTC = dt.timezone.utc
LEVEL_2M = "2 m above ground"
IEM_MODELS = {"LAMP": "LAV", "GFS_MOS": "GFS", "NBS": "NBS", "NBE": "NBE"}
TMP_VALID_HOURS = frozenset(list(range(12, 24)) + [0, 1, 2, 3])
MAX_FXX = 54  # beyond the day-after-next decision window


def f_to_k(f: float) -> float:
    return (f - 32.0) * 5.0 / 9.0 + 273.15


def mos_csv(client: CachedClient, city: City, model: str, start: dt.date, end_excl: dt.date) -> str:
    params = {"station": city.station_id, "model": model, "sts": f"{start.isoformat()}T00:00Z",
              "ets": f"{end_excl.isoformat()}T00:00Z", "format": "csv"}

    def ok(b: bytes) -> None:
        if not b.startswith(b"runtime,"):
            raise ValueError(f"IEM MOS {city.station_id}/{model}: unexpected body {b[:120]!r}")

    key = f"iem/mos/{model}/{city.station_id}_{start}_{end_excl}.csv"
    return client.get(key, f"{IEM}/cgi-bin/request/mos.py", params, validate=ok).decode()


def _ts(s: str) -> dt.datetime:
    s = s.strip()
    fmt = "%Y-%m-%d %H:%M:%S" if " " in s else "%Y-%m-%d"
    return dt.datetime.strptime(s, fmt).replace(tzinfo=UTC)


def _num(v: str | None) -> float | None:
    if v is None:
        return None
    v = v.strip()
    if v == "" or v.upper() in ("M", "NAN", "NONE"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def parse_mos_csv(source: str, station_id: str, text: str, url_key: str, seen: set | None = None
                  ) -> tuple[list[NwpPointForecast], dict]:
    """Rows of one IEM MOS CSV for ``source`` (LAMP / GFS_MOS / NBS / NBE).

    ``seen`` carries (init, fxx, var) keys across the quarter chunks of one station and model: IEM
    includes a runtime exactly at a chunk boundary in both requests, and the table's UNIQUE key does
    not catch it (``quantile`` is NULL), so duplicates are dropped here (first one kept).
    """
    out: list[NwpPointForecast] = []
    st = {"csv_rows": 0, "kept": 0, "bad_station": 0, "duplicates": 0}
    lag = PUBLISH_LAG_SECONDS[source]
    seen = set() if seen is None else seen
    for r in csv.DictReader(io.StringIO(text)):
        st["csv_rows"] += 1
        if r.get("station", station_id).strip() != station_id:
            st["bad_station"] += 1
            continue
        init, valid = _ts(r["runtime"]), _ts(r["ftime"])
        fxx = int((valid - init).total_seconds() // 3600)
        if (valid - init).total_seconds() % 3600 or not 0 <= fxx <= MAX_FXX:
            continue
        vals: list[tuple[str, float]] = []
        if source in ("LAMP", "GFS_MOS", "NBS") and valid.hour in TMP_VALID_HOURS:
            t = _num(r.get("tmp"))
            if t is not None:
                vals.append(("TMP", f_to_k(t)))
        if valid.hour == 0:
            mx = _num(r.get("n_x")) if source == "GFS_MOS" else _num(r.get("txn"))
            if source != "LAMP" and mx is not None:
                vals.append(("TMAX", f_to_k(mx)))
            sd = _num(r.get("xnd"))
            if source in ("NBS", "NBE") and sd is not None:
                vals.append(("TMAX_SD", sd * 5.0 / 9.0))
        for var, v in vals:
            k = (init, fxx, var)
            if k in seen:  # repeated row (chunk boundary or IEM duplicate); keep the first
                st["duplicates"] += 1
                continue
            seen.add(k)
            out.append(NwpPointForecast(
                source=source, member="det", station_id=station_id, init_ts=init, fxx=fxx, valid_ts=valid,
                var=var, level=LEVEL_2M, quantile=None, value=float(v), s3_key=url_key, s3_last_modified_ts=None,
                publish_lag_s=lag, available_at_ts=nwp_available_at(source, init)))
    st["kept"] = len(out)
    return out, st


def collect_guidance(client: CachedClient, cities: list[City], start: dt.date, end: dt.date,
                     sources=tuple(IEM_MODELS)) -> tuple[list[NwpPointForecast], dict]:
    """Every guidance row whose runtime falls in [start - 2 d, end + 1 d)."""
    rows: list[NwpPointForecast] = []
    stats: dict = {}
    lo, hi = start - dt.timedelta(days=2), end + dt.timedelta(days=1)
    for c in cities:
        for src in sources:
            model = IEM_MODELS[src]
            n, seen = 0, set()
            for a, b in quarter_chunks(lo, hi):
                text = mos_csv(client, c, model, a, b)
                r, st = parse_mos_csv(src, c.station_id, text, f"iem:mos.py?station={c.station_id}&model={model}",
                                      seen)
                rows += r
                n += st["kept"]
            stats[f"{c.station_id}/{src}"] = n
            log.info("guidance %s %s: %d rows", c.station_id, src, n)
    return rows, stats
