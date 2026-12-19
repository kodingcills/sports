"""ECMWF AIFS daily logger: index parsing, URL layout, and one logged cycle from a synthetic GRIB2 message
served by a fake client (no network)."""

from __future__ import annotations

import datetime as dt
import json

import duckdb
import numpy as np
import pytest
import requests

from sports.ingest import aifs_daily
from sports.ingest.cities import CITIES

UTC = dt.timezone.utc


def _grib(value_k: float) -> bytes:
    import eccodes

    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        for k, v in (("Ni", 360), ("Nj", 181), ("latitudeOfFirstGridPointInDegrees", 90.0),
                     ("longitudeOfFirstGridPointInDegrees", 0.0), ("latitudeOfLastGridPointInDegrees", -90.0),
                     ("longitudeOfLastGridPointInDegrees", 359.0), ("iDirectionIncrementInDegrees", 1.0),
                     ("jDirectionIncrementInDegrees", 1.0)):
            eccodes.codes_set(gid, k, v)
        ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
        eccodes.codes_set_values(gid, np.full(ni * nj, value_k))
        return eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)


def test_url_index_and_selection():
    init = dt.datetime(2026, 12, 18, 12, tzinfo=UTC)
    assert aifs_daily.file_url(init, 24) == ("https://data.ecmwf.int/forecasts/20261218/12z/aifs-single/0p25/oper/"
                                              "20261218120000-24h-oper-fc.grib2")
    lines = "\n".join(json.dumps(x) for x in [{"param": "2t", "levtype": "sfc", "_offset": 10, "_length": 5},
                                               {"param": "2d", "levtype": "sfc", "_offset": 15, "_length": 5}])
    assert aifs_daily.select_2t(aifs_daily.parse_index(lines))["_offset"] == 10
    with pytest.raises(LookupError):
        aifs_daily.select_2t([])
    assert aifs_daily.latest_cycle(dt.datetime(2026, 12, 19, 13, 30, tzinfo=UTC)) == dt.datetime(2026, 12, 19, 6, tzinfo=UTC)


class _Client:
    def __init__(self, tmp, blob):
        self.blob, self.tmp = blob, tmp

    def cache_path(self, key):
        return self.tmp / key

    def fetch(self, url, params=None, headers=None, allow_status=()):
        r = requests.Response()
        if url.endswith(".index"):
            r.status_code = 200
            r._content = json.dumps({"param": "2t", "levtype": "sfc", "_offset": 0, "_length": len(self.blob)}).encode()
        else:
            assert headers and headers["Range"] == f"bytes=0-{len(self.blob) - 1}"
            r.status_code, r._content = 206, self.blob
        return r


def test_log_cycle_stores_station_values_with_first_seen_availability(tmp_path):
    con = duckdb.connect()
    init = dt.datetime(2026, 12, 18, 0, tzinfo=UTC)
    seen = dt.datetime(2026, 12, 18, 6, 31, 7, tzinfo=UTC)
    st = aifs_daily.log_cycle(con, _Client(tmp_path, _grib(283.15)), init, list(CITIES.values()), steps=(0, 24),
                              now=lambda: seen)
    assert st["steps_ok"] == 2 and st["rows_new"] == 10
    rows = con.execute("SELECT station_id, step_h, value_k, available_at_ts, first_seen_ts, valid_ts FROM "
                       "aifs_point_forecasts ORDER BY step_h, station_id").fetchall()
    assert {r[0] for r in rows} == {c.station_id for c in CITIES.values()}
    assert all(abs(r[2] - 283.15) < 0.01 and r[3] == r[4] == seen.replace(tzinfo=None) for r in rows)
    assert rows[-1][5] == (init + dt.timedelta(hours=24)).replace(tzinfo=None)
    again = aifs_daily.log_cycle(con, _Client(tmp_path, _grib(290.0)), init, list(CITIES.values()), steps=(0,))
    assert again["rows_new"] == 0  # the first sighting is kept
