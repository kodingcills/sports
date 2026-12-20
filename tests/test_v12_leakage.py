"""Synthetic G1 for the Challenger v1.2 readers (hourly LAMP, ECMWF IFS) with planted-leak negative controls.

Two stations, five climate days, every hourly LAMP bulletin and every IFS cycle with its true availability.
Every row available after the cutoff is randomised or deleted and the v1.2 raw feature table must not change
by one bit. Each negative control rewrites one availability predicate into a realistic bug (LAMP 1 h early,
IFS at its init time, IFS 6 h early) and must be caught; the
frame-level ``guard.assert_pit`` independently refuses the leaky frames.
"""

from __future__ import annotations

import datetime as dt

import duckdb
import numpy as np
import pandas as pd
import pytest

from sports.contracts import leakage
from sports.v12 import guard
from sports.v12.features import AVAIL, build_v12_raw
from sports.v12.ingest import IFS_DDL, IFS_STEPS, LAMP_DDL

STATIONS = {"KNYC": ("KXHIGHNY", -5, (40.75, -74.0)), "KDEN": ("KXHIGHDEN", -7, (39.75, -104.75))}
DAYS = [dt.date(2026, 6, 6) + dt.timedelta(days=i) for i in range(5)]
TABLES = ("lamp_hourly", "ifs_point")


def _store(cut: dt.datetime) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("CREATE TABLE decision_snapshots (snapshot_id VARCHAR, market_ticker VARCHAR, event_ticker VARCHAR, "
                "station_id VARCHAR, climate_date DATE, as_of_ts TIMESTAMP)")
    con.execute(LAMP_DDL)
    con.execute(IFS_DDL)
    rng = np.random.default_rng(7)
    snaps, lamp, ifs = [], [], []
    for st, (ser, off, (la, lo)) in STATIONS.items():
        for d in DAYS:
            et = f"{ser}-{d:%y%b%d}".upper()
            for loc in (6, 10, 14, 17):
                ts = dt.datetime.combine(d, dt.time(loc)) - dt.timedelta(hours=off + 1)  # civil (DST) time
                if ts <= cut.replace(tzinfo=None):
                    snaps.append((f"{et}@{loc}", f"{et}-B80.5", et, st, d, ts))
        for d in [DAYS[0] - dt.timedelta(days=1)] + DAYS:
            for c in range(24):
                cyc = dt.datetime.combine(d, dt.time(c, 30))
                for i in range(25):
                    v = cyc.replace(minute=0) + dt.timedelta(hours=i + 1)
                    lamp.append((st, cyc, v, float(rng.integers(60, 95)), float(rng.integers(40, 70)),
                                 float(rng.choice([0, .1875, .4375, .75, 1.0])), float(rng.integers(1, 9)),
                                 cyc + dt.timedelta(seconds=guard.LAMP_LAG_S)))
            for cyc in (0, 12):
                init = dt.datetime.combine(d, dt.time(cyc))
                av = init + dt.timedelta(seconds=guard.IFS_LAG_S[cyc])
                for step, doff, params in IFS_STEPS[cyc]:
                    for p in params:
                        ifs.append((st, init, cyc, step, init + dt.timedelta(hours=step), d + dt.timedelta(days=doff),
                                    p, float(rng.normal(300, 4)), la, lo, av))
    if snaps:
        con.executemany("INSERT INTO decision_snapshots VALUES (?, ?, ?, ?, ?, ?)", snaps)
    con.executemany("INSERT INTO lamp_hourly VALUES (?, ?, ?, ?, ?, ?, ?, ?)", lamp)
    con.executemany("INSERT INTO ifs_point VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", ifs)
    return con


def _fn(lamp_avail: str = AVAIL, ifs_avail: str = AVAIL):
    def fn(c):
        return build_v12_raw(c, "decision_snapshots", lamp_avail=lamp_avail, ifs_avail=ifs_avail)
    return fn


CUTS = [dt.datetime(2026, 6, 9, 23, 0, tzinfo=dt.timezone.utc), dt.datetime(2026, 6, 10, 19, 0, tzinfo=dt.timezone.utc)]


@pytest.mark.parametrize("cut", CUTS)
def test_g1_v12_readers_invariant(cut):
    con = _store(cut)
    rep = leakage.assert_future_perturbation_invariant(con, _fn(), cut, tables=TABLES, trials=4, seed=11)
    assert rep.future_rows["lamp_hourly"] > 0 and rep.future_rows["ifs_point"] > 0
    raw = _fn()(con)
    assert raw["lamph_rem_max_f"].notna().mean() > 0.9 and raw["ifs_max_f"].notna().mean() > 0.9
    assert guard.assert_pit(raw, ["lamph_avail", "lamph_prev_avail", "ifs_avail", "ifs_prev_avail"]) > 0


LEAKS = [
    ("lamp 1 h early", "(r.available_at_ts - INTERVAL 1 HOUR)", AVAIL, CUTS[0]),
    ("ifs at init time", AVAIL, "r.init_ts", CUTS[1]),
    ("ifs 6 h early", AVAIL, "(r.available_at_ts - INTERVAL 6 HOUR)", CUTS[1]),
]


@pytest.mark.parametrize("name,la,ia,cut", LEAKS, ids=[x[0] for x in LEAKS])
def test_g1_catches_planted_leak(name, la, ia, cut):
    con = _store(cut)
    with pytest.raises(leakage.FutureLeakageError):
        leakage.assert_future_perturbation_invariant(con, _fn(la, ia), cut, tables=TABLES, trials=2, seed=11)


@pytest.mark.parametrize("name,la,ia,cut", LEAKS, ids=[x[0] for x in LEAKS])
def test_assert_pit_refuses_planted_leak(name, la, ia, cut):
    raw = _fn(la, ia)(_store(cut))
    with pytest.raises(guard.DevGuardViolation):
        guard.assert_pit(raw, ["lamph_avail", "lamph_prev_avail", "ifs_avail", "ifs_prev_avail"])
