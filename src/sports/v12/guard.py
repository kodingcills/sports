"""Hard guards for Challenger v1.2 (hourly GFS LAMP + ECMWF IFS open data), development data only.

Every ingest request, stored row, feature row, fit and benchmark goes through these checks; they raise
``DevGuardViolation`` (a ``holdout.HoldoutViolation``), never warn.

* Dates: a climate / bulletin / cycle date is admissible only if ``DATA_FIRST <= d <= DEV_END``
  (2026-08-20). Any bulletin or GRIB cycle dated after 2026-08-20 UTC is discarded before it is parsed
  further, so nothing after the development end is ever stored.
* Stations: only ``KNYC``, ``KMDW``, ``KMIA``, ``KAUS``, ``KDEN``. ``KPHL`` / ``KXHIGHPHIL`` and ``KLAX`` /
  ``KXHIGHLAX`` are refused by name (and every other station by non-membership).
* Spatial unlock: inside ``sports.spatial.unlock.scope()`` only, the concrete asserts below also admit KPHL /
  KXHIGHPHIL and KLAX / KXHIGHLAX (the one-shot run of ``configs/spatial_oos_phl_lax_frozen.json``). The pure
  predicates (``station_allowed`` etc., verified by Z3) are unchanged and always refuse them.
* Files: any path whose name contains ``holdout`` (and the M3 holdout artifacts) is refused before open.
* Point in time: a feature row is admissible only if ``available_ts <= decision_ts``. LAMP cycle ``HH:30Z``
  is published at ``HH:36Z``; it is used from ``HH:40Z`` (``LAMP_LAG_S``). IFS 00Z is used from 08:45Z and
  12Z from 19:45Z (``IFS_LAG_S``).

The predicates (``date_ordinal_allowed``, ``station_allowed``, ``pit_allowed``, ``row_admissible``,
``lamp_available_s``, ``ifs_available_s``) take an ``ops`` namespace so the Z3 suite executes the very same
code on symbolic values (``tests/formal/test_v12_formal.py``).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from sports.spatial import unlock
from sports.v11 import guard as g11

UTC = dt.timezone.utc
DevGuardViolation = g11.DevGuardViolation
DEV_END: dt.date = g11.DEV_END  # 2026-08-20
DEV_DATA_CUTOFF: dt.datetime = g11.DEV_DATA_CUTOFF  # 2026-08-21 04:00 UTC
DATA_START: dt.date = g11.DATA_START  # 2024-12-19 (first climate date of the feature frame)
DATA_FIRST: dt.date = dt.date(2024, 12, 18)  # first cycle date ingested (prior-day cycles feed 2024-12-19)
SCORE_START: dt.date = g11.SCORE_START  # 2025-05-16
DEV_STATIONS: tuple[str, ...] = ("KAUS", "KDEN", "KMDW", "KMIA", "KNYC")
FORBIDDEN = ("KPHL", "PHL", "KXHIGHPHIL", "KLAX", "LAX", "KXHIGHLAX")
FORBIDDEN_FILE_NAMES = g11.FORBIDDEN_FILE_NAMES
EPOCH = dt.datetime(1970, 1, 1)

DEV_END_ORDINAL = DEV_END.toordinal()
DATA_FIRST_ORDINAL = DATA_FIRST.toordinal()
LAMP_PUBLISH_S = 6 * 60  # cycle HH:30Z is on the NWS server at HH:36Z
LAMP_LAG_S = 10 * 60  # used from HH:40Z (conservative)
IFS_LAG_S = {0: 8 * 3600 + 45 * 60, 12: 7 * 3600 + 45 * 60}  # 00Z -> 08:45Z, 12Z -> 19:45Z


# ---------------------------------------------------------------- ops (concrete; Z3 passes a symbolic twin)
class PyOps:
    @staticmethod
    def And(*xs):
        return all(xs)

    @staticmethod
    def Or(*xs):
        return any(xs)

    @staticmethod
    def Not(x):
        return not x

    @staticmethod
    def eq(a, b):
        return a == b

    @staticmethod
    def ite(c, a, b):
        return a if c else b


# ---------------------------------------------------------------- pure predicates
def date_ordinal_allowed(ordinal, ops=PyOps):
    """``DATA_FIRST <= d <= DEV_END`` on proleptic ordinals."""
    return ops.And(DATA_FIRST_ORDINAL <= ordinal, ordinal <= DEV_END_ORDINAL)


def station_allowed(station, ops=PyOps):
    """One of the five development stations and none of the spatial out-of-sample names."""
    member = ops.Or(*[ops.eq(station, s) for s in DEV_STATIONS])
    banned = ops.Or(*[ops.eq(station, s) for s in FORBIDDEN])
    return ops.And(member, ops.Not(banned))


def pit_allowed(available_s, decision_s, ops=PyOps):
    """A source row may feed a decision only if it was available at or before the decision time."""
    return ops.And(available_s <= decision_s)


def row_admissible(date_ordinal, station, available_s, decision_s, ops=PyOps):
    return ops.And(date_ordinal_allowed(date_ordinal, ops), station_allowed(station, ops),
                   pit_allowed(available_s, decision_s, ops))


def lamp_available_s(cycle_s):
    """LAMP bulletin issued at ``cycle_s`` (HH:30Z) -> first usable second (HH:40Z)."""
    return cycle_s + LAMP_LAG_S


def ifs_available_s(init_s, cycle_hour, ops=PyOps):
    """IFS deterministic cycle ``init_s`` (00Z or 12Z) -> first usable second (08:45Z / 19:45Z)."""
    return init_s + ops.ite(cycle_hour == 0, IFS_LAG_S[0], IFS_LAG_S[12])


# ---------------------------------------------------------------- concrete asserts
def to_s(ts) -> int:
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return int((t - pd.Timestamp(EPOCH)) // pd.Timedelta(seconds=1))


def assert_date(d, what: str = "date") -> dt.date:
    x = g11._date(d)
    if not date_ordinal_allowed(x.toordinal()):
        raise DevGuardViolation(f"{what} {x} outside {DATA_FIRST}..{DEV_END}")
    return x


def assert_station(station: str) -> str:
    s = str(station).upper()
    if not (station_allowed(s) or unlock.station_ok(s)):
        raise DevGuardViolation(f"station {station!r} is not a development station {DEV_STATIONS}")
    return s


def assert_path(p) -> Path:
    return g11.assert_path(p)


def assert_source_frame(df: pd.DataFrame, name: str, date_col: str, ts_col: str = "available_at_ts") -> None:
    """A stored side table: dates in the development window, development stations only, timestamps <= cutoff."""
    if df is None or len(df) == 0:
        raise DevGuardViolation(f"{name}: empty, cannot verify")
    d = pd.to_datetime(df[date_col])
    if d.max().date() > DEV_END or d.min().date() < DATA_FIRST:
        raise DevGuardViolation(f"{name}: {date_col} {d.min().date()}..{d.max().date()} outside {DATA_FIRST}..{DEV_END}")
    bad = sorted({s for s in df["station_id"].astype(str).unique()
                  if not (station_allowed(s) or unlock.station_ok(s))})
    if bad:
        raise DevGuardViolation(f"{name}: non-development stations {bad}")
    g11.assert_frame_ts(df, ts_col, name)


def assert_pit(df: pd.DataFrame, avail_cols: list[str], decision_col: str = "as_of_ts", name: str = "features") -> int:
    """Refuse any feature row built from a source row with ``available_ts > decision_ts``.

    Returns the number of (row, source) pairs checked (NaT = source absent, nothing used)."""
    dec = pd.to_datetime(df[decision_col]).to_numpy(dtype="datetime64[ns]")
    n = 0
    for c in avail_cols:
        a = pd.to_datetime(df[c]).to_numpy(dtype="datetime64[ns]")
        used = ~np.isnat(a)
        bad = used & (a > dec)
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise DevGuardViolation(f"{name}: {c} = {a[i]} > {decision_col} = {dec[i]} ({int(bad.sum())} rows)")
        n += int(used.sum())
    return n


def assert_frame(df: pd.DataFrame, name: str = "frame") -> None:
    g11.assert_frame_dates(df, name=name)
    bad = sorted({s for s in df["station_id"].astype(str).unique()
                  if not (station_allowed(s) or unlock.station_ok(s))})
    if bad:
        raise DevGuardViolation(f"{name}: non-development stations {bad}")
    for c in ("market_ticker", "event_ticker"):
        if c in df.columns:
            ser = {t.split("-", 1)[0] for t in df[c].astype(str).unique()}
            ser_ok = {x for x in ser if unlock.series_ok(x)}
            if (ser - ser_ok) & set(FORBIDDEN) or ser - ser_ok - set(g11.DEV_SERIES):
                raise DevGuardViolation(f"{name}: non-development series {sorted(ser - ser_ok - set(g11.DEV_SERIES))}")
