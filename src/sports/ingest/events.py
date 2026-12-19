"""Event-driven decision snapshots (Milestone 3): fire 1-3 minutes after a real information arrival.

For every settled event and each fixed-clock anchor ``T`` (06:00, 10:00, 14:00, 17:00 local clock
time, the Milestone-1 decision times), the event-driven snapshot of that anchor is taken at

    as_of = floor_to_minute(a) + TRIGGER_DELAY,    a = the first information arrival with as_of > T

where an *information arrival* is the ``available_at_ts`` of a point-in-time row of the event's
station that carries new information:

* hourly METAR (routine prints at :51-:56) and SPECI (``asos_observations``),
* a new NWP / guidance drop: HRRR, NBM core, LAMP (``nwp_point_forecasts``: one arrival per
  (source, init_ts) at ``init_ts + publish lag``). GFS MOS and AIGFS are inputs but not triggers: their
  availability constants are conservative bounds (GFS MOS unmeasured, AIGFS p99 = 23 h), not arrival
  times, so a snapshot "2 minutes after" them would not follow a real arrival.

``TRIGGER_DELAY`` = 2 min, so ``as_of - a`` is in (1, 2] minutes. An anchor whose first trigger is
not within ``[T, T + MAX_DELAY)`` gets no event-driven snapshot (counted). HFMETAR rows (every 5 min)
are information but not triggers: they would make every minute a trigger.

The spine is point-in-time by construction: which snapshot exists, and when, depends only on rows with
``available_at_ts <= as_of`` (the chosen arrival, and the absence of earlier arrivals in ``(T, a)``),
so randomising or deleting rows available after a cutoff cannot change any snapshot with
``as_of <= cutoff``; the Milestone-3 G1 proof rebuilds the spine on every perturbed store.

``snapshot_id = "<event>@<YYYYMMDDTHHMMZ>/<strike>"`` (minute resolution; one snapshot per anchor, so
ids never collide with each other, and they differ from fixed-clock ids whenever the minute is not 00).
"""

from __future__ import annotations

import datetime as dt

import duckdb
import pandas as pd

from sports.contracts import fees
from sports.contracts.schemas import STATIONS

from .snapshots import DECISION_LOCAL_HOURS

TRIGGER_DELAY = dt.timedelta(minutes=2)
MAX_DELAY = dt.timedelta(minutes=60)
TRIGGER_OBS_KINDS = ("METAR", "SPECI")
TRIGGER_NWP_SOURCES = ("HRRR", "NBM_CORE", "LAMP")
_SERIES_STATION = {s.series_ticker: s.station_id for s in STATIONS.values()}
_STATION_TZ = {s.station_id: s.iana_tz for s in STATIONS.values()}


def _anchors(con: duckdb.DuckDBPyConnection, series: list[str], start: dt.date, end: dt.date) -> pd.DataFrame:
    ev = con.execute("""
        SELECT DISTINCT m.event_ticker, m.series_ticker, m.climate_date
        FROM kalshi_markets m JOIN settlement_labels l USING (event_ticker)
        WHERE m.series_ticker IN (SELECT unnest(?)) AND m.climate_date BETWEEN ? AND ?
        ORDER BY 1""", [series, start, end]).df()
    rows = []
    for e, ser, day in ev.itertuples(index=False):
        stn = _SERIES_STATION[ser]
        day = pd.Timestamp(day).date()
        for h in DECISION_LOCAL_HOURS:
            t = pd.Timestamp(dt.datetime.combine(day, dt.time(h)), tz=_STATION_TZ[stn]).tz_convert("UTC")
            rows.append((e, stn, day, h, t.tz_localize(None)))
    return pd.DataFrame(rows, columns=["event_ticker", "station_id", "climate_date", "anchor_local_hour", "anchor_ts"])


def build_event_spine(con: duckdb.DuckDBPyConnection, series: list[str], start: dt.date, end: dt.date
                      ) -> tuple[pd.DataFrame, dict]:
    """Event-driven snapshot spine (same columns as ``decision_snapshots``' spine plus trigger info)."""
    anc = _anchors(con, series, start, end)
    con.register("_ev_anchor_df", anc)
    delay_s = int(TRIGGER_DELAY.total_seconds())
    max_s = int(MAX_DELAY.total_seconds())
    trig = con.execute(f"""
        WITH a AS (SELECT * FROM _ev_anchor_df),
        arrivals AS (
            SELECT station_id, available_at_ts AS t, 'obs:' || report_kind AS src
            FROM asos_observations WHERE report_kind IN (SELECT unnest(?))
            UNION ALL
            SELECT DISTINCT station_id, available_at_ts AS t, 'nwp:' || source AS src
            FROM nwp_point_forecasts WHERE source IN (SELECT unnest(?))
        ),
        cand AS (
            SELECT a.event_ticker, a.anchor_local_hour, r.t, r.src,
                   date_trunc('minute', r.t) + to_seconds({delay_s}) AS as_of_ts
            FROM a JOIN arrivals r
              ON r.station_id = a.station_id
             AND date_trunc('minute', r.t) + to_seconds({delay_s}) > a.anchor_ts
             AND date_trunc('minute', r.t) + to_seconds({delay_s}) < a.anchor_ts + to_seconds({max_s})
        )
        SELECT event_ticker, anchor_local_hour, as_of_ts, t AS trigger_available_ts, src AS trigger_source
        FROM cand
        QUALIFY row_number() OVER (PARTITION BY event_ticker, anchor_local_hour ORDER BY t, src) = 1
        """, [list(TRIGGER_OBS_KINDS), list(TRIGGER_NWP_SOURCES)]).df()
    con.unregister("_ev_anchor_df")
    ev = anc.merge(trig, on=["event_ticker", "anchor_local_hour"], how="left")
    stats = {"anchors": int(len(ev)), "with_trigger": int(ev["as_of_ts"].notna().sum()),
             "trigger_sources": ev["trigger_source"].value_counts().to_dict()}
    ev = ev[ev["as_of_ts"].notna()]
    mk = con.execute("""SELECT ticker AS market_ticker, event_ticker FROM kalshi_markets
                        WHERE event_ticker IN (SELECT unnest(?)) ORDER BY ticker""",
                     [sorted(ev["event_ticker"].unique().tolist())]).df()
    sp = ev.merge(mk, on="event_ticker", how="inner")
    sp["as_of_ts"] = pd.to_datetime(sp["as_of_ts"])
    sp["snapshot_id"] = [f"{e}@{t:%Y%m%dT%H%MZ}/{fees.parse_kalshi_ticker(m).strike_code}"
                         for e, t, m in zip(sp["event_ticker"], sp["as_of_ts"], sp["market_ticker"])]
    sp["delay_min"] = (sp["as_of_ts"] - pd.to_datetime(sp["anchor_ts"])).dt.total_seconds() / 60.0
    cols = ["snapshot_id", "market_ticker", "event_ticker", "station_id", "climate_date", "as_of_ts",
            "anchor_local_hour", "anchor_ts", "trigger_available_ts", "trigger_source", "delay_min"]
    sp = sp[cols].sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
    stats["market_snapshots"] = int(len(sp))
    stats["median_delay_min"] = float(sp.drop_duplicates(["event_ticker", "as_of_ts"])["delay_min"].median()) \
        if len(sp) else None
    return sp, stats


def register_spine(con: duckdb.DuckDBPyConnection, spine: pd.DataFrame, name: str = "_event_spine") -> str:
    """Materialise ``spine`` as a temp table usable by ``features.build_features(con, spine=name)``."""
    con.register("_spine_tmp_df", spine)
    con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT * FROM _spine_tmp_df")
    con.unregister("_spine_tmp_df")
    return name
