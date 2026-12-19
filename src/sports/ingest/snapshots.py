"""Decision snapshots and their point-in-time features.

Spine: for every market of every settled event in scope, four decision times
on the climate date at 06:00, 10:00, 14:00 and 17:00 *local clock time*
(station IANA zone, DST-aware), converted to UTC. The NWS climate day itself
stays 00:00-24:00 LST (no DST), so during DST the 06:00 local snapshot is
05:00 LST. ``snapshot_id = "<event>@<YYYYMMDDTHHMMZ>/<strike>"``.

Features (``snapshot_features``) read every point-in-time table only through
``available_at_ts <= as_of_ts``:

* Running max ``M_t`` (integer tenths of C) over the LST day up to as_of:
  - hourly METAR/SPECI T-group and the RMK 6-hour max group ``1snnn``
    (the 6-hour group only when its whole 6-hour window lies inside the LST
    day: ``obs_ts - 6 h >= day start``);
  - 5-min HFMETAR T-group minus 0.5 C (its T-group is whole-degree C, so
    ``c - 0.5`` is the largest value the true temperature is known to exceed;
    ``running_max_source = hf_asos`` when it sets M_t);
  - the latest DSM (whole F, issuance-stamped) for the climate date,
    converted to tenths of C (``dsm`` when it strictly exceeds the T-groups).
* HRRR: for each valid hour 15Z..00Z the value from the latest available
  cycle; ``hrrr_day_max_f`` (max over those hours) and
  ``hrrr_rem_max_f`` (max over hours still ahead of as_of).
* NBM core: TMAX and its ensemble std dev from the latest available cycle.
* Quotes: ``yes_bid_close``/``yes_ask_close`` of the latest 60-min candle
  with ``available_at_ts (= end_period_ts) <= as_of_ts``, and its age.

The market structure (strikes) comes from ``kalshi_markets``; it is fixed when
a market opens (before every decision time) and no result column is read.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from decimal import Decimal
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

from sports.contracts import fees
from sports.contracts.bracket_math import tenth_c_to_f
from sports.contracts.schemas import STATIONS, DecisionSnapshot, insert_rows

DECISION_LOCAL_HOURS = (6, 10, 14, 17)
# HFMETAR (MADIS 5-min) T-groups carry whole-degree C only: the tenths digit is
# 0 on every one of the 105,111 HFMETAR rows of the Milestone-1 slice (hourly
# METAR: ~10-13%, as expected for real tenths). A whole-C reading c means the
# true value is >= c - 0.5 C, so HFMETAR enters M_t as (tenths - 5): a valid
# lower bound, which keeps HARD conditioning on M_t sound (SPEC 4.6).
HFMETAR_LOWER_BOUND_TENTHS = 5
UTC = dt.timezone.utc
_STATION_TZ = {s.station_id: s.iana_tz for s in STATIONS.values()}
_STATION_OFF = {s.station_id: s.lst_utc_offset_h for s in STATIONS.values()}
_SERIES_STATION = {s.series_ticker: s.station_id for s in STATIONS.values()}


def decision_times_utc(day: dt.date, iana_tz: str, hours=DECISION_LOCAL_HOURS) -> list[dt.datetime]:
    tz = ZoneInfo(iana_tz)
    return [dt.datetime.combine(day, dt.time(h), tzinfo=tz).astimezone(UTC) for h in hours]


def snapshot_id(event_ticker: str, as_of: dt.datetime, market_ticker: str) -> str:
    strike = fees.parse_kalshi_ticker(market_ticker).strike_code
    return f"{event_ticker}@{as_of.astimezone(UTC):%Y%m%dT%H%MZ}/{strike}"


def build_spine(con: duckdb.DuckDBPyConnection, series: list[str], start: dt.date, end: dt.date,
                hours=DECISION_LOCAL_HOURS) -> pd.DataFrame:
    """Snapshot spine for events whose oracle row exists (settled) in scope."""
    ms = con.execute(
        """SELECT m.ticker, m.event_ticker, m.series_ticker, m.climate_date
           FROM kalshi_markets m JOIN settlement_labels l USING (event_ticker)
           WHERE m.series_ticker IN (SELECT unnest(?)) AND m.climate_date BETWEEN ? AND ?
           ORDER BY m.event_ticker, m.ticker""",
        [series, start, end],
    ).fetchall()
    rows = []
    for ticker, event, ser, day in ms:
        stn = _SERIES_STATION[ser]
        for t in decision_times_utc(day, _STATION_TZ[stn], hours):
            rows.append((snapshot_id(event, t, ticker), ticker, event, stn, day, t.replace(tzinfo=None)))
    return pd.DataFrame(rows, columns=["snapshot_id", "market_ticker", "event_ticker", "station_id",
                                       "climate_date", "as_of_ts"])


def _k_to_f(k):
    return (np.asarray(k, dtype="float64") - 273.15) * 9.0 / 5.0 + 32.0


def f_to_tenth_c(f: int) -> int:
    """Whole F -> nearest integer tenth of C (half-up), exact integer arithmetic."""
    num = (int(f) - 32) * 50  # tenths of C = num / 9
    return (2 * num + 9) // 18


_EVENTS_SQL = """
    SELECT DISTINCT s.event_ticker, s.station_id, s.climate_date, s.as_of_ts,
           CAST(s.climate_date AS TIMESTAMP) - to_hours(o.off) AS d0,
           CAST(s.climate_date AS TIMESTAMP) + INTERVAL 1 DAY - to_hours(o.off) AS d1,
           CAST(s.climate_date AS TIMESTAMP) + INTERVAL 15 HOUR AS w0,
           CAST(s.climate_date AS TIMESTAMP) + INTERVAL 24 HOUR AS w1
    FROM {spine} s JOIN _snap_offsets o USING (station_id)"""


def event_features(con: duckdb.DuckDBPyConnection, spine: str = "decision_snapshots") -> pd.DataFrame:
    """One row per (event_ticker, as_of_ts); every source filtered on available_at_ts <= as_of_ts."""
    con.execute("CREATE OR REPLACE TEMP TABLE _snap_offsets (station_id VARCHAR, off INTEGER)")
    con.executemany("INSERT INTO _snap_offsets VALUES (?, ?)", sorted(_STATION_OFF.items()))
    ev = _EVENTS_SQL.format(spine=spine)
    base = con.execute(f"SELECT * FROM ({ev}) ORDER BY event_ticker, as_of_ts").df()
    key = ["event_ticker", "as_of_ts"]

    obs = con.execute(f"""
        WITH ev AS ({ev}),
        tg AS (
            SELECT e.event_ticker, e.as_of_ts, r.obs_ts, r.report_kind,
                   CASE WHEN r.report_kind = 'HFMETAR' THEN r.tgroup_tenth_c - {HFMETAR_LOWER_BOUND_TENTHS}
                        ELSE r.tgroup_tenth_c END AS v
            FROM ev e JOIN asos_observations r
              ON r.station_id = e.station_id AND r.available_at_ts <= e.as_of_ts
             AND r.obs_ts >= e.d0 AND r.obs_ts < e.d1
             AND r.report_kind IN ('METAR', 'SPECI', 'HFMETAR') AND r.tgroup_tenth_c IS NOT NULL
        ),
        six AS (
            SELECT e.event_ticker, e.as_of_ts, r.six_hr_max_tenth_c AS v
            FROM ev e JOIN asos_observations r
              ON r.station_id = e.station_id AND r.available_at_ts <= e.as_of_ts
             AND r.obs_ts - INTERVAL 6 HOUR >= e.d0 AND r.obs_ts < e.d1
             AND r.report_kind IN ('METAR', 'SPECI') AND r.six_hr_max_tenth_c IS NOT NULL
        ),
        agg AS (
            SELECT event_ticker, as_of_ts,
                   max(v) FILTER (WHERE report_kind <> 'HFMETAR') AS obs_hourly_max_tc,
                   max(v) FILTER (WHERE report_kind = 'HFMETAR') AS obs_hf_max_tc,
                   count(*) AS obs_n,
                   max(obs_ts) AS obs_last_ts
            FROM tg GROUP BY ALL
        ),
        last AS (
            SELECT event_ticker, as_of_ts, v AS obs_last_tc FROM tg
            QUALIFY row_number() OVER (PARTITION BY event_ticker, as_of_ts
                                       ORDER BY obs_ts DESC, report_kind) = 1
        ),
        sixagg AS (SELECT event_ticker, as_of_ts, max(v) AS obs_six_max_tc FROM six GROUP BY ALL)
        SELECT a.*, l.obs_last_tc, x.obs_six_max_tc
        FROM agg a JOIN last l USING (event_ticker, as_of_ts)
        LEFT JOIN sixagg x USING (event_ticker, as_of_ts)""").df()

    dsm = con.execute(f"""
        WITH ev AS ({ev})
        SELECT e.event_ticker, e.as_of_ts, r.max_f AS dsm_max_f, r.issued_at_ts AS dsm_issued_ts
        FROM ev e JOIN dsm_reports r
          ON r.station_id = e.station_id AND r.summary_date = e.climate_date
         AND r.available_at_ts <= e.as_of_ts AND r.max_f IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY e.event_ticker, e.as_of_ts
                                   ORDER BY r.issued_at_ts DESC, r.raw_text_sha256 DESC) = 1""").df()

    hrrr = con.execute(f"""
        WITH ev AS ({ev}),
        latest AS (
            SELECT e.event_ticker, e.as_of_ts, r.valid_ts, r.init_ts, r.value
            FROM ev e JOIN nwp_point_forecasts r
              ON r.station_id = e.station_id AND r.available_at_ts <= e.as_of_ts
             AND r.source = 'HRRR' AND r.var = 'TMP' AND r.member = 'det'
             AND r.valid_ts >= e.w0 AND r.valid_ts <= e.w1
            QUALIFY row_number() OVER (PARTITION BY e.event_ticker, e.as_of_ts, r.valid_ts
                                       ORDER BY r.init_ts DESC) = 1
        )
        SELECT event_ticker, as_of_ts, max(value) AS hrrr_day_max_k,
               max(value) FILTER (WHERE valid_ts > as_of_ts) AS hrrr_rem_max_k,
               count(*) AS hrrr_n_hours, max(init_ts) AS hrrr_latest_init
        FROM latest GROUP BY ALL""").df()

    nbm = con.execute(f"""
        WITH ev AS ({ev}),
        tmax AS (
            SELECT e.event_ticker, e.as_of_ts, r.init_ts, r.value
            FROM ev e JOIN nwp_point_forecasts r
              ON r.station_id = e.station_id AND r.available_at_ts <= e.as_of_ts
             AND r.source = 'NBM_CORE' AND r.var = 'TMAX' AND r.member = 'det' AND r.valid_ts = e.w1
            QUALIFY row_number() OVER (PARTITION BY e.event_ticker, e.as_of_ts ORDER BY r.init_ts DESC) = 1
        )
        SELECT t.event_ticker, t.as_of_ts, t.init_ts AS nbm_init, t.value AS nbm_tmax_k, s.value AS nbm_sd_k
        FROM tmax t JOIN ev e USING (event_ticker, as_of_ts)
        LEFT JOIN nwp_point_forecasts s
          ON s.station_id = e.station_id AND s.source = 'NBM_CORE' AND s.var = 'TMAX_ENS_STD_DEV'
         AND s.member = 'det' AND s.init_ts = t.init_ts AND s.valid_ts = e.w1
         AND s.available_at_ts <= e.as_of_ts""").df()

    out = base
    for part in (obs, dsm, hrrr, nbm):
        out = out.merge(part, on=key, how="left")
    out = out.sort_values(key, kind="mergesort").reset_index(drop=True)
    return _derive(out)


def _derive(f: pd.DataFrame) -> pd.DataFrame:
    """Deterministic derived columns (pure functions of the joined row)."""
    tg = f[["obs_hourly_max_tc", "obs_six_max_tc"]].max(axis=1)
    hf = f["obs_hf_max_tc"]
    dsm_tc = f["dsm_max_f"].map(lambda v: f_to_tenth_c(int(v)) if pd.notna(v) else np.nan)
    cand = pd.DataFrame({"hourly": tg, "hf": hf, "dsm": dsm_tc})
    m = cand.max(axis=1)
    src = np.where(
        m.isna(), None,
        np.where(dsm_tc.fillna(-1e9) > cand[["hourly", "hf"]].max(axis=1).fillna(-1e9), "dsm",
                 np.where(hf.fillna(-1e9) > tg.fillna(-1e9), "hf_asos", "hourly_metar")),
    )
    f["running_max_tenth_c"] = m.astype("Int64")
    f["running_max_source"] = pd.Series(src, index=f.index, dtype="object")
    f["running_max_f"] = f["running_max_tenth_c"].map(
        lambda v: tenth_c_to_f(int(v)) if pd.notna(v) else np.nan).astype("float64")
    f["obs_last_f"] = f["obs_last_tc"].map(lambda v: tenth_c_to_f(int(v)) if pd.notna(v) else np.nan).astype("float64")
    lst_hours = (pd.to_datetime(f["as_of_ts"]) - pd.to_datetime(f["d0"])).dt.total_seconds() / 3600.0
    f["lst_hour"] = lst_hours.astype("float64")
    f["hours_to_1800_lst"] = np.clip(18.0 - lst_hours, 0.0, 24.0).astype("float64")
    f["local_hour"] = [
        int(pd.Timestamp(t).tz_localize("UTC").tz_convert(_STATION_TZ[s]).hour)
        for t, s in zip(f["as_of_ts"], f["station_id"])
    ]
    f["hrrr_day_max_f"] = _k_to_f(f["hrrr_day_max_k"])
    f["hrrr_rem_max_f"] = _k_to_f(f["hrrr_rem_max_k"])
    f["nbm_tmax_f"] = _k_to_f(f["nbm_tmax_k"])
    f["nbm_sd_f"] = np.asarray(f["nbm_sd_k"], dtype="float64") * 9.0 / 5.0
    return f


QUOTE_INTERVALS_MIN = (1, 60)


def market_quotes(con: duckdb.DuckDBPyConnection, spine: str = "decision_snapshots") -> pd.DataFrame:
    """Latest closed candle per snapshot (available_at_ts <= as_of_ts).

    Milestone 3: 1-minute candles (kept around each decision anchor, ``kalshi_minute``) and 60-minute
    candles are both eligible; the one with the latest ``end_period_ts`` wins and a tie goes to the
    60-minute candle. Every fixed-clock decision time is on the hour, where the 60-minute candle ending
    at ``as_of_ts`` is the latest possible, so fixed-clock quotes are exactly the Milestone-2 quotes;
    event-driven snapshots (arbitrary minutes) get the book as of their own minute.
    """
    q = con.execute(f"""
        SELECT s.snapshot_id, r.end_period_ts AS quote_end_ts, r.period_interval_min AS quote_interval_min,
               CAST(r.yes_bid_close AS DOUBLE) AS yes_bid, CAST(r.yes_ask_close AS DOUBLE) AS yes_ask,
               CAST(r.yes_bid_close AS VARCHAR) AS yes_bid_str, CAST(r.yes_ask_close AS VARCHAR) AS yes_ask_str
        FROM {spine} s JOIN kalshi_candles r
          ON r.market_ticker = s.market_ticker AND r.period_interval_min IN {QUOTE_INTERVALS_MIN}
         AND r.available_at_ts <= s.as_of_ts
         AND r.yes_bid_close IS NOT NULL AND r.yes_ask_close IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY s.snapshot_id
                                   ORDER BY r.end_period_ts DESC, r.period_interval_min DESC) = 1""").df()
    sp = con.execute(f"""
        SELECT s.snapshot_id, s.market_ticker, s.event_ticker, s.station_id, s.climate_date, s.as_of_ts,
               m.strike_type, m.floor_strike, m.cap_strike
        FROM {spine} s JOIN kalshi_markets m ON m.ticker = s.market_ticker
        ORDER BY s.snapshot_id""").df()
    out = sp.merge(q, on="snapshot_id", how="left")
    lo, hi = [], []
    for st, fl, cp in zip(out["strike_type"], out["floor_strike"], out["cap_strike"]):
        if st == "between":
            lo.append(int(fl)); hi.append(int(cp))
        elif st == "greater":
            lo.append(int(fl) + 1); hi.append(None)
        elif st == "less":
            lo.append(None); hi.append(int(cp) - 1)
        else:
            raise ValueError(f"unsupported strike_type {st!r}")
    out["bracket_lo"] = pd.array(lo, dtype="Int64")
    out["bracket_hi"] = pd.array(hi, dtype="Int64")
    age = (pd.to_datetime(out["as_of_ts"]) - pd.to_datetime(out["quote_end_ts"])).dt.total_seconds() / 60.0
    out["quote_age_min"] = age.astype("float64")
    return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)


FEATURE_COLUMNS = [
    "running_max_tenth_c", "running_max_source", "running_max_f", "obs_n", "obs_last_f", "dsm_max_f",
    "lst_hour", "hours_to_1800_lst", "local_hour", "hrrr_day_max_f", "hrrr_rem_max_f", "hrrr_n_hours",
    "hrrr_latest_init", "nbm_tmax_f", "nbm_sd_f", "nbm_init",
]


def snapshot_features(con: duckdb.DuckDBPyConnection, spine: str = "decision_snapshots") -> pd.DataFrame:
    """Market-level feature matrix (one row per snapshot_id, sorted)."""
    ev = event_features(con, spine)
    mq = market_quotes(con, spine)
    out = mq.merge(ev[["event_ticker", "as_of_ts"] + FEATURE_COLUMNS], on=["event_ticker", "as_of_ts"], how="left")
    return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)


def _feature_digest(row: pd.Series) -> str:
    parts = []
    for c in FEATURE_COLUMNS:
        v = row[c]
        parts.append(f"{c}={'NA' if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA else repr(v)}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def write_decision_snapshots(con: duckdb.DuckDBPyConnection, spine: pd.DataFrame) -> dict:
    """Compute features for ``spine`` and (re)write its decision_snapshots rows."""
    con.register("_spine_df", spine)
    con.execute("CREATE OR REPLACE TEMP TABLE _spine AS SELECT * FROM _spine_df")
    con.unregister("_spine_df")
    feats = snapshot_features(con, "_spine")
    rows = []
    for r in feats.itertuples(index=False):
        b = Decimal(r.yes_bid_str) if isinstance(r.yes_bid_str, str) else None
        a = Decimal(r.yes_ask_str) if isinstance(r.yes_ask_str, str) else None
        two = b is not None and a is not None and b > 0 and a < 1
        rm = None if pd.isna(r.running_max_tenth_c) else int(r.running_max_tenth_c)
        rows.append(DecisionSnapshot(
            snapshot_id=r.snapshot_id, market_ticker=r.market_ticker, event_ticker=r.event_ticker,
            station_id=r.station_id, climate_date=pd.Timestamp(r.climate_date).date(),
            as_of_ts=pd.Timestamp(r.as_of_ts).to_pydatetime().replace(tzinfo=UTC),
            yes_bid_close=b, yes_ask_close=a, market_mid=(b + a) / 2 if two else None,
            running_max_tenth_c=rm, running_max_source=r.running_max_source if rm is not None else None,
            features_sha256=_feature_digest(pd.Series(r._asdict())),
        ))
    con.execute("DELETE FROM decision_snapshots WHERE snapshot_id IN (SELECT snapshot_id FROM _spine)")
    insert_rows(con, "decision_snapshots", rows)
    con.execute("DROP TABLE _spine")
    return {"snapshots_market_level": len(rows),
            "snapshots_event_level": int(feats[["event_ticker", "as_of_ts"]].drop_duplicates().shape[0])}
