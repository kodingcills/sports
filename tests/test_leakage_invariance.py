"""End-to-end future-perturbation invariance of the point-in-time feature store.

A synthetic two-station day (KNYC, KMDW, climate date 2026-12-15) is loaded
into the real DuckDB schema: HRRR + GEFS point forecasts, hourly METAR,
5-min HFMETAR (KMDW only; KNYC has none), delayed 1-min ASOS, CLI versions
and 60-min candles. Every row with available_at_ts > as_of_ts is then
randomised or deleted, and the feature matrix must not change by one bit.
Negative controls use realistic bugs (availability taken from init_ts,
obs_ts or a candle's start) and must be caught.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from decimal import Decimal

import duckdb
import numpy as np
import pandas as pd
import pytest

from sports.contracts import leakage
from sports.contracts.bracket_math import nws_round, tenth_c_to_f
from sports.contracts.schemas import (
    STATIONS,
    AsosObservation,
    CliReport,
    DecisionSnapshot,
    KalshiCandle,
    NwpPointForecast,
    create_tables,
    insert_rows,
    lst_day_bounds_utc,
    nwp_available_at,
)

UTC = dt.timezone.utc
DAY = dt.date(2026, 12, 15)
OFFSETS = {"KNYC": -5, "KMDW": -6}
MARKETS = {"KNYC": "KXHIGHNY-26DEC15-B44.5", "KMDW": "KXHIGHCHI-26DEC15-B34.5"}
HF_LAG = dt.timedelta(minutes=30)  # synthetic ingest lag for HFMETAR rows
METAR_LAG = dt.timedelta(minutes=20)  # synthetic ingest lag for hourly METAR rows


def _temp_tenth_c(station: str, ts: dt.datetime) -> int:
    """Deterministic diurnal curve in tenths of C (peak ~20Z)."""
    base = 40 if station == "KNYC" else 10
    hours = (ts - dt.datetime(2026, 12, 14, tzinfo=UTC)).total_seconds() / 3600
    return int(round(base + 45 * np.sin((hours - 14) / 24 * 2 * np.pi)))


def _metar(station: str, ts: dt.datetime, t: int, hf: bool) -> str:
    sign = "1" if t < 0 else "0"
    body = f"{'M' if t < 0 else ''}{abs(round(t / 10)):02d}"
    tail = " MADISHF" if hf else " AO2"
    return f"{station} {ts:%d%H%M}Z AUTO 00000KT 10SM CLR {body}/M05 A3000 RMK T{sign}{abs(t):03d}1050{tail}"


def _rows():
    nwp, obs, cli, candles = [], [], [], []
    start = dt.datetime(2026, 12, 14, tzinfo=UTC)
    for station in ("KNYC", "KMDW"):
        # HRRR hourly inits, fxx 0..30; GEFS 6-hourly, 3 members, fxx 0..42 step 6
        for h in range(0, 60):
            init = start + dt.timedelta(hours=h)
            for fxx in range(0, 31, 3):
                valid = init + dt.timedelta(hours=fxx)
                nwp.append(NwpPointForecast(
                    source="HRRR", member="det", station_id=station, init_ts=init, fxx=fxx, valid_ts=valid,
                    var="TMP", level="2 m above ground", value=_temp_tenth_c(station, valid) / 10 + 0.01 * h,
                    s3_key=f"hrrr.{init:%Y%m%d}/conus/hrrr.t{init:%H}z.wrfsfcf{fxx:02d}.grib2",
                    s3_last_modified_ts=init + dt.timedelta(minutes=60 + fxx),
                    publish_lag_s=6468, available_at_ts=nwp_available_at("HRRR", init)))
        for h in range(0, 60, 6):
            init = start + dt.timedelta(hours=h)
            for mem in ("gep01", "gep02", "gep03"):
                for fxx in range(0, 43, 6):
                    valid = init + dt.timedelta(hours=fxx)
                    nwp.append(NwpPointForecast(
                        source="GEFS", member=mem, station_id=station, init_ts=init, fxx=fxx, valid_ts=valid,
                        var="TMP", level="2 m above ground",
                        value=_temp_tenth_c(station, valid) / 10 + int(mem[-1]) * 0.3 - 0.6,
                        s3_key=f"gefs.{init:%Y%m%d}/{init:%H}/atmos/pgrb2sp25/{mem}.f{fxx:03d}",
                        publish_lag_s=15780, available_at_ts=nwp_available_at("GEFS", init)))
        # hourly METAR at :51, 5-min HFMETAR (not KNYC), 1-min ASOS (whole F, 6-day delay)
        for minute in range(0, 3 * 24 * 60, 5):
            ts = start + dt.timedelta(minutes=minute)
            t = _temp_tenth_c(station, ts)
            if ts.minute == 50:
                ts51 = ts + dt.timedelta(minutes=1)
                obs.append(AsosObservation(
                    station_id=station, obs_ts=ts51, report_kind="METAR", raw_text=_metar(station, ts51, t, False),
                    tgroup_tenth_c=t, body_whole_c=round(t / 10), iem_tmpf=round(tenth_c_to_f(t), 2),
                    precision="TENTH_C", available_at_ts=ts51 + METAR_LAG))
            if station != "KNYC":
                obs.append(AsosObservation(
                    station_id=station, obs_ts=ts, report_kind="HFMETAR", raw_text=_metar(station, ts, t, True),
                    tgroup_tenth_c=t, body_whole_c=round(t / 10), precision="TENTH_C",
                    available_at_ts=ts + HF_LAG))
            if minute % 60 == 0:
                obs.append(AsosObservation(
                    station_id=station, obs_ts=ts, report_kind="ASOS1MIN", whole_f=int(nws_round(tenth_c_to_f(t))),
                    precision="WHOLE_F", available_at_ts=ts + dt.timedelta(days=6)))
        # CLI: prior-day final, same-day prelim (afternoon) and final (next morning)
        off = OFFSETS[station]
        pil = STATIONS["KXHIGHNY" if station == "KNYC" else "KXHIGHCHI"].cli_pil
        for summary, issued, mx in (
            (DAY - dt.timedelta(days=1), dt.datetime(2026, 12, 15, 6, 30, tzinfo=UTC), 41),
            (DAY, dt.datetime(2026, 12, 15, 21, 30, tzinfo=UTC), 44),
            (DAY, dt.datetime(2026, 12, 16, 7, 0, tzinfo=UTC), 45),
        ):
            text = f"{pil} CLIMATE REPORT {summary} MAXIMUM {mx}"
            rank = 1 if issued.hour == 21 or summary != DAY else 2
            cli.append(CliReport(
                pil=pil, station_id=station, summary_date=summary, lst_utc_offset_h=off, issued_at_ts=issued,
                is_preliminary=issued < lst_day_bounds_utc(summary, off)[1], is_corrected=False, maximum_f=mx,
                version_rank=rank, raw_text=text, raw_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                available_at_ts=issued))
        # hourly candles for the market
        for h in range(0, 72):
            end = start + dt.timedelta(hours=h + 1)
            bid = (h % 40 + 5) / 100
            candles.append(KalshiCandle(
                market_ticker=MARKETS[station], period_interval_min=60, end_period_ts=end, source_tier="live",
                yes_bid_open=q(bid), yes_bid_high=q(bid), yes_bid_low=q(bid), yes_bid_close=q(bid),
                yes_ask_open=q(bid + 0.03), yes_ask_high=q(bid + 0.03), yes_ask_low=q(bid + 0.03),
                yes_ask_close=q(bid + 0.03), price_open=None, price_high=None, price_low=None, price_close=None,
                price_mean=None, price_previous=None, volume=q(10.0 * h), open_interest=q(100.0 + h),
                available_at_ts=end))
    return nwp, obs, cli, candles


def q(v: float) -> Decimal:
    return Decimal(f"{v:.4f}")


@pytest.fixture(scope="module")
def store_rows():
    return _rows()


def _store(rows, as_of_list):
    con = duckdb.connect()
    create_tables(con)
    nwp, obs, cli, candles = rows
    insert_rows(con, "nwp_point_forecasts", nwp)
    insert_rows(con, "asos_observations", obs)
    insert_rows(con, "cli_reports", cli)
    insert_rows(con, "kalshi_candles", candles)
    snaps = []
    for i, as_of in enumerate(as_of_list):
        for station in ("KNYC", "KMDW"):
            sid = f"{station}-{i:02d}"
            snaps.append(DecisionSnapshot(
                snapshot_id=sid, market_ticker=MARKETS[station], event_ticker=MARKETS[station].rsplit("-", 1)[0],
                station_id=station, climate_date=DAY, as_of_ts=as_of, yes_bid_close=None, yes_ask_close=None,
                market_mid=None, running_max_tenth_c=None, running_max_source=None,
                features_sha256=hashlib.sha256(sid.encode()).hexdigest()))
    insert_rows(con, "decision_snapshots", snaps)
    return con


def features(con):
    return leakage.build_feature_matrix(con, OFFSETS)


CUTOFFS = [
    dt.datetime(2026, 12, 15, 15, 7, tzinfo=UTC),  # mid-morning ET, before any same-day CLI
    dt.datetime(2026, 12, 15, 21, 41, tzinfo=UTC),  # just after the afternoon preliminary CLI
    dt.datetime(2026, 12, 16, 6, 55, tzinfo=UTC),  # after LST day end, before the final CLI
]


@pytest.mark.parametrize("cutoff", CUTOFFS, ids=lambda c: c.strftime("%dT%H%M"))
def test_features_are_invariant_to_future_rows(store_rows, cutoff):
    as_ofs = [cutoff - dt.timedelta(hours=3, minutes=13), cutoff - dt.timedelta(minutes=47), cutoff]
    con = _store(store_rows, as_ofs)
    report = leakage.assert_future_perturbation_invariant(con, features, cutoff, trials=4, seed=7)
    for t in ("nwp_point_forecasts", "asos_observations", "cli_reports", "kalshi_candles"):
        assert report.future_rows[t] > 0, t
        assert report.past_rows[t] > 0, t
    f = features(con)
    assert len(f) == 6 and f["obs_running_max_tenth_c"].notna().all()
    assert f["nwp_HRRR_max"].notna().all() and f["nwp_GEFS_max"].notna().all()
    assert f["yes_bid_close"].notna().all()
    # the running max uses only reports available by as_of and inside the LST day
    for _, row in f.iterrows():
        station, i = row.snapshot_id.split("-")
        as_of = as_ofs[int(i)]
        day_start = lst_day_bounds_utc(DAY, OFFSETS[station])[0]
        visible = [o.tgroup_tenth_c for o in store_rows[1] if o.station_id == station
                   and o.precision == "TENTH_C" and o.available_at_ts <= as_of and o.obs_ts >= day_start]
        assert row.obs_running_max_tenth_c == max(visible)


def test_preliminary_cli_is_visible_only_after_issuance(store_rows):
    early, late = CUTOFFS[0], CUTOFFS[1]
    con = _store(store_rows, [early, late])
    f = features(con).set_index("snapshot_id")
    assert pd.isna(f.loc["KNYC-00", "cli_latest_max_f"])
    assert f.loc["KNYC-01", "cli_latest_max_f"] == 44 and bool(f.loc["KNYC-01", "cli_latest_is_preliminary"])
    assert f.loc["KNYC-01", "cli_n_versions"] == 1


# --------------------------------------------------------------------------
# Negative controls: realistic leaks must be caught
# --------------------------------------------------------------------------
def leaky_nwp_by_init_time(con):
    """Bug: treats a forecast as known at its init time (ignores the publish lag)."""
    return con.execute("""
        SELECT s.snapshot_id, max(r.init_ts) AS latest_init, max_by(r.value, r.init_ts) AS v
        FROM decision_snapshots s JOIN nwp_point_forecasts r
          ON r.station_id = s.station_id AND r.init_ts <= s.as_of_ts AND r.source = 'HRRR' AND r.fxx = 6
        GROUP BY ALL ORDER BY 1""").df()


def leaky_obs_by_obs_time(con):
    """Bug: filters observations on obs_ts (ignores ingest lag)."""
    return con.execute("""
        SELECT s.snapshot_id, max(r.tgroup_tenth_c) AS m
        FROM decision_snapshots s JOIN asos_observations r
          ON r.station_id = s.station_id AND r.obs_ts <= s.as_of_ts AND r.precision = 'TENTH_C'
        GROUP BY ALL ORDER BY 1""").df()


def leaky_candle_by_start_time(con):
    """Bug: uses a candle once its period has started instead of ended."""
    return con.execute("""
        SELECT s.snapshot_id, max_by(r.yes_bid_close, r.end_period_ts) AS bid
        FROM decision_snapshots s JOIN kalshi_candles r
          ON r.market_ticker = s.market_ticker AND r.end_period_ts - INTERVAL 1 HOUR <= s.as_of_ts
        GROUP BY ALL ORDER BY 1""").df()


def leaky_whole_table_stat(con):
    """Bug: normalises with a statistic over the whole table (future included)."""
    return con.execute("""
        SELECT s.snapshot_id, (SELECT avg(value) FROM nwp_point_forecasts) AS mu
        FROM decision_snapshots s ORDER BY 1""").df()


@pytest.mark.parametrize(
    "leaky", [leaky_nwp_by_init_time, leaky_obs_by_obs_time, leaky_candle_by_start_time, leaky_whole_table_stat]
)
def test_negative_control_leaky_queries_are_caught(store_rows, leaky):
    cutoff = CUTOFFS[0]
    con = _store(store_rows, [cutoff - dt.timedelta(minutes=29), cutoff])
    with pytest.raises(leakage.FutureLeakageError):
        leakage.assert_future_perturbation_invariant(con, leaky, cutoff, trials=4, seed=11)


def test_correct_variants_of_the_controls_pass(store_rows):
    """Same queries with the availability filter: invariant."""
    cutoff = CUTOFFS[0]
    con = _store(store_rows, [cutoff - dt.timedelta(minutes=29), cutoff])

    def fixed(c):
        return c.execute("""
            SELECT s.snapshot_id, max(r.tgroup_tenth_c) AS m
            FROM decision_snapshots s JOIN asos_observations r
              ON r.station_id = s.station_id AND r.available_at_ts <= s.as_of_ts AND r.precision = 'TENTH_C'
            GROUP BY ALL ORDER BY 1""").df()

    leakage.assert_future_perturbation_invariant(con, fixed, cutoff, trials=4, seed=11)


# --------------------------------------------------------------------------
# Verifier guards
# --------------------------------------------------------------------------
def test_verifier_refuses_later_snapshots_and_vacuous_runs(store_rows):
    cutoff = CUTOFFS[0]
    con = _store(store_rows, [cutoff + dt.timedelta(hours=1)])
    with pytest.raises(ValueError, match="after as_of_ts"):
        leakage.assert_future_perturbation_invariant(con, features, cutoff)
    con = _store(store_rows, [cutoff])
    with pytest.raises(ValueError, match="vacuous"):
        leakage.assert_future_perturbation_invariant(
            con, features, dt.datetime(2027, 1, 1, tzinfo=UTC), tables=("cli_reports",))
    with pytest.raises(ValueError, match="timezone-aware"):
        leakage.assert_future_perturbation_invariant(con, features, cutoff.replace(tzinfo=None))


def test_latest_available_requires_point_in_time_table():
    con = duckdb.connect()
    create_tables(con)
    with pytest.raises(ValueError, match="not a point-in-time source"):
        leakage.latest_available(con, "SELECT * FROM decision_snapshots", "kalshi_markets",
                                 on={"market_ticker": "ticker"}, order_by=["close_time"], select=["status"])


def test_frame_digest_is_bit_exact():
    a = pd.DataFrame({"x": [0.0, np.nan], "s": ["a", None]})
    assert leakage.frame_digest(a) == leakage.frame_digest(a.copy())
    assert leakage.frame_digest(a) != leakage.frame_digest(pd.DataFrame({"x": [-0.0, np.nan], "s": ["a", None]}))
    assert leakage.frame_digest(a) != leakage.frame_digest(pd.DataFrame({"x": [0.0, 1e-300], "s": ["a", None]}))
    assert leakage.frame_digest(a) != leakage.frame_digest(a.astype({"x": "float32"}))
