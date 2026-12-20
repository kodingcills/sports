"""Challenger v2: schedule, guards and the development backtest harness (real-data tests skip without data)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sports.v2 import backtest as bt
from sports.v2 import guard, schedule
from sports.v2.config import SETTLEMENT_SOURCE_PRIORITY, ToxicityConfig, V2Config


def test_settlement_priority_is_twc_first():
    assert SETTLEMENT_SOURCE_PRIORITY[0] == "TWC" and SETTLEMENT_SOURCE_PRIORITY[1] == "NWS"


@pytest.mark.parametrize("minute,expected", [(50, False), (51, True), (56, True), (58, True), (59, False)])
def test_metar_window_with_receipt_lag(minute, expected):
    ts = dt.datetime(2025, 7, 1, 14, minute, 30)
    assert schedule.metar_window(ts, ToxicityConfig()) is expected


def test_metar_window_without_extension_is_spec():
    cfg = ToxicityConfig(receipt_lag_ext_min=0)
    assert schedule.metar_window(dt.datetime(2025, 7, 1, 14, 56, 59), cfg)
    assert not schedule.metar_window(dt.datetime(2025, 7, 1, 14, 57, 0), cfg)


@pytest.mark.parametrize("h,m,expected", [(5, 44, False), (5, 45, True), (6, 5, True), (6, 6, False), (11, 50, True),
                                          (23, 59, True), (0, 3, True), (14, 46, False)])
def test_synoptic_window(h, m, expected):
    assert schedule.synoptic_window(dt.datetime(2025, 7, 1, h, m), ToxicityConfig()) is expected


def test_candle_sql_matches_python_schedule():
    import duckdb

    cfg = ToxicityConfig()
    ends = pd.date_range("2025-07-01 00:01", "2025-07-02 00:00", freq="1min")
    con = duckdb.connect(":memory:")
    con.register("c", pd.DataFrame({"end_period_ts": ends}))
    got = con.execute(f"SELECT {schedule.candle_pull_sql(cfg, 'end_period_ts')} FROM c").fetchnumpy()
    flag = list(got.values())[0]
    want = [schedule.toxic_reason((t - pd.Timedelta(minutes=1)).to_pydatetime(), cfg) is not None for t in ends]
    assert list(map(bool, flag)) == want
    m3 = con.execute(f"SELECT {schedule.candle_pull_sql(None, 'end_period_ts')} FROM c").fetchnumpy()
    assert int(np.sum(list(m3.values())[0])) == 24 * 5


def test_event_windows():
    speci = pd.DataFrame({"station_id": ["KNYC"], "obs_ts": [pd.Timestamp("2025-07-01 14:13")]})
    settle = pd.DataFrame({"station_id": ["KMIA"], "issued_at_ts": [pd.Timestamp("2025-07-01 06:16")], "kind": ["dsm"]})
    w = schedule.event_windows(speci, settle, ToxicityConfig())
    assert list(w["reason"]) == ["speci", "dsm"]
    wins = [schedule.Window(r.start.to_pydatetime(), r.end.to_pydatetime(), r.reason) for r in w.itertuples()]
    assert schedule.in_event_window(dt.datetime(2025, 7, 1, 14, 20), wins) == "speci"
    assert schedule.in_event_window(dt.datetime(2025, 7, 1, 14, 21), wins) is None
    assert schedule.in_event_window(dt.datetime(2025, 7, 1, 6, 20), wins) == "dsm"


def test_guards_refuse_holdout_and_forbidden_cities(tmp_path):
    with pytest.raises(guard.DevGuardViolation):
        guard.assert_not_holdout_path(tmp_path / "m3_holdout.json")
    with pytest.raises(guard.DevGuardViolation):
        guard.open_store_read_only(tmp_path / "shadow_l2.duckdb")
    bad = pd.DataFrame({"climate_date": [dt.date(2026, 8, 21)], "market_ticker": ["KXHIGHNY-26AUG21-B80.5"]})
    with pytest.raises(guard.DevGuardViolation):
        guard.assert_frame_dates(bad)
    with pytest.raises(guard.DevGuardViolation):
        guard.assert_frame_cities(pd.DataFrame({"market_ticker": ["KXHIGHLAX-25JUL01-B80.5"]}))
    guard.assert_frame_cities(pd.DataFrame({"market_ticker": ["KXHIGHDEN-25JUL01-B80.5"], "station_id": ["KDEN"]}))


def test_block_bootstrap_is_paired_and_circular():
    dates = [dt.date(2025, 6, 1) + dt.timedelta(days=i) for i in range(30)]
    bb = bt.BlockBoot(dates, B=50, block=7, seed=1)
    assert bb.IDX.shape == (50, 30) and bb.IDX.min() >= 0 and bb.IDX.max() < 30
    d = np.diff(bb.IDX[:, :7], axis=1) % 30
    assert np.all(d == 1)


def test_zone():
    assert bt.zone_of(0.05) == bt.ZONES[0] and bt.zone_of(0.15) == bt.ZONES[1] and bt.zone_of(0.5) == bt.ZONES[2]


REAL = bt.EVAL_PARQUET.exists() and bt.CANDLES_PARQUET.exists()


@pytest.mark.skipif(not REAL, reason="development frames not present")
def test_real_data_reproduces_m3_maker_ex17():
    f, c1 = bt.load_frames()
    ex = bt.fill_extremes(f, c1, None, None)
    o = bt.simulate(f, ex, ex, "", V2Config())
    fl = o[o["filled"]]
    assert len(o) == 20987 and len(fl) == 11056
    assert round(float(fl["net1"].sum()), 2) == 433.50
    assert pd.to_datetime(o["climate_date"]).max().date() <= dt.date(2026, 8, 20)
    assert not o["gated"].any()
