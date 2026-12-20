"""Challenger v1.2: guards, LAMP bulletin parser isolation, IFS request plan, point-in-time feature selection."""

from __future__ import annotations

import datetime as dt
import gzip
import re

import duckdb
import numpy as np
import pandas as pd
import pytest

from sports.features.store import FEATURE_SETS
from sports.features.v12_names import IFS_BRACKET, IFS_EVENT, LAMP_BRACKET, LAMP_EVENT
from sports.v12 import guard
from sports.v12 import ingest as I
from sports.v12.features import build_v12_raw

V = guard.DevGuardViolation


# ---------------------------------------------------------------- guard
@pytest.mark.parametrize("d", [dt.date(2026, 8, 21), dt.date(2026, 12, 18), dt.date(2024, 12, 17)])
def test_guard_refuses_dates_outside_window(d):
    with pytest.raises(V):
        guard.assert_date(d)


def test_guard_accepts_window_ends():
    assert guard.assert_date(dt.date(2026, 8, 20)) == dt.date(2026, 8, 20)
    assert guard.assert_date(dt.datetime(2024, 12, 18, 23, 59)) == dt.date(2024, 12, 18)


@pytest.mark.parametrize("s", ["KPHL", "KXHIGHPHIL", "KLAX", "KXHIGHLAX", "PHL", "LAX", "KBOS", "kphl", ""])
def test_guard_refuses_non_dev_stations(s):
    assert not guard.station_allowed(s.upper())
    with pytest.raises(V):
        guard.assert_station(s)


@pytest.mark.parametrize("s", guard.DEV_STATIONS)
def test_guard_accepts_dev_stations(s):
    assert guard.assert_station(s.lower()) == s


@pytest.mark.parametrize("p", ["data/m3_holdout.json", "x/holdout_ledger.json", "/a/b/my_HOLDOUT_frame.parquet"])
def test_guard_refuses_holdout_paths(p):
    with pytest.raises(V):
        guard.assert_path(p)


def test_assert_pit_refuses_future_rows_and_counts_used():
    t = pd.Timestamp("2026-06-01 15:00")
    df = pd.DataFrame({"as_of_ts": [t, t], "a": [t, pd.NaT], "b": [t - pd.Timedelta("1h"), t]})
    assert guard.assert_pit(df, ["a", "b"]) == 3
    df.loc[1, "b"] = t + pd.Timedelta("1s")
    with pytest.raises(V, match="b"):
        guard.assert_pit(df, ["a", "b"])


def test_assert_frame_refuses_forbidden_series_and_late_dates():
    ok = pd.DataFrame({"climate_date": [dt.date(2026, 8, 20)], "station_id": ["KNYC"],
                       "event_ticker": ["KXHIGHNY-26AUG20"], "market_ticker": ["KXHIGHNY-26AUG20-B80.5"]})
    guard.assert_frame(ok)
    with pytest.raises(V):
        guard.assert_frame(ok.assign(event_ticker="KXHIGHPHIL-26AUG20"))
    with pytest.raises(V):
        guard.assert_frame(ok.assign(climate_date=dt.date(2026, 8, 21)))
    with pytest.raises(V):
        guard.assert_frame(ok.assign(station_id="KLAX"))


def test_lag_functions():
    c = guard.to_s("2026-06-01 12:30")
    assert guard.lamp_available_s(c) - c == 600
    i0, i12 = guard.to_s("2026-06-01 00:00"), guard.to_s("2026-06-01 12:00")
    assert guard.ifs_available_s(i0, 0) == guard.to_s("2026-06-01 08:45")
    assert guard.ifs_available_s(i12, 12) == guard.to_s("2026-06-01 19:45")


# ---------------------------------------------------------------- LAMP parser
def _bulletin(st: str, day: dt.date, hhmm: str = "1230", t0: int = 70) -> str:
    h0 = int(hhmm[:2]) + 1
    hours = " ".join(f"{(h0 + i) % 24:02d}" for i in range(25))
    tmp = " ".join(f"{t0 + i % 7:2d}" for i in range(25))
    dpt = " ".join(f"{t0 - 10:2d}" for _ in range(25))
    cld = " ".join(("CL", "FW", "SC", "BK", "OV")[i % 5] for i in range(25))
    cig = " ".join(f"{8 - i % 3:2d}" for i in range(25))
    return (f" {st}   GFS LAMP GUIDANCE   {day.month}/{day.day:02d}/{day.year}  {hhmm} UTC\n"
            f" UTC  {hours} \n TMP  {tmp} \n DPT  {dpt} \n CLD  {cld} \n CIG  {cig} \n"
            + " " * 81 + "\n")


def test_parse_lamp_keeps_only_dev_stations_and_dev_dates():
    txt = ("\n" + _bulletin("KPHL", dt.date(2026, 8, 1)) + _bulletin("KNYC", dt.date(2026, 8, 1))
           + _bulletin("KLAX", dt.date(2026, 8, 1)) + _bulletin("KDEN", dt.date(2026, 8, 20), "2330")
           + _bulletin("KNYC", dt.date(2026, 8, 21)) + _bulletin("KAUS", dt.date(2024, 12, 17)))
    rows = I.parse_lamp(txt.encode())
    df = pd.DataFrame(rows)
    assert set(df["station_id"]) == {"KNYC", "KDEN"}
    assert df["cycle_ts"].max() == pd.Timestamp("2026-08-20 23:30")
    assert len(df) == 50
    k = df[df["station_id"] == "KNYC"].reset_index(drop=True)
    assert k.loc[0, "valid_ts"] == pd.Timestamp("2026-08-01 13:00")
    assert k.loc[24, "valid_ts"] == pd.Timestamp("2026-08-02 13:00")
    assert k.loc[0, "available_at_ts"] == pd.Timestamp("2026-08-01 12:40")
    assert k.loc[0, "tmp_f"] == 70 and k.loc[0, "dpt_f"] == 60 and k.loc[0, "cld_frac"] == 0.0 and k.loc[3, "cld_frac"] == 0.75
    d = df[df["station_id"] == "KDEN"]
    assert d["valid_ts"].min() == pd.Timestamp("2026-08-21 00:00")  # forecast hours after a 08-20 cycle are fine


def test_parse_lamp_missing_sentinel_is_nan():
    b = _bulletin("KMIA", dt.date(2026, 8, 1)).replace(" TMP  70", " TMP 999", 1)
    rows = I.parse_lamp(b.encode())
    assert np.isnan(rows[0]["tmp_f"]) and rows[1]["tmp_f"] == 71


def test_parse_lamp_rejects_misaligned_hours():
    bad = _bulletin("KNYC", dt.date(2026, 8, 1)).replace(" UTC  13 14", " UTC  14 15")
    with pytest.raises(ValueError):
        I.parse_lamp(bad.encode())


def test_lamp_request_plan_is_dev_only():
    ms = I.months(guard.DATA_FIRST, guard.DEV_END)
    assert ms[0] == "202412" and ms[-1] == "202608" and len(ms) == 21
    assert I.LAMP_CYCLES == tuple(range(8, 24))


# ---------------------------------------------------------------- IFS request plan
class _FakeFetcher:
    def __init__(self):
        self.urls = []

    def get(self, url, rng=None):
        self.urls.append(url)
        return None  # every object "absent": exercises the plan without any network


def test_ifs_plan_never_targets_after_dev_end():
    jobs = I.ifs_jobs(guard.DATA_FIRST, guard.DEV_END)
    assert jobs[0] == (guard.DATA_FIRST, 12) and jobs[-1] == (guard.DEV_END, 12)
    assert all(d <= guard.DEV_END for d, _ in jobs)
    fe = _FakeFetcher()
    rows, info = I.fetch_ifs_cycle(guard.DEV_END, 12, fe, I.Grid())
    steps = sorted(int(re.search(r"-(\d+)h-oper-fc", u).group(1)) for u in fe.urls)
    assert steps == [6, 9, 12]  # the D+1 (2026-08-21) steps are never requested
    with pytest.raises(V):
        I.fetch_ifs_cycle(dt.date(2026, 8, 21), 0, fe, I.Grid())


# ---------------------------------------------------------------- features
def test_feature_sets_compose():
    fs = FEATURE_SETS["m3+lamp+ifs"]
    assert all(c in fs["event"] for c in LAMP_EVENT + IFS_EVENT)
    assert fs["bracket_extra"] == LAMP_BRACKET + IFS_BRACKET
    agn = FEATURE_SETS["m3+lamp+agn"]
    assert "city_code" not in agn["event"] and agn["agnostic"]
    assert "city_code" in FEATURE_SETS["m3+lamp"]["event"]
    assert "lamph_rem_max_f" not in FEATURE_SETS["m3"]["event"]


def test_m3_config_hash_unchanged():
    from sports.backtest import m3_run
    from sports.v11.run import arena_config

    cfg = arena_config("m3", False, workers=3)
    frozen = __import__("json").load(open(m3_run.REPO / "configs" / "m3_frozen.json"))
    assert m3_run.model_config_sha(cfg) == frozen["model_config_sha256"]


def _tiny_store(con):
    from sports.ingest.snapshots import _STATION_OFF  # noqa: F401  (offsets used by the spine SQL)

    con.execute("CREATE TABLE decision_snapshots (snapshot_id VARCHAR, market_ticker VARCHAR, event_ticker VARCHAR, "
                "station_id VARCHAR, climate_date DATE, as_of_ts TIMESTAMP)")
    con.execute(I.LAMP_DDL)
    con.execute(I.IFS_DDL)
    day = dt.date(2026, 6, 10)
    for h in (14, 18):  # 10:00 / 14:00 EDT
        con.execute("INSERT INTO decision_snapshots VALUES (?, ?, ?, 'KNYC', ?, ?)",
                    [f"s{h}", f"KXHIGHNY-26JUN10-B80.5", "KXHIGHNY-26JUN10", day, dt.datetime(2026, 6, 10, h)])
    rows = []
    for c in range(8, 24):
        cyc = dt.datetime(2026, 6, 10, c, 30)
        for i in range(25):
            v = cyc.replace(minute=0) + dt.timedelta(hours=i + 1)
            rows.append(("KNYC", cyc, v, 70.0 + c + (10 - abs(v.hour - 19)), 60.0, 0.5, 6.0,
                         cyc + dt.timedelta(minutes=10)))
    con.executemany("INSERT INTO lamp_hourly VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    irows = []
    for init, steps in ((dt.datetime(2026, 6, 9, 12), (30, 33, 36)), (dt.datetime(2026, 6, 10, 0), (18, 21, 24)),
                        (dt.datetime(2026, 6, 10, 12), (6, 9, 12))):
        av = init + dt.timedelta(seconds=guard.IFS_LAG_S[init.hour])
        for s in steps:
            irows.append(("KNYC", init, init.hour, s, init + dt.timedelta(hours=s), day, "mx2t3",
                          300.0 + init.hour / 12 + s / 100, 40.75, -74.0, av))
        s = steps[1]
        irows.append(("KNYC", init, init.hour, s, init + dt.timedelta(hours=s), day, "2t", 299.0, 40.75, -74.0, av))
        irows.append(("KNYC", init, init.hour, s, init + dt.timedelta(hours=s), day, "2d", 290.0, 40.75, -74.0, av))
    con.executemany("INSERT INTO ifs_point VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", irows)
    return con


def test_v12_raw_selects_newest_available_bulletin_and_cycle():
    con = _tiny_store(duckdb.connect())
    r = build_v12_raw(con, "decision_snapshots").set_index("as_of_ts")
    a, b = r.loc[pd.Timestamp("2026-06-10 14:00")], r.loc[pd.Timestamp("2026-06-10 18:00")]
    # 14:00Z: newest LAMP 13:30 (available 13:40), previous 12:30; IFS 00Z (12Z not until 19:45)
    assert a["lamph_avail"] == pd.Timestamp("2026-06-10 13:40")
    assert a["lamph_prev_avail"] == pd.Timestamp("2026-06-10 12:40")
    assert a["lamph_rev_f"] == pytest.approx(1.0)
    assert a["lamph_rem_max_f"] == pytest.approx(70 + 13 + 10)
    assert a["lamph_h_to_peak"] == 5
    assert a["ifs_avail"] == pd.Timestamp("2026-06-10 08:45")
    assert a["ifs_prev_avail"] == pd.Timestamp("2026-06-09 19:45")
    exp = (300.24 - 273.15) * 1.8 + 32
    assert a["ifs_max_f"] == pytest.approx(exp)
    assert a["ifs_rev_f"] == pytest.approx(((300.24) - (301.36)) * 1.8)
    assert a["ifs_dpd_f"] == pytest.approx(9 * 1.8)
    assert b["ifs_avail"] == pd.Timestamp("2026-06-10 08:45")  # 18:00Z < 19:45Z: still the 00Z run
    assert b["lamph_avail"] == pd.Timestamp("2026-06-10 17:40")
    for c in ("lamph_avail", "lamph_prev_avail", "ifs_avail", "ifs_prev_avail"):
        assert (pd.to_datetime(r[c]) <= r.index.to_series()).all()


def test_v12_raw_missing_sources_are_nan():
    con = _tiny_store(duckdb.connect())
    con.execute("DELETE FROM lamp_hourly")
    con.execute("DELETE FROM ifs_point WHERE init_ts >= '2026-06-10'")
    r = build_v12_raw(con, "decision_snapshots")
    assert r["lamph_rem_max_f"].isna().all() and r["lamph_avail"].isna().all()
    # only the 12Z of the day before is admissible: it is the newest, no previous cycle
    assert r["ifs_max_f"].notna().all() and r["ifs_rev_f"].isna().all()


def test_lamp_gzip_roundtrip_in_memory():
    txt = ("\n" + _bulletin("KMIA", dt.date(2025, 7, 1)) + _bulletin("KXHIGHPHIL", dt.date(2025, 7, 1))).encode()
    rows = I.parse_lamp(gzip.decompress(gzip.compress(txt)))
    assert {r["station_id"] for r in rows} == {"KMIA"}
    assert np.isfinite([r["tmp_f"] for r in rows]).all()
