"""Ingestion parsers and row builders (offline: probe evidence + synthetic text)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from sports.contracts.bracket_math import nws_round, tenth_c_to_f
from sports.contracts.schemas import (
    OBS_AVAILABILITY_LAG,
    PUBLISH_LAG_SECONDS,
    CliReport,
    DsmReport,
    KalshiMarket,
)
from sports.ingest import iem, kalshi, noaa, snapshots
from sports.ingest.cities import CITIES, resolve_cities

UTC = dt.timezone.utc
ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "research/spikes/probe-1-kalshi/evidence"
P2 = ROOT / "research/spikes/probe-2-weather-archive/evidence"


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _cli_text(ddhhmm: str, day: str, high: str, bbb: str = "") -> str:
    return (f"000 \nCDUS41 KOKX {ddhhmm}{(' ' + bbb) if bbb else ''}\nCLINYC\n\nCLIMATE REPORT\n"
            f"...THE CENTRAL PARK NY CLIMATE SUMMARY FOR {day}...\n\nTEMPERATURE (F)\n YESTERDAY\n"
            f"  MAXIMUM         {high}   2:51 PM  74    1990  52      4       56\n  MINIMUM         38\n")


def test_cli_parse_maximum_flags_and_dates():
    assert iem.parse_cli(_cli_text("150617", "NOVEMBER 14 2026", "46"))[:2] == (dt.date(2026, 11, 14), 46)
    assert iem.parse_cli(_cli_text("150617", "JULY 4 2026", "92R"))[1] == 92  # record flag
    assert iem.parse_cli(_cli_text("150617", "JULY 4 2026", "MM"))[1] is None
    assert iem.parse_cli(_cli_text("150617", "JULY 4 2026", "-5"))[1] == -5
    assert iem.parse_cli(_cli_text("150617", "JULY 4 2026", "51", bbb="CCA"))[2] is True


def test_wmo_time_is_anchored_to_filename_across_month_end():
    # product transmitted 31st 23:58Z, filed by IEM at 00:01Z on the 1st of the next month
    t = iem.anchored_wmo_time("312358", dt.datetime(2026, 11, 1, 0, 1, tzinfo=UTC))
    assert t == dt.datetime(2026, 10, 31, 23, 58, tzinfo=UTC)
    ts, hdr, bbb = iem.issuance_ts("CLINYC_202611150617.txt", _cli_text("150617", "NOVEMBER 14 2026", "46"))
    assert ts == dt.datetime(2026, 11, 15, 6, 17, tzinfo=UTC) and hdr == "CDUS41 KOKX 150617" and bbb is None


def test_cli_rows_rank_versions_and_flag_preliminary_by_lst_clock():
    prods = [
        ("CLINYC_202611142132.txt", _cli_text("142132", "NOVEMBER 14 2026", "46")),  # afternoon: preliminary
        ("CLINYC_202611150617.txt", _cli_text("150617", "NOVEMBER 14 2026", "46")),  # after 05Z: final
        ("CLINYC_202611150617.txt", _cli_text("150617", "NOVEMBER 14 2026", "46")),  # duplicate entry
        ("CLINYC_202611151321.txt", _cli_text("151321", "NOVEMBER 14 2026", "47", bbb="CCA")),  # revision
    ]
    rows, st = iem.cli_rows(CITIES["NY"], prods)
    assert st["duplicates"] == 1 and len(rows) == 3
    assert [r.version_rank for r in rows] == [1, 2, 3]
    assert [r.is_preliminary for r in rows] == [True, False, False]
    assert all(isinstance(r, CliReport) and r.available_at_ts == r.issued_at_ts for r in rows)
    assert rows[2].is_corrected and rows[2].maximum_f == 47


# --------------------------------------------------------------------------
# DSM
# --------------------------------------------------------------------------
def test_dsm_parser_on_probe2_evidence():
    recs = iem.parse_dsm((P2 / "04_iem_dsm_DSMMDW_recent_2026-12.txt").read_text(), "KMDW",
                         dt.datetime(2026, 12, 19, tzinfo=UTC))
    assert recs[0] == {"day": dt.date(2026, 12, 9), "hhmm": None, "max_f": 47, "max_t": "1440"}
    assert recs[1] == {"day": dt.date(2026, 12, 10), "hhmm": "1500", "max_f": 46, "max_t": "1314"}
    assert all(r["max_f"] is not None for r in recs)
    # COR corrections, three-digit and negative maxima, other stations ignored
    t = "KNYC DS COR 10/11 621651/ 480608//\nKNYC DS 1500 12/07 1021530/\nKMDW DS 03/01 -051230/\nKLGA DS 10/11 601200/"
    got = iem.parse_dsm(t, "KNYC", dt.datetime(2026, 11, 15, 5, 30, tzinfo=UTC))
    assert [(r["day"], r["max_f"], r["hhmm"]) for r in got] == [(dt.date(2026, 11, 10), 62, None),
                                                                 (dt.date(2026, 7, 12), 102, "1500")]
    neg = iem.parse_dsm(t, "KMDW", dt.datetime(2027, 1, 4, tzinfo=UTC))
    assert neg[0]["max_f"] == -5 and neg[0]["day"] == dt.date(2027, 1, 3)


def test_dsm_rows_use_the_later_of_wmo_and_filename_time():
    text = "001 \nCXUS41 KOKX 150529\nDSMNYC\nKNYC DS 14/11 461523/ 380729// 46/\n"
    rows, _ = iem.dsm_rows(CITIES["NY"], [("DSMNYC_202611150530.txt", text)])
    (r,) = rows
    assert isinstance(r, DsmReport)
    assert r.issued_at_ts == dt.datetime(2026, 11, 15, 5, 29, tzinfo=UTC)
    assert r.available_at_ts == dt.datetime(2026, 11, 15, 5, 30, tzinfo=UTC)
    assert (r.summary_date, r.max_f, r.is_intermediate) == (dt.date(2026, 11, 14), 46, False)


# --------------------------------------------------------------------------
# ASOS
# --------------------------------------------------------------------------
_CSV = """station,valid,tmpf,metar
MDW,2026-11-14 18:50,M,KMDW 141850Z AUTO 25009KT 10SM CLR 08/M03 A3020 RMK T00831031 MADISHF
MDW,2026-11-14 18:55,M,KMDW 141855Z AUTO 25009KT 10SM CLR 09/M03 A3020 RMK T00891031 MADISHF
MDW,2026-11-14 18:55,M,KMDW 141855Z AUTO 25009KT 10SM CLR 09/M03 A3020 RMK T00901031 MADISHF
MDW,2026-11-14 18:53,47.12,KMDW 141853Z 25010KT 10SM CLR 08/M03 A3020 RMK AO2 SLP231 T00841033 10089
"""


def test_asos_rows_tgroup_lag_and_kind_split():
    rows, st = iem.asos_rows(CITIES["CHI"], "HFMETAR", _CSV)
    assert st == {"rows": 3, "duplicates": 1, "no_tgroup": 0, "kind_mismatch": 1}
    assert [r.tgroup_tenth_c for r in rows] == [83, 89]  # first row kept for a duplicated minute
    for r in rows:
        assert r.report_kind == "HFMETAR" and r.iem_tmpf is None and r.precision == "TENTH_C"
        assert r.available_at_ts - r.obs_ts == OBS_AVAILABILITY_LAG["HFMETAR"]
    m, _ = iem.asos_rows(CITIES["CHI"], "METAR", _CSV)
    (r,) = m
    assert (r.tgroup_tenth_c, r.six_hr_max_tenth_c, r.iem_tmpf) == (84, 89, 47.12)
    assert r.available_at_ts - r.obs_ts == OBS_AVAILABILITY_LAG["METAR"]
    assert all(v > dt.timedelta(0) for v in OBS_AVAILABILITY_LAG.values())


# --------------------------------------------------------------------------
# Kalshi
# --------------------------------------------------------------------------
class _PagedStub:
    """Minimal CachedClient stand-in serving two tiers of market pages."""

    def __init__(self, pages):
        self.pages = pages

    def get_json(self, key, url, params=None, allow_status=()):
        tier = "historical" if "/historical/" in url else "live"
        seq = self.pages[(tier, params["series_ticker"])]
        i = int(params.get("cursor") or 0)
        return {"markets": seq[i], "cursor": str(i + 1) if i + 1 < len(seq) else ""}


def test_collect_markets_dedupes_tiers_and_skips_unparseable():
    hist = json.loads((P1 / "settled_market_historical_KXHIGHNY-26OCT22.json").read_text())["markets"]
    live = json.loads((P1 / "settled_market_live_KXHIGHNY-26DEC17.json").read_text())["markets"]
    odd = {**hist[0], "ticker": "HIGHCHI-2-24FEB28-T40", "event_ticker": "HIGHCHI-2-24FEB28"}
    stub = _PagedStub({("historical", "KXHIGHNY"): [hist[:3], hist[3:] + [odd]],
                       ("live", "KXHIGHNY"): [hist[:2] + live]})
    ms, tiers, counts = kalshi.collect_markets(stub, ["KXHIGHNY"], dt.date(2026, 10, 1), dt.date(2026, 12, 31))
    assert counts["unparseable_event_tickers"] == 1 and counts["overlap"] == 2
    assert len(ms) == 12 and len({m["ticker"] for m in ms}) == 12
    assert all(m["_tier"] == "historical" for m in ms if m["event_ticker"] == "KXHIGHNY-26OCT22")
    rows = [kalshi.market_row(m, m["_tier"]) for m in ms]
    assert all(isinstance(r, KalshiMarket) for r in rows)
    assert {r.climate_date for r in rows} == {dt.date(2026, 10, 22), dt.date(2026, 12, 17)}
    narrow, _, _ = kalshi.collect_markets(stub, ["KXHIGHNY"], dt.date(2026, 12, 17), dt.date(2026, 12, 17))
    assert {m["event_ticker"] for m in narrow} == {"KXHIGHNY-26DEC17"}


# --------------------------------------------------------------------------
# NOAA NODD
# --------------------------------------------------------------------------
def _idx_block(name: str) -> str:
    text = (P2 / "03_idx_samples.txt").read_text()
    return text.split(f"===== {name} =====\n", 1)[1].split("\n\n=====", 1)[0]


def test_idx_selection_hrrr_and_nbm_spread_are_one_adjacent_range():
    recs = noaa.parse_idx(_idx_block("HRRR_sfc_f06"))
    ((name, r),) = noaa.select_messages(recs, (("TMP", "TMP", noaa.LEVEL_2M, ""),))
    assert (r["start"], r["end"]) == (46680063, 47870360)
    nbm = noaa.parse_idx(_idx_block("NBM_core_f036_TMAX"))
    sel = noaa.select_messages(nbm, noaa.nbm_specs(dt.date(2026, 12, 19))[0].wanted)
    assert [n for n, _ in sel] == ["TMAX", "TMAX_ENS_STD_DEV"]
    assert sel[1][1]["start"] == sel[0][1]["end"] + 1  # contiguous -> a single HTTP range
    with pytest.raises(LookupError):
        noaa.select_messages(recs, (("TMAX", "TMAX", noaa.LEVEL_2M, ""),))


def test_nwp_specs_cover_afternoon_and_rows_use_publish_lag_not_last_modified():
    day = dt.date(2026, 11, 15)
    h = noaa.hrrr_specs(day)
    assert len(h) == 68  # Milestone 2: 3-hourly cycles (Milestone 1: 27 from 06/12/18Z)
    valid = {s.init_ts + dt.timedelta(hours=s.fxx) for s in h}
    assert valid == {dt.datetime(2026, 11, 15, 15, tzinfo=UTC) + dt.timedelta(hours=k) for k in range(10)}
    assert {s.init_ts.hour for s in h} == {0, 3, 6, 9, 12, 15, 18, 21}
    n = noaa.nbm_specs(day)
    assert [(s.init_ts, s.fxx) for s in n] == [
        (dt.datetime(2026, 11, 14, 12, tzinfo=UTC), 36), (dt.datetime(2026, 11, 15, 0, tzinfo=UTC), 24),
        (dt.datetime(2026, 11, 15, 6, tzinfo=UTC), 18), (dt.datetime(2026, 11, 15, 12, tzinfo=UTC), 12)]
    spec = n[3]
    d = {"values": {"TMAX": {"KNYC": 285.0}, "TMAX_ENS_STD_DEV": {"KNYC": 1.5}},
         "last_modified": "2026-11-15T13:20:00+00:00"}
    rows = noaa.rows_from_message(spec, d, ["KNYC"])
    for r in rows:
        assert r.available_at_ts == r.init_ts + dt.timedelta(seconds=PUBLISH_LAG_SECONDS["NBM_CORE"])
        assert r.s3_last_modified_ts == dt.datetime(2026, 11, 15, 13, 20, tzinfo=UTC)
        assert r.available_at_ts != r.s3_last_modified_ts
        assert r.valid_ts == dt.datetime(2026, 11, 16, 0, tzinfo=UTC)


# --------------------------------------------------------------------------
# Snapshot clock
# --------------------------------------------------------------------------
def test_decision_times_follow_local_dst_and_stay_inside_the_lst_day():
    ny_edt = snapshots.decision_times_utc(dt.date(2026, 10, 31), "America/New_York")
    ny_est = snapshots.decision_times_utc(dt.date(2026, 11, 2), "America/New_York")
    assert [t.hour for t in ny_edt] == [10, 14, 18, 21]
    assert [t.hour for t in ny_est] == [11, 15, 19, 22]
    den = snapshots.decision_times_utc(dt.date(2026, 10, 15), "America/Denver")
    assert [t.hour for t in den] == [12, 16, 20, 23]
    from sports.contracts.schemas import lst_day_bounds_utc

    for c in CITIES.values():
        for day in (dt.date(2026, 9, 20), dt.date(2026, 12, 18)):
            a, b = lst_day_bounds_utc(day, c.station.lst_utc_offset_h)
            assert all(a <= t < b for t in snapshots.decision_times_utc(day, c.station.iana_tz))


def test_dsm_whole_f_maps_to_tenths_that_round_back():
    for f in range(-40, 131):
        t = snapshots.f_to_tenth_c(f)
        assert nws_round(tenth_c_to_f(t)) == f
        assert abs(tenth_c_to_f(t) - f) <= 0.09


def test_city_registry():
    assert [c.key for c in resolve_cities(["NY", "KMDW", "CLIMIA", "KXHIGHAUS", "den"])] == ["NY", "CHI", "MIA", "AUS", "DEN"]
    assert CITIES["CHI"].dsm_pil == "DSMMDW" and CITIES["NY"].iem_asos_id == "NYC"
    with pytest.raises(ValueError):
        resolve_cities(["LAX"])


# --------------------------------------------------------------------------
# Oracle classification
# --------------------------------------------------------------------------
def _mk(strike, result, exp="46.00", settle=dt.datetime(2026, 11, 15, 12, tzinfo=UTC)):
    kind, *rest = strike
    fl = cp = None
    code = ""
    if kind == "between":
        fl, cp = rest
        code = f"B{fl + 0.5}"
    elif kind == "greater":
        fl = rest[0]
        code = f"T{fl}"
    else:
        cp = rest[0]
        code = f"T{cp}"
    return KalshiMarket(ticker=f"KXHIGHNY-26NOV14-{code}", event_ticker="KXHIGHNY-26NOV14", series_ticker="KXHIGHNY",
                        climate_date=dt.date(2026, 11, 14), strike_type=kind, floor_strike=fl, cap_strike=cp,
                        result=result, expiration_value=exp, settlement_ts=settle,
                        close_time=dt.datetime(2026, 11, 15, 4, 59, tzinfo=UTC), rules_primary="CLINYC",
                        status="finalized", source_tier="live")


def _cli(issued, high, prelim):
    import hashlib

    txt = f"x{issued.isoformat()}{high}"
    return CliReport(pil="CLINYC", station_id="KNYC", summary_date=dt.date(2026, 11, 14), lst_utc_offset_h=-5,
                     issued_at_ts=issued, is_preliminary=prelim, is_corrected=False, maximum_f=high, version_rank=1,
                     raw_text=txt, raw_text_sha256=hashlib.sha256(txt.encode()).hexdigest(), available_at_ts=issued)


def _grid(win, exp="46.00"):
    strikes = [("less", 44), ("between", 44, 45), ("between", 46, 47), ("between", 48, 49), ("greater", 49)]
    return [_mk(s, "yes" if i == win else "no", exp) for i, s in enumerate(strikes)]


def test_oracle_classification_cases():
    fin = dt.datetime(2026, 11, 15, 6, 17, tzinfo=UTC)
    pre = dt.datetime(2026, 11, 14, 21, 30, tzinfo=UTC)
    late = dt.datetime(2026, 11, 15, 13, 0, tzinfo=UTC)  # after settlement at 12:00
    early_rev = dt.datetime(2026, 11, 15, 9, 0, tzinfo=UTC)
    assert iem.classify_event(_grid(2), [_cli(pre, 45, True), _cli(fin, 46, False)])[0] == "MATCH_FIRST_FINAL_CLI"
    assert iem.classify_event(_grid(2, ""), [_cli(fin, 47, False)])[0] == "BRACKET_ONLY_MATCH_FIRST_FINAL_CLI"
    assert iem.classify_event(_grid(2), [])[0] == "NO_CLI_FINAL_IN_IEM_ARCHIVE"
    assert iem.classify_event(_grid(2), [_cli(fin, 45, False), _cli(early_rev, 46, False)])[0] == \
        "MATCH_CLI_REVISION_ISSUED_BEFORE_SETTLEMENT"
    st, ev = iem.classify_event(_grid(2), [_cli(fin, 45, False), _cli(late, 46, False)])
    assert st == "MISMATCH_UNEXPLAINED" and "after settlement" in ev["note"]
    assert iem.classify_event(_grid(2), [_cli(pre, 46, True), _cli(fin, 47, False)])[0] == \
        "MISMATCH_KALSHI_EQUALS_PRELIMINARY_CLI"
    scalar = _grid(2)
    scalar[0] = scalar[0].model_copy(update={"result": "scalar"})
    assert iem.classify_event(scalar, [_cli(fin, 46, False)])[0] == "SCALAR_SETTLEMENT"
    labels, exc = iem.oracle_statuses(_grid(2), [_cli(fin, 45, False)], {"KXHIGHNY": "KNYC"})
    assert labels[0].oracle_status == "MISMATCH_UNEXPLAINED" and len(exc) == 1 and labels[0].label_f == 45


def test_running_max_uses_hfmetar_as_whole_degree_lower_bound_and_dsm():
    import duckdb
    import pandas as pd

    from sports.contracts.schemas import AsosObservation, create_tables, insert_rows

    con = duckdb.connect()
    create_tables(con)
    t = dt.datetime(2026, 11, 14, 19, 0, tzinfo=UTC)  # 14:00 EST, inside the KMDW LST day (06Z..06Z)
    rows = [
        AsosObservation(station_id="KMDW", obs_ts=t - dt.timedelta(hours=3), report_kind="METAR",
                        raw_text="KMDW 141553Z RMK T02441000", tgroup_tenth_c=244, precision="TENTH_C",
                        available_at_ts=t - dt.timedelta(hours=3) + OBS_AVAILABILITY_LAG["METAR"]),
        AsosObservation(station_id="KMDW", obs_ts=t - dt.timedelta(hours=2), report_kind="HFMETAR",
                        raw_text="KMDW 141700Z 25/10 RMK T02500100 MADISHF", tgroup_tenth_c=250, body_whole_c=25,
                        precision="TENTH_C", available_at_ts=t - dt.timedelta(hours=2) + OBS_AVAILABILITY_LAG["HFMETAR"]),
        # visible only after as_of: must not count
        AsosObservation(station_id="KMDW", obs_ts=t - dt.timedelta(minutes=10), report_kind="HFMETAR",
                        raw_text="KMDW 141850Z 30/10 RMK T03000100 MADISHF", tgroup_tenth_c=300, body_whole_c=30,
                        precision="TENTH_C", available_at_ts=t - dt.timedelta(minutes=10) + OBS_AVAILABILITY_LAG["HFMETAR"]),
    ]
    insert_rows(con, "asos_observations", rows)
    con.execute("""CREATE TABLE spine AS SELECT 'KXHIGHCHI-26NOV14' AS event_ticker, 'KMDW' AS station_id,
                   DATE '2026-11-14' AS climate_date, TIMESTAMP '2026-11-14 19:00:00' AS as_of_ts""")
    f = snapshots.event_features(con, "spine")
    assert int(f.loc[0, "running_max_tenth_c"]) == 245  # HF 25 C -> lower bound 24.5 C beats METAR 24.4 C
    assert f.loc[0, "running_max_source"] == "hf_asos"
    con.execute("""INSERT INTO dsm_reports VALUES ('DSMMDW', 'KMDW', DATE '2026-11-14', TIMESTAMP '2026-11-14 18:00',
                   true, '1100', 77, '1050', 'x', ?, TIMESTAMP '2026-11-14 18:00')""",
                [__import__("hashlib").sha256(b"x").hexdigest()])
    f = snapshots.event_features(con, "spine")
    assert f.loc[0, "running_max_source"] == "dsm" and int(f.loc[0, "running_max_tenth_c"]) == snapshots.f_to_tenth_c(77)
    assert pd.notna(f.loc[0, "running_max_f"]) and nws_round(f.loc[0, "running_max_f"]) == 77
