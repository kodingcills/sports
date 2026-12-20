"""Challenger v1.1 components: development-date guard, AFD parser and lexicon, METAR extras, NBM qmd CDF,
solar geometry, station descriptors, composite feature sets and the city-agnostic model switches."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from sports.backtest import holdout, m3_run
from sports.backtest.arena3 import Arena3Config
from sports.features.store import FEATURE_SETS
from sports.features.v11_names import AGN_DROP, STN_DYNAMIC, STN_STATIC
from sports.v11 import afd, guard
from sports.v11.features import metar_extras, qmd_cdf
from sports.v11.ingest import AFD_LAG, parse_afd, qmd_key
from sports.v11.stations import descriptors, solar_position

UTC = dt.timezone.utc


# --------------------------------------------------------------------------
# hard date / place guard
# --------------------------------------------------------------------------
def test_guard_dev_end_is_2026_08_20_and_refuses_any_later_date():
    assert guard.DEV_END == dt.date(2026, 8, 20) == holdout.DEV_END
    assert guard.assert_dev_date(dt.date(2026, 8, 20)) == dt.date(2026, 8, 20)
    for bad in (dt.date(2026, 8, 21), dt.date(2026, 12, 18), "2026-09-01", dt.datetime(2026, 8, 21, 0, 1)):
        with pytest.raises(guard.DevGuardViolation):
            guard.assert_dev_date(bad)
    with pytest.raises(guard.DevGuardViolation):
        guard.assert_dev_range(dt.date(2025, 5, 16), dt.date(2026, 8, 21))
    with pytest.raises(guard.DevGuardViolation):
        guard.assert_dev_range(dt.date(2026, 5, 16), dt.date(2026, 5, 1))
    assert guard.assert_dev_range("2025-05-16", "2026-08-20") == (dt.date(2025, 5, 16), dt.date(2026, 8, 20))


def test_guard_frames_max_date_and_timestamp():
    ok = pd.DataFrame({"climate_date": [dt.date(2025, 5, 16), dt.date(2026, 8, 20)],
                       "ts": [pd.Timestamp("2026-08-20 23:00"), pd.Timestamp("2026-08-21 04:00")]})
    assert guard.assert_frame_dates(ok)[1] == dt.date(2026, 8, 20)
    guard.assert_frame_ts(ok, "ts")
    with pytest.raises(guard.DevGuardViolation):
        guard.assert_frame_dates(pd.DataFrame({"climate_date": [dt.date(2026, 8, 21)]}))
    with pytest.raises(guard.DevGuardViolation):
        guard.assert_frame_ts(pd.DataFrame({"ts": [pd.Timestamp("2026-08-21 04:00:01")]}), "ts")
    with pytest.raises(guard.DevGuardViolation):  # tz-aware timestamps are compared in UTC
        guard.assert_frame_ts(pd.DataFrame({"ts": [pd.Timestamp("2026-08-21 00:30", tz="America/Denver")]}), "ts")
    with pytest.raises(guard.DevGuardViolation):  # a vacuous (empty) check proves nothing
        guard.assert_frame_dates(pd.DataFrame({"climate_date": []}))


def test_guard_refuses_the_spatial_holdout_cities_and_holdout_files(tmp_path):
    for s in ("KPHL", "PHL", "KLAX", "LAX", "KSEA"):
        with pytest.raises(guard.DevGuardViolation):
            guard.assert_station(s)
    for s in ("KXHIGHPHIL", "KXHIGHLAX", "KXLOWTLAX"):
        with pytest.raises(guard.DevGuardViolation):
            guard.assert_series(s)
    for w in ("PHI", "LOX", "AFDLOX", "AFDPHI", "SEW"):
        with pytest.raises(guard.DevGuardViolation):
            guard.assert_wfo(w)
    assert [guard.assert_wfo(guard.DEV_WFO[s]) for s in guard.DEV_STATIONS] == ["EWX", "BOU", "LOT", "MFL", "OKX"]
    for s in guard.DEV_STATIONS:
        guard.assert_station(s)
    with pytest.raises(guard.DevGuardViolation):
        guard.assert_frame_stations(pd.DataFrame({"station_id": ["KNYC", "KPHL"]}))
    for name in ("m3_holdout.json", "holdout_ledger.json", "my_holdout_frame.parquet"):
        with pytest.raises(guard.DevGuardViolation):
            guard.assert_path(tmp_path / name)
    assert guard.assert_path(tmp_path / "v11_features.duckdb").name == "v11_features.duckdb"
    with pytest.raises(guard.DevGuardViolation):
        descriptors(pd.Series(["KLAX"]))


def test_guard_dev_store_check_rejects_late_rows_and_foreign_stations():
    import duckdb

    from sports.contracts.schemas import create_tables
    from sports.v11.ingest import AFD_DDL

    con = duckdb.connect()
    create_tables(con)
    con.execute(AFD_DDL)
    con.execute("INSERT INTO afd_products VALUES ('OKX', 'AFDOKX', 'x', '2026-08-20 20:00', NULL, NULL, 't', 's', "
                "'2026-08-20 20:15')")
    assert guard.assert_dev_store(con)["afd_products"].startswith("2026-08-20")
    con.execute("INSERT INTO afd_products VALUES ('LOX', 'AFDLOX', 'x', '2026-08-20 20:00', NULL, NULL, 't', 's', "
                "'2026-08-20 20:15')")
    with pytest.raises(guard.DevGuardViolation):
        guard.assert_dev_store(con)
    con.execute("DELETE FROM afd_products WHERE wfo = 'LOX'")
    con.execute("INSERT INTO afd_products VALUES ('OKX', 'AFDOKX', 'y', '2026-08-21 05:00', NULL, NULL, 't', 's', "
                "'2026-08-21 05:15')")
    with pytest.raises(holdout.HoldoutViolation):
        guard.assert_dev_store(con)


# --------------------------------------------------------------------------
# AFD parser and lexicon
# --------------------------------------------------------------------------
AFD_TEXT = """000
FXUS61 KOKX 161457
AFDOKX

Area Forecast Discussion
National Weather Service New York NY
1057 AM EDT Fri May 16 2025

.SYNOPSIS...
A backdoor cold front slips south this afternoon.

&&

.NEAR TERM /THROUGH TONIGHT/...
Low confidence in high temperatures today. The NBM looks too warm given the onshore flow, so highs were
lowered a few degrees. Some model disagreement on the timing of the front.

&&

.SHORT TERM /SATURDAY THROUGH SUNDAY NIGHT/...
Thunderstorms possible Sunday with a heat advisory possible.

&&

.AVIATION /15Z FRIDAY THROUGH TUESDAY/...
Fog and low stratus at the terminals.
"""


def test_afd_issuance_time_is_the_anchored_wmo_header_and_available_15_min_later():
    r = parse_afd("AFDOKX_202505161457.txt", AFD_TEXT, "OKX")
    assert r["issued_utc"] == dt.datetime(2025, 5, 16, 14, 57)
    assert r["available_at_ts"] == dt.datetime(2025, 5, 16, 14, 57) + AFD_LAG == dt.datetime(2025, 5, 16, 15, 12)
    assert r["wmo_header"] == "FXUS61 KOKX 161457" and r["pil"] == "AFDOKX"
    # month rollover: header day 31 anchored to a file name on the 1st of the next month
    r2 = parse_afd("AFDOKX_202506010003.txt", AFD_TEXT.replace("161457", "312358"), "OKX")
    assert r2["issued_utc"] == dt.datetime(2025, 5, 31, 23, 58)


def test_afd_lexicon_reads_only_current_day_sections():
    rel = afd.relevant_text(AFD_TEXT)
    assert "backdoor" in rel and "Low confidence" in rel
    assert "Thunderstorms" not in rel  # SHORT TERM skipped because a NEAR TERM section exists
    assert "terminals" not in rel  # AVIATION dropped
    fl = afd.flags(AFD_TEXT)
    assert fl["afd_lowconf"] == 1 and fl["afd_seabreeze"] == 1 and fl["afd_guid_warm"] == 1
    assert fl["afd_disagree"] == 1 and fl["afd_front_timing"] == 1 and fl["afd_front"] == 1
    assert fl["afd_convective"] == 0 and fl["afd_heat"] == 0 and fl["afd_fog_stratus"] == 0
    assert fl["afd_guid_cool"] == 0 and fl["afd_update"] == 0
    assert fl["afd_n_flags"] == sum(fl[k] for k in afd.FLAG_NAMES)
    # an office without a NEAR TERM section keeps SHORT TERM (today) and DISCUSSION / KEY MESSAGES
    t2 = ".KEY MESSAGES...\n- Record highs possible.\n\n.SHORT TERM /TODAY/...\nSea breeze will cap highs.\n"
    f2 = afd.flags(t2)
    assert f2["afd_heat"] == 1 and f2["afd_seabreeze"] == 1
    assert afd.flags("plain text without sections, high confidence")["afd_highconf"] == 1


def test_metar_extras_parse_pressure_ceiling_visibility_and_weather():
    x = metar_extras("KMDW 101851Z 22012G20KT 1 1/2SM -TSRA BR BKN008 OVC020 24/22 A2987 RMK AO2 T02390217")
    assert x["alt"] == pytest.approx(29.87) and x["ceiling_kft"] == pytest.approx(0.8)
    assert x["vis_sm"] == pytest.approx(1.5) and x["wx_precip"] == 1 and x["wx_ts"] == 1 and x["wx_fog"] == 1
    assert x["wdir"] == 220 and x["wspd"] == 12 and x["sky"] == 1.0
    y = metar_extras("KDEN 101853Z 00000KT 10SM CLR 30/M02 A3001 RMK AO2")
    assert y["ceiling_kft"] == 30.0 and y["vis_sm"] == 10 and y["wx_precip"] == 0 and np.isnan(y["wdir"])


# --------------------------------------------------------------------------
# NBM qmd
# --------------------------------------------------------------------------
def test_qmd_windows_end_06z_next_day_for_each_cycle():
    for cyc, (key_fxx, window) in {0: (30, "12-30"), 6: (24, "6-24"), 12: (18, "0-18")}.items():
        key, fxx, w = qmd_key(dt.date(2025, 7, 1), cyc)
        assert fxx == key_fxx and w == f"{window} hour max fcst"
        assert key == f"blend.20250701/{cyc:02d}/qmd/blend.t{cyc:02d}z.qmd.f{fxx:03d}.co.grib2"
        assert dt.datetime(2025, 7, 1, cyc) + dt.timedelta(hours=fxx) == dt.datetime(2025, 7, 2, 6)
    with pytest.raises(guard.DevGuardViolation):
        from sports.v11.ingest import _extract_qmd

        _extract_qmd(("2026-08-21", 0))


def test_qmd_cdf_hits_the_quantiles_and_is_monotone():
    Q = np.array([[80.0, 82.0, 84.0, 85.0, 88.0]])
    for q, lev in zip(Q[0], (0.10, 0.25, 0.50, 0.75, 0.90)):
        assert qmd_cdf(np.array([q]), Q)[0] == pytest.approx(lev, abs=2e-3)
    xs = np.linspace(60, 110, 501)
    F = qmd_cdf(xs, np.repeat(Q, len(xs), axis=0))
    assert np.all(np.diff(F) >= -1e-12) and F[0] < 1e-4 and F[-1] > 1 - 1e-4
    assert qmd_cdf(np.array([np.inf, -np.inf]), np.repeat(Q, 2, axis=0)).tolist() == [1.0, 0.0]
    assert np.isnan(qmd_cdf(np.array([84.0]), np.array([[80.0, np.nan, 84.0, 85.0, 88.0]]))[0])


# --------------------------------------------------------------------------
# solar geometry and station descriptors
# --------------------------------------------------------------------------
def test_solar_geometry_matches_textbook_values():
    ts = pd.Series(pd.to_datetime(["2025-06-21 16:56", "2025-12-21 16:56", "2025-06-21 04:00"]))
    s = solar_position(np.array([40.7789] * 3), np.array([-73.9692] * 3), ts)
    # noon elevation 90 - lat + declination: 72.7 deg at the June solstice, 25.8 deg at the December one
    assert s["sun_noon_elev_deg"][0] == pytest.approx(72.7, abs=0.3)
    assert s["sun_noon_elev_deg"][1] == pytest.approx(25.8, abs=0.3)
    assert abs(s["h_since_solar_noon"][0]) < 0.1 and s["sun_elev_deg"][0] == pytest.approx(72.7, abs=0.4)
    assert s["day_len_h"][0] == pytest.approx(15.1, abs=0.2) and s["day_len_h"][1] == pytest.approx(9.25, abs=0.2)
    assert s["insol_rem_frac"][0] == pytest.approx(0.5, abs=0.02) and s["insol_rem_frac"][2] == 1.0
    assert s["sun_elev_deg"][2] < 0


def test_station_descriptors_cover_only_development_stations():
    d = descriptors(pd.Series(["KMIA", "KDEN", "KNYC"]))
    assert d["stn_elev_m"].tolist() == [4.0, 1656.0, 27.0]
    assert d.loc[0, "stn_water_w"] > 0.7 and d.loc[1, "stn_water_w"] < 1e-10
    assert np.isnan(d.loc[1, "water_bearing_deg"])


# --------------------------------------------------------------------------
# composite feature sets and the city-agnostic switches
# --------------------------------------------------------------------------
def test_composite_feature_sets_and_city_agnostic_mode():
    m3 = FEATURE_SETS["m3"]
    assert "city_code" in m3["event"] and "bracket_extra" not in m3
    fs = FEATURE_SETS["m3+intra+ens"]
    assert fs["event"][:len(m3["event"])] == m3["event"] and "tslope_1h" in fs["event"] and "qmd_skew" in fs["event"]
    assert "b_p_qmd" in fs["bracket"] and fs["bracket_extra"] == ["b_p_qmd", "b_lp_qmd_minus_mkt", "b_z_qmd",
                                                                   "b_edge_dist_q50"]
    assert not fs["agnostic"] and "city_code" in fs["event"]
    agn = FEATURE_SETS["m3+intra+agn"]
    assert agn["agnostic"] and not any(c in agn["event"] for c in AGN_DROP)
    assert all(c in agn["event"] for c in STN_STATIC + STN_DYNAMIC)
    for bad in ("m4+intra", "m3+foo", "m3+intra+intra"):
        with pytest.raises(KeyError):
            FEATURE_SETS[bad]
    from sports.models.gbm import _cat_frame, cat_features

    assert cat_features("m3") == ["station_id", "local_hour_cat"] and cat_features("m3+agn") == ["local_hour_cat"]
    df = pd.DataFrame({c: [0.0] for c in dict.fromkeys(agn["event"] + agn["bracket"] + m3["event"] + m3["bracket"])})
    from sports.features.store import BRACKET_MARKET_FEATURES, MARKET_EVENT_FEATURES

    for c in MARKET_EVENT_FEATURES + BRACKET_MARKET_FEATURES:
        df[c] = 0.0
    df["station_id"], df["local_hour"] = "KNYC", 14
    assert "station_id" not in _cat_frame(df, "m3+agn").columns and "station_id" in _cat_frame(df, "m3").columns


def test_m3_frozen_configuration_hash_is_unchanged_by_the_v11_switches():
    from sports.models.emos_plus import EmosPlusConfig

    frozen = json.loads((m3_run.REPO / "configs" / "m3_frozen.json").read_text())
    assert m3_run.model_config_sha(Arena3Config(folds=m3_run.folds(holdout.DEV_END))) == frozen["model_config_sha256"]
    assert "city_intercepts" not in EmosPlusConfig().to_dict()
    assert EmosPlusConfig(city_intercepts=False).to_dict()["city_intercepts"] is False


def test_emos_plus_without_city_intercepts_fits_and_predicts():
    from sports.models.emos_plus import EmosPlusConfig, fit_emos_plus, predict_markets

    rng = np.random.default_rng(0)
    n = 400
    truth = 60 + 10 * np.sin(np.arange(n) / 20) + rng.normal(0, 2, n)
    ev = pd.DataFrame({
        "event_ticker": [f"E{i}" for i in range(n)], "as_of_ts": pd.Timestamp("2025-06-01 15:00"),
        "station_id": np.where(np.arange(n) % 2, "KNYC", "KMDW"), "nbm_tmax_f": truth + rng.normal(0, 1.5, n),
        "hrrr_day_max_f": truth + rng.normal(0, 2, n), "gefs_mean_f": truth + rng.normal(0, 2, n),
        "hrrr_c1_max_f": truth, "hours_to_1800_lst": 8.0, "hrrr_rem_max_f": truth, "obs_minus_hrrr_now": 0.0,
        "hrrr_jump_f": 0.0, "gefs_jump_f": 0.0, "dew_depression_f": 10.0, "sky_cover": 0.3, "nbm_sd_f": 2.0,
        "gefs_spread_f": 2.0, "nwp_std_f": 1.0, "temp_minus_max": -5.0, "heat_rate_1h": 1.0, "hours_to_peak": 5.0,
        "cliff_up_f": 0.3, "running_max_f": truth - 8})
    m = fit_emos_plus(ev, np.floor(truth + 0.5), EmosPlusConfig(city_intercepts=False))
    assert m.cities == []
    mk = ev[["event_ticker", "as_of_ts"]].copy()
    mk["bracket_lo"], mk["bracket_hi"] = pd.array([None] * n, dtype="Int64"), pd.array([None] * n, dtype="Int64")
    p = predict_markets(m, ev, mk)
    assert np.allclose(p.to_numpy(), 1.0)
