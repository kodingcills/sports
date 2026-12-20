"""Defensive METAR / SPECI quote-puller: parsing, triggers, policy, resilience, logging and replay windows.

No network: every HTTP source runs on a fake session. The live smoke test (NOAA TGFTP + aviationweather.gov only)
runs only with ``SPORTS_LIVE_SMOKE=1``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os

import duckdb
import pandas as pd
import pytest

from sports.analysis import defensive_replay as dr
from sports.contracts import bracket_math as bm
from sports.shadow import defensive_pull as dp

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 7, 15, 18, 51, tzinfo=UTC)  # 13:51 CDT / 12:51 CST at KMDW


def obs(station="KMDW", ts=T0, kind="METAR", tenth_c=300, lag_s=150.0, source="awc", raw=None):
    return dp.Obs(station, ts, kind, tenth_c, "TENTH_C", raw or f"{station} {ts:%d%H%M}Z", source,
                  ts + dt.timedelta(seconds=lag_s))


# ---------------------------------------------------------------- parsing
def test_tenth_c_to_whole_f_matches_half_up_rounding_of_the_exact_conversion():
    for t in range(-400, 500):
        f = bm.tenth_c_to_f(t)
        assert dp.tenth_c_to_whole_f(t) == int((f * 2 + 1) // 2) or abs(f - round(f)) == 0.5
        assert abs(dp.tenth_c_to_whole_f(t) - f) <= 0.5


def test_parse_tgftp_routine_and_inferred_speci():
    rx = dt.datetime(2026, 12, 20, 19, 54, 30, tzinfo=UTC)
    txt = "2026/12/20 19:51\nKNYC 201951Z AUTO 26007KT 10SM CLR 06/M06 A2989 RMK AO2 SLP113 T00611056\n"
    o = dp.parse_tgftp(txt, rx)
    assert (o.station, o.obs_ts, o.kind, o.tenth_c, o.temp_f, o.precision) == (
        "KNYC", dt.datetime(2026, 12, 20, 19, 51, tzinfo=UTC), "METAR", 61, 43, "TENTH_C")
    assert o.latency_s == 210.0
    sp = dp.parse_tgftp("2026/12/20 20:17\nKNYC 202017Z 27012G22KT 3SM -SN OVC010 M01/M03 A2990\n", rx)
    assert sp.kind == "SPECI" and sp.precision == "WHOLE_C" and sp.tenth_c == -10
    assert dp.parse_tgftp("2026/12/20 19:51\n", rx) is None
    assert dp.parse_tgftp("garbage", rx) is None


def test_obs_time_rolls_back_to_the_previous_month():
    rx = dt.datetime(2026, 1, 1, 0, 3, tzinfo=UTC)
    o = dp.obs_from_raw("KLAX 312353Z 00000KT 10SM CLR 15/08 A3001 RMK T01500083", "tgftp", rx)
    assert o.obs_ts == dt.datetime(2025, 12, 31, 23, 53, tzinfo=UTC)


def test_parse_awc_json_uses_metar_type_and_skips_bad_rows():
    rx = dt.datetime(2026, 12, 20, 19, 56, tzinfo=UTC)
    payload = [
        {"icaoId": "KLAX", "obsTime": 1797796380, "metarType": "METAR",
         "rawOb": "METAR KLAX 201953Z VRB06KT 10SM FEW017 21/13 A2995 RMK AO2 SLP141 T02110133 $"},
        {"icaoId": "KDEN", "obsTime": 1797796000, "metarType": "SPECI",
         "rawOb": "SPECI KDEN 201946Z 36015KT 2SM -SN BKN008 M02/M04 A3012 RMK T10221044"},
        {"icaoId": "KAUS", "obsTime": "not-a-number", "rawOb": "x"},
        "junk",
    ]
    out = dp.parse_awc_json(payload, rx)
    assert [(o.station, o.kind, o.tenth_c) for o in out] == [("KLAX", "METAR", 211), ("KDEN", "SPECI", -22)]
    assert dp.parse_awc_json({"error": 1}, rx) == []


def test_thresholds_from_brackets_handles_open_tails_and_na():
    br = [(None, 89), (90, 91), (92, 93), (94, pd.NA), (float("nan"), 80)]
    assert dp.thresholds_from_brackets(br) == (81, 90, 92, 94)


# ---------------------------------------------------------------- triggers
def detector(**kw):
    d = dp.MetarTriggerDetector(dp.TriggerConfig(**kw))
    d.set_event("KMDW", "KXHIGHCHI-26JUL15", dt.date(2026, 7, 15), (86, 88, 90))
    return d


def test_speci_pulls_and_routine_metar_without_news_does_not():
    d = detector()
    assert d.observe(obs(tenth_c=280)) == []  # 82 F, first report, below every threshold - 1
    s = d.observe(obs(ts=T0 + dt.timedelta(minutes=17), kind="SPECI", tenth_c=275))
    assert len(s) == 1 and s[0].reasons == ("speci",) and s[0].event_tickers == ("KXHIGHCHI-26JUL15",)
    assert s[0].until_ts == s[0].detected_ts + dt.timedelta(seconds=600)


def test_new_max_crossing_approach_and_jump():
    d = detector()
    d.observe(obs(tenth_c=280))                                              # 82 F
    a = d.observe(obs(ts=T0 + dt.timedelta(hours=1), tenth_c=294))           # 85 F: new max, 1 below 86
    assert set(a[0].reasons) == {"new_max", "approach", "jump"}
    b = d.observe(obs(ts=T0 + dt.timedelta(hours=2), tenth_c=303))           # 87 F: crosses 86
    assert {"new_max", "crossing", "approach"} <= set(b[0].reasons)
    assert b[0].running_max_before_f == 85 and b[0].temp_f == 87
    c = d.observe(obs(ts=T0 + dt.timedelta(hours=3), tenth_c=297))           # 85 F: below the max, no news
    assert c == []


def test_jump_down_triggers_and_out_of_order_reports_are_ignored():
    d = detector(near_f=0, new_max=False)
    d.observe(obs(tenth_c=300))
    assert d.observe(obs(ts=T0 + dt.timedelta(hours=1), tenth_c=270))[0].reasons == ("jump",)
    assert d.observe(obs(ts=T0 + dt.timedelta(minutes=30), tenth_c=350)) == []
    assert d.state["KMDW"].running_max_f == 86


def test_old_deliveries_update_state_but_never_pull():
    d = detector()
    d.observe(obs(tenth_c=280))
    assert d.observe(obs(ts=T0 + dt.timedelta(hours=1), kind="SPECI", tenth_c=320, lag_s=3600)) == []
    assert d.state["KMDW"].running_max_f == 90


def test_duplicates_across_sources_pull_once_and_record_both_latencies():
    d = detector()
    a = d.observe(obs(kind="SPECI", lag_s=100, source="tgftp"))
    b = d.observe(obs(kind="SPECI", lag_s=160, source="awc"))
    assert len(a) == 1 and b == []
    assert [(x["source"], x["latency_s"], x["first"]) for x in d.latency] == [("tgftp", 100.0, True), ("awc", 160.0, False)]


def test_no_signal_without_an_active_event_of_that_climate_date():
    d = dp.MetarTriggerDetector()
    d.set_event("KMDW", "KXHIGHCHI-26JUL14", dt.date(2026, 7, 14), (86,))
    assert d.observe(obs(kind="SPECI")) == []
    d2 = dp.MetarTriggerDetector()
    assert d2.observe(obs(kind="SPECI")) == []


def test_running_max_resets_at_the_lst_climate_day_boundary():
    d = dp.MetarTriggerDetector()
    st = "KNYC"  # LST = UTC-5: the climate day of 2026-07-15 ends 05:00Z on the 16th
    d.set_event(st, "KXHIGHNY-26JUL16", dt.date(2026, 7, 16), (70,))
    d.observe(obs(st, dt.datetime(2026, 7, 16, 4, 51, tzinfo=UTC), tenth_c=300))
    assert d.state[st].climate_date == dt.date(2026, 7, 15)
    s = d.observe(obs(st, dt.datetime(2026, 7, 16, 5, 51, tzinfo=UTC), tenth_c=205))  # 68.9 -> 69 F
    assert d.state[st].climate_date == dt.date(2026, 7, 16) and d.state[st].running_max_f == 69
    assert s and s[0].reasons == ("approach", "jump") and s[0].running_max_before_f is None


# ---------------------------------------------------------------- policy
def test_policy_cooldown_extension_and_gate():
    p = dp.QuotePullPolicy()
    d = detector()
    s = d.observe(obs(kind="SPECI"))[0]
    p.on_signal(s)
    ev = "KXHIGHCHI-26JUL15"
    assert p.is_pulled(ev, s.detected_ts) and p.is_pulled(ev, s.until_ts - dt.timedelta(seconds=1))
    assert not p.is_pulled(ev, s.until_ts)
    assert p.gate(ev, [("o",)], s.detected_ts) == [] and p.gate(ev, [("o",)], s.until_ts) == [("o",)]
    assert not p.is_pulled("OTHER", s.detected_ts)
    early = dp.PullSignal(s.station, s.event_tickers, s.reasons, s.kind, s.obs_ts, s.detected_ts, 1.0, None, None,
                          s.detected_ts + dt.timedelta(seconds=5), "x")
    p.on_signal(early)  # a shorter later signal never shortens the pull
    assert p.pulled_until[ev] == s.until_ts


def test_policy_until_recompute():
    p = dp.QuotePullPolicy(until_recompute=True)
    s = detector().observe(obs(kind="SPECI"))[0]
    p.on_signal(s)
    ev = s.event_tickers[0]
    later = s.until_ts + dt.timedelta(hours=1)
    assert p.is_pulled(ev, later)
    p.on_recompute(ev, s.detected_ts - dt.timedelta(seconds=1))  # stale model run: still pulled
    assert p.is_pulled(ev, later)
    p.on_recompute(ev, s.detected_ts)
    assert not p.is_pulled(ev, later)


# ---------------------------------------------------------------- resilience (fake HTTP)
class Resp:
    def __init__(self, status=200, text="", headers=None):
        self.status_code, self.text, self.headers = status, text, headers or {}


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": dict(headers or {})})
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


TG = "2026/07/15 18:51\nKMDW 151851Z 21010KT 10SM FEW050 30/18 A2990 RMK AO2 T03000183\n"


def test_tgftp_conditional_get_304_and_station_mismatch():
    clk = lambda: T0 + dt.timedelta(minutes=3)  # noqa: E731
    s = FakeSession([Resp(200, TG, {"Last-Modified": "Wed, 15 Jul 2026 18:53:10 GMT", "ETag": '"abc"'}),
                     Resp(304), Resp(200, TG.replace("KMDW", "KORD"))])
    src = dp.TgftpSource(session=s, clock=clk)
    r1 = src.fetch("KMDW")
    assert r1.ok and r1.changed and r1.obs[0].temp_f == 86
    r2 = src.fetch("KMDW")
    assert r2.ok and not r2.changed and r2.status == 304
    assert s.calls[1]["headers"] == {"If-None-Match": '"abc"', "If-Modified-Since": "Wed, 15 Jul 2026 18:53:10 GMT"}
    r3 = src.fetch("KMDW")
    assert not r3.ok and r3.error.startswith("station_mismatch")


def test_circuit_breaker_opens_after_repeated_failures_and_sends_nothing_while_open():
    s = FakeSession([ConnectionError("x"), Resp(503), Resp(500)])
    src = dp.TgftpSource(session=s)
    errs = [src.fetch("KMDW").error for _ in range(3)]
    assert errs == ["ConnectionError", "http_503", "http_500"]
    r = src.fetch("KMDW")
    assert r.error == "circuit_open" and len(s.calls) == 3
    br = src.breakers["KMDW"]
    assert br.trips == 1 and 59 <= br.open_until - __import__("time").monotonic() <= 61


def test_retry_after_is_honoured():
    s = FakeSession([Resp(429, "", {"Retry-After": "120"})])
    src = dp.AwcSource(session=s)
    assert src.fetch_all(["KMDW"]).error == "http_429"
    assert src.fetch_all(["KMDW"]).error == "circuit_open" and len(s.calls) == 1


def test_awc_batches_stations_with_integer_hours_and_filters_foreign_stations():
    payload = [{"icaoId": "KMDW", "obsTime": int(T0.timestamp()), "metarType": "SPECI",
                "rawOb": "SPECI KMDW 151851Z 21010KT 10SM 30/18 A2990 RMK T03000183"},
               {"icaoId": "KXXX", "obsTime": int(T0.timestamp()), "rawOb": "METAR KXXX 151851Z 30/18 A2990"}]
    s = FakeSession([Resp(200, json.dumps(payload), {"etag": 'W/"1"'}), Resp(200, "not json")])
    src = dp.AwcSource(session=s, clock=lambda: T0 + dt.timedelta(minutes=2))
    r = src.fetch_all(["KMDW", "KNYC"])
    assert [o.kind for o in r.obs] == ["SPECI"]
    assert s.calls[0]["params"] == {"ids": "KMDW,KNYC", "format": "json", "hours": 2}
    assert src.fetch_all(["KMDW", "KNYC"]).error == "parse_error"


def test_kalshi_weather_source_is_inert_unless_explicitly_enabled(monkeypatch):
    s = FakeSession([])
    monkeypatch.delenv(dp.KalshiWeatherSource.ENV_FLAG, raising=False)
    for enabled in (False, True):
        src = dp.KalshiWeatherSource({"KMDW": "chicago"}, session=s, enabled=enabled)
        assert src.fetch("KMDW").error == "disabled"
        assert asyncio.run(src.poll(["KMDW"])) == []
    monkeypatch.setenv(dp.KalshiWeatherSource.ENV_FLAG, "1")
    assert dp.KalshiWeatherSource({"KMDW": "chicago"}, session=s, enabled=False).fetch("KMDW").error == "disabled"
    assert s.calls == []


def test_backoff_delay_is_bounded():
    import random

    rng = random.Random(1)
    for a in range(12):
        assert 0 <= dp.backoff_delay(a, 2.0, 60.0, rng) <= min(60.0, 2.0 * 2 ** a)


# ---------------------------------------------------------------- feed, logging, threading
class ListSource:
    name = "fake"

    def __init__(self, batches):
        self.batches = list(batches)

    async def poll(self, stations):
        await asyncio.sleep(0)
        if not self.batches:
            return []
        return [dp.FetchResult("fake", "k", 200, True, True, 0.01, None, self.batches.pop(0))]


def test_feed_marks_first_response_as_backlog_and_logs_to_duckdb():
    det = detector()
    feed = dp.DefensivePullFeed(["KMDW"], [], det, clock=lambda: T0)
    first = [obs(kind="SPECI", lag_s=1800 - 1)]
    second = [obs(ts=T0 + dt.timedelta(minutes=20), kind="SPECI")]
    feed.ingest([dp.FetchResult("fake", "k", 200, True, True, 0.0, None, first)])
    feed.ingest([dp.FetchResult("fake", "k", 200, True, True, 0.0, None, second)])
    sigs = feed.drain()
    assert len(sigs) == 2 and feed.drain() == []
    con = duckdb.connect(":memory:")
    n = feed.logger.flush(con)
    assert n == {"dp_obs": 2, "dp_signals": 2, "dp_fetch": 2}
    assert con.execute("SELECT list(backlog ORDER BY obs_ts) FROM dp_obs").fetchone()[0] == [True, False]
    assert feed.logger.flush(con) == {"dp_obs": 0, "dp_signals": 0, "dp_fetch": 0}
    assert feed.policy.is_pulled("KXHIGHCHI-26JUL15", second[0].received_ts)


def test_repeated_window_responses_are_not_fresh_deliveries():
    """AWC returns its whole window on every changed response: only the genuinely new report is a delivery."""
    det = detector()
    feed = dp.DefensivePullFeed(["KMDW"], [], det, clock=lambda: T0)
    a, b = obs(ts=T0, lag_s=60.0), obs(ts=T0 + dt.timedelta(hours=1), lag_s=170.0)
    feed.ingest([dp.FetchResult("awc", "k", 200, True, True, 0.0, None, [a])])
    feed.ingest([dp.FetchResult("awc", "k", 200, True, True, 0.0, None, [a, b])])
    old = obs(ts=T0 - dt.timedelta(hours=1), lag_s=3700.0)
    feed.ingest([dp.FetchResult("awc", "k", 200, True, True, 0.0, None, [old, a, b])])
    con = duckdb.connect(":memory:")
    feed.logger.flush(con)
    rows = con.execute("SELECT obs_ts, backlog FROM dp_obs ORDER BY obs_ts").fetchall()
    assert [r[1] for r in rows] == [True, True, False]  # old (late), a (priming), b (fresh)
    assert len(rows) == 3


def test_feed_survives_a_crashing_source_and_stops_cleanly():
    class Boom:
        name = "boom"

        async def poll(self, stations):
            raise RuntimeError("boom")

    det = detector()
    src = ListSource([[obs(kind="SPECI", lag_s=60.0)]])
    feed = dp.DefensivePullFeed(["KMDW"], [Boom(), src], det,
                                schedule=dp.PollSchedule(base_s=0.05, fast_s=0.05, fast_minutes=()))
    th = feed.start_thread()
    import time

    deadline = time.time() + 5
    while not feed.errors and time.time() < deadline:
        time.sleep(0.05)
    feed.stop()
    assert not th.is_alive()
    assert feed.errors[("boom", "RuntimeError")] >= 1
    assert len(feed.drain()) == 1


def test_logger_is_bounded():
    lg = dp.PullLogger(maxlen=3)
    for i in range(5):
        lg.obs(obs(ts=T0 + dt.timedelta(minutes=i)), True)
    assert lg.pending() == 3 and lg.dropped == 2


# ---------------------------------------------------------------- replay windows
def test_signal_windows_never_credit_prints_before_arrival():
    sig = pd.DataFrame({"station_id": ["KMDW"], "received_ts": [pd.Timestamp("2026-07-15 18:53:42", tz="UTC")],
                        "until_ts": [pd.Timestamp("2026-07-15 19:03:42", tz="UTC")]})
    w = dr.signal_windows(sig)
    # fill_extremes pulls a candle ending T when start < T <= end + 1 min
    ends = pd.date_range("2026-07-15 18:50", "2026-07-15 19:08", freq="min")
    pulled = [t for t in ends if w["start"][0] < t <= w["end"][0] + pd.Timedelta(minutes=1)]
    assert pulled[0] == pd.Timestamp("2026-07-15 18:55")   # (18:54, 18:55] is the first minute fully after 18:53:42
    assert pulled[-1] == pd.Timestamp("2026-07-15 19:03")  # (19:02, 19:03] is the last fully before 19:03:42
    assert all(t - pd.Timedelta(minutes=1) >= pd.Timestamp("2026-07-15 18:53:42") for t in pulled)


def test_replay_detect_matches_the_live_detector_on_the_same_reports():
    reports = pd.DataFrame({
        "station_id": ["KMDW"] * 3, "report_kind": ["METAR", "SPECI", "METAR"],
        "obs_ts": pd.to_datetime(["2026-07-15 17:51", "2026-07-15 18:10", "2026-07-15 18:51"]),
        "tgroup_tenth_c": [280, 285, 303], "body_whole_c": [28, 28, 30], "raw_text": ["a", "b", "c"]})
    events = pd.DataFrame({"event_ticker": ["KXHIGHCHI-26JUL15"], "station_id": ["KMDW"],
                           "climate_date": [dt.date(2026, 7, 15)], "thresholds": [(86, 88, 90)]})
    s = dr.detect(reports, events, dp.TriggerConfig(), 2.7)
    # 18:10 SPECI 83 F > 82 F max; 18:51 87 F crosses 86, is 1 below 88 and 4 above the last report
    assert list(s["reasons"]) == ["speci,new_max", "new_max,crossing,approach,jump"]
    assert (s["received_ts"] - s["obs_ts"]).dt.total_seconds().tolist() == [162.0, 162.0]


# ---------------------------------------------------------------- live smoke (opt-in, NOAA / AWC only)
@pytest.mark.skipif(os.environ.get("SPORTS_LIVE_SMOKE") != "1", reason="live network smoke test (SPORTS_LIVE_SMOKE=1)")
def test_live_smoke_tgftp_and_awc():
    res = dp.smoke(30.0)
    assert res["kalshi_requests"] == 0
    by = {r["source"]: r for r in res["fetch"]}
    assert by["tgftp"]["ok"] >= len(dp.SMOKE_STATIONS) and by["awc"]["ok"] >= 1
    st = {(r["station"], r["source"]) for r in res["latest"] if r["temp_f"] is not None}
    assert {s for s, _ in st} == set(dp.SMOKE_STATIONS)
