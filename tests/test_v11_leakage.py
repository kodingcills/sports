"""G1 for every Challenger v1.1 data read, on a synthetic two-station store, with negative controls.

KNYC (hourly METAR only) and KMDW (hourly METAR + 5-min HFMETAR), climate date 2026-06-10, with 16 prior
days of METAR, CLI and NBM core (walk-forward station climate), NBM qmd percentiles (00/06/12Z) and Area
Forecast Discussions every 3 h. Every row with ``available_at_ts`` after the cutoff is randomised or
deleted and the v1.1 raw feature table must not change by one bit. Each negative control rewrites one
availability filter into a realistic bug (AFD by issue time, observations by obs time, qmd by init
time, CLI without availability) and must be caught.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re

import duckdb
import numpy as np
import pytest

from sports.contracts import leakage
from sports.contracts.bracket_math import tenth_c_to_f
from sports.contracts.schemas import (STATIONS, AsosObservation, CliReport, DecisionSnapshot, NwpPointForecast,
                                      PUBLISH_LAG_SECONDS, create_tables, insert_rows, lst_day_bounds_utc)
from sports.v11.features import build_v11_raw
from sports.v11.ingest import AFD_DDL, AFD_LAG
from sports.v11.run import V11_TABLES

UTC = dt.timezone.utc
DAY = dt.date(2026, 6, 10)
FIRST = dt.date(2026, 5, 25)
OFFSETS = {"KNYC": -5, "KMDW": -6}
SERIES = {"KNYC": "KXHIGHNY", "KMDW": "KXHIGHCHI"}
WFO = {"KNYC": "OKX", "KMDW": "LOT"}
LAG = dt.timedelta(minutes=25)
AFD_PHRASES = ("Low confidence in highs today.", "A sea breeze will cap highs near the coast.",
               "Model disagreement on the timing of the cold front.", "High confidence, good agreement.",
               "Thunderstorms and debris clouds may limit heating.", "The NBM looks too warm; highs lowered.")


def _t(station: str, ts: dt.datetime) -> int:
    """Diurnal curve in tenths of C peaking ~20Z, slow drift by day."""
    base = 220 if station == "KNYC" else 200
    hours = (ts - dt.datetime(2026, 5, 1, tzinfo=UTC)).total_seconds() / 3600
    return int(round(base + 60 * np.sin((hours - 14) / 24 * 2 * np.pi) + 15 * np.sin(hours / 97)))


def _metar(station: str, ts: dt.datetime, t: int, hf: bool) -> str:
    wd = (ts.hour * 15) % 360
    sky = ("CLR", "FEW040", "SCT050", "BKN012", "OVC008")[ts.hour % 5]
    wx = " -RA" if ts.hour % 7 == 0 else ""
    body = f"{'M' if t < 0 else ''}{abs(round(t / 10)):02d}/{abs(round(t / 10)) - 8:02d}"
    alt = 2990 + ts.hour % 9
    return (f"{station} {ts:%d%H%M}Z {wd:03d}{5 + ts.hour % 6:02d}KT 10SM{wx} {sky} {body} A{alt} "
            f"RMK AO2 T{'1' if t < 0 else '0'}{abs(t):03d}{'1' if t < 80 else '0'}{abs(t - 80):03d}"
            f"{' MADISHF' if hf else ''}")


def _rows():
    obs, cli, nwp, afd = [], [], [], []
    start = dt.datetime.combine(FIRST, dt.time(0), tzinfo=UTC)
    end = dt.datetime.combine(DAY + dt.timedelta(days=1), dt.time(6), tzinfo=UTC)
    for st in ("KNYC", "KMDW"):
        ts = start
        while ts < end:
            t = _t(st, ts)
            if ts.minute == 50:
                ts51 = ts + dt.timedelta(minutes=1)
                obs.append(AsosObservation(station_id=st, obs_ts=ts51, report_kind="METAR",
                                           raw_text=_metar(st, ts51, t, False), tgroup_tenth_c=t,
                                           body_whole_c=round(t / 10), iem_tmpf=round(tenth_c_to_f(t), 2),
                                           precision="TENTH_C", available_at_ts=ts51 + LAG))
            if st == "KMDW" and ts.date() >= DAY - dt.timedelta(days=1):
                tw = int(round(t / 10)) * 10  # HFMETAR T-group is whole C
                obs.append(AsosObservation(station_id=st, obs_ts=ts, report_kind="HFMETAR",
                                           raw_text=_metar(st, ts, tw, True), tgroup_tenth_c=tw,
                                           body_whole_c=round(tw / 10), precision="TENTH_C", available_at_ts=ts + LAG))
            ts += dt.timedelta(minutes=5)
        off = OFFSETS[st]
        pil = STATIONS[SERIES[st]].cli_pil
        d = FIRST
        while d <= DAY:  # the climate date's own CLI (prelim 21:30Z, final next morning) is never a feature
            mx = int(round(tenth_c_to_f(_t(st, dt.datetime.combine(d, dt.time(20), tzinfo=UTC)))))
            # final CLI next morning; the 2026-06-09 final arrives late (17:00Z), after the first cutoff
            issued = dt.datetime.combine(d + dt.timedelta(days=1), dt.time(17 if d == DAY - dt.timedelta(days=1) else 7),
                                         tzinfo=UTC)
            for iss, prelim, val in ((dt.datetime.combine(d, dt.time(21, 30), tzinfo=UTC), True, mx - 1),
                                     (issued, False, mx)):
                text = f"{pil} CLIMATE REPORT {d} MAXIMUM {val} {iss:%H%M}"
                cli.append(CliReport(pil=pil, station_id=st, summary_date=d, lst_utc_offset_h=off, issued_at_ts=iss,
                                     is_preliminary=prelim and iss < lst_day_bounds_utc(d, off)[1], is_corrected=False,
                                     maximum_f=val, version_rank=1 if prelim else 2, raw_text=text,
                                     raw_text_sha256=hashlib.sha256(text.encode()).hexdigest(), available_at_ts=iss))
            d += dt.timedelta(days=1)
        d = FIRST
        while d <= DAY + dt.timedelta(days=1):  # the D+1 run is available only after both cutoffs
            init = dt.datetime.combine(d, dt.time(0), tzinfo=UTC)
            truth = tenth_c_to_f(_t(st, dt.datetime.combine(d, dt.time(20), tzinfo=UTC)))
            nwp.append(NwpPointForecast(source="NBM_CORE", member="det", station_id=st, init_ts=init, fxx=24,
                                        valid_ts=init + dt.timedelta(hours=24), var="TMAX", level="2 m above ground",
                                        value=(truth + 1.2 - 32) * 5 / 9 + 273.15, s3_key="nbm",
                                        publish_lag_s=PUBLISH_LAG_SECONDS["NBM_CORE"],
                                        available_at_ts=init + dt.timedelta(seconds=PUBLISH_LAG_SECONDS["NBM_CORE"])))
            if DAY - dt.timedelta(days=2) <= d <= DAY:
                for cyc in (0, 6, 12):
                    ci = dt.datetime.combine(d, dt.time(cyc), tzinfo=UTC)
                    fxx = {0: 30, 6: 24, 12: 18}[cyc]
                    for q, dz in ((0.1, -3.0), (0.25, -1.4), (0.5, 0.0), (0.75, 1.1 + cyc / 12), (0.9, 2.6 + cyc / 6)):
                        nwp.append(NwpPointForecast(
                            source="NBM_QMD", member="det", station_id=st, init_ts=ci, fxx=fxx,
                            valid_ts=ci + dt.timedelta(hours=fxx), var="TMAX", level="2 m above ground", quantile=q,
                            value=(truth + dz + cyc / 10 - 32) * 5 / 9 + 273.15, s3_key="qmd",
                            publish_lag_s=PUBLISH_LAG_SECONDS["NBM_QMD"],
                            available_at_ts=ci + dt.timedelta(seconds=PUBLISH_LAG_SECONDS["NBM_QMD"])))
            d += dt.timedelta(days=1)
        # AFDs every 3 h, one issued 5 minutes before the first cutoff (available 10 minutes after it)
        ts = dt.datetime.combine(DAY - dt.timedelta(days=2), dt.time(1), tzinfo=UTC)
        i = 0
        while ts < end:
            text = f"FXUS6 K{WFO[st]} {ts:%d%H%M}\n.NEAR TERM /TODAY/...\n{AFD_PHRASES[i % len(AFD_PHRASES)]}\n&&\n"
            afd.append((WFO[st], f"AFD{WFO[st]}", f"AFD{WFO[st]}_{ts:%Y%m%d%H%M}.txt", ts.replace(tzinfo=None), None,
                        None, text, hashlib.sha256(text.encode()).hexdigest(), (ts + AFD_LAG).replace(tzinfo=None)))
            ts += dt.timedelta(hours=3) if ts.hour != 13 else dt.timedelta(hours=2)
            i += 1
    return obs, cli, nwp, afd


@pytest.fixture(scope="module")
def rows():
    return _rows()


def _store(rows, as_ofs):
    obs, cli, nwp, afd = rows
    con = duckdb.connect()
    create_tables(con)
    con.execute(AFD_DDL)
    insert_rows(con, "asos_observations", obs)
    insert_rows(con, "cli_reports", cli)
    insert_rows(con, "nwp_point_forecasts", nwp)
    con.executemany("INSERT INTO afd_products VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", afd)
    snaps = []
    for i, a in enumerate(as_ofs):
        for st in ("KNYC", "KMDW"):
            ev = f"{SERIES[st]}-26JUN10"
            sid = f"{st}-{i:02d}"
            snaps.append(DecisionSnapshot(snapshot_id=sid, market_ticker=f"{ev}-B70.5", event_ticker=ev, station_id=st,
                                          climate_date=DAY, as_of_ts=a, yes_bid_close=None, yes_ask_close=None,
                                          market_mid=None, running_max_tenth_c=None, running_max_source=None,
                                          features_sha256=hashlib.sha256(sid.encode()).hexdigest()))
    insert_rows(con, "decision_snapshots", snaps)
    return con


class Leaky:
    """Connection proxy that rewrites one availability filter of every query (a realistic bug)."""

    def __init__(self, con, pattern: str, repl: str):
        self.con, self.pattern, self.repl, self.hits = con, re.compile(pattern), repl, 0

    def execute(self, q, *a):
        q2, n = self.pattern.subn(self.repl, q)
        self.hits += n
        return self.con.execute(q2, *a)

    def __getattr__(self, k):
        return getattr(self.con, k)


def feats(con):
    return build_v11_raw(con, "decision_snapshots")


CUTOFFS = [dt.datetime(2026, 6, 10, 15, 7, tzinfo=UTC), dt.datetime(2026, 6, 10, 22, 2, tzinfo=UTC)]


@pytest.mark.parametrize("cutoff", CUTOFFS, ids=lambda c: c.strftime("%H%M"))
def test_v11_features_are_invariant_to_every_future_row(rows, cutoff):
    as_ofs = [cutoff - dt.timedelta(hours=3, minutes=13), cutoff - dt.timedelta(minutes=47), cutoff]
    con = _store(rows, as_ofs)
    rep = leakage.assert_future_perturbation_invariant(con, feats, cutoff, tables=V11_TABLES, trials=4, seed=11)
    for t in ("asos_observations", "nwp_point_forecasts", "cli_reports", "afd_products"):
        assert rep.future_rows[t] > 0 and rep.past_rows[t] > 0, t
    f = feats(con)
    assert len(f) == 6
    assert f["has_afd"].eq(1).all() and f["afd_age_h"].between(0, 4).all()
    assert f[[f"qmd_q{q}_f" for q in (10, 25, 50, 75, 90)]].notna().all().all()
    assert f["stn_tmax_mean_30d"].notna().all() and f["stn_nbm_bias_30d"].notna().all()
    assert f["stn_nbm_bias_30d"].round(6).eq(1.2).all() or f["stn_nbm_bias_30d"].between(0.5, 2.0).all()
    assert f["stn_peak_hour_30d"].notna().all() and f["stn_dtr_30d"].notna().all()
    mdw = f[f["event_ticker"].str.startswith("KXHIGHCHI")]
    assert mdw["tslope_30m"].notna().all() and (mdw["n_obs_1h"] >= 10).all()  # 5-min HFMETAR stream
    nyc = f[f["event_ticker"].str.startswith("KXHIGHNY")]
    assert (nyc["n_obs_1h"] <= 2).all()  # hourly METAR only
    # the newest AFD visible is the newest one whose availability (issue + 15 min) is <= as_of
    for _, r in f.iterrows():
        avail = [a[8] for a in rows[3] if a[0] == ("OKX" if r.event_ticker.startswith("KXHIGHNY") else "LOT")
                 and a[8] <= r.as_of_ts]
        issued = max(a[3] for a in rows[3] if a[8] in avail and a[0] == ("OKX" if r.event_ticker.startswith("KXHIGHNY") else "LOT"))
        assert r.afd_age_h == pytest.approx((r.as_of_ts - issued).total_seconds() / 3600)


LEAKS = {
    "afd_by_issue_time": (r"a\.available_at_ts <= e\.as_of_ts", "a.issued_utc <= e.as_of_ts"),
    "obs_by_obs_time": (r"r\.available_at_ts <= e\.as_of_ts(\s+AND r\.obs_ts >= least)", r"r.obs_ts <= e.as_of_ts\1"),
    "qmd_by_init_time": (r"r\.available_at_ts <= e\.as_of_ts AND r\.source = 'NBM_QMD'",
                         "r.init_ts <= e.as_of_ts AND r.source = 'NBM_QMD'"),
    "cli_without_availability": (r"c\.available_at_ts <= e\.as_of_ts AND NOT c\.is_preliminary", "NOT c.is_preliminary"),
}


@pytest.mark.parametrize("leak", sorted(LEAKS))
def test_negative_controls_are_caught(rows, leak):
    cutoff = CUTOFFS[0]
    con = _store(rows, [cutoff - dt.timedelta(minutes=47), cutoff])
    pat, repl = LEAKS[leak]
    proxies = []

    def leaky(c):
        p = Leaky(c, pat, repl)
        proxies.append(p)
        return build_v11_raw(p, "decision_snapshots")

    with pytest.raises(leakage.FutureLeakageError):
        leakage.assert_future_perturbation_invariant(con, leaky, cutoff, tables=V11_TABLES, trials=4, seed=11)
    assert proxies and all(p.hits > 0 for p in proxies)  # the bug was really injected
