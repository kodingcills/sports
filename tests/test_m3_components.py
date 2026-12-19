"""Milestone-3 components on synthetic data: rounding cliffs, guidance parser, AIGFS specs, event-driven
spine (incl. point-in-time invariance), 1-minute quotes, hurdle-BQN geometry, ACI, multinomial Kelly,
Baker-McHale shrinkage, synoptic cap, deflated Sharpe, and the frozen-holdout guards."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import duckdb
import numpy as np
import pandas as pd
import pytest

from sports.backtest import dsr, holdout, kelly, m3_score
from sports.backtest.arena_score import U, _FeeTable, trade_table
from sports.contracts import cli_rounding as cr
from sports.contracts import fees, leakage
from sports.contracts.bracket_math import nws_round, tenth_c_to_f
from sports.contracts.schemas import (PUBLISH_LAG_SECONDS, AsosObservation, KalshiCandle, KalshiMarket,
                                      NwpPointForecast, SettlementLabel, create_tables, insert_rows)
from sports.ingest import events, mos, noaa
from sports.ingest.snapshots import market_quotes
from sports.models.hurdle_bqn import AciConfig, AciTemperature, aps_coverage_prob, temper

UTC = dt.timezone.utc


# --------------------------------------------------------------------------
# exact 0.1 C -> whole F geometry
# --------------------------------------------------------------------------
def test_reported_f_matches_nws_round_of_exact_conversion():
    t = np.arange(-600, 600)
    assert (cr.reported_f(t) == nws_round(tenth_c_to_f(t))).all()


def test_exact_cells_partition_the_tenth_grid():
    ks = np.arange(-20, 120)
    lo = cr.first_tenth_reporting(ks)
    assert (cr.reported_f(lo) >= ks).all() and (cr.reported_f(lo - 1) < ks).all()
    owned = cr.tenths_owned(ks)
    assert set(np.unique(owned).tolist()) <= {5, 6}
    e = cr.exact_lower_edge_f(ks)
    assert (np.diff(e) > 0).all()
    assert np.abs(e - (ks - 0.5)).max() <= 0.09 + 1e-12  # never more than one tenth-cell from the naive edge
    for t in range(-300, 400):
        k = cr.tenths_to_next_report(t)
        assert 1 <= k <= 6 and cr.reported_f(t + k) == cr.reported_f(t) + 1 and cr.reported_f(t + k - 1) == cr.reported_f(t)


# --------------------------------------------------------------------------
# guidance ingest
# --------------------------------------------------------------------------
_LAV = """runtime,ftime,model,tmp,dpt,station
2026-06-10 12:00:00,2026-06-10 13:00:00,LAV,70,60,KNYC
2026-06-10 12:00:00,2026-06-10 19:00:00,LAV,81,60,KNYC
2026-06-10 12:00:00,2026-06-10 07:00:00,LAV,60,60,KNYC
"""
_NBS = """runtime,ftime,model,tmp,txn,xnd,station
2026-06-10 07:00:00,2026-06-11 00:00:00,NBS,79,84,2.0,KMDW
2026-06-10 07:00:00,2026-06-11 12:00:00,NBS,66,63,1.0,KMDW
"""
_GFS = """runtime,ftime,model,n_x,tmp,station
2026-06-10,2026-06-11 00:00:00,GFS,83.0,78,KAUS
2026-06-10,2026-06-11 00:00:00,GFS,83.0,78,KAUS
"""


def test_mos_parser_values_lags_and_dedupe():
    rows, st = mos.parse_mos_csv("LAMP", "KNYC", _LAV, "k")
    assert [(r.var, r.fxx) for r in rows] == [("TMP", 1), ("TMP", 7)]  # 07Z is outside the kept valid hours
    assert rows[1].value == pytest.approx((81 - 32) * 5 / 9 + 273.15)
    assert all(r.available_at_ts - r.init_ts == dt.timedelta(seconds=PUBLISH_LAG_SECONDS["LAMP"]) for r in rows)
    rows, _ = mos.parse_mos_csv("NBS", "KMDW", _NBS, "k")
    by = {(r.var, r.valid_ts.hour): r.value for r in rows}
    assert by[("TMAX", 0)] == pytest.approx((84 - 32) * 5 / 9 + 273.15)
    assert by[("TMAX_SD", 0)] == pytest.approx(2.0 * 5 / 9)
    assert ("TMAX", 12) not in by  # the 12Z column is the minimum
    seen: set = set()
    rows, st = mos.parse_mos_csv("GFS_MOS", "KAUS", _GFS, "k", seen)
    assert st["duplicates"] == 2 and {r.var for r in rows} == {"TMAX", "TMP"}
    rows2, st2 = mos.parse_mos_csv("GFS_MOS", "KAUS", _GFS, "k", seen)  # next chunk repeats the boundary runtime
    assert rows2 == [] and st2["duplicates"] == 4
    assert all(r.available_at_ts - r.init_ts == dt.timedelta(hours=6) for r in rows)


def test_aigfs_specs_respect_the_archive_start_and_lag():
    assert noaa.aigfs_specs(dt.date(2026, 4, 10)) == []
    s = noaa.aigfs_specs(dt.date(2026, 7, 1))
    assert len(s) == 10 and {x.source for x in s} == {"AIGFS"}
    valid = {x.init_ts + dt.timedelta(hours=x.fxx) for x in s}
    assert valid == {dt.datetime(2026, 7, 1, 18, tzinfo=UTC), dt.datetime(2026, 7, 2, 0, tzinfo=UTC)}
    newest = max(x.init_ts for x in s)
    assert newest + dt.timedelta(seconds=PUBLISH_LAG_SECONDS["AIGFS"]) < dt.datetime(2026, 7, 1, 18, tzinfo=UTC)
    assert all(x.s3_key.startswith(f"aigfs.{x.init_ts:%Y%m%d}/{x.init_ts:%H}/model/atmos/grib2/") for x in s)


# --------------------------------------------------------------------------
# event-driven spine and 1-minute quotes on a tiny synthetic store
# --------------------------------------------------------------------------
DAY = dt.date(2026, 6, 10)


def _market(t, strike_type, fl, cp):
    return KalshiMarket(ticker=t, event_ticker="KXHIGHNY-26JUN10", series_ticker="KXHIGHNY", climate_date=DAY,
                        strike_type=strike_type, floor_strike=fl, cap_strike=cp, result="no",
                        close_time=dt.datetime(2026, 6, 11, 4, 59, tzinfo=UTC), rules_primary="x", status="finalized",
                        source_tier="historical")


def _store():
    con = duckdb.connect()
    create_tables(con)
    insert_rows(con, "kalshi_markets", [_market("KXHIGHNY-26JUN10-T80", "less", None, 80.0),
                                        _market("KXHIGHNY-26JUN10-T81", "greater", 80.0, None)])
    insert_rows(con, "settlement_labels", [SettlementLabel(
        event_ticker="KXHIGHNY-26JUN10", series_ticker="KXHIGHNY", station_id="KNYC", climate_date=DAY,
        oracle_status="MATCH_FIRST_FINAL_CLI", n_markets=2, kalshi_settled_high=82, winning_bracket_lo=81,
        winning_bracket_hi=None, winning_market="KXHIGHNY-26JUN10-T81", cli_first_final_high=82,
        cli_first_final_issued_ts=dt.datetime(2026, 6, 11, 6, tzinfo=UTC), label_f=82,
        settlement_ts=dt.datetime(2026, 6, 11, 12, tzinfo=UTC))])
    obs = []
    for h in range(4, 24):  # hourly METAR at :51, 25-min availability lag
        ts = dt.datetime(2026, 6, 10, h, 51, tzinfo=UTC)
        obs.append(AsosObservation(station_id="KNYC", obs_ts=ts, report_kind="METAR",
                                   raw_text=f"KNYC 10{h:02d}51Z 18005KT 10SM CLR 25/15 A3000 RMK T02500150",
                                   tgroup_tenth_c=250, body_whole_c=25, iem_tmpf=77.0,
                                   precision="TENTH_C", available_at_ts=ts + dt.timedelta(minutes=25)))
    insert_rows(con, "asos_observations", obs)
    gfs = dt.datetime(2026, 6, 10, 12, tzinfo=UTC)
    insert_rows(con, "nwp_point_forecasts", [NwpPointForecast(
        source="GFS_MOS", member="det", station_id="KNYC", init_ts=gfs, fxx=12, valid_ts=gfs + dt.timedelta(hours=12),
        var="TMAX", level="2 m above ground", value=300.0, s3_key="k", publish_lag_s=21600,
        available_at_ts=gfs + dt.timedelta(hours=6))])
    return con


def test_event_spine_fires_two_minutes_after_the_first_arrival_after_each_anchor():
    con = _store()
    sp, st = events.build_event_spine(con, ["KXHIGHNY"], DAY, DAY)
    ev = sp.drop_duplicates(["event_ticker", "as_of_ts"]).sort_values("as_of_ts")
    assert st["with_trigger"] == 4 and len(sp) == 8
    # 14:00 EDT = 18:00Z; the GFS MOS bound (18:00Z) is not a trigger; METAR 17:51Z arrives 18:16Z -> 18:18Z
    row = ev[ev["anchor_local_hour"] == 14].iloc[0]
    assert row["as_of_ts"] == pd.Timestamp("2026-06-10 18:18") and row["trigger_source"] == "obs:METAR"
    assert ((ev["as_of_ts"] - pd.to_datetime(ev["trigger_available_ts"])) == pd.Timedelta(minutes=2)).all()
    assert (ev["delay_min"] > 0).all() and (ev["delay_min"] < 60).all()
    assert all("@20260610T" in s and not s.split("@")[1].startswith("20260610T1800") for s in sp["snapshot_id"])


def test_event_spine_is_invariant_to_rows_available_after_the_cutoff():
    con = _store()
    cutoff = dt.datetime(2026, 6, 10, 19, 0, tzinfo=UTC)

    def fn(c):
        sp, _ = events.build_event_spine(c, ["KXHIGHNY"], DAY, DAY)
        return sp[sp["as_of_ts"] <= pd.Timestamp(cutoff.replace(tzinfo=None))].reset_index(drop=True)

    rep = leakage.assert_future_perturbation_invariant(con, fn, cutoff, tables=["asos_observations",
                                                                              "nwp_point_forecasts"], trials=4, seed=3)
    assert rep.future_rows["asos_observations"] > 0


def _candle(t, minutes, end, bid, ask):
    end = end.replace(tzinfo=UTC)
    return KalshiCandle(market_ticker=t, period_interval_min=minutes, end_period_ts=end, source_tier="historical",
                        yes_bid_open=None, yes_bid_high=None, yes_bid_low=None, yes_bid_close=Decimal(bid),
                        yes_ask_open=None, yes_ask_high=None, yes_ask_low=None, yes_ask_close=Decimal(ask),
                        price_open=None, price_high=None, price_low=None, price_close=None, price_mean=None,
                        price_previous=None, volume=Decimal(0), open_interest=Decimal(0), available_at_ts=end)


def test_quotes_take_the_newest_candle_and_the_60_minute_candle_on_ties():
    con = _store()
    t = "KXHIGHNY-26JUN10-T81"
    insert_rows(con, "kalshi_candles", [
        _candle(t, 60, dt.datetime(2026, 6, 10, 18, 0), "0.40", "0.44"),
        _candle(t, 1, dt.datetime(2026, 6, 10, 18, 0), "0.39", "0.45"),
        _candle(t, 1, dt.datetime(2026, 6, 10, 18, 17), "0.50", "0.53"),
        _candle(t, 1, dt.datetime(2026, 6, 10, 18, 19), "0.70", "0.72"),  # after as_of: never used
    ])
    con.execute("""CREATE TEMP TABLE sp AS SELECT * FROM (VALUES
        ('a', 'KXHIGHNY-26JUN10-T81', 'KXHIGHNY-26JUN10', 'KNYC', DATE '2026-06-10', TIMESTAMP '2026-06-10 18:00:00'),
        ('b', 'KXHIGHNY-26JUN10-T81', 'KXHIGHNY-26JUN10', 'KNYC', DATE '2026-06-10', TIMESTAMP '2026-06-10 18:18:00'))
        t(snapshot_id, market_ticker, event_ticker, station_id, climate_date, as_of_ts)""")
    q = market_quotes(con, "sp").set_index("snapshot_id")
    assert (q.loc["a", "yes_bid"], q.loc["a", "quote_interval_min"]) == (0.40, 60)
    assert (q.loc["b", "yes_bid"], q.loc["b", "quote_interval_min"]) == (0.50, 1)
    assert q.loc["b", "quote_age_min"] == 1.0


# --------------------------------------------------------------------------
# ACI
# --------------------------------------------------------------------------
def test_randomised_aps_coverage_is_exact_for_calibrated_forecasts():
    rng = np.random.default_rng(0)
    cov = []
    for _ in range(4000):
        p = rng.dirichlet(np.ones(6))
        y = rng.choice(6, p=p)
        cov.append(aps_coverage_prob(p, y, 0.2))
    assert abs(np.mean(cov) - 0.8) < 0.02


def test_aci_raises_the_temperature_of_an_overconfident_forecaster():
    rng = np.random.default_rng(1)
    aci = AciTemperature(AciConfig())
    for d in range(60):
        P, Y, C = [], [], []
        for e in range(20):
            truth = rng.dirichlet(np.ones(6))
            sharp = truth ** 4 / (truth ** 4).sum()  # overconfident version of the truth
            pc = temper(sharp, np.zeros(6, dtype=int), aci.tau)
            y = np.zeros(6)
            y[rng.choice(6, p=truth)] = 1
            P.append(pc)
            Y.append(y)
            C.append(np.full(6, e))
        aci.update_day(str(d), np.concatenate(P), np.concatenate(C), np.concatenate(Y))
    assert aci.tau > 1.5
    p = temper(np.array([0.7, 0.2, 0.1]), np.zeros(3, dtype=int), 2.0)
    assert p.sum() == pytest.approx(1.0) and p[0] < 0.7


# --------------------------------------------------------------------------
# multinomial Kelly
# --------------------------------------------------------------------------
def _brute(p, ask, bid, B, cap):
    best = (-np.inf, None)
    for y0 in range(cap + 1):
        for y1 in range(cap + 1):
            for n2 in range(cap + 1):
                y = np.array([y0, y1, 0.0])
                n = np.array([0.0, 0.0, n2])
                cy = ask + kelly.FEE_RATE * ask * (1 - ask)
                cn = (1 - bid) + kelly.FEE_RATE * bid * (1 - bid)
                W = B - (y @ cy + n @ cn) + y + (n.sum() - n)
                u = float(np.sum(p * np.log(W)))
                if u > best[0]:
                    best = (u, (y0, y1, n2))
    return best


def test_multinomial_kelly_matches_brute_force_and_respects_caps():
    p = np.array([0.55, 0.30, 0.15])
    ask = np.array([0.45, 0.30, 0.25])
    bid = np.array([0.42, 0.27, 0.22])
    ok = np.array([True, True, True])
    y, n, g = kelly.solve_event(p, ask, bid, ok, ok, bankroll=20.0, cap=6)
    assert (y <= 6 + 1e-9).all() and (n <= 6 + 1e-9).all() and (y >= -1e-12).all() and g >= 0
    u_cont = float(np.sum(p * np.log(20.0 - (y @ (ask + .07 * ask * (1 - ask)) + n @ ((1 - bid) + .07 * bid * (1 - bid)))
                                       + y + (n.sum() - n))))
    u_brute, _ = _brute(p, ask, bid, 20.0, 6)
    assert u_cont >= u_brute - 1e-6  # the continuous optimum is at least as good as every integer grid point
    # no edge -> no position
    y, n, _ = kelly.solve_event(ask.copy() / ask.sum(), ask, bid, ok, ok, bankroll=50.0, cap=10)
    assert y.sum() + n.sum() < 1e-6
    # untradeable sides stay at zero
    y, n, _ = kelly.solve_event(p, ask, bid, np.array([False, True, True]), np.array([False] * 3), 50.0, 10)
    assert y[0] == 0 and n.sum() == 0


def test_baker_mchale_shrinks_toward_the_market_on_the_simplex():
    p, m = np.array([0.6, 0.3, 0.1]), np.array([0.4, 0.4, 0.2])
    ps, s = kelly.shrink_baker_mchale(p, m, np.zeros(3))
    assert s == 1.0 and np.allclose(ps, p)
    ps, s = kelly.shrink_baker_mchale(p, m, np.full(3, 0.02))
    assert 0 < s < 1 and ps.sum() == pytest.approx(1.0) and np.all(np.abs(ps - m) < np.abs(p - m))


def _trade_frame(n_cities=5, p_model=0.8):
    rows = []
    stations = ["KNYC", "KMDW", "KMIA", "KAUS", "KDEN"][:n_cities]
    for i, stn in enumerate(stations):
        for k in range(3):
            rows.append({"snapshot_id": f"E{i}@1/{k}", "event_ticker": f"E{i}", "as_of_ts": pd.Timestamp("2026-06-10 18:00"),
                         "climate_date": dt.date(2026, 6, 10), "local_hour": 14, "station_id": stn,
                         "y": 1.0 if k == 0 else 0.0, "quote_fresh": True,
                         "yes_bid_str": ["0.38", "0.30", "0.20"][k], "yes_ask_str": ["0.40", "0.33", "0.23"][k],
                         "p_market": [0.4, 0.33, 0.27][k], "p_m": [p_model, (1 - p_model) / 2, (1 - p_model) / 2][k],
                         "p_a": [p_model, 0.1, 0.1][k], "p_b": [p_model, 0.1, 0.1][k]})
    return pd.DataFrame(rows)


def test_kelly_trades_apply_the_synoptic_cap_and_exact_fees():
    f = _trade_frame()
    t = trade_table(f)
    fee = _FeeTable(fees.CENT)
    loose = kelly.KellyConfig(bankroll=50.0, depth_cap=10, synoptic_cap=10_000.0)
    tight = kelly.KellyConfig(bankroll=50.0, depth_cap=10, synoptic_cap=20.0)
    tr_l, d_l = m3_score.kelly_trades(f, t, "p_m", ["p_a", "p_b"], loose, fee)
    tr_t, d_t = m3_score.kelly_trades(f, t, "p_m", ["p_a", "p_b"], tight, fee)
    assert tr_l["contracts"].max() <= 10 and d_l["events_synoptic_capped"] == 0
    assert d_t["events_synoptic_capped"] == 5 and tr_t["contracts"].sum() < tr_l["contracts"].sum()
    for r in tr_l.itertuples():
        assert r.fee_u == int(fees.taker_fee(Decimal(r.fill_u) / U, r.contracts, unit=fees.CENT) * U)
    flat = m3_score.flat_trades(t, f["p_m"].to_numpy(), 0.05, fee)
    assert set(flat["contracts"]) == {1}
    assert len(m3_score.daily_series(flat, np.array(["2026-06-10"]))) == 1


# --------------------------------------------------------------------------
# deflated Sharpe
# --------------------------------------------------------------------------
def test_deflated_sharpe_penalises_many_trials():
    rng = np.random.default_rng(2)
    d = rng.normal(0.2, 1.0, 120)
    assert dsr.expected_max_sharpe(1, 0.01) == 0.0
    assert dsr.expected_max_sharpe(1000, 0.01) > dsr.expected_max_sharpe(10, 0.01) > 0
    one = dsr.deflated_sharpe(d, 1, 0.01)
    many = dsr.deflated_sharpe(d, 1000, 0.01)
    assert one["dsr"] == pytest.approx(one["psr_vs_0"])
    assert many["dsr"] < one["dsr"] and 0 <= many["dsr"] <= 1
    assert dsr.deflated_sharpe(np.zeros(50), 100, 0.01)["sharpe_daily"] == 0.0


# --------------------------------------------------------------------------
# frozen holdout guards
# --------------------------------------------------------------------------
def test_dev_store_cannot_see_the_holdout(tmp_path):
    con = _store()
    late = dt.datetime(2026, 9, 1, 12, 51, tzinfo=UTC)
    insert_rows(con, "asos_observations", [AsosObservation(
        station_id="KNYC", obs_ts=late, report_kind="METAR", raw_text="KNYC 011251Z 20/10 RMK T02000100",
        tgroup_tenth_c=200, body_whole_c=20, iem_tmpf=68.0, precision="TENTH_C",
        available_at_ts=late + dt.timedelta(minutes=25))])
    con.execute("UPDATE kalshi_markets SET climate_date = DATE '2026-08-25' WHERE ticker LIKE '%T81'")
    dev = holdout.make_dev_store(con)
    assert dev.execute("SELECT count(*) FROM asos_observations WHERE obs_ts > '2026-08-21'").fetchone()[0] == 0
    assert dev.execute("SELECT max(climate_date) FROM kalshi_markets").fetchone()[0] <= holdout.DEV_END
    holdout.assert_dev_store(dev)
    with pytest.raises(holdout.HoldoutViolation):
        holdout.assert_dev_store(con)
    with pytest.raises(holdout.HoldoutViolation):
        holdout.assert_dev_frame(pd.DataFrame({"climate_date": [dt.date(2026, 8, 21)]}))
    holdout.assert_dev_frame(pd.DataFrame({"climate_date": [holdout.DEV_END]}))
    assert holdout.HOLDOUT_DAYS == 120 and holdout.HOLDOUT_START - holdout.DEV_END == dt.timedelta(days=1)


def test_holdout_ledger_allows_exactly_one_scoring(tmp_path):
    led = holdout.HoldoutLedger(tmp_path / "ledger.json")
    led.assert_unscored()
    led.record({"git_sha": "abc", "scored_at": "now"})
    led.finalize(result_sha256="r")
    assert led.entries()[0]["result_sha256"] == "r"
    with pytest.raises(holdout.HoldoutViolation):
        led.assert_unscored()
    with pytest.raises(holdout.HoldoutViolation):
        led.record({"git_sha": "def"})


def test_m3_fold_grid_starts_a_block_on_the_first_holdout_date():
    from sports.backtest.m3_run import folds

    f = folds(holdout.HOLDOUT_END)
    starts = [w for w, _ in f.blocks()]
    assert holdout.HOLDOUT_START in starts
    assert folds(holdout.DEV_END).blocks()[-1][1] == holdout.DEV_END
