"""Milestone-3 real-data checks on data/sports.duckdb (built by ``python -m sports.ingest`` then
``python -m sports.ingest.m3``): source contracts, guidance sanity, the event-driven spine, G1 on the
full M3 store (fixed + event-driven features, every M3 model incl. hurdle-BQN + ACI and the stack) with
negative controls, and the development-store guard."""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from sports.backtest import holdout, m3_run
from sports.backtest.engine import MarketConfig
from sports.contracts import leakage
from sports.contracts.schemas import M3_GUIDANCE_SOURCES, OBS_AVAILABILITY_LAG, POINT_IN_TIME_TABLES, PUBLISH_LAG_SECONDS
from sports.features import build_features
from sports.ingest import events, kalshi_minute

DB = Path(__file__).resolve().parents[1] / "data" / "sports.duckdb"
UTC = dt.timezone.utc
SERIES = m3_run.SERIES
CUTOFF = dt.datetime(2026, 6, 19, 23, 0, tzinfo=UTC)  # AIGFS, guidance and 1-min candles exist on both sides

pytestmark = pytest.mark.skipif(not DB.exists(), reason="data/sports.duckdb not built")


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    dst = tmp_path_factory.mktemp("m3store") / "sports.duckdb"
    shutil.copyfile(DB, dst)
    con = duckdb.connect(str(dst))
    yield con
    con.close()


def test_m3_sources_are_in_the_store_with_their_availability_contracts(store):
    by = dict(store.execute("SELECT source, count(*) FROM nwp_point_forecasts GROUP BY 1").fetchall())
    for src in M3_GUIDANCE_SOURCES + ("AIGFS",):
        assert by.get(src, 0) > 0, src
        bad = store.execute("""SELECT count(*) FROM nwp_point_forecasts WHERE source = ?
                               AND (publish_lag_s <> ? OR available_at_ts <> init_ts + to_seconds(publish_lag_s))""",
                            [src, PUBLISH_LAG_SECONDS[src]]).fetchone()[0]
        assert bad == 0, src
    dup = store.execute("""SELECT count(*) FROM (SELECT source, member, station_id, init_ts, fxx, var, count(*) c
                           FROM nwp_point_forecasts GROUP BY ALL HAVING c > 1)""").fetchone()[0]
    assert dup == 0
    assert store.execute("SELECT min(init_ts) FROM nwp_point_forecasts WHERE source = 'AIGFS'").fetchone()[0] >= \
        dt.datetime(2026, 4, 16)
    assert int(OBS_AVAILABILITY_LAG["HFMETAR"].total_seconds()) == 1500
    assert store.execute("""SELECT count(*) FROM asos_observations WHERE report_kind = 'HFMETAR'
                            AND epoch(available_at_ts) - epoch(obs_ts) <> 1500""").fetchone()[0] == 0
    m1 = store.execute("""SELECT c.end_period_ts, m.series_ticker, m.climate_date FROM kalshi_candles c
                          JOIN kalshi_markets m ON m.ticker = c.market_ticker
                          WHERE c.period_interval_min = 1
                            AND hash(c.market_ticker || CAST(c.end_period_ts AS VARCHAR)) % 1000 = 0""").fetchall()
    assert len(m1) > 1000
    for end, ser, day in m1:  # kept only around the decision anchors
        assert kalshi_minute.keep_mask_ts(ser, day, int(end.replace(tzinfo=UTC).timestamp()))


def test_guidance_and_consensus_track_the_label_at_every_station(store):
    f = build_features(store, m3=True).drop_duplicates(["event_ticker", "as_of_ts"])
    lab = store.execute("SELECT event_ticker, label_f FROM settlement_labels WHERE label_f IS NOT NULL").df()
    m = f[f["local_hour"] == 10].merge(lab, on="event_ticker")
    for col, lim in (("lamp_max_f", 4.0), ("gfsmos_tmax_f", 4.0), ("nbs_tmax_f", 4.0), ("nbe_tmax_f", 4.0),
                     ("cons_mean_f", 3.5), ("aigfs_max_f", 7.0)):
        mae = (m[col] - m["label_f"]).abs().groupby(m["station_id"]).mean()
        assert set(mae.index) == {"KAUS", "KDEN", "KMDW", "KMIA", "KNYC"}, col
        assert (mae < lim).all(), (col, mae.round(2).to_dict())
    early = f[pd.to_datetime(f["climate_date"]) < pd.Timestamp("2026-04-17")]
    assert (early["has_aigfs"] == 0).all() and early["aigfs_max_f"].isna().all()
    late = f[pd.to_datetime(f["climate_date"]) > pd.Timestamp("2026-05-01")]
    assert late["has_aigfs"].mean() > 0.9


def test_event_driven_spine_on_the_real_store(store):
    sp, st = events.build_event_spine(store, SERIES, dt.date(2024, 12, 19), dt.date(2026, 12, 18))
    assert st["with_trigger"] / st["anchors"] > 0.99
    ev = sp.drop_duplicates(["event_ticker", "as_of_ts"])
    lagd = (ev["as_of_ts"] - pd.to_datetime(ev["trigger_available_ts"])).dt.total_seconds()
    assert ((lagd > 60) & (lagd <= 120)).all()  # 1-2 minutes after the arrival
    assert ((ev["delay_min"] > 0) & (ev["delay_min"] < 60)).all()
    assert set(ev["trigger_source"]) <= {"obs:METAR", "obs:SPECI", "nwp:HRRR", "nwp:NBM_CORE", "nwp:LAMP"}
    events.register_spine(store, sp)
    g = build_features(store, spine="_event_spine", m3=True)
    assert (g["quote_age_min"].dropna() >= 0).all()
    assert (g["quote_interval_min"] == 1).mean() > 0.5  # most event-driven quotes come from a 1-minute candle
    fx = build_features(store, m3=True)
    assert (fx["quote_interval_min"].dropna() == 60).all()  # fixed-clock quotes are the Milestone-2 60-min quotes


def _truncated(store):
    work = leakage._clone(store)
    work.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [CUTOFF.replace(tzinfo=None)])
    return work


def _features_both(c):
    c.execute("SET threads = 8")
    fx, _ = m3_run.make_spine(c, "fixed", dt.date(2024, 12, 19), CUTOFF.date(), CUTOFF)
    ev, _ = m3_run.make_spine(c, "event", dt.date(2024, 12, 19), CUTOFF.date(), CUTOFF)
    a = build_features(c, spine=fx, mcfg=MarketConfig(), m3=True).assign(spine_kind="fixed")
    b = build_features(c, spine=ev, mcfg=MarketConfig(), m3=True).assign(spine_kind="event")
    return pd.concat([a, b], ignore_index=True)


def test_m3_feature_store_is_invariant_to_future_rows(store):
    rep = leakage.assert_future_perturbation_invariant(_truncated(store), _features_both, CUTOFF,
                                                       tables=POINT_IN_TIME_TABLES, trials=3, seed=20261219)
    for t in POINT_IN_TIME_TABLES:
        assert rep.future_rows[t] > 0 and rep.past_rows[t] > 0, t


def _leaky_lamp_by_init(con):
    return con.execute("""SELECT s.snapshot_id, max(r.init_ts) AS i FROM decision_snapshots s
        JOIN nwp_point_forecasts r ON r.station_id = s.station_id AND r.source = 'LAMP' AND r.init_ts <= s.as_of_ts
        GROUP BY ALL ORDER BY 1""").df()


def _leaky_minute_candle_by_start(con):
    return con.execute("""SELECT s.snapshot_id, arg_max(r.yes_ask_close, r.end_period_ts) AS a FROM decision_snapshots s
        JOIN kalshi_candles r ON r.market_ticker = s.market_ticker AND r.period_interval_min = 1
         AND r.end_period_ts - INTERVAL 1 MINUTE <= s.as_of_ts + INTERVAL 1 HOUR GROUP BY ALL ORDER BY 1""").df()


def _leaky_event_trigger_by_obs_time(con):
    return con.execute("""SELECT s.snapshot_id, min(r.obs_ts) AS t FROM decision_snapshots s
        JOIN asos_observations r ON r.station_id = s.station_id AND r.report_kind = 'METAR'
         AND r.obs_ts > s.as_of_ts - INTERVAL 30 MINUTE GROUP BY ALL ORDER BY 1""").df()


@pytest.mark.parametrize("leaky", [_leaky_lamp_by_init, _leaky_minute_candle_by_start, _leaky_event_trigger_by_obs_time])
def test_m3_negative_controls_are_caught(store, leaky):
    with pytest.raises(leakage.FutureLeakageError):
        leakage.assert_future_perturbation_invariant(_truncated(store), leaky, CUTOFF, trials=2, seed=7)


def test_full_m3_arena_is_invariant_to_future_rows(store):
    """Fixed + event-driven features and every M3 model (hurdle-BQN + ACI, stack) on a short fold grid."""
    rep = m3_run.m3_leakage_proof(store, trials=2, workers=4, log=lambda *_: None)
    assert rep["passed"] and all(v > 0 for v in rep["future_rows"].values())
    assert rep["rows"]["fixed"] > 0 and rep["rows"]["event"] > 0
    for c in ("p_hurdle_bqn", "p_hurdle_bqn_raw", "p_hybrid_stack", "p_mlx_dist_net", "p_lgbm_residual"):
        assert rep["predictions_compared"][c] > 0, c
    assert rep["future_nwp_rows_by_source"].get("AIGFS", 0) > 0 and rep["future_1min_candles"] > 0


def test_development_store_holds_no_holdout_information(store):
    dev = holdout.make_dev_store(store)
    mx = holdout.assert_dev_store(dev)
    assert all(v is None or v == "None" or v <= "2026-08-21 04:00:00" for k, v in mx.items()
               if k in POINT_IN_TIME_TABLES)
    n_hold = store.execute("SELECT count(*) FROM settlement_labels WHERE climate_date >= ?",
                           [holdout.HOLDOUT_START]).fetchone()[0]
    assert n_hold > 500 and dev.execute("SELECT count(*) FROM settlement_labels WHERE climate_date >= ?",
                                        [holdout.HOLDOUT_START]).fetchone()[0] == 0
    sp, _ = events.build_event_spine(dev, SERIES, dt.date(2024, 12, 19), dt.date(2026, 12, 18))
    assert sp["climate_date"].max() <= holdout.DEV_END
    assert np.isfinite(dev.execute("SELECT count(*) FROM kalshi_candles").fetchone()[0])
