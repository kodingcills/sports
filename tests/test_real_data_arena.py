"""Milestone-2 G1 on the real multi-year store: feature store and full arena (incl. hybrid stack).

Copies data/sports.duckdb, keeps decision snapshots up to a cutoff, then
randomises or deletes every row of all five point-in-time tables whose
available_at_ts is after the cutoff. The full Milestone-2 feature frame, and
the walk-forward predictions of every base model plus the hybrid stack, must
be bit-for-bit identical. Negative controls (leaky variants) must be caught.
The store is git-ignored and built by ``python -m sports.ingest``.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pytest

from sports.backtest.arena import ALL_MODELS, PCOL, ArenaConfig, ArenaFolds, predictions_digest_frame
from sports.backtest.engine import MarketConfig
from sports.contracts import leakage
from sports.contracts.schemas import OBS_AVAILABILITY_LAG, POINT_IN_TIME_TABLES, PUBLISH_LAG_SECONDS
from sports.features import build_features

DB = Path(__file__).resolve().parents[1] / "data" / "sports.duckdb"
UTC = dt.timezone.utc

pytestmark = pytest.mark.skipif(not DB.exists(), reason="data/sports.duckdb not built (python -m sports.ingest)")


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    dst = tmp_path_factory.mktemp("m2store") / "sports.duckdb"
    shutil.copyfile(DB, dst)
    con = duckdb.connect(str(dst))
    yield con
    con.close()


@pytest.fixture(scope="module")
def slice_dates(store):
    sl = json.loads(store.execute("SELECT value FROM ingest_meta WHERE key = 'slice'").fetchone()[0])
    return dt.date.fromisoformat(sl["start"]), dt.date.fromisoformat(sl["end"])


def _truncated(store, cutoff):
    work = leakage._clone(store)
    work.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [cutoff.replace(tzinfo=None)])
    return work


def test_store_has_the_milestone2_sources(store):
    by = dict(store.execute("SELECT source || '/' || member, count(*) FROM nwp_point_forecasts GROUP BY 1").fetchall())
    assert by.get("HRRR/det", 0) > 0 and by.get("NBM_CORE/det", 0) > 0
    assert by.get("GEFS/mean", 0) > 0 and by.get("GEFS/spread", 0) > 0
    cycles = {r[0] for r in store.execute("SELECT DISTINCT hour(init_ts) FROM nwp_point_forecasts WHERE source = 'HRRR'").fetchall()}
    assert cycles == {0, 3, 6, 9, 12, 15, 18, 21}
    lags = {k: int(v.total_seconds()) for k, v in OBS_AVAILABILITY_LAG.items()}
    assert lags == {"METAR": 1500, "SPECI": 1500, "HFMETAR": 1500}  # Milestone 3 (sports.ingest.m3 re-stamps)
    bad = store.execute("""SELECT count(*) FROM asos_observations WHERE report_kind IN ('METAR', 'SPECI', 'HFMETAR')
                           AND epoch(available_at_ts) - epoch(obs_ts) <> 1500""").fetchone()[0]
    assert bad == 0


def test_feature_ages_respect_every_availability_lag(store):
    f = build_features(store).drop_duplicates(["event_ticker", "as_of_ts"])
    assert len(f) > 1000
    assert (f["obs_age_min"].dropna() >= min(OBS_AVAILABILITY_LAG.values()).total_seconds() / 60).all()
    for src, col in (("HRRR", "hrrr_age_h"), ("NBM_CORE", "nbm_age_h"), ("GEFS", "gefs_age_h")):
        assert (f[col].dropna() >= 0).all(), col
    # the newest NWP cycle used is never newer than init + publish lag allows
    hrrr_init_age = (f["as_of_ts"] - f["hrrr_c1_init"]).dt.total_seconds()
    assert (hrrr_init_age.dropna() >= PUBLISH_LAG_SECONDS["HRRR"]).all()
    assert f["gefs_mean_f"].notna().mean() > 0.95 and f["hrrr_jump_f"].notna().mean() > 0.95


def test_feature_store_is_invariant_to_future_rows(store, slice_dates):
    start, end = slice_dates
    cutoff = dt.datetime.combine(start + (end - start) / 2, dt.time(17), tzinfo=UTC)
    work = _truncated(store, cutoff)
    rep = leakage.assert_future_perturbation_invariant(work, lambda c: build_features(c, mcfg=MarketConfig()), cutoff,
                                                       tables=POINT_IN_TIME_TABLES, trials=3, seed=20261219)
    for t in POINT_IN_TIME_TABLES:
        assert rep.future_rows[t] > 0 and rep.past_rows[t] > 0, t


def _leaky_obs_by_obs_time(con):
    return con.execute("""
        SELECT s.snapshot_id, max(r.tgroup_tenth_c) AS m FROM decision_snapshots s JOIN asos_observations r
          ON r.station_id = s.station_id AND r.obs_ts <= s.as_of_ts GROUP BY ALL ORDER BY 1""").df()


def _leaky_candle_by_period_start(con):
    return con.execute("""
        SELECT s.snapshot_id, arg_max(r.yes_ask_close, r.end_period_ts) AS a FROM decision_snapshots s
        JOIN kalshi_candles r ON r.market_ticker = s.market_ticker
         AND r.end_period_ts - INTERVAL 60 MINUTE <= s.as_of_ts GROUP BY ALL ORDER BY 1""").df()


def _leaky_gefs_by_init(con):
    return con.execute("""
        SELECT s.snapshot_id, max(r.init_ts) AS i FROM decision_snapshots s JOIN nwp_point_forecasts r
          ON r.station_id = s.station_id AND r.source = 'GEFS' AND r.init_ts <= s.as_of_ts GROUP BY ALL ORDER BY 1""").df()


@pytest.mark.parametrize("leaky", [_leaky_obs_by_obs_time, _leaky_candle_by_period_start, _leaky_gefs_by_init])
def test_negative_controls_are_caught(store, slice_dates, leaky):
    start, end = slice_dates
    cutoff = dt.datetime.combine(start + (end - start) / 2, dt.time(17), tzinfo=UTC)
    with pytest.raises(leakage.FutureLeakageError):
        leakage.assert_future_perturbation_invariant(_truncated(store, cutoff), leaky, cutoff, trials=2, seed=7)


def test_full_arena_and_hybrid_stack_are_invariant_to_future_rows(store, slice_dates):
    """Every base model + the stack over a short fold grid (same code path as the official run)."""
    start, end = slice_dates
    folds = ArenaFolds(start, end, warmup_days=28, meta_warmup_days=14)
    cfg = ArenaConfig(folds=folds, workers=3)
    until = folds.stack_start + dt.timedelta(days=6)
    cutoff = dt.datetime.combine(until, dt.time(23), tzinfo=UTC)
    work = _truncated(store, cutoff)

    def fn(c):
        return predictions_digest_frame(c, cfg, until)

    base = fn(work)
    for m in ALL_MODELS:
        assert base[PCOL[m]].notna().sum() > 0, m
    stack = base["p_hybrid_stack"].dropna()
    assert len(stack) > 0 and np.isfinite(stack).all()
    rep = leakage.assert_future_perturbation_invariant(work, fn, cutoff, tables=POINT_IN_TIME_TABLES, trials=3,
                                                       seed=20261219)
    assert all(rep.future_rows[t] > 0 for t in POINT_IN_TIME_TABLES)


def test_every_nwp_source_tracks_the_label_at_every_station(store):
    """Regression for the NBM alternative-row-scanning bug (KMDW read from a mirrored column) and for
    feature-assembly bugs: at 10:00 local, each NWP max forecast is within a few F of the CLI label at
    every station."""
    f = build_features(store).drop_duplicates(["event_ticker", "as_of_ts"])
    lab = store.execute("SELECT event_ticker, label_f FROM settlement_labels WHERE label_f IS NOT NULL").df()
    m = f[f["local_hour"] == 10].merge(lab, on="event_ticker")
    for col in ("nbm_tmax_f", "hrrr_day_max_f", "gefs_mean_f"):
        mae = (m[col] - m["label_f"]).abs().groupby(m["station_id"]).mean()
        assert set(mae.index) == {"KAUS", "KDEN", "KMDW", "KMIA", "KNYC"}, col
        assert (mae < 5.0).all(), (col, mae.round(2).to_dict())
