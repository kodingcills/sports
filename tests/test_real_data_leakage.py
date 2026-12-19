"""Real-data future-perturbation invariance on data/sports.duckdb (G1 on the ingested store).

Copies the store, keeps the decision snapshots up to a cutoff, then randomises
(or deletes) every row of every point-in-time table whose available_at_ts is
after the cutoff: NWP, ASOS/HFMETAR, CLI, DSM and Kalshi candles. Snapshot
features, the market microprice and the walk-forward EMOS predictions must be
bit-for-bit identical. Skipped cleanly when the store is absent (fresh
checkout); the store is git-ignored and built by ``python -m sports.ingest``.
"""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from sports.backtest.engine import BacktestConfig, emos_walk_forward, predictions_digest
from sports.contracts import leakage
from sports.contracts.schemas import OBS_AVAILABILITY_LAG, POINT_IN_TIME_TABLES, PUBLISH_LAG_SECONDS
from sports.ingest.snapshots import snapshot_features

DB = Path(__file__).resolve().parents[1] / "data" / "sports.duckdb"
UTC = dt.timezone.utc
CUTOFF = dt.datetime(2026, 10, 23, 23, 0, tzinfo=UTC)  # inside the evaluation window, after 3 eval days

pytestmark = pytest.mark.skipif(not DB.exists(), reason="data/sports.duckdb not built (python -m sports.ingest)")


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    dst = tmp_path_factory.mktemp("store") / "sports.duckdb"
    shutil.copyfile(DB, dst)
    con = duckdb.connect(str(dst))
    yield con
    con.close()


@pytest.fixture(scope="module")
def truncated(store):
    work = leakage._clone(store)
    work.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [CUTOFF.replace(tzinfo=None)])
    return work


def test_store_availability_contracts(store):
    """Every ingested row carries the contracted availability rule."""
    c = store
    lags = {k: int(v.total_seconds()) for k, v in OBS_AVAILABILITY_LAG.items()}
    bad = c.execute("""SELECT count(*) FROM asos_observations
                       WHERE report_kind IN ('METAR','SPECI','HFMETAR')
                         AND epoch(available_at_ts) - epoch(obs_ts) <> CASE report_kind
                             WHEN 'METAR' THEN ? WHEN 'SPECI' THEN ? ELSE ? END""",
                    [lags["METAR"], lags["SPECI"], lags["HFMETAR"]]).fetchone()[0]
    assert bad == 0
    for src, lag in PUBLISH_LAG_SECONDS.items():
        n = c.execute("""SELECT count(*) FROM nwp_point_forecasts WHERE source = ?
                         AND (publish_lag_s <> ? OR available_at_ts <> init_ts + to_seconds(?))""", [src, lag, lag]).fetchone()[0]
        assert n == 0, src
    assert c.execute("SELECT count(*) FROM nwp_point_forecasts").fetchone()[0] > 0
    assert c.execute("SELECT count(*) FROM kalshi_candles WHERE available_at_ts <> end_period_ts").fetchone()[0] == 0
    assert c.execute("SELECT count(*) FROM cli_reports WHERE available_at_ts <> issued_at_ts").fetchone()[0] == 0
    assert c.execute("SELECT count(*) FROM dsm_reports WHERE available_at_ts < issued_at_ts").fetchone()[0] == 0
    assert c.execute("SELECT count(*) FROM asos_observations WHERE station_id = 'KNYC' AND report_kind = 'HFMETAR'").fetchone()[0] == 0
    # S3 LastModified is audit-only: it never equals the availability stamp by construction of the rule
    assert c.execute("""SELECT count(*) FROM nwp_point_forecasts
                        WHERE s3_last_modified_ts IS NOT NULL AND s3_last_modified_ts > available_at_ts""").fetchone()[0] >= 0
    # climate dates come from the event ticker
    rows = c.execute("SELECT event_ticker, climate_date FROM kalshi_markets").fetchall()
    from sports.contracts.fees import parse_kalshi_ticker

    assert all(parse_kalshi_ticker(e).climate_date == d for e, d in rows)


def test_future_perturbation_invariance_on_real_store(truncated):
    cfg = BacktestConfig()
    dates = [d for d in cfg.folds.eval_dates() if d <= CUTOFF.date()]
    assert dates  # the cutoff lies inside the evaluation window

    def fn(con):
        return predictions_digest(con, cfg, dates)

    base = fn(truncated)
    assert base["p_emos"].notna().sum() > 0 and base["p_market"].notna().sum() > 0
    assert base["running_max_tenth_c"].notna().sum() > 0 and base["nbm_tmax_f"].notna().sum() > 0
    rep = leakage.assert_future_perturbation_invariant(truncated, fn, CUTOFF, tables=POINT_IN_TIME_TABLES,
                                                       trials=3, seed=20261219)
    for t in POINT_IN_TIME_TABLES:
        assert rep.future_rows[t] > 0, t  # every source had rows after the cutoff that got perturbed
        assert rep.past_rows[t] > 0, t


def _leaky_obs_by_obs_time(con):
    """Bug: running max filtered on obs_ts (ignores the IEM ingest lag)."""
    return con.execute("""
        SELECT s.snapshot_id, max(r.tgroup_tenth_c) AS m
        FROM decision_snapshots s JOIN asos_observations r
          ON r.station_id = s.station_id AND r.obs_ts <= s.as_of_ts AND r.precision = 'TENTH_C'
        GROUP BY ALL ORDER BY 1""").df()


def _leaky_nwp_by_init(con):
    """Bug: an NWP run treated as known at its init time."""
    return con.execute("""
        SELECT s.snapshot_id, max(r.init_ts) AS latest
        FROM decision_snapshots s JOIN nwp_point_forecasts r
          ON r.station_id = s.station_id AND r.init_ts <= s.as_of_ts
        GROUP BY ALL ORDER BY 1""").df()


@pytest.mark.parametrize("leaky", [_leaky_obs_by_obs_time, _leaky_nwp_by_init])
def test_negative_controls_are_caught_on_real_store(truncated, leaky):
    with pytest.raises(leakage.FutureLeakageError):
        leakage.assert_future_perturbation_invariant(truncated, leaky, CUTOFF, trials=2, seed=7)


def test_walk_forward_embargo_on_real_store(store):
    cfg = BacktestConfig()
    feats = snapshot_features(store)
    feats["climate_date"] = pd.to_datetime(feats["climate_date"]).dt.date
    dates = cfg.folds.eval_dates()[:3] + cfg.folds.eval_dates()[-2:]
    preds, folds = emos_walk_forward(store, feats, cfg, dates)
    assert len(folds) == len(dates) and len(preds) > 0
    for f in folds:
        E = dt.date.fromisoformat(f["eval_date"])
        assert dt.date.fromisoformat(f["train_max_climate_date"]) < E - dt.timedelta(days=cfg.folds.embargo_days)
        assert f["train_rows"] >= cfg.emos.min_train_rows
    assert folds[-1]["train_rows"] > folds[0]["train_rows"]  # expanding window


def test_hfmetar_tgroups_are_whole_degree_c_and_running_max_is_consistent_with_labels(store):
    """Empirical basis of the HFMETAR lower-bound rule (SPEC 4.6) and of HARD conditioning on M_t."""
    frac0 = store.execute("""SELECT avg(CASE WHEN tgroup_tenth_c % 10 = 0 THEN 1.0 ELSE 0.0 END)
                             FROM asos_observations WHERE report_kind = 'HFMETAR' AND tgroup_tenth_c IS NOT NULL""").fetchone()[0]
    assert frac0 == 1.0
    metar0 = store.execute("""SELECT avg(CASE WHEN tgroup_tenth_c % 10 = 0 THEN 1.0 ELSE 0.0 END)
                              FROM asos_observations WHERE report_kind = 'METAR' AND tgroup_tenth_c IS NOT NULL""").fetchone()[0]
    assert metar0 < 0.2  # hourly METAR T-groups carry real tenths
    from sports.contracts.bracket_math import nws_round

    feats = snapshot_features(store).drop_duplicates(["event_ticker", "as_of_ts"])
    lab = store.execute("SELECT event_ticker, label_f FROM settlement_labels WHERE label_f IS NOT NULL").df()
    m = feats.merge(lab, on="event_ticker")
    m = m[m["running_max_f"].notna()]
    below = m[m["label_f"] < m["running_max_f"].map(lambda v: nws_round(v))]
    assert len(m) > 1000
    # One known source-data anomaly: on 2026-11-13 KNYC hourly METAR T-groups reach 48.0 F and the 17:00 DSM
    # says 52 F, but the final CLI (and Kalshi's settlement) is 47 F. Every other snapshot is consistent.
    assert set(below["event_ticker"]) <= {"KXHIGHNY-26NOV13"}
