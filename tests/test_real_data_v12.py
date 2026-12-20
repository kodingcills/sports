"""Challenger v1.2 real-data checks on the development store (skipped when the stores are not available).

The root store is opened ``read_only=True`` (``SPORTS_DB`` or ``$SPORTS_DATA_DIR/sports.duckdb``) and read
through ``v12.run.filtered_dev_store`` (development filters inside every read); the LAMP / IFS side stores
come from ``data/v12_{lamp,ifs}.duckdb``. Checks: side-table availability contracts and station / date
scope, the development guard on the assembled store, and G1 on the M3 + v1.1 + v1.2 feature frame. The
model-level G1 (walk-forward predictions, planted leaks) is ``python -m sports.v12.run g1``.
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import pytest

from sports.contracts import leakage
from sports.v12 import guard
from sports.v12.ingest import IFS_STORE, LAMP_STORE

REPO = Path(__file__).resolve().parents[1]
_D = os.environ.get("SPORTS_DATA_DIR")
DB = Path(os.environ.get("SPORTS_DB", Path(_D) / "sports.duckdb" if _D else REPO / "data" / "sports.duckdb"))
V11_STORE = REPO / "data" / "v11_features.duckdb"
CUTOFF = dt.datetime(2026, 6, 19, 23, 0, tzinfo=dt.timezone.utc)

pytestmark = pytest.mark.skipif(not (DB.exists() and LAMP_STORE.exists() and IFS_STORE.exists() and V11_STORE.exists()),
                                reason="sports.duckdb (SPORTS_DB / SPORTS_DATA_DIR) or the v1.1 / v1.2 side stores not built")


@pytest.fixture(scope="module")
def dev():
    from sports.v12.run import dev_store

    con = dev_store(str(DB), log=lambda *_: None)
    yield con
    con.close()


def test_side_tables_follow_their_contracts(dev):
    lamp = dev.execute("""SELECT count(*), count(*) FILTER (WHERE available_at_ts <> cycle_ts + INTERVAL 10 MINUTE),
                                 count(*) FILTER (WHERE minute(cycle_ts) <> 30 OR hour(cycle_ts) < 8),
                                 max(cycle_ts), min(cycle_ts), count(DISTINCT station_id),
                                 count(*) FILTER (WHERE abs(tmp_f) >= 999) FROM lamp_hourly""").fetchone()
    assert lamp[0] > 1_000_000 and lamp[1] == 0 and lamp[2] == 0 and lamp[6] == 0
    assert lamp[3].date() <= guard.DEV_END and lamp[4].date() >= guard.DATA_FIRST and lamp[5] == 5
    ifs = dev.execute("""SELECT count(*), count(*) FILTER (WHERE available_at_ts <> init_ts + CASE WHEN cycle_hour = 0
                                 THEN INTERVAL 525 MINUTE ELSE INTERVAL 465 MINUTE END),
                                 max(target_date), max(init_ts), count(DISTINCT param) FROM ifs_point""").fetchone()
    assert ifs[0] > 40_000 and ifs[1] == 0 and ifs[2] <= guard.DEV_END and ifs[3].date() <= guard.DEV_END and ifs[4] == 3
    for t in ("lamp_hourly", "ifs_point"):
        st = {r[0] for r in dev.execute(f"SELECT DISTINCT station_id FROM {t}").fetchall()}
        assert st == set(guard.DEV_STATIONS)


def test_dev_store_guard(dev):
    from sports.backtest import holdout

    holdout.assert_dev_store(dev)
    mx = dev.execute("SELECT max(climate_date) FROM decision_snapshots").fetchone()[0]
    assert mx <= guard.DEV_END
    ser = {r[0] for r in dev.execute("SELECT DISTINCT series_ticker FROM kalshi_markets").fetchall()}
    assert not ser & {"KXHIGHPHIL", "KXHIGHLAX"} and len(ser) == 5


def test_g1_feature_frame_on_real_store(dev):
    from sports.backtest import m3_run
    from sports.backtest.arena3 import load_features3
    from sports.v11.features import add_v11_features
    from sports.v11.run import arena_config
    from sports.v12.features import add_v12_features
    from sports.v12.run import G1_TABLES

    work = leakage._clone(dev)
    work.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [CUTOFF.replace(tzinfo=None)])

    def fn(c):
        c.execute("SET threads = 8")
        spine, _ = m3_run.make_spine(c, "fixed", dt.date(2026, 5, 20), CUTOFF.date(), CUTOFF)
        f = load_features3(c, arena_config("m3", False), spine)
        f = add_v12_features(c, add_v11_features(c, f, spine), spine)
        return f.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)

    rep = leakage.assert_future_perturbation_invariant(work, fn, CUTOFF, tables=G1_TABLES, trials=2, seed=3)
    assert rep.future_rows["lamp_hourly"] > 0 and rep.future_rows["ifs_point"] > 0
