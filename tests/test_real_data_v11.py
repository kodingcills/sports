"""Challenger v1.1 real-data checks on the development store (skipped when the stores are not built).

The root store is opened read-only (``SPORTS_DB``, default ``data/sports.duckdb``) and copied into the
in-memory development store; the v1.1 side tables come from ``data/v11_features.duckdb``. Checks: side
table availability contracts, the development guard on the assembled store, and G1 (randomise / delete
every row available after the cutoff in all six point-in-time tables) on the M3 + v1.1 feature frame.
The model-level G1 (every v1.1 configuration's walk-forward predictions) is ``python -m sports.v11.run g1``.
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import pytest

from sports.contracts import leakage
from sports.contracts.schemas import PUBLISH_LAG_SECONDS
from sports.v11 import guard
from sports.v11.ingest import AFD_LAG, V11_STORE

REPO = Path(__file__).resolve().parents[1]
DB = Path(os.environ.get("SPORTS_DB", REPO / "data" / "sports.duckdb"))
UTC = dt.timezone.utc
CUTOFF = dt.datetime(2026, 6, 19, 23, 0, tzinfo=UTC)

pytestmark = pytest.mark.skipif(not (DB.exists() and V11_STORE.exists()),
                                reason="data/sports.duckdb (SPORTS_DB) or data/v11_features.duckdb not built")


@pytest.fixture(scope="module")
def dev():
    from sports.v11.run import dev_store

    con = dev_store(str(DB), log=lambda *_: None)
    yield con
    con.close()


def test_side_tables_follow_their_availability_contracts(dev):
    a = dev.execute("SELECT wfo, count(*), min(issued_utc), max(available_at_ts), "
                    "count(*) FILTER (WHERE available_at_ts <> issued_utc + INTERVAL 15 MINUTE) FROM afd_products "
                    "GROUP BY 1 ORDER BY 1").fetchall()
    assert [r[0] for r in a] == sorted(guard.DEV_WFO.values())
    assert AFD_LAG == dt.timedelta(minutes=15)
    for wfo, n, first, last_av, bad in a:
        assert n > 2500 and bad == 0 and first <= dt.datetime(2024, 12, 18)
        assert last_av <= guard.DEV_DATA_CUTOFF.replace(tzinfo=None)
    q = dev.execute("""SELECT count(*), count(DISTINCT station_id), min(init_ts), max(init_ts),
                              count(*) FILTER (WHERE available_at_ts <> init_ts + to_seconds(?)),
                              count(*) FILTER (WHERE valid_ts <> init_ts + to_hours(fxx)),
                              count(*) FILTER (WHERE hour(valid_ts) <> 6),
                              list(DISTINCT quantile ORDER BY quantile)
                       FROM nwp_point_forecasts WHERE source = 'NBM_QMD'""",
                    [PUBLISH_LAG_SECONDS["NBM_QMD"]]).fetchone()
    n, n_st, first, last, bad_av, bad_valid, bad_hour, qs = q
    assert n > 40_000 and n_st == 5 and bad_av == 0 and bad_valid == 0 and bad_hour == 0
    assert qs == [0.1, 0.25, 0.5, 0.75, 0.9]
    assert first.date() <= dt.date(2024, 12, 19) and last.date() <= guard.DEV_END
    # GRIB packing leaves a few percentile sets out of order by < 0.2 K (54 of 9,150 sets, <= 0.165 K when
    # ingested); qmd_cdf enforces monotonicity, so only rare, tiny inversions are accepted
    n_sets, n_bad, worst = dev.execute("""
        SELECT count(*), count(*) FILTER (WHERE v <> list_sort(v)),
               min(list_min(list_transform(range(1, len(v)), lambda i: v[i + 1] - v[i])))
        FROM (SELECT station_id, init_ts, list(value ORDER BY quantile) v FROM nwp_point_forecasts
              WHERE source = 'NBM_QMD' GROUP BY ALL)""").fetchone()
    assert n_bad / n_sets < 0.01 and worst > -0.2


def test_development_store_holds_only_development_rows(dev):
    g = guard.assert_dev_store(dev)
    assert g["decision_snapshots"] <= "2026-08-20"
    assert dev.execute("SELECT count(*) FROM settlement_labels WHERE climate_date > ?", [guard.DEV_END]).fetchone()[0] == 0
    st = {r[0] for r in dev.execute("SELECT DISTINCT station_id FROM decision_snapshots").fetchall()}
    assert st == set(guard.DEV_STATIONS)


def test_g1_m3_plus_v11_features_on_the_development_store(dev):
    from sports.v11.run import V11_TABLES, build_frame

    work = leakage._clone(dev)
    work.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [CUTOFF.replace(tzinfo=None)])

    def fn(c):
        c.execute("SET threads = 4")
        f, _ = build_frame(c, dt.date(2026, 6, 1), CUTOFF.date(), CUTOFF, log=lambda *_: None)
        return f

    rep = leakage.assert_future_perturbation_invariant(work, fn, CUTOFF, tables=V11_TABLES, trials=2, seed=5)
    for t in V11_TABLES:
        if t != "dsm_reports":
            assert rep.future_rows[t] > 0, t
    f = fn(leakage._clone(work))
    assert f["has_afd"].mean() > 0.99 and f["has_qmd"].mean() > 0.95
    assert f["stn_nbm_bias_30d"].notna().mean() > 0.95
    hf = f["station_id"] != "KNYC"  # KNYC has no 5-min HFMETAR feed, so its 1-h slope needs 3 hourly/special obs
    assert f.loc[hf, "tslope_1h"].notna().mean() > 0.95 and f.loc[hf, "n_obs_1h"].median() >= 10
