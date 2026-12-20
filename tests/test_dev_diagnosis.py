"""Development-only guards and statistics of the Milestone-3 diagnosis (synthetic data)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from sports.analysis import dev_stats as S
from sports.analysis.m3_dev_diagnosis import (DEV_END, assert_dev_dates, assert_dev_timestamps,
                                              assert_not_holdout_path)
from sports.backtest import holdout


def test_dev_date_guard_accepts_dev_and_reports_span():
    df = pd.DataFrame({"climate_date": [dt.date(2025, 5, 16), DEV_END]})
    assert assert_dev_dates(df) == (dt.date(2025, 5, 16), dt.date(2026, 8, 20))


@pytest.mark.parametrize("bad", [dt.date(2026, 8, 21), dt.date(2026, 12, 18), dt.date(2027, 1, 1)])
def test_dev_date_guard_refuses_any_later_date(bad):
    df = pd.DataFrame({"climate_date": [dt.date(2025, 6, 1), bad]})
    with pytest.raises(holdout.HoldoutViolation):
        assert_dev_dates(df)


def test_dev_date_guard_refuses_empty():
    with pytest.raises(holdout.HoldoutViolation):
        assert_dev_dates(pd.DataFrame({"climate_date": pd.Series([], dtype="object")}))


def test_timestamp_guard_cutoff():
    ok = pd.DataFrame({"ts": pd.to_datetime(["2026-08-01 10:00", "2026-08-21 04:00"])})
    assert assert_dev_timestamps(ok, "ts")[1] == pd.Timestamp("2026-08-21 04:00")
    bad = pd.DataFrame({"ts": pd.to_datetime(["2026-08-21 04:01"])})
    with pytest.raises(holdout.HoldoutViolation):
        assert_dev_timestamps(bad, "ts")


@pytest.mark.parametrize("name", ["data/m3_holdout.json", "data/holdout_ledger.json", "data/x_HOLDOUT_preds.parquet"])
def test_holdout_paths_refused(name):
    with pytest.raises(holdout.HoldoutViolation):
        assert_not_holdout_path(name)
    assert assert_not_holdout_path("data/m3_dev.json").name == "m3_dev.json"


def test_date_bootstrap_mean_and_total():
    dates = np.repeat(np.array([f"2026-01-{d:02d}" for d in range(1, 21)]), 5)
    v = np.ones(len(dates))
    b = S.DateBoot(dates, B=200, seed=1)
    m = b.mean(v, dates)
    assert m["est"] == pytest.approx(1.0) and m["lo"] == pytest.approx(1.0) and m["n_dates"] == 20
    t = b.total(v, dates)
    assert t["est"] == pytest.approx(100.0) and t["lo"] <= 100.0 <= t["hi"]


def test_buckets_and_zones():
    x = np.array([0.01, 0.07, 0.2, 0.4, 0.6, 0.8, 0.95])
    assert list(S.price_bucket(x)) == S.PRICE_ORDER
    assert list(S.zone(np.array([0.05, 0.95, 0.15, 0.85, 0.5]))) == [
        "tails <10c / >90c", "tails <10c / >90c", "shoulders 10-20c / 80-90c", "shoulders 10-20c / 80-90c",
        "middle 20-80c"]
    assert list(S.edge_bucket(np.array([0.01, 0.02, 0.05, 0.08, 0.2]))) == ["<0.02"] + S.EDGE_ORDER


def test_logistic_fit_recovers_calibrated_slope():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.98, 20000)
    y = (rng.random(len(p)) < p).astype(float)
    beta = S.logistic_fit(np.column_stack([np.ones(len(p)), S.logit(p)]), y)
    assert beta[1] == pytest.approx(1.0, abs=0.06) and beta[0] == pytest.approx(0.0, abs=0.06)
