"""Release candidate v1.2-a: probability-frame loader guards and the wiring of a step frame into Component A."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from sports.candidate import config as C
from sports.candidate import frames
from sports.candidate.sizing import KellySizer
from sports.v2 import backtest as bt
from sports.v2 import guard as g2
from sports.v2.config import V2Config


def _frame(series="KXHIGHNY", station="KNYC", date=dt.date(2026, 7, 1)) -> pd.DataFrame:
    rows = []
    ts = pd.Timestamp(f"{date} 14:00")
    for j in range(6):
        rows.append({"snapshot_id": f"{series}-X@{j}", "market_ticker": f"{series}-26JUL01-B{80 + j}.5",
                     "event_ticker": f"{series}-26JUL01", "station_id": station, "climate_date": date, "as_of_ts": ts,
                     "local_hour": 10, "bracket_order": float(j), "yes_bid": 0.10, "yes_ask": 0.14,
                     "p_market": 1 / 6, "two_sided": True, "quote_fresh": True, "y": float(j == 2),
                     **{c: 1 / 6 for c in frames.PROB_COLS}})
    return pd.DataFrame(rows)


def test_step_loader_replaces_only_probabilities(tmp_path):
    base = _frame()
    step = base.copy()
    step["p_hybrid_stack"] = np.array([0.05, 0.1, 0.5, 0.2, 0.1, 0.05])
    step.sample(frac=1.0, random_state=0).to_parquet(tmp_path / "x_step.parquet")
    out = frames.load_step("x_step", base, tmp_path)
    assert np.allclose(out["p_hybrid_stack"].to_numpy(), step["p_hybrid_stack"].to_numpy())
    assert out["snapshot_id"].tolist() == base["snapshot_id"].tolist()


def test_step_loader_refuses_changed_market_columns(tmp_path):
    base = _frame()
    step = base.copy()
    step.loc[3, "yes_ask"] = 0.15
    step.to_parquet(tmp_path / "x_step.parquet")
    with pytest.raises(g2.DevGuardViolation):
        frames.load_step("x_step", base, tmp_path)


@pytest.mark.parametrize("series,station", [("KXHIGHPHIL", "KPHL"), ("KXHIGHLAX", "KLAX")])
def test_step_loader_refuses_untouched_cities(tmp_path, series, station):
    base = _frame()
    _frame(series, station).to_parquet(tmp_path / "x_step.parquet")
    with pytest.raises(Exception):
        frames.load_step("x_step", base, tmp_path)


def test_step_loader_refuses_post_dev_dates_and_holdout_paths(tmp_path):
    base = _frame()
    _frame(date=dt.date(2026, 8, 21)).to_parquet(tmp_path / "x_step.parquet")
    with pytest.raises(Exception):
        frames.load_step("x_step", base, tmp_path)
    _frame().to_parquet(tmp_path / "m3_holdout_step.parquet")
    with pytest.raises(g2.DevGuardViolation):
        frames.load_step("m3_holdout_step", base, tmp_path)


def test_step_loader_checks_registered_hash(tmp_path):
    base = _frame()
    base.to_parquet(tmp_path / "s4_agn.parquet")  # registered name, wrong bytes
    with pytest.raises(g2.DevGuardViolation, match="sha256"):
        frames.load_step("s4_agn", base, tmp_path)


def test_component_a_on_a_step_frame_with_and_without_kelly():
    f = _frame()
    f["p_hybrid_stack"] = [0.02, 0.05, 0.6, 0.2, 0.1, 0.03]
    ex = pd.DataFrame({"lo": [0.05] * 6, "hi": [0.2] * 6, "bid_end": [0.1] * 6, "ask_end": [0.14] * 6},
                      index=f["snapshot_id"].to_numpy())
    unit = bt.simulate(f, ex, ex, "A", V2Config())
    assert len(unit) and (unit["contracts"] == 1).all()
    k = bt.simulate(f, ex, ex, "A", V2Config(), sizer=KellySizer(C.FixedKelly.from_m4()))
    assert (k["contracts"] >= 1).all() and k["contracts"].max() <= 3
    assert bt.event_worst_case(k).max() <= C.EVENT_CAP_DOLLARS
    m3 = bt.simulate(f, ex, ex, "", V2Config(), sizer=KellySizer(C.FixedKelly.from_m4()))  # sizer ignored without A
    assert (m3["contracts"] == 1).all()


def test_rows_and_trials_are_preregistered():
    names = [r[0] for r in C.ROWS]
    assert set(C.NEW_ROWS) == {"s4_A", "s4_A_kelly"} and set(C.NEW_ROWS) <= set(names)
    assert set(C.BASELINES) <= set(names) and C.TRIALS_BEFORE == 1367
    assert all(r[1] in ("m3", "s4_agn", "s3_lamp_ifs", "d1_m3_agn") for r in C.ROWS)
