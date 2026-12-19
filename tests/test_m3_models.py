"""Hurdle-BQN head (MLX, Metal GPU) on synthetic events: censoring at M_t, simplex output, determinism."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from sports.contracts import cli_rounding as cr
from sports.features.store import FEATURE_SETS, MARKET_EVENT_FEATURES
from sports.models.hurdle_bqn import BR_COLS, HurdleBqn, HurdleConfig


def _frame(n_events=240, seed=0):
    rng = np.random.default_rng(seed)
    ev_cols = FEATURE_SETS["m3"]["event"] + MARKET_EVENT_FEATURES
    rows = []
    for e in range(n_events):
        tc = int(rng.integers(150, 300))  # running max in tenths of C
        r = cr.reported_f(tc)
        T = r + max(0.0, rng.normal(1.0, 2.0))  # true high at or above the running max
        lab = int(np.floor(T + 0.5))
        edges = [r - 3, r - 1, r + 1, r + 3, r + 5]  # 2-degree brackets around the running max + two tails
        brackets = [(None, edges[0])] + [(edges[i] + 1, edges[i + 1]) for i in range(4)] + [(edges[-1] + 1, None)]
        evf = {c: rng.normal() for c in ev_cols}
        base = {"event_ticker": f"E{e}", "as_of_ts": pd.Timestamp("2025-06-01 18:00"),
                "climate_date": dt.date(2025, 6, 1) + dt.timedelta(days=e // 10), "running_max_tenth_c": tc,
                "cons_mean_f": r + 1.0, **evf}
        for k, (lo, hi) in enumerate(brackets):
            y = float((lo is None or lab >= lo) and (hi is None or lab <= hi))
            rows.append({**base, "bracket_rank": k + 1, "bracket_lo": lo, "bracket_hi": hi, "p_market": 1 / 6, "y": y,
                         **{c: rng.normal() for c in BR_COLS}})
    f = pd.DataFrame(rows)
    f["bracket_lo"] = f["bracket_lo"].astype("Int64")
    f["bracket_hi"] = f["bracket_hi"].astype("Int64")
    return f


def test_hurdle_bqn_is_censored_at_the_running_max_and_outputs_a_simplex():
    f = _frame()
    cfg = HurdleConfig(max_epochs=3, fallback_epochs=2)
    m = HurdleBqn(cfg).fit(f)
    p, parts = m.predict(f, return_parts=True)
    s = pd.Series(p).groupby([f["event_ticker"]]).sum()
    assert np.allclose(s.to_numpy(), 1.0, atol=1e-5) and np.isfinite(p).all()
    # P(reported high < nws_round(M_t)) is at most the documented sensor-spike epsilon
    r = cr.reported_f(f["running_max_tenth_c"].astype("int64").to_numpy())
    below = f["bracket_hi"].astype("float64").fillna(np.inf).to_numpy() < r
    mass = pd.Series(np.where(below, parts["p_dist"].to_numpy(), 0.0)).groupby(f["event_ticker"]).sum()
    assert (mass <= cfg.eps_below + 1e-6).all() and (mass > 0).any()
    assert ((parts["pi"] >= 0) & (parts["pi"] <= 1)).all()
    # deterministic refit
    p2 = HurdleBqn(cfg).fit(f).predict(f)
    assert np.allclose(p, p2, atol=1e-6)
