"""EMOS fitting/prediction, embargo enforcement, Bar 1 metrics and Bar 2 P&L arithmetic."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from sports.backtest import scorecard
from sports.backtest.engine import EmbargoViolation, FoldSpec, MarketConfig, assert_embargo, market_baseline
from sports.contracts import fees
from sports.contracts.bracket_math import HARD, Bracket, bracket_probabilities, normal, nws_round
from sports.models import emos


# --------------------------------------------------------------------------
# EMOS
# --------------------------------------------------------------------------
def _synthetic(n_days=60, seed=0, b_true=(1.0, 0.5)):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for d in range(n_days):
        for city in ("KNYC", "KMDW", "KDEN"):
            truth = 55 + 15 * np.sin(d / 9) + rng.normal(0, 1)
            nbm_sd = rng.uniform(1.0, 4.0)
            y = truth + rng.normal(0, nbm_sd)  # spread is informative
            nbm = truth + rng.normal(0, 0.3) + (2.0 if city == "KDEN" else 0.0)  # city bias
            hrrr = truth + rng.normal(0, 1.5)
            for hours in (12.0, 8.0, 4.0, 1.0):
                frac_done = 1 - hours / 13
                m = y - abs(rng.normal(0, 1)) * (1 - frac_done) * 4 if frac_done > 0.2 else np.nan
                if not np.isnan(m) and m > y:
                    m = y
                rows.append({"station_id": city, "nbm_tmax_f": nbm, "hrrr_day_max_f": hrrr, "nbm_sd_f": nbm_sd,
                             "running_max_f": m, "hrrr_rem_max_f": hrrr if hours > 2 else np.nan,
                             "hours_to_1800_lst": hours})
                labels.append(float(nws_round(y)))
    return pd.DataFrame(rows), np.array(labels)


def test_log_interval_matches_direct_difference():
    lo = np.array([-3.0, -0.5, 0.2, 5.0, 9.0, -40.0])
    hi = np.array([-1.0, 0.5, 1.3, 6.0, 9.5, -39.0])
    got = np.exp(emos._log_interval(lo, hi))
    want = np.where(lo > 0, norm.sf(lo) - norm.sf(hi), norm.cdf(hi) - norm.cdf(lo))  # tail-safe reference
    np.testing.assert_allclose(got[:5], want[:5], rtol=1e-9)
    deep = emos._log_interval(lo, hi)[5]  # both CDFs are ~1e-300; the log form stays finite and ordered
    assert np.isfinite(deep) and deep < -700 and deep > emos._log_interval(np.array([-41.0]), np.array([-40.0]))[0]


def test_mixture_likelihood_equals_bracket_math_probability():
    # unit-width grid: P(R = L) from the fitted-likelihood code == bracket_probabilities
    grid = [Bracket(None, 40)] + [Bracket(k, k) for k in range(41, 70)] + [Bracket(70, None)]
    for mu, sig, p, M, L in [(55.0, 3.0, 0.3, 53.4, 53), (55.0, 3.0, 0.3, 53.4, 57), (60.2, 1.1, 0.0, np.nan, 61),
                             (48.0, 2.0, 0.8, 52.04, 52), (48.0, 2.0, 0.8, 52.04, 54)]:
        rm = None if np.isnan(M) else M
        probs = bracket_probabilities(normal(mu, sig), grid, rm, HARD, p_already_set=p if rm is not None else 0.0)
        idx = next(i for i, b in enumerate(grid) if (b.lo is None or L >= b.lo) and (b.hi is None or L <= b.hi))
        ll = emos._row_log_lik(np.array([mu]), np.array([sig]), np.array([p]), np.array([float(L)]), np.array([M]))
        assert np.exp(ll[0]) == pytest.approx(probs[idx], rel=1e-7, abs=1e-12)


def test_emos_fit_learns_bias_spread_and_already_set():
    x, y = _synthetic()
    m = emos.fit_emos(x, y, emos.EmosConfig(ridge_city=0.5))
    assert m.converged and m.n_train == len(x)
    pp = m.predict_params(x)
    early = x["running_max_f"].isna().to_numpy()  # no running max yet: mu is the plain daily-max forecast
    resid = y - pp["mu_f"].to_numpy()
    assert abs(resid[early].mean()) < 0.4
    den = early & (x["station_id"] == "KDEN").to_numpy()
    assert abs(resid[den].mean()) < 0.6  # the +2 F KDEN bias is absorbed by its intercept
    hi_sd = early & (x["nbm_sd_f"] > 3.0).to_numpy()
    lo_sd = early & (x["nbm_sd_f"] < 2.0).to_numpy()
    assert pp["sigma_f"][hi_sd].mean() > pp["sigma_f"][lo_sd].mean()  # heteroscedastic
    # the fitted mixture beats a climatological normal on the integer labels
    ll_fit = emos._row_log_lik(pp["mu_f"].to_numpy(), pp["sigma_f"].to_numpy(), pp["p_already_set"].to_numpy(),
                               y, x["running_max_f"].to_numpy()).mean()
    ll_clim = emos._row_log_lik(np.full(len(y), y.mean()), np.full(len(y), y.std()), np.zeros(len(y)),
                                y, x["running_max_f"].to_numpy()).mean()
    assert ll_fit > ll_clim + 0.5
    late = (x["hours_to_1800_lst"] == 1.0).to_numpy() & x["running_max_f"].notna().to_numpy()
    mid = (x["hours_to_1800_lst"] == 8.0).to_numpy() & x["running_max_f"].notna().to_numpy()
    assert pp["p_already_set"][late].mean() > pp["p_already_set"][mid].mean()
    assert ((pp["p_already_set"] >= 0) & (pp["p_already_set"] <= 1)).all()


def test_emos_refuses_tiny_training_sets_and_is_deterministic():
    x, y = _synthetic(n_days=5)
    with pytest.raises(ValueError, match="training rows"):
        emos.fit_emos(x.iloc[:50], y[:50])
    a = emos.fit_emos(x, y, emos.EmosConfig(min_train_rows=10))
    b = emos.fit_emos(x, y, emos.EmosConfig(min_train_rows=10))
    assert np.array_equal(a.theta, b.theta)


def test_event_probabilities_on_a_kalshi_grid():
    lo = [None, 44, 46, 48, 50, 52]
    hi = [43, 45, 47, 49, 51, None]
    perm = [3, 0, 5, 1, 4, 2]  # arbitrary market order
    p = emos.bracket_probs_for_event(47.2, 2.0, 0.25, 46.04, [lo[i] for i in perm], [hi[i] for i in perm])
    assert p.sum() == pytest.approx(1.0, abs=1e-9)
    by = dict(zip([lo[i] for i in perm], p))
    assert by[None] == 0.0 and by[44] == 0.0  # below the running max (hard)
    assert by[46] > 0.25  # atom on nws_round(46.04) = 46
    with pytest.raises(ValueError):
        emos.bracket_probs_for_event(47.2, 2.0, 0.0, None, [None, 44, 48], [43, 45, None])  # gap 46-47


# --------------------------------------------------------------------------
# Walk-forward embargo
# --------------------------------------------------------------------------
def test_embargo_boundary():
    E = dt.date(2026, 11, 10)
    assert_embargo(pd.Series([dt.date(2026, 11, 8), dt.date(2026, 10, 1)]), E, 1)
    with pytest.raises(EmbargoViolation):
        assert_embargo(pd.Series([dt.date(2026, 11, 9)]), E, 1)
    with pytest.raises(EmbargoViolation):
        assert_embargo(pd.Series([dt.date(2026, 11, 10)]), E, 1)
    assert_embargo(pd.Series([], dtype=object), E, 1)
    fs = FoldSpec()
    assert fs.eval_dates()[0] == dt.date(2026, 10, 20) and fs.eval_dates()[-1] == dt.date(2026, 12, 18)
    assert len(fs.eval_dates()) == 60
    assert (fs.eval_start - fs.warmup_start).days == 30


# --------------------------------------------------------------------------
# Market microprice
# --------------------------------------------------------------------------
def test_market_microprice_normalises_and_handles_empty_sides():
    t = pd.Timestamp("2026-11-15 15:00")
    f = pd.DataFrame({
        "snapshot_id": list("abcdefg"), "event_ticker": ["E1"] * 4 + ["E2"] * 3, "as_of_ts": [t] * 7,
        "yes_bid": [0.40, 0.30, 0.00, 0.95, 0.5, 0.0, 0.2], "yes_ask": [0.42, 0.33, 0.02, 1.00, 0.52, 1.0, 0.22],
        "quote_age_min": [0, 0, 60, 0, 0, 0, 0],
    })
    out = market_baseline(f, MarketConfig(max_quote_age_min=180))
    e1 = out[out.event_ticker == "E1"]
    raw = np.array([0.41, 0.315, 0.01, 0.975])
    np.testing.assert_allclose(e1["p_market"], raw / raw.sum())
    assert e1["event_n_one_sided"].iloc[0] == 2
    assert out[out.event_ticker == "E2"]["p_market"].isna().all()  # a bracket with no quote at all
    stale = market_baseline(f.assign(quote_age_min=[0, 0, 600, 0, 0, 0, 0]), MarketConfig(max_quote_age_min=180))
    assert stale[stale.event_ticker == "E1"]["p_market"].isna().all()


# --------------------------------------------------------------------------
# Bar 1 metrics
# --------------------------------------------------------------------------
def test_event_scores_by_hand():
    p = np.array([0.1, 0.2, 0.6, 0.1])
    y = np.array([0, 0, 1, 0])
    s = scorecard.event_scores(p, y)
    assert s["brier"] == pytest.approx(0.01 + 0.04 + 0.16 + 0.01)
    assert s["log_loss"] == pytest.approx(-np.log(0.6))
    # cumulative F = .1 .3 .9 ; O = 0 0 1
    assert s["crps"] == pytest.approx(0.01 + 0.09 + 0.01)
    assert scorecard.event_scores(np.array([0.0, 1.0]), np.array([1, 0]))["log_loss"] == pytest.approx(-np.log(1e-4))
    with pytest.raises(ValueError):
        scorecard.event_scores(p, np.array([0, 1, 1, 0]))


def test_debiased_ece_is_near_zero_when_calibrated_and_large_when_not():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 200_000)
    y = (rng.uniform(0, 1, p.size) < p).astype(float)
    good = scorecard.debiased_ece(p, y)
    assert abs(good["ece_debiased"]) < 0.01 and good["ece_l1"] < 0.02
    bad = scorecard.debiased_ece(np.clip(p + 0.15, 0, 1), y)
    assert bad["ece_debiased"] > 0.1
    # the debiasing term removes the sampling noise of a small calibrated sample
    small = scorecard.debiased_ece(p[:300], y[:300])
    assert abs(small["ece_debiased"]) < small["ece_l1"] + 1e-12


def _frame(n_dates=6):
    rows = []
    rng = np.random.default_rng(1)
    for d in range(n_dates):
        day = dt.date(2026, 11, 1) + dt.timedelta(days=d)
        for h in (6, 17):
            win = rng.integers(0, 3)
            pm = rng.dirichlet([2, 2, 2])
            pe = 0.5 * pm + 0.5 * np.eye(3)[win]
            for k in range(3):
                rows.append({"snapshot_id": f"{day}{h}{k}", "event_ticker": f"E{day}", "as_of_ts": h,
                             "climate_date": day, "local_hour": h, "station_id": "KNYC", "bracket_order": k,
                             "y": int(k == win), "pm": pm[k], "pe": pe[k]})
    return pd.DataFrame(rows)


def test_bar1_bootstrap_is_date_clustered_and_seeded():
    f = _frame()
    a = scorecard.bar1(f, {"m": "pm", "e": "pe"}, baseline="m", B=300, seed=5)
    b = scorecard.bar1(f, {"m": "pm", "e": "pe"}, baseline="m", B=300, seed=5)
    assert a == b
    d = a["bootstrap"]["diffs"]["e-m"]["brier"]
    assert d["diff"] < 0 and d["ci95"][0] <= d["diff"] <= d["ci95"][1]
    assert a["overall"]["n_event_snapshots"] == 12 and a["overall"]["n_dates"] == 6
    assert set(a["by_local_hour"]) == {"6", "17"}


# --------------------------------------------------------------------------
# Bar 2 arithmetic
# --------------------------------------------------------------------------
def test_bar2_trade_rule_and_fee_units():
    f = pd.DataFrame([
        # p=0.60 vs ask 0.50 -> YES edge 0.10; wins
        {"snapshot_id": "a", "climate_date": "2026-11-01", "p": 0.60, "yes_bid_str": "0.4800", "yes_ask_str": "0.5000",
         "quote_fresh": True, "y": 1, "local_hour": 10, "station_id": "KNYC"},
        # p=0.20 vs bid 0.30 -> NO edge 0.10 at 0.70; YES resolves -> NO loses
        {"snapshot_id": "b", "climate_date": "2026-11-01", "p": 0.20, "yes_bid_str": "0.3000", "yes_ask_str": "0.3300",
         "quote_fresh": True, "y": 1, "local_hour": 10, "station_id": "KNYC"},
        # edge 0.03 only
        {"snapshot_id": "c", "climate_date": "2026-11-02", "p": 0.36, "yes_bid_str": "0.3000", "yes_ask_str": "0.3300",
         "quote_fresh": True, "y": 0, "local_hour": 14, "station_id": "KMDW"},
        # stale quote: never traded
        {"snapshot_id": "d", "climate_date": "2026-11-02", "p": 0.90, "yes_bid_str": "0.1000", "yes_ask_str": "0.1100",
         "quote_fresh": False, "y": 1, "local_hour": 14, "station_id": "KMDW"},
    ])
    tr = scorecard.simulate_trades(f, "p", 0.05)
    assert list(tr["side"]) == ["yes", "no"]
    assert list(tr["fee"]) == [fees.taker_fee(Decimal("0.50"), 1), fees.taker_fee(Decimal("0.70"), 1)]
    assert list(tr["fee"]) == [Decimal("0.02"), Decimal("0.02")]  # whole cent default
    assert tr["net"].sum() == (Decimal(1) - Decimal("0.50") - Decimal("0.02")) + (-Decimal("0.70") - Decimal("0.02"))
    trc = scorecard.simulate_trades(f, "p", 0.05, unit=fees.CENTICENT)
    assert list(trc["fee"]) == [Decimal("0.0175"), Decimal("0.0147")]
    assert len(scorecard.simulate_trades(f, "p", 0.02)) == 3
    res = scorecard.bar2(f, "p", (0.02, 0.05), B=200)
    w = res["0.05"]["whole_cent"]
    assert w["n_trades"] == 2 and w["n_yes"] == 1 and w["win_rate"] == 0.5
    assert Decimal(w["gross_pnl"]) == Decimal("-0.20") and Decimal(w["fees"]) == Decimal("0.04")
    assert Decimal(w["net_pnl"]) == Decimal("-0.24") and w["roi"] == pytest.approx(-0.24 / 1.20)
    assert Decimal(res["0.05"]["centicent"]["fees"]) == Decimal("0.0322")
