"""Properties of the point-mass + continuous-tail bracket integrator.

The probe-3 module (research/spikes/probe-3-m4-math/bracket_math.py) is loaded
by file path and used as the reference for p_already_set = 0.
"""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from sports.contracts import bracket_math as bm
from sports.contracts.metar import parse_metar_temps

ROOT = Path(__file__).resolve().parents[1]
PROBE3 = ROOT / "research/spikes/probe-3-m4-math/bracket_math.py"
PROBE2_EV = ROOT / "research/spikes/probe-2-weather-archive/evidence"

_spec = importlib.util.spec_from_file_location("probe3_bracket_math", PROBE3)
probe3 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = probe3  # dataclasses resolve annotations through sys.modules
_spec.loader.exec_module(probe3)

SETTINGS = settings(
    max_examples=120,
    derandomize=True,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
MC_SETTINGS = settings(SETTINGS, max_examples=25)


# --------------------------------------------------------------------------
# Strategies
# --------------------------------------------------------------------------
@st.composite
def dists(draw):
    loc = draw(st.floats(-20.0, 105.0))
    scale = draw(st.floats(0.3, 15.0))
    skew = draw(st.one_of(st.just(0.0), st.floats(-8.0, 8.0)))
    return bm.PredictiveDist(loc, scale, skew)


@st.composite
def grids(draw, closed: bool = False):
    lo_hi = draw(st.integers(-10, 95))
    n = draw(st.integers(0, 8))
    widths = draw(st.lists(st.sampled_from([1, 2, 3]), min_size=n, max_size=n))
    brackets = [bm.Bracket(None, lo_hi)]
    nxt = lo_hi + 1
    for w in widths:
        brackets.append(bm.Bracket(nxt, nxt + w - 1))
        nxt += w
    brackets.append(bm.Bracket(nxt, None))
    if closed:
        if draw(st.booleans()):
            brackets[0] = bm.Bracket(lo_hi - 1, lo_hi)
        if draw(st.booleans()):
            brackets[-1] = bm.Bracket(nxt, nxt + 1)
    return brackets


@st.composite
def censors(draw):
    if draw(st.booleans()):
        return bm.HARD
    gap = draw(st.sampled_from(["exponential", "uniform", "point"]))
    delta = draw(st.sampled_from([0.0, 0.3, 1.0, 2.5]))
    return bm.Censor("soft", delta, gap)


def running_max(draw, dist):
    """Running max from integer tenths of C, near the distribution."""
    target_f = dist.loc + draw(st.floats(-3.0, 1.5)) * dist.scale
    t = int(round((target_f - 32.0) * 50.0 / 9.0))
    return bm.tenth_c_to_f(t)


def cumulative(p):
    return np.cumsum(p)


# --------------------------------------------------------------------------
# p_already_set = 0 is probe 3, bit for bit
# --------------------------------------------------------------------------
@SETTINGS
@given(st.data())
def test_p_zero_is_bitwise_probe3(data):
    dist = data.draw(dists())
    grid = data.draw(grids(closed=data.draw(st.booleans())))
    m = running_max(data.draw, dist) if data.draw(st.booleans()) else None
    censor = data.draw(censors())
    d3 = probe3.PredictiveDist(dist.loc, dist.scale, dist.skew)
    g3 = [probe3.Bracket(b.lo, b.hi) for b in grid]
    c3 = probe3.Censor(censor.mode, censor.delta, censor.gap)
    want, (wb, wa) = probe3.bracket_probabilities(d3, g3, m, c3, return_outside=True)
    got, (gb, ga) = bm.bracket_probabilities(dist, grid, m, censor, p_already_set=0.0, return_outside=True)
    assert got.tobytes() == want.tobytes()
    assert (gb, ga) == (wb, wa)
    plain = bm.bracket_probabilities(dist, grid, m, censor)
    assert plain.tobytes() == probe3.bracket_probabilities(d3, g3, m, c3).tobytes()
    assert bm.continuous_bracket_probabilities(dist, grid, m, censor).tobytes() == want.tobytes()
    x = data.draw(st.floats(-20.0, 110.0))
    assert bm.conditional_cdf(dist, x, m, censor) == probe3.conditional_cdf(d3, x, m, c3)


def test_probe3_helpers_unchanged():
    for x in (-1.5, -0.5, 0.5, 2.5, 33.08, 0.49999999999999994):
        assert bm.nws_round(x) == probe3.nws_round(x)
        assert bm.nws_round(x, "half_away") == probe3.nws_round(x, "half_away")
    for t in range(-400, 500, 7):
        assert bm.tenth_c_to_f(t) == probe3.tenth_c_to_f(t)
    assert [(b.lo, b.hi) for b in bm.make_grid(49, 60)] == [(b.lo, b.hi) for b in probe3.make_grid(49, 60)]


# --------------------------------------------------------------------------
# Normalisation, range, finiteness
# --------------------------------------------------------------------------
@SETTINGS
@given(st.data())
def test_sums_to_one_each_in_unit_interval(data):
    dist = data.draw(dists())
    grid = data.draw(grids())
    m = running_max(data.draw, dist)
    p = data.draw(st.floats(0.0, 1.0))
    probs = bm.bracket_probabilities(dist, grid, m, data.draw(censors()), p_already_set=p)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert abs(probs.sum() - 1.0) <= 1e-9


@SETTINGS
@given(st.data())
def test_closed_grid_plus_outside_mass_is_one(data):
    dist = data.draw(dists())
    grid = data.draw(grids(closed=True))
    m = running_max(data.draw, dist)
    p = data.draw(st.floats(0.0, 1.0))
    probs, (below, above) = bm.bracket_probabilities(dist, grid, m, p_already_set=p, return_outside=True)
    assert abs(probs.sum() + below + above - 1.0) <= 1e-9
    assert min(below, above) >= 0.0


@pytest.mark.parametrize("sigmas", [-200.0, -40.0, 40.0, 200.0])
@pytest.mark.parametrize("censor", [bm.HARD, bm.Censor("soft", 1.0, "exponential"), bm.Censor("soft", 2.0, "uniform")])
@pytest.mark.parametrize("skew", [0.0, 5.0, -5.0])
@pytest.mark.parametrize("p", [0.0, 0.37, 1.0])
def test_extreme_tails_stay_finite_and_normalised(sigmas, censor, skew, p):
    dist = bm.PredictiveDist(50.0, 2.0, skew)
    grid = bm.make_grid(39, 60)
    m = 50.0 + sigmas * 2.0
    probs = bm.bracket_probabilities(dist, grid, m, censor, p_already_set=p)
    assert np.all(np.isfinite(probs))
    assert abs(probs.sum() - 1.0) <= 1e-9
    assert np.all((probs >= 0.0) & (probs <= 1.0))


# --------------------------------------------------------------------------
# Where the atom goes
# --------------------------------------------------------------------------
@SETTINGS
@given(st.data())
def test_p_one_is_all_mass_on_bracket_containing_rounded_running_max(data):
    dist = data.draw(dists())
    grid = data.draw(grids())
    m = running_max(data.draw, dist)
    tie = data.draw(st.sampled_from(["half_up", "half_away"]))
    probs = bm.bracket_probabilities(dist, grid, m, p_already_set=1.0, tie=tie)
    idx = bm.bracket_index(bm.nws_round(m, tie), grid)
    expect = np.zeros(len(grid))
    expect[idx] = 1.0
    assert probs.tobytes() == expect.tobytes()
    # the reported integer is inside the bracket's continuous interval
    b = grid[idx]
    assert b.lower_edge <= m < b.upper_edge or (tie == "half_away" and m < 0)


@SETTINGS
@given(st.data())
def test_mixture_is_exact_convex_combination(data):
    dist = data.draw(dists())
    grid = data.draw(grids())
    m = running_max(data.draw, dist)
    censor = data.draw(censors())
    p = data.draw(st.floats(0.0, 1.0))
    cont = bm.continuous_bracket_probabilities(dist, grid, m, censor)
    atom = bm.bracket_probabilities(dist, grid, m, censor, p_already_set=1.0)
    mix = bm.bracket_probabilities(dist, grid, m, censor, p_already_set=p)
    np.testing.assert_allclose(mix, p * atom + (1 - p) * cont, rtol=0, atol=1e-15)


def test_atom_outside_closed_grid_goes_to_outside_mass():
    dist = bm.normal(70.0, 3.0)
    grid = [bm.Bracket(60, 61), bm.Bracket(62, 63)]
    probs, (below, above) = bm.bracket_probabilities(dist, grid, 75.2, p_already_set=0.4, return_outside=True)
    assert above >= 0.4 and abs(probs.sum() + below + above - 1.0) <= 1e-12
    probs, (below, above) = bm.bracket_probabilities(
        bm.normal(55.0, 3.0), [bm.Bracket(60, 61), bm.Bracket(62, None)], 50.0, p_already_set=0.25, return_outside=True
    )
    assert below >= 0.25 - 1e-15


def test_half_integer_running_max_atom_follows_half_up():
    # t = 25 tenths C -> exactly 36.5 F; half-up reports 37, the bracket whose
    # continuous interval [36.5, 37.5) contains M.
    m = bm.tenth_c_to_f(25)
    assert m == 36.5
    grid = [bm.Bracket(None, 36), bm.Bracket(37, 38), bm.Bracket(39, None)]
    probs = bm.bracket_probabilities(bm.normal(36.0, 1.0), grid, m, p_already_set=1.0)
    assert list(probs) == [0.0, 1.0, 0.0]


@pytest.mark.parametrize("bad", [-0.01, 1.01, math.nan, math.inf])
def test_rejects_bad_p_already_set(bad):
    with pytest.raises(ValueError):
        bm.bracket_probabilities(bm.normal(50, 2), bm.make_grid(45, 56), 48.0, p_already_set=bad)


def test_atom_requires_running_max():
    with pytest.raises(ValueError, match="needs a running max"):
        bm.bracket_probabilities(bm.normal(50, 2), bm.make_grid(45, 56), None, p_already_set=0.1)
    # p = 0 with no running max is the unconditioned probe-3 law
    assert bm.bracket_probabilities(bm.normal(50, 2), bm.make_grid(45, 56), None).sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Support and stochastic ordering
# --------------------------------------------------------------------------
@SETTINGS
@given(st.data())
def test_zero_mass_below_rounded_running_max(data):
    dist = data.draw(dists())
    grid = data.draw(grids())
    m = running_max(data.draw, dist)
    p = data.draw(st.floats(0.0, 1.0))
    probs = bm.bracket_probabilities(dist, grid, m, data.draw(censors()), p_already_set=p)
    r = bm.nws_round(m)
    for b, q in zip(grid, probs):
        if b.hi is not None and b.hi < r:
            assert q == 0.0


@SETTINGS
@given(st.data())
def test_raising_p_already_set_never_decreases_cumulative_mass(data):
    """Atom at round(M) is the bottom of the continuous support (Y >= M => R >= round(M)),
    so more atom weight makes R stochastically smaller: P(R <= k) is non-decreasing in p."""
    dist = data.draw(dists())
    grid = data.draw(grids())
    m = running_max(data.draw, dist)
    censor = data.draw(censors())
    p1, p2 = sorted(data.draw(st.lists(st.floats(0.0, 1.0), min_size=2, max_size=2)))
    c1 = cumulative(bm.bracket_probabilities(dist, grid, m, censor, p_already_set=p1))
    c2 = cumulative(bm.bracket_probabilities(dist, grid, m, censor, p_already_set=p2))
    assert np.all(c2 >= c1 - 1e-12)


@SETTINGS
@given(st.data())
def test_raising_running_max_never_increases_cumulative_mass(data):
    """At fixed p, both the atom location round(M) and the continuous part move up."""
    dist = data.draw(dists())
    grid = data.draw(grids())
    censor = data.draw(censors())
    p = data.draw(st.floats(0.0, 1.0))
    m1 = running_max(data.draw, dist)
    m2 = m1 + data.draw(st.sampled_from([0.18, 0.9, 1.8, 4.5]))
    c1 = cumulative(bm.bracket_probabilities(dist, grid, m1, censor, p_already_set=p))
    c2 = cumulative(bm.bracket_probabilities(dist, grid, m2, censor, p_already_set=p))
    assert np.all(c2 <= c1 + 1e-9)


# --------------------------------------------------------------------------
# Monte Carlo agreement
# --------------------------------------------------------------------------
@MC_SETTINGS
@given(st.data())
def test_matches_monte_carlo_of_the_generative_story(data):
    """With prob p the high is already set (R = round(M)); else Y ~ f | Y >= M, R = round(Y)."""
    from scipy import stats

    dist = data.draw(dists())
    grid = data.draw(grids())
    m = running_max(data.draw, dist)
    p = data.draw(st.floats(0.0, 1.0))
    frozen = stats.skewnorm(a=dist.skew, loc=dist.loc, scale=dist.scale)
    fm = float(frozen.cdf(m))
    assume(fm < 0.995)  # inverse-CDF sampling of the tail stays accurate
    n = 200_000
    rng = np.random.default_rng(data.draw(st.integers(0, 2**32 - 1)))
    already = rng.random(n) < p
    y = frozen.ppf(fm + (1.0 - fm) * rng.random(n))
    y = np.maximum(y, m)
    r = np.where(already, bm.nws_round(m), bm.nws_round(y))
    freq = np.zeros(len(grid))
    vals, cnt = np.unique(r, return_counts=True)
    for v, c in zip(vals, cnt):
        freq[bm.bracket_index(int(v), grid)] += c
    freq /= n
    probs = bm.bracket_probabilities(dist, grid, m, p_already_set=p)
    sd = np.sqrt(np.maximum(probs * (1 - probs), 1e-12) / n)
    assert np.all(np.abs(freq - probs) <= 5 * sd + 2e-4), (freq, probs)


# --------------------------------------------------------------------------
# 0.1 C T-group precision
# --------------------------------------------------------------------------
@SETTINGS
@given(st.integers(-450, 500), st.data())
def test_atom_bracket_from_tenth_c_matches_exact_rational_rounding(t, data):
    grid = data.draw(grids())
    m = bm.tenth_c_to_f(t)
    exact = Fraction(9 * t + 1600, 50)
    r_exact = math.floor(exact + Fraction(1, 2))  # half-up on the exact value
    assert bm.nws_round(m) == r_exact
    assert bm.running_max_bracket_index(m, grid) == bm.bracket_index(r_exact, grid)


@pytest.mark.parametrize(
    "metar,tg_f,body_f",
    [
        # probe 2, evidence/04_iem_tgroup_vs_body_examples.csv
        ("KMDW 100053Z 19006KT 10SM CLR 06/M01 A2994 RMK AO2 SLP149 T00561011", 42.08, 42.8),
        ("KMIA 100153Z 14004KT 10SM SCT023 26/21 A3005 RMK AO2 SLP175 T02560211 $", 78.08, 78.8),
    ],
)
def test_whole_c_body_moves_the_atom_but_t_group_does_not(metar, tg_f, body_f):
    t = parse_metar_temps(metar)
    m_tg = bm.tenth_c_to_f(t.tgroup_tenth_c)
    m_body = bm.c_to_f(float(t.body_whole_c))
    assert m_tg == pytest.approx(tg_f, abs=1e-12) and m_body == pytest.approx(body_f, abs=1e-12)
    r = bm.nws_round(m_tg)
    grid = [bm.Bracket(None, r), bm.Bracket(r + 1, r + 2), bm.Bracket(r + 3, None)]
    dist = bm.normal(r + 1.0, 2.0)
    p_tg = bm.bracket_probabilities(dist, grid, m_tg, p_already_set=0.6)
    p_body = bm.bracket_probabilities(dist, grid, m_body, p_already_set=0.6)
    assert p_tg[0] >= 0.6 and p_body[0] == 0.0
    assert np.abs(p_tg - p_body).max() > 0.5


def test_t_group_parser_matches_probe2_examples():
    for name in ("04_iem_tgroup_vs_body_examples.csv", "04_iem_6hr_max_group_examples.csv"):
        with open(PROBE2_EV / name, newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows
        for row in rows:
            t = parse_metar_temps(row["metar"])
            assert t.tgroup_tenth_c / 10 == pytest.approx(float(row["tgroup_tmpc"]), abs=1e-9)
            if "body_tmpc" in row:
                assert t.body_whole_c == pytest.approx(float(row["body_tmpc"]))
                assert bm.tenth_c_to_f(t.tgroup_tenth_c) == pytest.approx(float(row["tg_f"]), abs=1e-9)
            if "six_hr_max_tmpc" in row:
                assert t.six_hr_max_tenth_c / 10 == pytest.approx(float(row["six_hr_max_tmpc"]), abs=1e-9)


def test_hfmetar_rows_need_raw_t_group_and_knyc_has_none():
    """Probe 2: HFMETAR tmpf is M on every row; T-group parses; no KNYC HFMETAR."""
    path = PROBE2_EV / "04_iem_asos_metar_hfmetar_recent_2026-12-10..18.csv"
    n_hf = n_tg = n_hourly_tg = 0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            t = parse_metar_temps(row["metar"])
            if t.is_hfmetar:
                n_hf += 1
                assert row["tmpf"] == "M"
                assert row["station"] != "NYC"
                n_tg += t.tgroup_tenth_c is not None
            elif t.tgroup_tenth_c is not None and row["tmpf"] not in ("M", ""):
                n_hourly_tg += 1
                # IEM tmpf follows the T-group within 0.11 F (probe 2: 1027/1027)
                assert abs(float(row["tmpf"]) - bm.tenth_c_to_f(t.tgroup_tenth_c)) <= 0.11
    assert n_hf > 7000 and n_tg / n_hf >= 0.97 and n_hourly_tg > 1000
