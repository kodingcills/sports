"""Property-based and example tests for bracket_math.

Run from the repo root:  uv run pytest
Hypothesis profile "ci" (default) is derandomised and reproducible;
set HYPOTHESIS_PROFILE=explore for a random, larger search.
"""

from __future__ import annotations

import math
import os
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from scipy import integrate, stats

from bracket_math import (
    HARD,
    Bracket,
    Censor,
    PredictiveDist,
    bracket_index,
    bracket_probabilities,
    c_to_f,
    conditional_cdf,
    make_grid,
    normal,
    nws_round,
    skew_normal,
    skew_normal_from_moments,
    tenth_c_to_f,
    validate_grid,
)

_COMMON = dict(
    deadline=None,
    database=None,  # no .hypothesis/ directory in the repo
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much, HealthCheck.data_too_large],
)
settings.register_profile("ci", max_examples=120, derandomize=True, print_blob=True, **_COMMON)
settings.register_profile("explore", max_examples=600, derandomize=False, print_blob=True, **_COMMON)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))

MC_SETTINGS = settings(max_examples=40)  # each example draws 300k samples

# --------------------------------------------------------------------------
# Strategies
# --------------------------------------------------------------------------
GAPS = ("exponential", "uniform", "point")


@st.composite
def dists(draw, family: str):
    mu = draw(st.floats(-30.0, 110.0))
    sigma = draw(st.floats(0.05, 25.0))
    if family == "normal":
        return normal(mu, sigma)
    alpha = draw(st.one_of(st.floats(-30.0, 30.0), st.sampled_from([-30.0, -3.0, 0.5, 3.0, 30.0])))
    return skew_normal(mu, sigma, alpha)


@st.composite
def grids(draw, closed: bool = False, around: float | None = None):
    centre = 55.0 if around is None else around
    hi0 = int(round(centre)) + draw(st.integers(-25, 8))
    n = draw(st.integers(0, 12))
    widths = draw(st.lists(st.sampled_from([1, 2, 3, 5]), min_size=n, max_size=n))
    brackets: list[Bracket] = []
    nxt = hi0 + 1
    for w in widths:
        brackets.append(Bracket(nxt, nxt + w - 1))
        nxt += w
    last_lo = nxt
    lo_open = True if not closed else draw(st.booleans())
    hi_open = True if not closed else draw(st.booleans())
    if lo_open:
        brackets.insert(0, Bracket(None, hi0))
    else:
        brackets.insert(0, Bracket(hi0 - 1, hi0))
    brackets.append(Bracket(last_lo, None) if hi_open else Bracket(last_lo, last_lo + 1))
    validate_grid(brackets)
    return brackets


@st.composite
def censors(draw, hard_only: bool = False, max_delta: float = 10.0):
    if hard_only:
        return HARD
    mode = draw(st.sampled_from(["hard", "soft", "soft"]))
    if mode == "hard":
        return HARD
    delta = draw(st.one_of(st.just(0.0), st.floats(1e-6, max_delta), st.floats(0.0, max_delta)))
    return Censor("soft", delta, draw(st.sampled_from(GAPS)))


def running_max(draw, dist: PredictiveDist, lo_z: float = -14.0, hi_z: float = 45.0):
    """M as loc + z*scale: from far below the support to far into the tail."""
    if draw(st.integers(0, 9)) == 0:
        return None
    z = draw(st.one_of(st.floats(lo_z, hi_z), st.floats(10.0, hi_z), st.floats(-3.0, 4.0)))
    return dist.loc + z * dist.scale


@st.composite
def scenarios(draw, family: str, closed: bool = False, hard_only: bool = False, max_delta: float = 10.0):
    d = draw(dists(family))
    g = draw(grids(closed=closed, around=d.loc))
    m = running_max(draw, d)
    c = draw(censors(hard_only=hard_only, max_delta=max_delta))
    return d, g, m, c


FAMILIES = pytest.mark.parametrize("family", ["normal", "skewnormal"])


# --------------------------------------------------------------------------
# Rounding, units, grids
# --------------------------------------------------------------------------
def test_nws_round_tie_conventions_including_negatives():
    just_below = float(np.nextafter(0.5, 0.0))  # 0.49999999999999994: floor(x + 0.5) would give 1
    xs = np.array([-2.5, -1.5, -0.5, -just_below, 0.0, just_below, 0.5, 1.5, 2.5, 72.5])
    up = nws_round(xs, "half_up").tolist()
    away = nws_round(xs, "half_away").tolist()
    assert up == [-2, -1, 0, 0, 0, 0, 1, 2, 3, 73]
    assert away == [-3, -2, -1, 0, 0, 0, 1, 2, 3, 73]
    assert nws_round(0.5) == 1 and isinstance(nws_round(0.5), int)
    with pytest.raises(ValueError):
        nws_round(1.0, "banker")  # type: ignore[arg-type]


@given(st.floats(-1e6, 1e6, allow_nan=False))
def test_nws_round_matches_exact_rational_arithmetic(x):
    fr = Fraction(x)
    assert nws_round(x, "half_up") == math.floor(fr + Fraction(1, 2))
    away = math.floor(abs(fr) + Fraction(1, 2))
    assert nws_round(x, "half_away") == (away if fr >= 0 else -away)


def test_tenth_c_to_f_is_exact_and_not_whole_c_quantised():
    assert tenth_c_to_f(0) == 32.0
    assert tenth_c_to_f(100) == 50.0
    assert tenth_c_to_f(-400) == -40.0
    assert tenth_c_to_f(225) == 72.5  # 22.5 C is an exact half-integer F tie
    assert tenth_c_to_f(222) == pytest.approx(71.96, abs=1e-12)
    assert c_to_f(22.2) == pytest.approx(71.96, abs=1e-12)
    arr = tenth_c_to_f(np.array([0, 222, -400]))
    assert arr.tolist() == [32.0, pytest.approx(71.96), -40.0]
    with pytest.raises(TypeError):
        tenth_c_to_f(np.array([22.2]))


@given(st.integers(-600, 600))
def test_tenth_c_to_f_matches_rational(t):
    assert tenth_c_to_f(t) == float(Fraction(t, 10) * Fraction(9, 5) + 32)


def test_whole_c_metar_body_differs_from_tenth_c_and_moves_probabilities():
    tenths = np.arange(-300, 501)
    precise = tenth_c_to_f(tenths)
    whole_c = nws_round(tenths / 10.0, "half_away")  # METAR body reports whole C
    quantised = c_to_f(whole_c.astype(float))
    err = np.abs(precise - quantised)
    assert err.max() == pytest.approx(0.9, abs=1e-9)  # 0.5 C * 1.8
    # a large share of values land in a different integer F (and so a different bracket edge side)
    assert np.mean(nws_round(precise) != nws_round(quantised)) > 0.2

    # concrete case: 21.4 C body reads 21 C. 70.52 F vs 69.8 F.
    m_precise, m_whole = tenth_c_to_f(214), c_to_f(21.0)
    assert m_precise == pytest.approx(70.52) and m_whole == pytest.approx(69.8)
    d, g = normal(72.0, 2.5), make_grid(65, 76, width=2)
    p_precise = bracket_probabilities(d, g, m_precise)
    p_whole = bracket_probabilities(d, g, m_whole)
    assert np.abs(p_precise - p_whole).max() > 0.02


def test_make_grid_and_validation():
    g = make_grid(49, 60)
    assert [b.label() for b in g] == ["<=49", "50-51", "52-53", "54-55", "56-57", "58-59", ">=60"]
    assert g[0].upper_edge == 49.5 and g[1].lower_edge == 49.5 and g[-1].lower_edge == 59.5
    assert g[0].lower_edge == -math.inf and g[-1].upper_edge == math.inf
    assert bracket_index(49, g) == 0 and bracket_index(50, g) == 1 and bracket_index(75, g) == 6
    assert bracket_index(3, [Bracket(5, 6)]) is None
    with pytest.raises(ValueError):
        make_grid(49, 60, width=3)
    with pytest.raises(ValueError):
        validate_grid([Bracket(None, 49), Bracket(51, 52)])  # gap
    with pytest.raises(ValueError):
        validate_grid([Bracket(10, 12), Bracket(None, 9)])  # open lower tail not first
    with pytest.raises(ValueError):
        validate_grid([Bracket(10, None), Bracket(11, 12)])  # open upper tail not last
    with pytest.raises(ValueError):
        Bracket(5, 4)
    with pytest.raises(ValueError):
        Censor("hard", 1.0)
    with pytest.raises(ValueError):
        PredictiveDist(0.0, -1.0)


def test_unconditioned_probabilities_match_scipy_cdf_at_half_integers():
    d, g = normal(54.3, 3.1), make_grid(49, 60)
    p = bracket_probabilities(d, g)
    edges = [-np.inf] + [b.upper_edge for b in g[:-1]] + [np.inf]
    ref = np.diff(stats.norm(54.3, 3.1).cdf(edges))
    assert np.allclose(p, ref, atol=1e-12)


def test_negative_temperatures_and_tie_conventions_agree_in_distribution():
    d = normal(-3.2, 4.0)
    g = make_grid(-9, 2, width=2)  # <=-9, -8..-7, ..., 0..1, >=2
    p = bracket_probabilities(d, g)
    ref = np.diff(stats.norm(-3.2, 4.0).cdf([-np.inf] + [b.upper_edge for b in g[:-1]] + [np.inf]))
    assert np.allclose(p, ref, atol=1e-12)
    rng = np.random.default_rng(7)
    y = d.scipy_frozen().rvs(size=400_000, random_state=rng)
    for tie in ("half_up", "half_away"):
        r = nws_round(y, tie)
        counts = np.zeros(len(g))
        for i, b in enumerate(g):
            lo = -np.inf if b.lo is None else b.lo
            hi = np.inf if b.hi is None else b.hi
            counts[i] = np.sum((r >= lo) & (r <= hi))
        phat = counts / len(y)
        assert np.abs(phat - p).max() < 5 * math.sqrt(0.25 / len(y))


# --------------------------------------------------------------------------
# Hard/soft relationship and special cases
# --------------------------------------------------------------------------
@FAMILIES
@given(data=st.data())
def test_soft_with_zero_delta_is_exactly_hard(family, data):
    d, g, m, _ = data.draw(scenarios(family))
    gap = data.draw(st.sampled_from(GAPS))
    hard = bracket_probabilities(d, g, m, HARD)
    soft0 = bracket_probabilities(d, g, m, Censor("soft", 0.0, gap))
    assert np.array_equal(hard, soft0)


@FAMILIES
@given(data=st.data())
def test_soft_with_vanishing_delta_converges_to_hard(family, data):
    d = data.draw(dists(family))
    g = data.draw(grids(around=d.loc))
    m = d.loc + data.draw(st.floats(-3.0, 6.0)) * d.scale
    gap = data.draw(st.sampled_from(["exponential", "uniform"]))
    hard = bracket_probabilities(d, g, m, HARD)
    soft = bracket_probabilities(d, g, m, Censor("soft", 1e-7 * d.scale, gap))
    assert np.abs(hard - soft).max() < 1e-4


@FAMILIES
@given(data=st.data())
def test_point_gap_is_hard_truncation_at_shifted_max(family, data):
    d, g, m, _ = data.draw(scenarios(family))
    assume(m is not None)
    delta = data.draw(st.floats(0.0, 6.0))
    soft = bracket_probabilities(d, g, m, Censor("soft", delta, "point"))
    shifted = bracket_probabilities(d, g, m + delta, HARD)
    assert np.allclose(soft, shifted, atol=1e-12, rtol=0)


# --------------------------------------------------------------------------
# Core invariants (hard and soft, Normal and Skew-Normal)
# --------------------------------------------------------------------------
@FAMILIES
@given(data=st.data())
def test_sum_to_one_finite_and_each_probability_in_unit_interval(family, data):
    d, g, m, c = data.draw(scenarios(family))
    p = bracket_probabilities(d, g, m, c)
    assert np.all(np.isfinite(p)), (p, d, m, c)
    assert np.all(p >= 0.0) and np.all(p <= 1.0)
    assert abs(p.sum() - 1.0) <= 1e-9


@pytest.mark.parametrize("gap", GAPS)
@pytest.mark.parametrize("mode", ["hard", "soft"])
@FAMILIES
def test_extreme_tail_running_max_stays_finite_and_normalised(family, mode, gap):
    g = make_grid(49, 60)
    for alpha in ([0.0] if family == "normal" else [-30.0, -2.0, 2.0, 30.0]):
        d = PredictiveDist(54.0, 0.5, alpha)
        for k in (10.0, 10.5, 25.0, 40.0, 200.0):
            m = d.loc + k * d.scale
            c = HARD if mode == "hard" else Censor("soft", 2.0, gap)
            p = bracket_probabilities(d, g, m, c)
            assert np.all(np.isfinite(p)) and abs(p.sum() - 1.0) <= 1e-9
            # nothing below the bracket that holds the rounded running max
            assert np.all(p[: bracket_index(nws_round(m), g)] == 0.0)


def test_regression_denormal_running_max_next_to_split_point():
    """Found by the 'explore' profile: M = -1e-309 put a split point 2e-308 from an endpoint."""
    d = skew_normal(0.0, 0.05, 3.0)
    g = [Bracket(None, 0), Bracket(1, None)]
    for m in (-1.1125369292536e-309, 0.0, 5e-324, -5e-324):
        for c in (HARD, Censor("soft", 1e-3, "exponential"), Censor("soft", 1.0, "uniform")):
            p = bracket_probabilities(d, g, m, c)
            assert np.all(np.isfinite(p)) and abs(p.sum() - 1.0) <= 1e-9


@FAMILIES
@given(data=st.data())
def test_zero_mass_strictly_below_running_max_and_floor_form(family, data):
    d, g, m, c = data.draw(scenarios(family))
    assume(m is not None)
    p = bracket_probabilities(d, g, m, c)
    r_m = nws_round(m)
    for pi, b in zip(p, g):
        if b.hi is not None and b.hi < r_m:
            assert pi == 0.0, (b.label(), pi, m)  # exact support constraint Y >= M
        if b.hi is not None and b.hi < math.floor(m):
            assert pi == 0.0  # the weaker "strictly below floor(M)" form


@FAMILIES
@given(data=st.data())
def test_raising_running_max_never_increases_cumulative_mass(family, data):
    """Stochastic dominance: P(R <= k | M2) <= P(R <= k | M1) for M1 < M2, every k.

    The naive 'mass on each bracket below M never rises' is trivially true (it is
    zero); the per-bracket claim for brackets at/above M is false, so the
    substantive invariant is monotone cumulative mass.
    """
    d = data.draw(dists(family))
    g = data.draw(grids(around=d.loc))
    c = data.draw(censors())
    z1 = data.draw(st.floats(-12.0, 30.0))
    dz = data.draw(st.one_of(st.floats(0.0, 3.0), st.floats(0.0, 0.2)))
    m1, m2 = d.loc + z1 * d.scale, d.loc + (z1 + dz) * d.scale
    c1 = np.cumsum(bracket_probabilities(d, g, m1, c))
    c2 = np.cumsum(bracket_probabilities(d, g, m2, c))
    assert np.all(c2 <= c1 + 1e-9)
    # and vs. no conditioning at all
    c0 = np.cumsum(bracket_probabilities(d, g, None, c))
    assert np.all(c1 <= c0 + 1e-9)


@FAMILIES
@given(data=st.data())
def test_soft_stochastically_dominates_hard_at_same_running_max(family, data):
    d = data.draw(dists(family))
    g = data.draw(grids(around=d.loc))
    m = d.loc + data.draw(st.floats(-12.0, 30.0)) * d.scale
    soft = Censor("soft", data.draw(st.floats(0.0, 10.0)), data.draw(st.sampled_from(GAPS)))
    cs = np.cumsum(bracket_probabilities(d, g, m, soft))
    ch = np.cumsum(bracket_probabilities(d, g, m, HARD))
    assert np.all(cs <= ch + 1e-9)


@FAMILIES
@given(data=st.data())
def test_running_max_far_below_support_is_a_noop_in_hard_mode(family, data):
    d = data.draw(dists(family))
    g = data.draw(grids(around=d.loc))
    m = d.loc - data.draw(st.floats(14.0, 60.0)) * d.scale
    assert np.allclose(bracket_probabilities(d, g, m, HARD), bracket_probabilities(d, g, None), atol=1e-9, rtol=0)


@FAMILIES
@given(data=st.data())
def test_closed_grid_masses_plus_outside_equal_one(family, data):
    d, g, m, c = data.draw(scenarios(family, closed=True))
    p, (below, above) = bracket_probabilities(d, g, m, c, return_outside=True)
    assert np.all(np.isfinite(p)) and below >= 0.0 and above >= 0.0
    assert abs(p.sum() + below + above - 1.0) <= 1e-9
    if g[0].lo is None:
        assert below == 0.0
    if g[-1].hi is None:
        assert above == 0.0


# --------------------------------------------------------------------------
# Partition / contiguity versus independent references
# --------------------------------------------------------------------------
def _edges(grid):
    return [grid[0].lower_edge] + [b.upper_edge for b in grid]


def _reference_hard(d: PredictiveDist, grid, m):
    f = d.scipy_frozen()
    lo = -np.inf if m is None else m
    base = 0.0 if m is None else float(f.cdf(m))
    norm = 1.0 - base
    cdf = lambda x: float(f.cdf(x))  # noqa: E731
    return np.array(
        [max(cdf(b.upper_edge) - cdf(max(b.lower_edge, lo)), 0.0) / norm for b in grid]
    )


def _reference_soft(d: PredictiveDist, grid, m, c: Censor):
    """Independent dense-grid trapezoid of pdf * G over each bracket."""
    f = d.scipy_frozen()
    lo_all, hi_all = d.loc - 14.0 * d.scale, d.loc + 14.0 * d.scale

    def G(x):
        if c.delta == 0.0:
            return (x >= 0).astype(float)
        if c.gap == "exponential":
            return np.where(x > 0, -np.expm1(-np.maximum(x, 0) / c.delta), 0.0)
        if c.gap == "uniform":
            return np.clip(x / c.delta, 0.0, 1.0)
        return (x >= c.delta).astype(float)

    out = []
    for b in grid:
        a = max(b.lower_edge, lo_all, m)
        z = min(b.upper_edge, hi_all)
        if not a < z:
            out.append(0.0)
            continue
        # refine near the gap kinks by placing nodes densely on the whole piece
        y = np.linspace(a, z, 400_001)
        out.append(float(integrate.trapezoid(f.pdf(y) * G(y - m), y)))
    out = np.array(out)
    assume(out.sum() > 1e-9)  # the reference underflows when the conditioned mass is ~0
    return out / out.sum()


@FAMILIES
@given(data=st.data())
def test_hard_bracket_probabilities_are_differences_of_conditional_cdf(family, data):
    d = data.draw(dists(family))
    g = data.draw(grids(around=d.loc))
    f = d.scipy_frozen()
    q = data.draw(st.floats(0.0, 0.97))
    m = None if q == 0.0 else float(f.ppf(q))
    assume(m is None or abs(m - d.loc) < 8 * d.scale)
    p = bracket_probabilities(d, g, m, HARD)
    # (1) against scipy's CDF in the benign regime (S(M) >= 3%, no catastrophic cancellation)
    assert np.allclose(p, _reference_hard(d, g, m), atol=1e-8, rtol=0)
    # (2) against this module's own conditional CDF at the half-integer edges
    cdf = np.array([conditional_cdf(d, e, m, HARD) for e in _edges(g)[1:-1]])
    series = np.concatenate([[0.0], cdf, [1.0]])
    assert np.allclose(p, np.diff(series), atol=1e-9, rtol=0)
    # (3) contiguity: conditional CDF is non-decreasing across the grid edges
    assert np.all(np.diff(series) >= -1e-12)


@FAMILIES
@settings(max_examples=25)
@given(data=st.data())
def test_soft_bracket_probabilities_match_independent_trapezoid(family, data):
    d = data.draw(dists(family))
    g = data.draw(grids(around=d.loc))
    f = d.scipy_frozen()
    m = float(f.ppf(data.draw(st.floats(0.01, 0.9))))
    c = Censor("soft", data.draw(st.floats(0.2, 4.0)) * d.scale, data.draw(st.sampled_from(GAPS)))
    p = bracket_probabilities(d, g, m, c)
    assert np.allclose(p, _reference_soft(d, g, m, c), atol=2e-6, rtol=0)
    cdf = np.array([conditional_cdf(d, e, m, c) for e in _edges(g)[1:-1]])
    series = np.concatenate([[0.0], cdf, [1.0]])
    assert np.allclose(p, np.diff(series), atol=1e-9, rtol=0)


@given(data=st.data())
def test_numeric_integration_path_agrees_with_closed_form_normal(data):
    """Two independent algorithms (log_ndtr vs quad) for Normal + hard, deep into the tail."""
    d = data.draw(dists("normal"))
    g = data.draw(grids(around=d.loc))
    m = d.loc + data.draw(st.floats(-14.0, 40.0)) * d.scale
    closed = bracket_probabilities(d, g, m, HARD)
    numeric = bracket_probabilities(d, g, m, HARD, _force_numeric=True)
    assert np.allclose(closed, numeric, atol=1e-9, rtol=0)


@given(data=st.data())
def test_skew_normal_reflection_symmetry_of_conditional_cdf(data):
    d = data.draw(dists("skewnormal"))
    g = data.draw(grids(around=d.loc))
    z = data.draw(st.floats(-3.0, 3.0))
    m = d.loc + z * d.scale
    # reflect Y -> -Y : SN(alpha) <-> SN(-alpha); P(Y >= m) <-> P(-Y <= -m)
    mirror = skew_normal(-d.loc, d.scale, -d.skew)
    p_cdf = conditional_cdf(d, m + 1.0, m, HARD)  # P(Y < m + 1 | Y >= m)
    # mirrored: P(-Y > -m - 1 | -Y <= -m) = 1 - P(-Y <= -m-1)/P(-Y <= -m)
    f = mirror.scipy_frozen()
    assume(float(f.cdf(-m)) > 1e-6)
    expected = 1.0 - float(f.cdf(-m - 1.0)) / float(f.cdf(-m))
    assert p_cdf == pytest.approx(expected, abs=1e-8)
    assert bracket_probabilities(d, g, m).shape == (len(g),)


# --------------------------------------------------------------------------
# Monte Carlo agreement with rounding applied at half-integer boundaries
# --------------------------------------------------------------------------
def _mc_bracket_probs(d, grid, m, c: Censor, n, seed, tie):
    rng = np.random.default_rng(seed)
    y = d.scipy_frozen().rvs(size=n, random_state=rng)
    keep = np.ones(n, dtype=bool)
    if m is not None:
        keep &= y >= m
        if c.mode == "soft" and c.delta > 0.0:
            if c.gap == "exponential":
                gap = rng.exponential(c.delta, size=n)
            elif c.gap == "uniform":
                gap = rng.uniform(0.0, c.delta, size=n)
            else:
                gap = np.full(n, c.delta)
            keep &= y >= m + gap  # generative model: the final max is >= the true running max
    r = nws_round(y[keep], tie)  # integer rounding applied to the raw continuous draw
    counts = np.zeros(len(grid))
    for i, b in enumerate(grid):
        lo = -np.inf if b.lo is None else b.lo
        hi = np.inf if b.hi is None else b.hi
        counts[i] = np.sum((r >= lo) & (r <= hi))
    n_acc = int(keep.sum())
    return counts / max(n_acc, 1), n_acc


@pytest.mark.parametrize("mode", ["hard", "soft"])
@FAMILIES
@MC_SETTINGS
@given(data=st.data())
def test_analytical_matches_monte_carlo_with_integer_rounding(family, mode, data):
    d = data.draw(dists(family))
    g = data.draw(grids(around=d.loc))
    tie = data.draw(st.sampled_from(["half_up", "half_away"]))
    f = d.scipy_frozen()
    q = data.draw(st.floats(0.0, 0.85))
    m = None if q < 0.02 else float(f.ppf(q))
    c = HARD if mode == "hard" else Censor("soft", data.draw(st.floats(0.0, 2.0)) * d.scale, data.draw(st.sampled_from(GAPS)))
    n = 300_000
    phat, n_acc = _mc_bracket_probs(d, g, m, c, n, data.draw(st.integers(0, 2**31 - 1)), tie)
    assume(n_acc >= 3_000)
    p = bracket_probabilities(d, g, m, c)
    # Tolerance: 5 standard errors of a binomial proportion on the accepted draws,
    # plus 3/n_acc for tiny probabilities (Poisson regime). With <= 17 brackets and
    # ~120 examples per test the family-wise false-alarm rate is ~1e-3 at worst
    # (the ci profile is derandomised, so the outcome is reproducible).
    tol = 5.0 * np.sqrt(np.maximum(p * (1.0 - p), 0.0) / n_acc) + 3.0 / n_acc
    assert np.all(np.abs(phat - p) <= tol), (np.abs(phat - p).max(), tol.min(), d, m, c)


# --------------------------------------------------------------------------
# Skew-Normal parameter helper
# --------------------------------------------------------------------------
@given(st.floats(-20.0, 120.0), st.floats(0.1, 20.0), st.floats(-0.99, 0.99))
def test_skew_normal_from_moments_roundtrip(mean, sd, skewness):
    d = skew_normal_from_moments(mean, sd, skewness)
    m, v, s = d.scipy_frozen().stats(moments="mvs")
    assert float(m) == pytest.approx(mean, abs=1e-8 * max(1.0, abs(mean)))
    assert float(v) == pytest.approx(sd**2, rel=1e-8)
    assert float(s) == pytest.approx(skewness, abs=1e-7)
    assert d.mean() == pytest.approx(mean, abs=1e-8 * max(1.0, abs(mean)))
    with pytest.raises(ValueError):
        skew_normal_from_moments(mean, sd, 0.996)
