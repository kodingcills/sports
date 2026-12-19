"""Map a predictive temperature distribution onto integer-degree brackets.

Promoted from research/spikes/probe-3-m4-math/bracket_math.py. Every function
that exists in the probe module keeps its behaviour here (the test-suite checks
bit-for-bit equality against the probe copy). The one addition is the
point-mass + continuous-tail mixture selected by ``p_already_set`` (see
"Already-set mixture" below); ``p_already_set=0`` reproduces the probe exactly.

Contract
========
Latent quantity
    Y is the continuous (unobserved) daily maximum temperature in degrees F.
    Its predictive distribution is Normal(mu, sigma) or Skew-Normal(xi, omega,
    alpha) (scipy.stats.skewnorm with a=alpha, loc=xi, scale=omega; alpha=0 is
    exactly Normal). For alpha != 0 the ``loc`` parameter is NOT the mean; use
    ``skew_normal_from_moments`` to build one from (mean, sd, skewness).

Reported quantity
    The NWS CLI product reports an integer R = round(Y). Rounding convention:
    half-up (ties toward +infinity): R = floor(Y + 0.5). This is the default.
    ``half_away`` (ties away from zero) is available and differs from half-up
    ONLY for exact negative ties (e.g. -0.5 -> 0 under half-up, -1 under
    half-away; -1.5 -> -1 vs -2). Which of the two NWS applies to negative
    values is [UNVERIFIED] (no primary document was checked in this probe).
    Because Y is continuous, ties have probability zero, so every probability
    computed here is identical under both conventions; the tie rule only
    changes ``nws_round`` on exact half-integers (which DO occur for the
    running max, see below) and the closed/open side of each interval.

Integer bracket -> continuous interval
    A bracket [a, b] (integers, a <= b) is the set of Y that round into [a, b]:
        [a - 0.5, b + 0.5)   (half-up; closed below, open above).
    Under half-away-from-zero, negative brackets are (a - 0.5, b + 0.5]
    instead; the difference is a single point and has probability zero.
    Open tails: ``lo=None`` means (-inf, b + 0.5); ``hi=None`` means
    [a - 0.5, +inf). A grid is a list of contiguous brackets, each starting at
    the previous hi + 1; only the first may have lo=None and only the last
    may have hi=None. Grids with closed ends are allowed: probabilities are
    then masses of the full distribution (they sum to 1 - outside mass).

Running max and its precision
    M_t is the running maximum observed so far, in F. Sources report 0.1 C;
    convert with F = C * 9 / 5 + 32 WITHOUT first rounding to whole C
    (``tenth_c_to_f`` does this exactly from integer tenths of C). The
    hourly METAR body temperature is whole C and loses up to 0.9 F, which can
    move M_t across a bracket edge; the test-suite demonstrates this.
    M_t is treated as exact: sensor quantisation (+-0.05 C = +-0.09 F) is
    ignored. Whether the 0.1 C values are themselves derived from whole-F
    sensor readings is [UNVERIFIED]; if so, M_t is an integer-F value up to
    +-0.04 F of conversion noise, which does not change any bracket (edges are
    half-integers, 0.46 F away).

Conditioning (the ablation switch, ``Censor``)
    HARD  (mode="hard"): M_t is the true running max (1-min/5-min ASOS or
        DSM). The posterior of Y is the truncation  Y | Y >= M_t, density
            p(y) = f(y) 1[y >= M_t] / S(M_t),   S = 1 - F.
        NOTE: this is a continuous truncation. The real daily max has an atom
        at M_t (probability that the max has already been reached); that atom
        is added by the already-set mixture below (p_already_set > 0).
    SOFT  (mode="soft"): M_t is the max of hourly METAR values only. The true
        running max is M* = M_t + D where the latent gap D >= 0 has CDF G,
        independent of Y a priori. Since Y >= M* must hold, the posterior is
            p(y) proportional to f(y) * P(D <= y - M_t) = f(y) * G(y - M_t),
        for y >= M_t (zero below). Gap families (``Censor.gap``):
            "exponential": D ~ Exp(mean=delta),   G(x) = 1 - exp(-x/delta)
            "uniform":     D ~ U[0, delta],       G(x) = clip(x/delta, 0, 1)
            "point":       D = delta (constant), G(x) = 1[x >= delta]
        delta is in F and delta = 0 (any gap family) is EXACTLY the hard
        mode: G(x) = 1 for x >= 0. Independence of D and Y is a modelling
        simplification (hot days likely have bigger intra-hour spikes).
    Invariants (tested):
        * Support is y >= M_t in both modes: any bracket with hi <
          nws_round(M_t) has probability exactly 0 (equivalently its upper
          edge hi + 0.5 <= M_t). This is stricter than hi < floor(M_t).
        * G is log-concave for all three gap families, hence the posterior
          is monotone in the likelihood ratio, hence first-order stochastic
          dominance: raising M_t never increases the cumulative probability
          P(R <= k) for ANY k. (A per-bracket "mass never increases" claim
          is false for brackets at or above M_t, whose mass can rise.)
        * Soft stochastically dominates hard at the same M_t.

Already-set mixture (``p_already_set``)
    Let p = p_already_set in [0, 1] be the probability that the daily high has
    already occurred, i.e. that the final Y equals the running max M_t. The
    reported-value law is the mixture
        P(R in B_i) = p * 1[nws_round(M_t, tie) in B_i]
                      + (1 - p) * P_cont(R in B_i | Y >= M_t),
    where
      * the point mass sits on the single bracket that contains the reported
        integer r_M = nws_round(M_t, tie) (``bracket_index(r_M, grid)``). This
        is the rounding convention used for every other bracket: under
        half-up, Y = M_t reports r_M = floor(M_t + 0.5), and M_t lies in that
        bracket's continuous interval [lo - 0.5, hi + 0.5). If r_M falls
        outside a closed grid, the atom joins the outside mass on that side.
      * the continuous part is exactly the probe-3 law above: Y | Y >= M_t
        (HARD), or the soft latent-gap weighting f(y) G(y - M_t) on y >= M_t
        (SOFT). In SOFT mode the atom is still placed at the observed M_t;
        the latent gap D is ignored for the atom (documented approximation).
    p > 0 requires a running max (``running_max_f`` not None). With p = 0 the
    computation is (1 - 0) * P_cont + 0 * atom, which is bit-for-bit P_cont.
    Invariants (tested):
        * Since Y >= M_t implies R >= r_M, the atom is the lower end of the
          continuous support, so raising p never decreases P(R <= k) for any
          k (the mixture becomes stochastically smaller).
        * Raising M_t at fixed p never increases P(R <= k) for any k (the
          atom location and the continuous part both move up).
        * Support: any bracket with hi < r_M still has probability exactly 0.

Numerics
    Everything is evaluated in log space and normalised by the sum of all
    piece masses (so finite grids sum to <= 1 and exhaustive grids sum to 1
    to ~1e-15). Normal + hard uses closed-form log_ndtr differences on the
    side of the distribution with no cancellation. All other cases integrate
    the density relative to its value at the point of the piece nearest the
    mode (integrand <= 1, so there is no under/overflow even for
    M_t > mu + 40 sigma). Supported |skew| <= MAX_ABS_SKEW.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy import integrate, optimize, special, stats

__all__ = [
    "Bracket",
    "Censor",
    "HARD",
    "MAX_ABS_SKEW",
    "PredictiveDist",
    "NumericalPrecisionError",
    "bracket_index",
    "bracket_probabilities",
    "continuous_bracket_probabilities",
    "running_max_bracket_index",
    "c_to_f",
    "conditional_cdf",
    "make_grid",
    "normal",
    "nws_round",
    "skew_normal",
    "skew_normal_from_moments",
    "tenth_c_to_f",
    "validate_grid",
]

MAX_ABS_SKEW = 100.0
_LOG2 = math.log(2.0)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_NEG_INF = -math.inf
_TIE = Literal["half_up", "half_away"]
_GAP = Literal["exponential", "uniform", "point"]
# Below this gap (in sigma units) a soft model is numerically the hard model.
_MIN_SOFT_DELTA_Z = 1e-12


class NumericalPrecisionError(RuntimeError):
    """Raised when numerical integration cannot reach the requested accuracy."""


# --------------------------------------------------------------------------
# Rounding and unit helpers
# --------------------------------------------------------------------------
def nws_round(x, tie: _TIE = "half_up"):
    """Round to an integer using an explicit tie convention. Vectorised.

    half_up:   ties toward +inf: 0.5 -> 1, -0.5 -> 0, -1.5 -> -1, 2.5 -> 3.
    half_away: ties away from zero: 0.5 -> 1, -0.5 -> -1, -1.5 -> -2, 2.5 -> 3.
    Uses floor + fractional comparison (never floor(x + 0.5), which rounds
    0.49999999999999994 up).
    """
    a = np.asarray(x, dtype=np.float64)
    if tie == "half_up":
        r = np.floor(a)
        out = r + (a - r >= 0.5)
    elif tie == "half_away":
        mag = np.abs(a)
        r = np.floor(mag)
        out = np.copysign(r + (mag - r >= 0.5), a)
        out = np.where(out == 0, 0.0, out)  # no negative zero
    else:
        raise ValueError(f"unknown tie convention {tie!r}")
    out = out.astype(np.int64)
    return int(out) if out.ndim == 0 else out


def c_to_f(c):
    """Celsius to Fahrenheit, C * 9 / 5 + 32, no intermediate rounding."""
    return c * 9.0 / 5.0 + 32.0


def tenth_c_to_f(tenths_c):
    """Convert integer tenths of a degree C (e.g. METAR T-group 0222 -> 222) to F.

    Exact integer arithmetic before the single final division:
    F = (9 * tenths + 1600) / 50. Accepts an int or an integer array.
    """
    if isinstance(tenths_c, (int, np.integer)):
        return (9 * int(tenths_c) + 1600) / 50.0
    t = np.asarray(tenths_c)
    if not np.issubdtype(t.dtype, np.integer):
        raise TypeError("tenth_c_to_f needs integer tenths of C; use c_to_f for floats")
    return (9 * t.astype(np.int64) + 1600) / 50.0


# --------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PredictiveDist:
    """Normal (skew == 0) or Skew-Normal predictive distribution of Y in F."""

    loc: float
    scale: float
    skew: float = 0.0

    def __post_init__(self) -> None:
        for name in ("loc", "scale", "skew"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.scale <= 0:
            raise ValueError("scale must be > 0")
        if abs(self.skew) > MAX_ABS_SKEW:
            raise ValueError(f"|skew| must be <= {MAX_ABS_SKEW}")

    # z-space helpers: z = (y - loc) / scale
    def logpdf_z(self, z: float) -> float:
        out = _LOG2 - 0.5 * z * z - _HALF_LOG_2PI
        if self.skew != 0.0:
            out += float(special.log_ndtr(self.skew * z))
        else:
            out -= _LOG2
        return out

    def dlogpdf_z(self, z: float) -> float:
        out = -z
        if self.skew != 0.0:
            a = self.skew
            t = a * z
            out += a * math.exp(-0.5 * t * t - _HALF_LOG_2PI - float(special.log_ndtr(t)))
        return out

    def mode_z(self) -> float:
        a = self.skew
        if a == 0.0:
            return 0.0
        s = abs(a)

        def g(z: float) -> float:
            t = s * z
            return -z + s * math.exp(-0.5 * t * t - _HALF_LOG_2PI - float(special.log_ndtr(t)))

        # g(0) > 0 and g(2) < 0 for every s > 0, so the root is bracketed.
        root = optimize.brentq(g, 0.0, 2.0, xtol=1e-14, rtol=1e-14)
        return math.copysign(root, a)

    def scipy_frozen(self):
        return stats.skewnorm(a=self.skew, loc=self.loc, scale=self.scale)

    def mean(self) -> float:
        d = self.skew / math.sqrt(1.0 + self.skew**2)
        return self.loc + self.scale * d * math.sqrt(2.0 / math.pi)


def normal(mu: float, sigma: float) -> PredictiveDist:
    return PredictiveDist(loc=mu, scale=sigma, skew=0.0)


def skew_normal(loc: float, scale: float, skew: float) -> PredictiveDist:
    return PredictiveDist(loc=loc, scale=scale, skew=skew)


def skew_normal_from_moments(mean: float, sd: float, skewness: float) -> PredictiveDist:
    """Direct-parameter Skew-Normal from (mean, sd, skewness). |skewness| < 0.9953."""
    if sd <= 0:
        raise ValueError("sd must be > 0")
    if abs(skewness) >= 0.9952717464311565:
        raise ValueError("Skew-Normal skewness must satisfy |skewness| < 0.99527")
    r = math.copysign(abs(2.0 * skewness / (4.0 - math.pi)) ** (1.0 / 3.0), skewness)
    mu_z = r / math.sqrt(1.0 + r * r)
    delta = mu_z / math.sqrt(2.0 / math.pi)
    alpha = delta / math.sqrt(1.0 - delta * delta)
    omega = sd / math.sqrt(1.0 - mu_z * mu_z)
    return PredictiveDist(loc=mean - omega * mu_z, scale=omega, skew=alpha)


# --------------------------------------------------------------------------
# Brackets
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Bracket:
    """Integer bracket [lo, hi] of reported degrees; None marks an open tail."""

    lo: int | None
    hi: int | None

    def __post_init__(self) -> None:
        if self.lo is not None and self.hi is not None and self.lo > self.hi:
            raise ValueError(f"bracket lo {self.lo} > hi {self.hi}")

    @property
    def lower_edge(self) -> float:
        return -math.inf if self.lo is None else self.lo - 0.5

    @property
    def upper_edge(self) -> float:
        return math.inf if self.hi is None else self.hi + 0.5

    def label(self) -> str:
        if self.lo is None:
            return f"<={self.hi}"
        if self.hi is None:
            return f">={self.lo}"
        return f"{self.lo}" if self.lo == self.hi else f"{self.lo}-{self.hi}"


def validate_grid(grid: Sequence[Bracket]) -> None:
    if len(grid) == 0:
        raise ValueError("grid must contain at least one bracket")
    for i, b in enumerate(grid):
        if b.lo is None and i != 0:
            raise ValueError("only the first bracket may have an open lower tail")
        if b.hi is None and i != len(grid) - 1:
            raise ValueError("only the last bracket may have an open upper tail")
        if i > 0 and grid[i - 1].hi is not None and b.lo is not None and b.lo != grid[i - 1].hi + 1:
            raise ValueError(f"grid not contiguous between {grid[i - 1].label()} and {b.label()}")


def make_grid(lower_tail_hi: int, upper_tail_lo: int, width: int = 2) -> list[Bracket]:
    """Kalshi-style grid: <=lower_tail_hi, then width-wide brackets, then >=upper_tail_lo.

    make_grid(49, 60) -> <=49, 50-51, 52-53, 54-55, 56-57, 58-59, >=60.
    """
    if width < 1:
        raise ValueError("width must be >= 1")
    if upper_tail_lo <= lower_tail_hi:
        raise ValueError("upper_tail_lo must exceed lower_tail_hi")
    if (upper_tail_lo - (lower_tail_hi + 1)) % width != 0:
        raise ValueError("interior span must be a multiple of width")
    grid = [Bracket(None, lower_tail_hi)]
    lo = lower_tail_hi + 1
    while lo < upper_tail_lo:
        grid.append(Bracket(lo, lo + width - 1))
        lo += width
    grid.append(Bracket(upper_tail_lo, None))
    validate_grid(grid)
    return grid


def bracket_index(r: int, grid: Sequence[Bracket]) -> int | None:
    """Index of the bracket containing reported integer r, or None if outside a closed grid."""
    for i, b in enumerate(grid):
        if (b.lo is None or r >= b.lo) and (b.hi is None or r <= b.hi):
            return i
    return None


# --------------------------------------------------------------------------
# Conditioning specification
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Censor:
    """How the running max conditions Y. See module docstring."""

    mode: Literal["hard", "soft"] = "hard"
    delta: float = 0.0
    gap: _GAP = "exponential"

    def __post_init__(self) -> None:
        if self.mode not in ("hard", "soft"):
            raise ValueError("mode must be 'hard' or 'soft'")
        if self.gap not in ("exponential", "uniform", "point"):
            raise ValueError("gap must be 'exponential', 'uniform' or 'point'")
        if not (math.isfinite(self.delta) and self.delta >= 0):
            raise ValueError("delta must be finite and >= 0")
        if self.mode == "hard" and self.delta != 0.0:
            raise ValueError("hard mode requires delta == 0")


HARD = Censor("hard")


# --------------------------------------------------------------------------
# Closed form (Normal, no weight)
# --------------------------------------------------------------------------
def _logsubexp(a: float, b: float) -> float:
    """log(exp(a) - exp(b)) for a >= b."""
    if b == _NEG_INF:
        return a
    if a <= b:
        return _NEG_INF
    return a + math.log(-math.expm1(b - a))


def _normal_log_mass(z1: float, z2: float) -> float:
    if not z1 < z2:
        return _NEG_INF
    if z1 >= 0.0:
        return _logsubexp(float(special.log_ndtr(-z1)), float(special.log_ndtr(-z2)))
    return _logsubexp(float(special.log_ndtr(z2)), float(special.log_ndtr(z1)))


# --------------------------------------------------------------------------
# Numerical integration path
# --------------------------------------------------------------------------
def _make_weight(censor: Censor, zm: float, scale: float):
    """Return (weight(z) in [0, 1], kink points in z-space) for the gap model."""
    dz = censor.delta / scale
    if censor.gap == "exponential":
        pts = [zm + dz * k for k in (0.25, 1.0, 4.0, 16.0, 40.0)]

        def w(z: float) -> float:
            x = z - zm
            return 0.0 if x <= 0.0 else -math.expm1(-x / dz)

        return w, pts
    # uniform
    pts = [zm, zm + dz]

    def w(z: float) -> float:
        x = z - zm
        if x <= 0.0:
            return 0.0
        return 1.0 if x >= dz else x / dz

    return w, pts


def _quad_checked(f, a: float, b: float, points: list[float]) -> float:
    # drop split points that sit (almost) on an endpoint: a sliver of width ~1e-308
    # defeats the adaptive rule without improving accuracy
    eps = 1e-12 * max(1.0, abs(a), abs(b))
    pts = [p for p in sorted(set(points)) if a + eps < p < b - eps] or None
    for limit, epsrel in ((500, 1e-11), (4000, 1e-9)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", integrate.IntegrationWarning)
            val, err = integrate.quad(f, a, b, points=pts, epsabs=0.0, epsrel=epsrel, limit=limit)
        if val == 0.0 or err <= 1e-8 * abs(val):
            return val
    if err <= 1e-6 * abs(val):
        return val
    raise NumericalPrecisionError(f"quad failed on [{a}, {b}]: value={val}, err={err}")


def _log_mass_numeric(dist: PredictiveDist, z1: float, z2: float, weight=None, kinks=()) -> float:
    """log of  integral_{z1}^{z2} pdf_z(z) * weight(z) dz, computed relative to a reference."""
    if not z1 < z2:
        return _NEG_INF
    zm = dist.mode_z()
    zref = min(max(zm, z1), z2)
    ref = dist.logpdf_z(zref)
    slope = 0.0 if z1 < zm < z2 else abs(dist.dlogpdf_z(zref))
    # beyond the mode the log-density has curvature <= -1 and slope >= `slope`,
    # so the relative density is below exp(-50) after this reach
    reach = min(40.0, 50.0 / max(slope, 1e-9))
    a = max(z1, zref - reach)
    b = min(z2, zref + reach)
    if not a < b:
        return _NEG_INF
    pts = list(kinks)
    if dist.skew != 0.0:
        pts.append(0.0)

    if weight is None:

        def f(z: float) -> float:
            return math.exp(dist.logpdf_z(z) - ref)

    else:

        def f(z: float) -> float:
            return math.exp(dist.logpdf_z(z) - ref) * weight(z)

    val = _quad_checked(f, a, b, pts)
    return ref + math.log(val) if val > 0.0 else _NEG_INF


# --------------------------------------------------------------------------
# Core: masses of the partition of the real line induced by `cuts`
# --------------------------------------------------------------------------
def _piece_probabilities(
    dist: PredictiveDist,
    cuts: Sequence[float],
    running_max_f: float | None,
    censor: Censor,
    force_numeric: bool = False,
) -> np.ndarray:
    """Probabilities of (-inf,c0), [c0,c1), ..., [c_n, inf) after conditioning."""
    edges = [-math.inf, *cuts, math.inf]
    z_edges = [(e - dist.loc) / dist.scale if math.isfinite(e) else e for e in edges]

    m = running_max_f
    effective = censor
    if m is not None:
        if not math.isfinite(m):
            raise ValueError("running_max_f must be finite or None")
        if censor.mode == "soft":
            if censor.gap == "point" or censor.delta / dist.scale < _MIN_SOFT_DELTA_Z:
                m = m + censor.delta  # constant gap: hard truncation at M + delta
                effective = HARD
    else:
        effective = HARD

    soft = effective.mode == "soft" and effective.delta > 0.0
    zm = (m - dist.loc) / dist.scale if m is not None else -math.inf
    weight, kinks = _make_weight(effective, zm, dist.scale) if soft else (None, ())
    use_closed = dist.skew == 0.0 and not soft and not force_numeric

    logm = np.empty(len(edges) - 1)
    for j in range(len(edges) - 1):
        z1 = max(z_edges[j], zm)
        z2 = z_edges[j + 1]
        if not z1 < z2:
            logm[j] = _NEG_INF
        elif use_closed:
            logm[j] = _normal_log_mass(z1, z2)
        else:
            logm[j] = _log_mass_numeric(dist, z1, z2, weight, kinks)

    top = np.max(logm)
    if not math.isfinite(top):
        raise NumericalPrecisionError("all piece masses are zero")
    w = np.exp(logm - top)
    return w / w.sum()


def _grid_cuts(grid: Sequence[Bracket]) -> tuple[list[float], int, int]:
    validate_grid(grid)
    cuts = sorted({e for b in grid for e in (b.lower_edge, b.upper_edge) if math.isfinite(e)})
    start = 0 if grid[0].lo is None else 1
    return cuts, start, len(grid)


def continuous_bracket_probabilities(
    dist: PredictiveDist,
    grid: Sequence[Bracket],
    running_max_f: float | None = None,
    censor: Censor = HARD,
    *,
    return_outside: bool = False,
    _force_numeric: bool = False,
):
    """Probe-3 continuous law: P(R in bracket_i | information), no atom.

    This is ``bracket_probabilities`` of research/spikes/probe-3-m4-math,
    unchanged.

    running_max_f=None means no conditioning. For grids with open tails at both
    ends the result sums to 1; for closed ends the missing mass is the
    probability outside the grid (returned as (below, above) when
    ``return_outside`` is true).
    """
    cuts, start, n = _grid_cuts(grid)
    pieces = _piece_probabilities(dist, cuts, running_max_f, censor, _force_numeric)
    probs = pieces[start : start + n].copy()
    if not return_outside:
        return probs
    below = float(pieces[0]) if start == 1 else 0.0
    above = float(pieces[start + n]) if start + n < len(pieces) else 0.0
    return probs, (below, above)


def conditional_cdf(
    dist: PredictiveDist,
    x_f: float,
    running_max_f: float | None = None,
    censor: Censor = HARD,
) -> float:
    """P(Y < x_f | information) (continuous Y; the CDF of the conditioned law)."""
    return float(_piece_probabilities(dist, [float(x_f)], running_max_f, censor)[0])


# --------------------------------------------------------------------------
# Already-set mixture: point mass at round(M_t) + conditioned continuous tail
# --------------------------------------------------------------------------
def running_max_bracket_index(
    running_max_f: float, grid: Sequence[Bracket], tie: _TIE = "half_up"
) -> int | None:
    """Index of the bracket holding the reported value of the running max.

    The reported integer is ``nws_round(running_max_f, tie)``; returns None if
    it lies outside a closed grid.
    """
    if not math.isfinite(running_max_f):
        raise ValueError("running_max_f must be finite")
    validate_grid(grid)
    return bracket_index(int(nws_round(running_max_f, tie)), grid)


def bracket_probabilities(
    dist: PredictiveDist,
    grid: Sequence[Bracket],
    running_max_f: float | None = None,
    censor: Censor = HARD,
    *,
    p_already_set: float = 0.0,
    tie: _TIE = "half_up",
    return_outside: bool = False,
    _force_numeric: bool = False,
):
    """P(R in bracket_i) under the already-set mixture (see module docstring).

    ``p_already_set`` is the point mass on the bracket containing
    ``nws_round(running_max_f, tie)``; ``1 - p_already_set`` is spread by
    ``continuous_bracket_probabilities`` (the probe-3 continuous law
    conditioned on Y >= running_max_f). ``p_already_set=0`` (the default)
    returns bit-for-bit what probe 3's ``bracket_probabilities`` returns.
    """
    p = float(p_already_set)
    if not (math.isfinite(p) and 0.0 <= p <= 1.0):
        raise ValueError("p_already_set must be in [0, 1]")
    if p > 0.0 and running_max_f is None:
        raise ValueError("p_already_set > 0 needs a running max (running_max_f is None)")
    if tie not in ("half_up", "half_away"):
        raise ValueError(f"unknown tie convention {tie!r}")

    cont, (below, above) = continuous_bracket_probabilities(
        dist, grid, running_max_f, censor, return_outside=True, _force_numeric=_force_numeric
    )
    probs = (1.0 - p) * cont
    below = (1.0 - p) * below
    above = (1.0 - p) * above
    if p > 0.0:
        idx = running_max_bracket_index(float(running_max_f), grid, tie)
        if idx is not None:
            probs[idx] += p
        elif grid[0].lo is not None and int(nws_round(running_max_f, tie)) < grid[0].lo:
            below += p
        else:
            above += p
    if not return_outside:
        return probs
    return probs, (below, above)
