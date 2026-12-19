"""Exact 0.1 C -> whole F rounding geometry of the reported daily high (Milestone 3, SPEC 12.5).

The running max ``M_t`` is held in integer tenths of a degree C (METAR T-groups). A tenth ``t`` is
reported as the whole-F value ``r(t) = round_half_up((9 t + 1600) / 50)`` (the CLI / Kalshi integer),
computed here with integers only: ``r(t) = (9 t + 1625) // 50``.

One whole F spans 5.56 tenths of C, so consecutive integers own either 5 or 6 tenths (aliasing), and a
bracket boundary at ``x.5 F`` sits between two specific tenths. Under the sensor model "the continuous
temperature is quantised to the nearest tenth of C, then converted and rounded", the reported value is
``k`` exactly when the continuous temperature (F) lies in

    [ e(k), e(k + 1) ),   e(k) = 9 (t_lo(k) - 1/2) / 50 + 32,   t_lo(k) = ceil((50 k - 1625) / 9)

(``t_lo(k)`` = the smallest tenth that reports ``>= k``). ``e(k)`` differs from the naive ``k - 0.5``
by up to 0.09 F; the Milestone-3 hurdle likelihood integrates over these exact cells.
Half-up ties for negative values follow ``bracket_math.nws_round`` (SPEC 9, item 19).
"""

from __future__ import annotations

import numpy as np


def reported_f(tenths_c):
    """Whole F reported for integer tenths of C (exact integer arithmetic, half-up)."""
    t = np.asarray(tenths_c, dtype=np.int64)
    out = (9 * t + 1625) // 50
    return int(out) if out.ndim == 0 else out


def first_tenth_reporting(k):
    """Smallest integer tenth of C whose reported F is >= k."""
    k = np.asarray(k, dtype=np.int64)
    num = 50 * k - 1625
    out = -((-num) // 9)  # ceil(num / 9) for integers
    return int(out) if out.ndim == 0 else out


def exact_lower_edge_f(k):
    """Continuous F above which the reported value is >= k: 9 (t_lo(k) - 0.5) / 50 + 32."""
    t = np.asarray(first_tenth_reporting(k), dtype=np.float64)
    out = 9.0 * (t - 0.5) / 50.0 + 32.0
    return float(out) if out.ndim == 0 else out


def tenths_to_next_report(tenths_c):
    """Number of tenth-C steps from ``t`` until the reported F increases (1, 2 or 3 ... never 0)."""
    t = np.asarray(tenths_c, dtype=np.int64)
    out = first_tenth_reporting(reported_f(t) + 1) - t
    return int(out) if np.ndim(out) == 0 else out


def tenths_owned(k):
    """How many tenths of C report exactly k (5 or 6)."""
    k = np.asarray(k, dtype=np.int64)
    out = first_tenth_reporting(k + 1) - first_tenth_reporting(k)
    return int(out) if out.ndim == 0 else out
