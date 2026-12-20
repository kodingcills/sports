"""Exact integer model of ``contracts.fees._quadratic_fee``, shared by the Z3 proofs and the differential tests.

A price is ``k / G`` dollars with ``G = arena_score.U = 20000`` (half-centicent grid; every 4-decimal Kalshi
quote is on it). With the fee rate ``rate = rn / rd`` every quantity is an integer multiple of
``1 / D`` dollars, ``D = rd * G**2``:

    raw_n  = M * rn * C * k * (G - k)            (M * rate * C * P * (1 - P))
    pc_n   = C * k * rd * G                      (position cost C * P)
    fee_n  = ceil((raw_n + pc_n) / u_n) * u_n - pc_n   if raw_n > 0 else 0,   u_n = unit * D
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

from sports.backtest import arena_score
from sports.contracts import fees

G = arena_score.U
TAKER = Fraction(fees.TAKER_FEE_RATE)
MAKER = Fraction(fees.MAKER_FEE_RATE)


def denom(rate: Fraction) -> int:
    return rate.denominator * G * G


def unit_n(unit: Decimal, rate: Fraction) -> int:
    u = Fraction(unit) * denom(rate)
    assert u.denominator == 1, "fee unit must be a whole number of model units"
    return int(u)


def raw_n(k: int, c: int, rate: Fraction, m: int = 1) -> int:
    return m * rate.numerator * c * k * (G - k)


def pc_n(k: int, c: int, rate: Fraction) -> int:
    return c * k * rate.denominator * G


def fee_n(k: int, c: int, unit: Decimal, rate: Fraction = TAKER, m: int = 1) -> int:
    r = raw_n(k, c, rate, m)
    if r == 0:
        return 0
    u, p = unit_n(unit, rate), pc_n(k, c, rate)
    return -((-(r + p)) // u) * u - p  # ceil((r + p) / u) * u - p


def fee_dollars(k: int, c: int, unit: Decimal, rate: Fraction = TAKER, m: int = 1) -> Fraction:
    return Fraction(fee_n(k, c, unit, rate, m), denom(rate))
