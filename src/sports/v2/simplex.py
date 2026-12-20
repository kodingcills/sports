"""Mutually exclusive n-bracket simplex: synthetic identities, no-arbitrage bands, projections, mispricing.

An event has ``n`` mutually exclusive, exhaustive brackets (Kalshi MECNET daily-high events: n = 6). Exactly
one bracket settles YES. Prices are YES prices in dollars (or cents: every identity is linear).

Synthetic positions (``k`` = settled bracket):

* synthetic YES on ``b`` = NO on every ``j != b``. Payoff ``sum_{j != b} 1[k != j] = (n - 1) - 1[k != b]``
  which equals ``1[k == b] + (n - 2)``: after paying ``n - 2`` it is exactly one YES on ``b``. Hence
  ``synthetic_yes_cost(b) = sum_{j != b} no_price(j) - (n - 2)``.
* synthetic NO on ``b`` = YES on every ``j != b``. Payoff ``sum_{j != b} 1[k == j] = 1[k != b]``:
  ``synthetic_no_cost(b) = sum_{j != b} yes_price(j)``.

With ask prices these are the taker costs; with our own resting bid prices they are the passive costs. v2 uses
them only passively (dominance and routing), never to take.

No-arbitrage band of a coherent book: ``sum_j yes_bid(j) <= 1 <= sum_j yes_ask(j)``. Direct vs synthetic
dominance: ``yes_ask(b) <= synthetic_yes_cost_ask(b)`` and ``1 - yes_bid(b) <= synthetic_no_cost_ask(b)`` must
hold for every b in a coherent book (both reduce to the band).

Projections onto the probability simplex ``{p >= 0, sum p = 1}``:

* Euclidean (Wang & Carreira-Perpinan 2013): sort ``u`` descending, ``rho = max{j : u_j + (1 - sum_{i<=j}
  u_i) / j > 0}``, ``tau = (sum_{i<=rho} u_i - 1) / rho``, ``p = max(v - tau, 0)``.
* KL / I-projection of positive ``v``: ``p = v / sum v`` (logit / softmax coordinates shift by a constant).

The passive mispricing signal is ``s_j = proj(mid)_j - mid_j``: positive when bracket ``j`` is cheap relative to
the coherent book (the book under-rounds), negative when it is rich (the book over-rounds).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------- payoffs and synthetic identities
def yes_payoff(k, b, ite=None):
    """1 if bracket b settles YES under outcome k. ``ite`` lets Z3 execute the same code symbolically."""
    if ite is None:
        return 1 if k == b else 0
    return ite(k == b, 1, 0)


def no_payoff(k, b, ite=None):
    if ite is None:
        return 0 if k == b else 1
    return ite(k == b, 0, 1)


def synthetic_yes_cost(no_prices: Sequence, b: int):
    """Cost of one synthetic YES on ``b`` from NO prices of every other bracket: sum_{j!=b} no(j) - (n - 2)."""
    n = len(no_prices)
    return sum(no_prices[j] for j in range(n) if j != b) - (n - 2)


def synthetic_no_cost(yes_prices: Sequence, b: int):
    """Cost of one synthetic NO on ``b`` from YES prices of every other bracket: sum_{j!=b} yes(j)."""
    n = len(yes_prices)
    return sum(yes_prices[j] for j in range(n) if j != b)


def synthetic_yes_payoff(k, b: int, n: int, ite=None):
    """Payoff of the synthetic YES basket (NO on every j != b, minus the n - 2 dollar cash leg) at outcome k."""
    return sum(no_payoff(k, j, ite) for j in range(n) if j != b) - (n - 2)


def synthetic_no_payoff(k, b: int, n: int, ite=None):
    return sum(yes_payoff(k, j, ite) for j in range(n) if j != b)


def synthetic_yes_pnl(k, b: int, no_prices: Sequence, ite=None):
    """Settlement P&L of the synthetic YES basket bought at the given NO prices."""
    n = len(no_prices)
    return sum(no_payoff(k, j, ite) - no_prices[j] for j in range(n) if j != b)


def synthetic_no_pnl(k, b: int, yes_prices: Sequence, ite=None):
    n = len(yes_prices)
    return sum(yes_payoff(k, j, ite) - yes_prices[j] for j in range(n) if j != b)


# ---------------------------------------------------------------- band / dominance
def no_arb_band(yes_bid: Sequence[float], yes_ask: Sequence[float], tol: float = 1e-12) -> dict:
    """Coherence of a book: sum(bid) <= 1 <= sum(ask) (with tolerance)."""
    sb, sa = float(np.sum(yes_bid)), float(np.sum(yes_ask))
    return {"sum_bid": sb, "sum_ask": sa, "bid_ok": sb <= 1 + tol, "ask_ok": sa >= 1 - tol,
            "coherent": (sb <= 1 + tol) and (sa >= 1 - tol), "overround": sa - 1.0, "underround": 1.0 - sb}


def dominance(yes_bid: Sequence[float], yes_ask: Sequence[float], tol: float = 1e-12) -> dict:
    """Direct vs synthetic taker dominance per bracket (all must hold in a coherent book).

    ``yes_direct_ok[b]``: buying YES directly at the ask is no dearer than the synthetic from NO asks
    (``no_ask(j) = 1 - yes_bid(j)``). ``no_direct_ok[b]``: buying NO directly (``1 - yes_bid(b)``) is no dearer
    than the synthetic from YES asks."""
    yb, ya = np.asarray(yes_bid, dtype="float64"), np.asarray(yes_ask, dtype="float64")
    n = len(yb)
    no_ask = 1.0 - yb
    syn_yes = np.array([synthetic_yes_cost(no_ask, b) for b in range(n)])
    syn_no = np.array([synthetic_no_cost(ya, b) for b in range(n)])
    return {"syn_yes_cost": syn_yes, "syn_no_cost": syn_no,
            "yes_direct_ok": ya <= syn_yes + tol, "no_direct_ok": (1.0 - yb) <= syn_no + tol}


def passive_synthetic_costs(yes_bid: Sequence[float], yes_ask: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Passive (resting at the touch) synthetic costs.

    Passive YES on b via resting NO bids at ``1 - yes_ask(j)`` on j != b: ``1 - sum_{j!=b} yes_ask(j)``.
    Passive NO on b via resting YES bids at ``yes_bid(j)`` on j != b: ``sum_{j!=b} yes_bid(j)``."""
    yb, ya = np.asarray(yes_bid, dtype="float64"), np.asarray(yes_ask, dtype="float64")
    n = len(yb)
    no_bid = 1.0 - ya
    syn_yes = np.array([synthetic_yes_cost(no_bid, b) for b in range(n)])
    syn_no = np.array([synthetic_no_cost(yb, b) for b in range(n)])
    return syn_yes, syn_no


# ---------------------------------------------------------------- projections
def project_euclid(v: Sequence[float]) -> np.ndarray:
    """Euclidean projection onto the probability simplex (Wang & Carreira-Perpinan 2013).

    Finite inputs only. The output is non-negative; it is renormalised by its own sum so that ``sum == 1``
    holds to within a few ulps (the real-arithmetic correctness of ``rho`` / ``tau`` is proved in Z3)."""
    x = np.asarray(v, dtype="float64")
    if x.ndim != 1 or len(x) == 0 or not np.all(np.isfinite(x)):
        raise ValueError("project_euclid needs a finite 1-d vector")
    u = np.sort(x)[::-1]
    css = np.cumsum(u)
    j = np.arange(1, len(u) + 1)
    cond = u + (1.0 - css) / j > 0
    rho = int(j[cond][-1])
    tau = (css[rho - 1] - 1.0) / rho
    p = np.maximum(x - tau, 0.0)
    s = p.sum()
    if s <= 0:  # cannot happen for finite input (rho >= 1); defensive
        return np.full(len(x), 1.0 / len(x))
    p = p / s
    return p


def project_kl(v: Sequence[float], floor: float = 1e-9) -> np.ndarray:
    """I-projection (KL) of a positive vector onto the simplex: ``v / sum v`` (entries floored at ``floor``)."""
    x = np.asarray(v, dtype="float64")
    if x.ndim != 1 or len(x) == 0 or not np.all(np.isfinite(x)):
        raise ValueError("project_kl needs a finite 1-d vector")
    x = np.maximum(x, floor)
    return x / x.sum()


def project(v: Sequence[float], method: str = "kl") -> np.ndarray:
    if method == "kl":
        return project_kl(v)
    if method == "euclid":
        return project_euclid(v)
    raise ValueError(f"unknown projection {method!r}")


def book_mids(yes_bid: Sequence[float], yes_ask: Sequence[float]) -> np.ndarray:
    yb, ya = np.asarray(yes_bid, dtype="float64"), np.asarray(yes_ask, dtype="float64")
    return (yb + ya) / 2.0


def mispricing_signal(yes_bid: Sequence[float], yes_ask: Sequence[float], method: str = "kl") -> np.ndarray:
    """Per-bracket passive skew ``proj(mid) - mid`` (price units; > 0 = cheap vs the coherent book)."""
    mid = book_mids(yes_bid, yes_ask)
    return project(mid, method) - mid


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))
