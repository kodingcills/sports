"""Exact multinomial Kelly over an event's mutually exclusive brackets (Milestone 3, SPEC 12.6).

For one event snapshot with K brackets (exactly one resolves YES) and model probabilities ``p``, buy
``y_i`` YES contracts at the ask ``a_i`` and/or ``n_i`` NO contracts at ``1 - b_i``. Wealth if bracket
``j`` wins, starting from a notional bankroll ``B``:

    W_j = B - sum_i (y_i c^Y_i + n_i c^N_i) + y_j + sum_{i != j} n_i,
    c^Y_i = a_i + r a_i (1 - a_i),   c^N_i = (1 - b_i) + r b_i (1 - b_i)     (r = 0.07 taker fee rate)

``max_x sum_j p_j log W_j`` subject to ``0 <= y_i, n_i <= depth_cap`` is concave; it is solved for all
K brackets jointly (both sides) with ``scipy.optimize.minimize`` (L-BFGS-B, analytic gradient), then
rounded down to whole contracts. Execution P&L always uses the exact whole-cent fee on the rounded
size (``fees.taker_fee``), never the smooth fee used inside the optimiser.

Baker-McHale shrinkage (Baker & McHale 2013, optimal Kelly under parameter uncertainty): the model's
edge over the market mid is shrunk by ``s = E^2 / (E^2 + V)`` before solving, with
``E^2 = sum_i (p_i - m_i)^2`` and ``V = sum_i var_i`` the across-model variance of the base models'
bracket probabilities (ensemble spread). ``p_shrunk = m + s (p - m)`` stays on the simplex.

Cross-city synoptic cap: weather regimes are shared across NYC/CHI/DEN/AUS/MIA, so the positions of
all cities at the same (climate date, decision anchor) are scaled down together until their summed
worst-case loss is at most ``synoptic_cap`` dollars.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize

FEE_RATE = 0.07


@dataclass(frozen=True)
class KellyConfig:
    bankroll: float = 50.0  # USD notional per event snapshot, not compounded
    depth_cap: int = 10  # contracts per bracket and side (historical candles carry no depth)
    synoptic_cap: float = 60.0  # USD summed worst-case loss across cities per (date, anchor)
    shrink: str = "baker_mchale"
    min_size: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


def shrink_baker_mchale(p: np.ndarray, mid: np.ndarray, var: np.ndarray) -> tuple[np.ndarray, float]:
    e2 = float(np.sum((p - mid) ** 2))
    v = float(np.sum(np.nan_to_num(var, nan=0.0)))
    s = e2 / (e2 + v) if e2 + v > 0 else 0.0
    return mid + s * (p - mid), s


def solve_event(p: np.ndarray, ask: np.ndarray, bid: np.ndarray, yes_ok: np.ndarray, no_ok: np.ndarray,
                bankroll: float, cap: int, fee_rate: float = FEE_RATE) -> tuple[np.ndarray, np.ndarray, float]:
    """Continuous joint log-optimal (YES, NO) sizes per bracket; returns (y, n, expected log growth).

    ``fee_rate`` defaults to the taker rate; a maker (fee 0) passes 0 with its resting prices as
    ``ask`` (YES bid price paid) and ``bid`` (the YES price a NO bid sells at)."""
    K = len(p)
    cy = ask + fee_rate * ask * (1 - ask)
    cn = (1 - bid) + fee_rate * bid * (1 - bid)
    ub_y = np.where(yes_ok, float(cap), 0.0)
    ub_n = np.where(no_ok, float(cap), 0.0)
    if not (ub_y.any() or ub_n.any()):
        return np.zeros(K), np.zeros(K), 0.0

    def wealth(x):
        y, n = x[:K], x[K:]
        cost = y @ cy + n @ cn
        return bankroll - cost + y + (n.sum() - n)  # W_j for each j

    def f(x):
        W = wealth(x)
        if np.any(W <= 0):
            return 1e9, np.zeros_like(x)
        val = -np.sum(p * np.log(W))
        g = p / W  # dU/dW_j
        # dW_j/dy_i = -cy_i + 1[i=j];  dW_j/dn_i = -cn_i + 1[i!=j]
        gy = -(g.sum() * cy) + g
        gn = -(g.sum() * cn) + (g.sum() - g)
        return val, -np.concatenate([gy, gn])

    x0 = np.zeros(2 * K)
    bounds = list(zip(np.zeros(2 * K), np.concatenate([ub_y, ub_n])))
    res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500, "ftol": 1e-12})
    x = np.clip(res.x, 0, np.concatenate([ub_y, ub_n]))
    return x[:K], x[K:], float(-res.fun - np.log(bankroll))


def worst_case_loss(y: np.ndarray, n: np.ndarray, cy: np.ndarray, cn: np.ndarray) -> float:
    cost = float(y @ cy + n @ cn)
    payoff = y + (n.sum() - n)
    return cost - float(payoff.min())
