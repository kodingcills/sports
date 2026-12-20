"""Fixed-Kelly sizing of Component A's quotes (secondary diagnostic row ``s4_A_kelly``).

One joint ``kelly.solve_event`` per event snapshot over Component A's candidate quotes: a YES bid at ``b`` is a
YES purchase at ``b``, a NO bid (YES offer at ``a``) a NO purchase at ``1 - a``; probability = the normalised
stack vector Component A uses (no shrink), fee 0 (maker), bankroll and depth cap from the frozen M4 Kelly
diagnostic. Sizes are floored to whole contracts; a size of 0 posts nothing (``KellyConfig.min_size = 1``).

Admission keeps Component A's order (expected edge x fill probability) and its exposure rule: each order is
clipped down to the largest size ``amm.fits_caps`` accepts given the held position and the orders already admitted,
so the $3.00 event / 3-contract bracket / portfolio caps bound every fill subset exactly as for unit sizes.

Known property (stated before scoring): when Component A quotes both sides of one bracket (``bid < ask``) the
pair YES at ``b`` + NO at ``1 - a`` pays $1 for ``1 - (a - b)`` in every outcome, so the joint solve sizes it
to the depth cap and Component A's caps decide the size. That is why this row is a diagnostic only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from sports.backtest.kelly import solve_event
from sports.v2 import amm
from sports.v2.config import AMMConfig

from .config import FixedKelly


def kelly_sizes(quotes, p: np.ndarray, k: FixedKelly) -> dict:
    """``{(bracket, side): whole contracts}`` for the quotes of one event snapshot (0 if nothing is sized)."""
    n = len(p)
    yes_ok, no_ok = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    price_y, price_n = np.full(n, 0.5), np.full(n, 0.5)
    for q in quotes:
        if q.side == 1:
            yes_ok[q.bracket], price_y[q.bracket] = True, q.price_cents / 100.0
        else:
            no_ok[q.bracket], price_n[q.bracket] = True, q.price_cents / 100.0
    pp = np.asarray(p, dtype="float64")
    pp = pp / pp.sum()
    y, nn, _ = solve_event(pp, price_y, price_n, yes_ok, no_ok, k.bankroll, k.depth_cap, fee_rate=k.fee_rate)
    out = {}
    for j in range(n):
        if yes_ok[j]:
            out[(j, 1)] = _floor(y[j], k.depth_cap)
        if no_ok[j]:
            out[(j, -1)] = _floor(nn[j], k.depth_cap)
    return out


def _floor(x: float, cap: int) -> int:
    if x is None or not math.isfinite(float(x)) or x <= 0:
        return 0
    return int(min(cap, math.floor(float(x) + 1e-9)))


@dataclass
class KellySizer:
    """Callable for ``sports.v2.backtest.simulate(..., sizer=...)``; keeps counters for the report."""

    k: FixedKelly
    solver_errors: int = 0
    events: int = 0
    kelly_zero: int = 0
    clipped: int = 0
    sizes: dict = field(default_factory=dict)  # admitted size -> count

    def __call__(self, quotes, p, held: amm.Position, cfg: AMMConfig, other_events_wc: int = 0,
                 portfolio_cap: int | None = None) -> list:
        self.events += 1
        if not quotes:
            return []
        try:
            want = kelly_sizes(quotes, p, self.k)
        except Exception:  # noqa: BLE001 -- a failed solve posts unit sizes (Component A's own rule)
            self.solver_errors += 1
            want = {(q.bracket, q.side): max(1, amm.order_size(cfg)) for q in quotes}
        chosen: list[tuple] = []
        out = []
        for q in quotes:
            s = int(want.get((q.bracket, q.side), 0))
            if s <= 0:
                self.kelly_zero += 1
                continue
            s0 = s
            while s > 0:
                ok, _ = amm.fits_caps(held, chosen, (q.bracket, q.side, s, q.price_cents), cfg, other_events_wc,
                                      portfolio_cap)
                if ok:
                    break
                s -= 1
            if s <= 0:
                continue
            if s < s0:
                self.clipped += 1
            chosen.append((q.bracket, q.side, s, q.price_cents))
            out.append((q, s))
            self.sizes[s] = self.sizes.get(s, 0) + 1
        return out

    def stats(self) -> dict:
        return {"events": self.events, "solver_errors": self.solver_errors, "kelly_zero_quotes": self.kelly_zero,
                "clipped_by_caps": self.clipped, "admitted_size_counts": {str(k): v for k, v in sorted(self.sizes.items())}}
