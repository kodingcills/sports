"""Simplex-aware logit market maker over a mutually exclusive n-bracket event.

Reservation prices
------------------
The calibrated event vector ``p`` (frozen M3 hybrid stack, sums to 1) is moved into softmax coordinates
``theta = log p``. Holding net YES inventory ``q`` (contracts per bracket; a NO contract is ``-1`` YES plus
one dollar) gives settlement P&L ``q . Y`` with covariance ``q' J q``, ``J = diag(p) - p p'`` (the multinomial
covariance, which is also the Jacobian of softmax). The inventory-averse shift is

    theta' = theta - gamma * J q,      r = (1 - n eps) softmax(theta') + eps

so long YES on bracket b lowers b's reservation price and raises every other bracket's (they hedge b), and the
reservation vector always lies strictly inside the simplex: ``eps <= r_i <= 1 - (n - 1) eps`` and ``sum r = 1``.

Quotes
------
Half-spread ``h_i = max(tick, c0 + c1 r_i (1 - r_i)) + premium`` (variance scaled, 1c floor, plus the empirical
adverse-selection premium of the time bucket). Targets ``floor(center - h)`` / ``ceil(center + h)`` in cents are
quantised by ``post_only_bid`` / ``post_only_ask`` onto the 1c grid ``[1, 99]``: a bid is always ``< best ask``
and an ask always ``> best bid`` (never crossing: post-only), at most ``improve_ticks`` inside the touch and at
most ``max_depth_ticks`` behind it, and ``bid < ask``. Those integer functions take an ``ops`` namespace so the
Z3 proofs execute this exact code on symbolic integers.

Exposure
--------
Positions are held per bracket and side in integer cents. ``worst_case_loss_cents`` is the largest settlement
loss over the n mutually exclusive outcomes. ``fits_caps`` bounds the loss of the held position plus **any
subset** of the resting orders and the candidate (per outcome, each resting order adds only its loss-increasing
part, so orders that hedge each other are never credited against each other) and accepts the candidate only if
the event worst case, the per-bracket one-sided contract cap and the portfolio worst case stay within limits.

Router
------
For each bracket with a direct quote, the passive synthetic route (NO bids on every other bracket for a YES
view; YES bids on every other bracket for a NO view) replaces the direct order when the book's passive
synthetic cost undercuts the direct touch by at least a tick and the routed legs' expected net edge (edge x
queue-position fill probability) exceeds the direct order's. Nothing is ever taken.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import simplex
from .config import AMMConfig, MAX_PRICE_CENTS, MIN_PRICE_CENTS


# ---------------------------------------------------------------- symbolic-execution helpers
class IntOps:
    """Concrete integer / boolean operations (the Z3 suite swaps in a symbolic twin)."""

    @staticmethod
    def imin(a, b):
        return a if a <= b else b

    @staticmethod
    def imax(a, b):
        return a if a >= b else b

    @staticmethod
    def ite(c, a, b):
        return a if c else b

    @staticmethod
    def And(*xs):
        return all(xs)

    @staticmethod
    def Or(*xs):
        return any(xs)

    @staticmethod
    def Not(x):
        return not x


# ---------------------------------------------------------------- reservation prices
def jacobian(p: Sequence[float]) -> np.ndarray:
    """Multinomial covariance / softmax Jacobian ``diag(p) - p p'``."""
    v = np.asarray(p, dtype="float64")
    return np.diag(v) - np.outer(v, v)


def reservation(p: Sequence[float], q: Sequence[float] | None, cfg: AMMConfig) -> np.ndarray:
    """Coherent reservation prices: softmax of ``log p - gamma J q``, floored strictly inside (0, 1)."""
    v = np.asarray(p, dtype="float64")
    n = len(v)
    if n < 2 or not np.all(np.isfinite(v)):
        raise ValueError("reservation needs a finite vector of at least two brackets")
    v = np.clip(v, cfg.prob_floor, None)
    v = v / v.sum()
    theta = np.log(v)
    if cfg.use_jacobian and q is not None:
        qq = np.nan_to_num(np.asarray(q, dtype="float64"), nan=0.0, posinf=0.0, neginf=0.0)
        theta = theta - cfg.gamma * (jacobian(v) @ qq)
    theta = theta - theta.max()
    theta = np.clip(theta, -cfg.logit_clip, 0.0)
    e = np.exp(theta)
    s = e / e.sum()
    eps = cfg.prob_floor
    return (1.0 - n * eps) * s + eps


def half_spread(r: np.ndarray, premium: float, cfg: AMMConfig) -> np.ndarray:
    """``max(tick, c0 + c1 r (1 - r)) + premium`` (dollars); premium is clipped at >= 0."""
    r = np.asarray(r, dtype="float64")
    base = np.maximum(0.01, cfg.half_spread_base + cfg.half_spread_var * r * (1.0 - r))
    prem = premium if (premium is not None and np.isfinite(premium) and premium > 0) else 0.0
    return base + prem


# ---------------------------------------------------------------- post-only grid (integer cents)
def post_only_bid(target, best_bid, best_ask, improve, depth, ops=IntOps):
    """YES bid in cents and whether it may be posted.

    Never crosses (``< best_ask``), at most ``improve`` ticks above the best bid, at most ``depth`` ticks below
    it, on the grid ``[MIN_PRICE_CENTS, MAX_PRICE_CENTS]``; the book must be two-sided and uncrossed."""
    hi = ops.imin(ops.imin(best_ask - 1, best_bid + improve), MAX_PRICE_CENTS)
    lo = ops.imax(best_bid - depth, MIN_PRICE_CENTS)
    px = ops.imin(target, hi)
    book_ok = ops.And(best_bid >= MIN_PRICE_CENTS, best_ask <= MAX_PRICE_CENTS, best_bid < best_ask)
    ok = ops.And(book_ok, px >= lo, px >= MIN_PRICE_CENTS, px <= MAX_PRICE_CENTS, px < best_ask)
    return px, ok


def post_only_ask(target, best_bid, best_ask, improve, depth, ops=IntOps):
    """YES ask in cents (= our NO bid at ``100 - ask``) and whether it may be posted (mirror of the bid)."""
    lo = ops.imax(ops.imax(best_bid + 1, best_ask - improve), MIN_PRICE_CENTS)
    hi = ops.imin(best_ask + depth, MAX_PRICE_CENTS)
    px = ops.imax(target, lo)
    book_ok = ops.And(best_bid >= MIN_PRICE_CENTS, best_ask <= MAX_PRICE_CENTS, best_bid < best_ask)
    ok = ops.And(book_ok, px <= hi, px >= MIN_PRICE_CENTS, px <= MAX_PRICE_CENTS, px > best_bid)
    return px, ok


def post_only_pair(t_bid, t_ask, best_bid, best_ask, improve, depth, ops=IntOps):
    """Both sides; a pair that would not satisfy ``bid < ask`` posts neither side."""
    b, ok_b = post_only_bid(t_bid, best_bid, best_ask, improve, depth, ops)
    a, ok_a = post_only_ask(t_ask, best_bid, best_ask, improve, depth, ops)
    pair_ok = ops.Or(ops.Not(ops.And(ok_b, ok_a)), b < a)
    return b, ops.And(ok_b, pair_ok), a, ops.And(ok_a, pair_ok)


def to_cents_floor(x: float) -> int:
    return int(math.floor(x * 100.0 + 1e-9))


def to_cents_ceil(x: float) -> int:
    return int(math.ceil(x * 100.0 - 1e-9))


# ---------------------------------------------------------------- exposure (integer cents)
@dataclass
class Position:
    """Held contracts and their total cost (cents) per bracket and side."""

    n: int
    yes_n: list = field(default_factory=list)
    yes_cost: list = field(default_factory=list)
    no_n: list = field(default_factory=list)
    no_cost: list = field(default_factory=list)

    def __post_init__(self):
        for name in ("yes_n", "yes_cost", "no_n", "no_cost"):
            if not getattr(self, name):
                setattr(self, name, [0] * self.n)

    def copy(self) -> "Position":
        return Position(self.n, list(self.yes_n), list(self.yes_cost), list(self.no_n), list(self.no_cost))

    def add(self, j: int, side: int, size: int, price_cents: int) -> "Position":
        """Add a fill: ``side`` +1 = YES bought at ``price_cents``; -1 = NO bought at ``100 - price_cents``."""
        out = self.copy()
        if side == 1:
            out.yes_n[j] = out.yes_n[j] + size
            out.yes_cost[j] = out.yes_cost[j] + size * price_cents
        else:
            out.no_n[j] = out.no_n[j] + size
            out.no_cost[j] = out.no_cost[j] + size * (100 - price_cents)
        return out

    def net_yes(self) -> list:
        return [self.yes_n[j] - self.no_n[j] for j in range(self.n)]


def payout_cents(pos: Position, k, ite=None):
    tot = 0
    for j in range(pos.n):
        tot = tot + 100 * pos.yes_n[j] * simplex.yes_payoff(k, j, ite) + 100 * pos.no_n[j] * simplex.no_payoff(k, j, ite)
    return tot


def outcome_losses_cents(pos: Position) -> list:
    """Settlement loss (cost - payout, cents) for each of the n outcomes."""
    cost = sum(pos.yes_cost) + sum(pos.no_cost)
    return [cost - payout_cents(pos, k) for k in range(pos.n)]


def worst_case_loss_cents(pos: Position, ops=IntOps):
    ls = outcome_losses_cents(pos)
    w = ls[0]
    for x in ls[1:]:
        w = ops.imax(w, x)
    return w


def order_loss_cents(order: tuple, k, ite=None):
    """Settlement loss (cost - payout, cents) of one order ``(bracket, side, size, price_cents)`` if it fully fills
    and bracket ``k`` settles YES."""
    j, side, size, px = order
    if side == 1:
        return size * px - 100 * size * simplex.yes_payoff(k, j, ite)
    return size * (100 - px) - 100 * size * simplex.no_payoff(k, j, ite)


def conservative_losses_cents(held: Position, resting: Sequence[tuple], ops=IntOps) -> list:
    """Per-outcome loss bound valid for **every** subset of the resting orders filling (fully or partly): the held
    loss plus, for each resting order, only its loss-increasing part ``max(0, loss)``. Counting resting orders as
    filled is not enough: two orders that hedge each other may not both fill."""
    base = outcome_losses_cents(held)
    out = []
    for k in range(held.n):
        tot = base[k]
        for r in resting:
            tot = tot + ops.imax(0, order_loss_cents(r, k))
        out.append(tot)
    return out


def conservative_worst_case_cents(held: Position, resting: Sequence[tuple] = (), ops=IntOps):
    ls = conservative_losses_cents(held, resting, ops)
    w = ls[0]
    for x in ls[1:]:
        w = ops.imax(w, x)
    return w


def fits_caps(held: Position, resting: Sequence[tuple], order: tuple, cfg: AMMConfig, other_events_wc=0,
              portfolio_cap=None, ops=IntOps):
    """Accept ``order = (bracket, side, size, price_cents)`` only if, for every subset of the resting orders and the
    new order that may fill, the event worst-case loss, the per-bracket one-sided cap and the portfolio worst case
    stay within their limits (``conservative_worst_case_cents``).

    Returns ``(ok, conservative_worst_case_after)``."""
    j, side, size, px = order
    pos = held
    for (jj, ss, zz, pp) in resting:
        pos = pos.add(jj, ss, zz, pp)
    after = pos.add(j, side, size, px)
    wc = conservative_worst_case_cents(held, list(resting) + [order], ops)
    # per-bracket cap: |net YES| with resting orders counted on their own side (each side separately)
    long_j = after.yes_n[j]
    short_j = after.no_n[j]
    side_room = ops.ite(side == 1, long_j - held.no_n[j], short_j - held.yes_n[j])
    cap_p = cfg.max_event_loss_cents * 4 if portfolio_cap is None else portfolio_cap
    ok = ops.And(size >= 0, px >= MIN_PRICE_CENTS, px <= MAX_PRICE_CENTS,
                 wc <= cfg.max_event_loss_cents,
                 side_room <= cfg.max_bracket_contracts,
                 other_events_wc + wc <= cap_p)
    return ok, wc


def order_size(cfg: AMMConfig, room: float | int | None = None) -> int:
    """Contracts for one order: ``min(order_size, room)`` clipped at 0; NaN / None / negative room -> 0."""
    base = int(cfg.order_size) if cfg.order_size and cfg.order_size > 0 else 0
    if room is None:
        return base
    try:
        r = float(room)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(r) or r <= 0:
        return 0
    return max(0, min(base, int(math.floor(r))))


# ---------------------------------------------------------------- quoting an event snapshot
@dataclass(frozen=True)
class Quote:
    bracket: int
    side: int          # +1 YES bid, -1 NO bid (YES ask)
    price_cents: int   # YES price of the resting order
    value: float       # skewed model value of YES (dollars) used for the edge
    edge: float        # dollars per contract vs the value
    queue: int         # ticks relative to the touch (+ = inside / improving, 0 = join, - = behind)
    route: str         # "direct" or "synthetic"
    fill_prob: float = 0.0


DEFAULT_FILL_PRIOR = {1: 0.65, 0: 0.50, -1: 0.30, -2: 0.20, -3: 0.15}


def fill_prob(queue: int, table: dict | None = None) -> float:
    t = table or DEFAULT_FILL_PRIOR
    q = max(-3, min(1, int(queue)))
    return float(t.get(q, DEFAULT_FILL_PRIOR[q]))


def _bid_quote(j, center, h, bb, ba, cfg: AMMConfig, route="direct", min_edge=None) -> Quote | None:
    px, ok = post_only_bid(to_cents_floor(center - h), bb, ba, cfg.improve_ticks, cfg.max_depth_ticks)
    if not ok:
        return None
    edge = center - px / 100.0
    if edge < (cfg.min_edge if min_edge is None else min_edge) - 1e-12:
        return None
    return Quote(j, 1, int(px), float(center), float(edge), int(px - bb), route)


def _ask_quote(j, center, h, bb, ba, cfg: AMMConfig, route="direct", min_edge=None) -> Quote | None:
    px, ok = post_only_ask(to_cents_ceil(center + h), bb, ba, cfg.improve_ticks, cfg.max_depth_ticks)
    if not ok:
        return None
    edge = px / 100.0 - center
    if edge < (cfg.min_edge if min_edge is None else min_edge) - 1e-12:
        return None
    return Quote(j, -1, int(px), float(center), float(edge), int(ba - px), route)


def quote_event(p: Sequence[float], yes_bid_c: Sequence[int], yes_ask_c: Sequence[int], quotable: Sequence[bool],
                held: Position, cfg: AMMConfig, premium: float = 0.0, fill_table: dict | None = None
                ) -> dict:
    """All candidate quotes for one event snapshot (before exposure caps).

    ``yes_bid_c`` / ``yes_ask_c``: touch in integer cents; ``quotable``: two-sided fresh book per bracket.
    Returns ``{"r", "center", "h", "signal", "quotes"}``; quotes are sorted by expected edge (edge x fill prob)."""
    n = len(p)
    bb = [int(x) for x in yes_bid_c]
    ba = [int(x) for x in yes_ask_c]
    q = held.net_yes()
    r = reservation(p, q, cfg)
    if cfg.use_simplex_skew:
        sig = simplex.mispricing_signal(np.array(bb) / 100.0, np.array(ba) / 100.0, cfg.projection)
    else:
        sig = np.zeros(n)
    center = r + cfg.simplex_kappa * sig if cfg.use_simplex_skew else r.copy()
    h = half_spread(r, premium, cfg)
    quotes: list[Quote] = []
    for j in range(n):
        if not quotable[j]:
            continue
        qb = _bid_quote(j, center[j], h[j], bb[j], ba[j], cfg)
        qa = _ask_quote(j, center[j], h[j], bb[j], ba[j], cfg)
        if not cfg.two_sided and qb is not None and qa is not None:
            if qb.edge >= qa.edge:
                qa = None
            else:
                qb = None
        for x in (qb, qa):
            if x is not None:
                quotes.append(x)
    if cfg.use_router and all(quotable):
        quotes = route_synthetic(quotes, center, h, bb, ba, cfg, fill_table)
    quotes = [Quote(**{**x.__dict__, "fill_prob": fill_prob(x.queue, fill_table)}) for x in quotes]
    quotes.sort(key=lambda x: (-(x.edge * x.fill_prob), x.bracket, x.side))
    return {"r": r, "center": center, "h": h, "signal": sig, "quotes": quotes}


def route_synthetic(quotes: list, center, h, bb, ba, cfg: AMMConfig, fill_table: dict | None = None) -> list:
    """Passive synthetic-side router (never takes).

    For a direct YES bid on b: if the passive synthetic YES cost ``1 - sum_{j!=b} ask_j`` is at least a tick
    below the direct touch bid, the legs (NO bids at the touch-or-better on every j != b with non-negative leg
    edge) are compared with the direct order on expected edge (edge x queue fill probability); the better route
    is kept. Mirror for a direct NO bid on b with legs = YES bids on j != b."""
    n = len(bb)
    yb, ya = np.array(bb) / 100.0, np.array(ba) / 100.0
    syn_yes, syn_no = simplex.passive_synthetic_costs(yb, ya)
    have = {(x.bracket, x.side): x for x in quotes}
    out = dict(have)
    for (j, side), x in sorted(have.items()):
        if side == 1:
            gap = yb[j] - syn_yes[j]
            leg_side, legs_br = -1, [k for k in range(n) if k != j]
        else:
            gap = (1.0 - ya[j]) - syn_no[j]
            leg_side, legs_br = 1, [k for k in range(n) if k != j]
        if gap < 0.01 - 1e-12:
            continue
        legs = []
        for k in legs_br:
            if (k, -leg_side) in out:  # never quote against our own direct view on a leg bracket
                continue
            mk = _ask_quote if leg_side == -1 else _bid_quote
            lq = mk(k, center[k], h[k], bb[k], ba[k], cfg, route="synthetic", min_edge=0.0)
            if lq is not None:
                legs.append(lq)
        if not legs:
            continue
        ev_direct = x.edge * fill_prob(x.queue, fill_table)
        ev_legs = sum(lq.edge * fill_prob(lq.queue, fill_table) for lq in legs)
        if ev_legs > ev_direct + 1e-12:
            out.pop((j, side), None)
            for lq in legs:
                out.setdefault((lq.bracket, lq.side), lq)
    return list(out.values())


def select_orders(quotes: Sequence[Quote], held: Position, cfg: AMMConfig, other_events_wc: int = 0,
                  portfolio_cap: int | None = None) -> list:
    """Greedy, expected-edge-ordered admission under the exposure caps (any subset of the admitted orders may
    fill; ``fits_caps`` bounds every such subset)."""
    chosen: list[tuple] = []
    out = []
    for x in quotes:
        size = order_size(cfg)
        if size <= 0:
            continue
        order = (x.bracket, x.side, size, x.price_cents)
        ok, _ = fits_caps(held, chosen, order, cfg, other_events_wc, portfolio_cap)
        if ok:
            chosen.append(order)
            out.append((x, size))
    return out
