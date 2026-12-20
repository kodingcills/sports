"""Toxicity-timed quoting state machine (one market; paper only).

States: ``IDLE``, ``QUOTING``, ``CANCEL_IN_FLIGHT``, ``TOXIC_WINDOW``, ``STALE_BOOK``, ``KILL_SWITCH``.
Events: ``book_delta``, ``partial_fill``, ``cancel_ack``, ``amend_ack``, ``enter_toxic_window``,
``exit_toxic_window``, ``seq_gap``, ``feed_stale``, ``rate_limit_429``, ``book_resync``, ``restart`` and the
write-budget ``budget_refill`` tick.

Design rules
------------
* **Protective cancels first.** ``enter_toxic_window``, ``seq_gap``, ``feed_stale`` and ``restart`` send a
  cancel for every order not already cancel-requested, in the same transition. New quotes are posted only on a
  ``book_delta`` with a fresh, in-sequence book outside every toxic window, without the kill switch: in
  ``IDLE`` / ``QUOTING``, or in ``CANCEL_IN_FLIGHT`` when the pending cancels are voluntary requotes
  (cancel-replace; ``book_delta`` choice ``cancel_i``).
* **Reserved cancel budget.** ``tokens`` is the write budget left in the current period. A new quote needs
  ``tokens >= n_open + 2`` (it spends one and must leave one cancel per open order, its own included); an amend
  needs ``tokens >= n_open + 1``; a cancel needs only a token, and the invariant ``tokens >= n_open`` (open =
  not yet cancel-requested) guarantees one is always there. ``rate_limit_429`` suspends every non-cancel write
  until the next refill and drops the budget to the reserve: a 429 can never block a protective cancel.
* **Conservative exposure.** Exposure counts the realised position plus the remaining size of *every* resting
  order, including those whose cancel is unacknowledged and those with an amend in flight, so a partial fill
  racing a cancel can never push realised + resting exposure past the cap. Amends never increase size.
* **Idempotent client order ids.** ``next_coid`` only grows; acks for unknown / already-removed orders are
  no-ops; ``guard.PaperGateway`` drops a duplicate client order id.

``explore`` enumerates every reachable state (bounded orders, sizes, budget) under every event interleaving;
the formal suite checks the safety and liveness properties on that graph.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from enum import Enum


class Mode(str, Enum):
    IDLE = "IDLE"
    QUOTING = "QUOTING"
    CANCEL_IN_FLIGHT = "CANCEL_IN_FLIGHT"
    TOXIC_WINDOW = "TOXIC_WINDOW"
    STALE_BOOK = "STALE_BOOK"
    KILL_SWITCH = "KILL_SWITCH"


EVENTS = ("book_delta", "partial_fill", "cancel_ack", "amend_ack", "enter_toxic_window", "exit_toxic_window",
          "seq_gap", "feed_stale", "rate_limit_429", "book_resync", "restart", "budget_refill")
PROTECTIVE = ("enter_toxic_window", "seq_gap", "feed_stale", "restart")
BENIGN = ("cancel_ack", "amend_ack", "exit_toxic_window", "book_resync", "budget_refill", "book_delta")

LIVE, CANCEL_PENDING, AMEND_PENDING = "LIVE", "CANCEL_PENDING", "AMEND_PENDING"


@dataclass(frozen=True)
class SMConfig:
    cap: int = 4                  # max(long, short) exposure in contracts
    order_size: int = 2           # contracts per new quote (partial fills of 1)
    max_orders: int = 3
    write_tokens: int = 6         # budget per refill period
    count_pending_in_exposure: bool = True   # negative-control switch (must stay True)
    reserve_cancel_budget: bool = True       # negative-control switch (must stay True)
    guard_new_quotes: bool = True            # negative-control switch (must stay True)


@dataclass(frozen=True)
class Order:
    coid: int
    side: int        # +1 YES bid, -1 NO bid
    remaining: int
    status: str


@dataclass(frozen=True)
class SMState:
    mode: Mode = Mode.IDLE
    toxic: bool = False
    stale: bool = False
    killed: bool = False
    rate_limited: bool = False
    orders: tuple = ()
    position: int = 0
    tokens: int = 6
    next_coid: int = 0
    quotes_posted: int = 0       # cumulative new quotes (monotone; the checker uses deltas)

    # ---- derived quantities
    def n_open(self) -> int:
        """Orders that still need a cancel to be sent (LIVE or with an amend in flight)."""
        return sum(1 for o in self.orders if o.status != CANCEL_PENDING)

    def n_pending_cancel(self) -> int:
        return sum(1 for o in self.orders if o.status == CANCEL_PENDING)

    def resting(self) -> int:
        return sum(o.remaining for o in self.orders)

    def exposure(self, count_pending: bool = True) -> tuple[int, int]:
        """(long, short): position plus remaining size of resting orders on each side."""
        def keep(o):
            return count_pending or o.status != CANCEL_PENDING
        yes = sum(o.remaining for o in self.orders if o.side == 1 and keep(o))
        no = sum(o.remaining for o in self.orders if o.side == -1 and keep(o))
        return self.position + yes, -self.position + no

    def true_exposure(self) -> int:
        """Realised + resting exposure as the exchange sees it (every resting order can still fill)."""
        lo, sh = self.exposure(True)
        return max(lo, sh)


def initial_state(cfg: SMConfig) -> SMState:
    return SMState(tokens=cfg.write_tokens)


def _settle(s: SMState) -> SMState:
    """Mode from the protective flags, in priority order: kill switch, stale book (its protective cancels drain
    inside ``STALE_BOOK``), cancels in flight (toxic-window pulls and voluntary requotes), toxic window."""
    if s.killed:
        m = Mode.KILL_SWITCH
    elif s.stale:
        m = Mode.STALE_BOOK
    elif s.n_pending_cancel() > 0:
        m = Mode.CANCEL_IN_FLIGHT
    elif s.toxic:
        m = Mode.TOXIC_WINDOW
    elif s.orders:
        m = Mode.QUOTING
    else:
        m = Mode.IDLE
    return replace(s, mode=m)


def _cancel_all(s: SMState) -> SMState:
    """Send a cancel for every open order (one token each; the reserve guarantees the tokens)."""
    out, tok = [], s.tokens
    for o in s.orders:
        if o.status != CANCEL_PENDING and tok >= 1:
            out.append(replace(o, status=CANCEL_PENDING))
            tok -= 1
        else:
            out.append(o)
    return replace(s, orders=tuple(out), tokens=tok)


QUOTE_MODES = (Mode.IDLE, Mode.QUOTING, Mode.CANCEL_IN_FLIGHT)


def quoting_allowed(s: SMState, cfg: SMConfig) -> bool:
    """New quotes / amends only with a fresh in-sequence book, outside toxic windows, no kill switch, no 429.

    ``CANCEL_IN_FLIGHT`` is allowed only for voluntary requote cancels (cancel-replace): a protective cancel
    always comes with a toxic / stale / killed flag, which blocks quoting."""
    if s.rate_limited:
        return False
    if not cfg.guard_new_quotes:
        return True
    return s.mode in QUOTE_MODES and not (s.toxic or s.stale or s.killed)


def can_post(s: SMState, side: int, cfg: SMConfig) -> bool:
    if not quoting_allowed(s, cfg):
        return False
    if len(s.orders) >= cfg.max_orders:
        return False
    need = s.n_open() + 2 if cfg.reserve_cancel_budget else 1
    if s.tokens < need:
        return False
    lo, sh = s.exposure(cfg.count_pending_in_exposure)
    return (lo if side == 1 else sh) + cfg.order_size <= cfg.cap


def can_amend(s: SMState, i: int, cfg: SMConfig) -> bool:
    if not quoting_allowed(s, cfg):
        return False
    if i >= len(s.orders) or s.orders[i].status != LIVE:
        return False
    need = s.n_open() + 1 if cfg.reserve_cancel_budget else 1
    return s.tokens >= need


def book_delta_choices(cfg: SMConfig) -> tuple:
    return (("none", "post_yes", "post_no") + tuple(f"amend_{i}" for i in range(cfg.max_orders))
            + tuple(f"cancel_{i}" for i in range(cfg.max_orders)))


def step(s: SMState, event: str, arg, cfg: SMConfig) -> SMState:
    """One transition. ``arg``: the order index for fills / acks, the controller choice for ``book_delta``."""
    if event == "book_delta":
        if arg in ("post_yes", "post_no"):
            side = 1 if arg == "post_yes" else -1
            if can_post(s, side, cfg):
                o = Order(s.next_coid, side, cfg.order_size, LIVE)
                s = replace(s, orders=s.orders + (o,), tokens=s.tokens - 1, next_coid=s.next_coid + 1,
                            quotes_posted=s.quotes_posted + 1)
        elif isinstance(arg, str) and arg.startswith("amend_"):
            i = int(arg.split("_")[1])
            if can_amend(s, i, cfg):
                os_ = list(s.orders)
                os_[i] = replace(os_[i], status=AMEND_PENDING)
                s = replace(s, orders=tuple(os_), tokens=s.tokens - 1)
        elif isinstance(arg, str) and arg.startswith("cancel_"):
            # voluntary requote cancel (cancel-replace); uses one reserved token, which it also frees
            i = int(arg.split("_")[1])
            if i < len(s.orders) and s.orders[i].status != CANCEL_PENDING and s.tokens >= 1:
                os_ = list(s.orders)
                os_[i] = replace(os_[i], status=CANCEL_PENDING)
                s = replace(s, orders=tuple(os_), tokens=s.tokens - 1)
        return _settle(s)
    if event == "partial_fill":
        if arg is None or arg >= len(s.orders):
            return s
        o = s.orders[arg]
        rest = o.remaining - 1
        os_ = list(s.orders)
        if rest <= 0:
            os_.pop(arg)
        else:
            os_[arg] = replace(o, remaining=rest)
        return _settle(replace(s, orders=tuple(os_), position=s.position + o.side))
    if event == "cancel_ack":
        if arg is None or arg >= len(s.orders) or s.orders[arg].status != CANCEL_PENDING:
            return s  # idempotent: unknown / already removed / not cancel-requested -> no-op
        os_ = list(s.orders)
        os_.pop(arg)
        return _settle(replace(s, orders=tuple(os_)))
    if event == "amend_ack":
        if arg is None or arg >= len(s.orders) or s.orders[arg].status != AMEND_PENDING:
            return s
        os_ = list(s.orders)
        os_[arg] = replace(os_[arg], status=LIVE)
        return _settle(replace(s, orders=tuple(os_)))
    if event == "enter_toxic_window":
        return _settle(_cancel_all(replace(s, toxic=True)))
    if event == "exit_toxic_window":
        return _settle(replace(s, toxic=False))
    if event in ("seq_gap", "feed_stale"):
        return _settle(_cancel_all(replace(s, stale=True)))
    if event == "restart":
        # local state is rebuilt from the client-order-id journal; every known order is mass-cancelled and the
        # kill switch holds until all acks are in and the book is resynced
        return _settle(_cancel_all(replace(s, killed=True, stale=True)))
    if event == "rate_limit_429":
        floor = s.n_open() if cfg.reserve_cancel_budget else 0
        return _settle(replace(s, rate_limited=True, tokens=min(s.tokens, floor)))
    if event == "budget_refill":
        return _settle(replace(s, tokens=cfg.write_tokens, rate_limited=False))
    if event == "book_resync":
        s = replace(s, stale=False)
        if s.killed and s.n_pending_cancel() == 0:
            s = replace(s, killed=False)
        return _settle(s)
    raise ValueError(f"unknown event {event!r}")


def event_args(event: str, cfg: SMConfig) -> tuple:
    if event == "book_delta":
        return book_delta_choices(cfg)
    if event in ("partial_fill", "cancel_ack", "amend_ack"):
        return tuple(range(cfg.max_orders))
    return (None,)


def canonical(s: SMState) -> tuple:
    """Hash key: client order ids renumbered by rank, the cumulative quote counter dropped (the policy depends
    on neither, so the abstraction is exact for every property checked)."""
    os_ = tuple((i, o.side, o.remaining, o.status) for i, o in enumerate(s.orders))
    return (s.mode, s.toxic, s.stale, s.killed, s.rate_limited, os_, s.position, s.tokens)


def explore(cfg: SMConfig, max_states: int = 2_000_000) -> dict:
    """Breadth-first enumeration of every reachable state under every event / argument interleaving.

    Returns ``{"states": {key: state}, "edges": [(key, event, arg, key2, posted)], "n_states", "n_edges"}``;
    ``posted`` is the number of new quotes on that transition."""
    s0 = initial_state(cfg)
    k0 = canonical(s0)
    states = {k0: s0}
    edges = []
    dq = deque([k0])
    while dq:
        k = dq.popleft()
        s = states[k]
        for ev in EVENTS:
            for a in event_args(ev, cfg):
                t = step(s, ev, a, cfg)
                kt = canonical(t)
                edges.append((k, ev, a, kt, t.quotes_posted - s.quotes_posted))
                if kt not in states:
                    states[kt] = replace(t, quotes_posted=0, next_coid=len(t.orders))
                    dq.append(kt)
                    if len(states) > max_states:
                        raise RuntimeError("state space bound exceeded")
    return {"states": states, "edges": edges, "n_states": len(states), "n_edges": len(edges)}
