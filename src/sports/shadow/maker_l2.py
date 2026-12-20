"""Milestone-4 pre-registered maker rule on live L2 data: pure functions, no I/O (paper only).

The rule is the live counterpart of the development simulator (``analysis.dev_stats.maker_orders`` /
``maker_fills``), so the realism gate compares like with like:

* **Entry** (``decide``): at an entry anchor (06:00, 10:00, 14:00 local on the market's own climate date;
  17:00 is excluded) with a two-sided book, best YES bid ``b``, best YES ask ``a`` and raw mid
  ``m = (a + b) / 2``: if ``p > m`` and ``p - b >= theta`` rest one YES bid at ``b``; else if ``p < m`` and
  ``a - p >= theta`` rest one NO bid at ``1 - a`` (an offer to sell YES at ``a``). ``p`` is the frozen
  hybrid stack probability, used directly (no shrink toward the market).
* **Rest**: ``rest_minutes`` after posting, pulled during the :51-:56 ASOS / METAR window
  (``in_cancel_window``) and re-posted at the same price afterwards while the rest window is open.
* **Strict trade-through fills** (``trade_fills`` / ``book_fills``): a YES bid at ``b`` fills only on a
  print strictly below ``b`` or a book whose best YES ask is strictly below ``b``; a NO bid (YES offer at
  ``a``) only on a print strictly above ``a`` or a book whose best YES bid is strictly above ``a``. A
  touch (equality) never fills; prints / books inside the cancel window or outside the rest window are
  ignored (``order_live_at``).
* **Markouts** (``markout``): ``side * (mid_yes(t_fill + h) - post_yes_px)`` per contract, side = +1 for
  a YES bid and -1 for a NO bid. Positive = the market moved in our favour after the fill; negative =
  adverse selection. ``mid_move`` is the same against the mid at posting (the simulator's
  ``mid_move_our_side``).
* **Settlement**: maker fee 0, held to settlement: ``net = payoff - cost`` with ``cost = b`` (YES) or
  ``1 - a`` (NO).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from decimal import Decimal
from zoneinfo import ZoneInfo

ONE = Decimal(1)
CANCEL_MINUTES = (51, 52, 53, 54, 55, 56)
YES, NO = 1, -1


def in_cancel_window(ts: dt.datetime, minutes: tuple[int, ...] = CANCEL_MINUTES) -> bool:
    """True from hh:51:00 through hh:56:59 (resting quotes are pulled)."""
    return ts.minute in minutes


def entry_anchors_utc(iana_tz: str, day: dt.date, hours: tuple[int, ...]) -> list[tuple[int, dt.datetime]]:
    """(local hour, UTC instant) of each entry anchor on climate date ``day`` (DST-aware)."""
    tz = ZoneInfo(iana_tz)
    return [(h, dt.datetime.combine(day, dt.time(h), tzinfo=tz).astimezone(dt.timezone.utc)) for h in hours]


def entry_hour_allowed(local_hour: int, allowed: tuple[int, ...], excluded: tuple[int, ...] = (17,)) -> bool:
    return local_hour in allowed and local_hour not in excluded


@dataclass(frozen=True)
class Decision:
    side: int  # +1 YES bid, -1 NO bid, 0 none
    post_yes_px: Decimal | None  # the YES price of the resting order (b for a YES bid, a for a NO bid)
    cost: Decimal | None  # dollars paid per contract if filled (b, or 1 - a)
    mid: Decimal | None
    reason: str


def decide(p: float | None, yes_bid: Decimal | None, yes_ask: Decimal | None, theta: float) -> Decision:
    """The pre-registered join-the-touch rule for one market at one anchor (one contract)."""
    if p is None:
        return Decision(0, None, None, None, "no model probability")
    if yes_bid is None or yes_ask is None:
        return Decision(0, None, None, None, "book not two-sided")
    if yes_ask <= yes_bid:
        return Decision(0, None, None, None, "crossed or locked book")
    b, a = float(yes_bid), float(yes_ask)
    mid = (yes_bid + yes_ask) / 2
    m = float(mid)
    if p > m and p - b >= theta - 1e-12:
        return Decision(YES, yes_bid, yes_bid, mid, f"p {p:.4f} > mid {m:.4f}, p - bid {p - b:.4f} >= {theta}")
    if p < m and a - p >= theta - 1e-12:
        return Decision(NO, yes_ask, ONE - yes_ask, mid, f"p {p:.4f} < mid {m:.4f}, ask - p {a - p:.4f} >= {theta}")
    return Decision(0, None, None, mid, f"edge below theta {theta} at the touch")


@dataclass
class Order:
    order_id: str
    ticker: str
    event_ticker: str
    climate_date: dt.date
    local_hour: int
    side: int
    post_yes_px: Decimal
    cost: Decimal
    p: float
    mid0: Decimal
    posted_ts: dt.datetime
    expires_ts: dt.datetime
    status: str = "resting"  # resting | pulled | filled | expired
    fill_ts: dt.datetime | None = None
    fill_trigger: str | None = None
    fill_ref: str | None = None
    markouts_done: set = field(default_factory=set)


def order_live_at(o: Order, ts: dt.datetime, cancel_minutes: tuple[int, ...] = CANCEL_MINUTES) -> bool:
    """Whether the paper quote is resting in the book at instant ``ts`` (rest window, not pulled)."""
    return o.posted_ts < ts <= o.expires_ts and not in_cancel_window(ts, cancel_minutes)


def trade_fills(o: Order, trade_yes_price: Decimal) -> bool:
    """Strict trade-through: a print exactly at our price (a touch) does not fill."""
    if o.side == YES:
        return trade_yes_price < o.post_yes_px
    return trade_yes_price > o.post_yes_px


def book_fills(o: Order, best_yes_bid: Decimal | None, best_yes_ask: Decimal | None) -> bool:
    """Strict book cross-through: the opposite side must move strictly past our price."""
    if o.side == YES:
        return best_yes_ask is not None and best_yes_ask < o.post_yes_px
    return best_yes_bid is not None and best_yes_bid > o.post_yes_px


def markout(side: int, mid_yes: Decimal, post_yes_px: Decimal) -> Decimal:
    """Per-contract markout in dollars: > 0 favourable, < 0 adverse selection."""
    return side * (mid_yes - post_yes_px)


def mid_move(side: int, mid_yes: Decimal, mid0: Decimal) -> Decimal:
    return side * (mid_yes - mid0)


def settle_net(side: int, cost: Decimal, result: str) -> Decimal:
    """Held-to-settlement net per contract (maker fee 0). ``result`` is the market's 'yes' / 'no'."""
    if result not in ("yes", "no"):
        raise ValueError(f"unsettled result {result!r}")
    win = (result == "yes") if side == YES else (result == "no")
    return (ONE if win else Decimal(0)) - cost
