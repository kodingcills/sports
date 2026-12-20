"""L2 order book, conservative taker depth walker and passive-maker simulator (paper only).

Kalshi's public order book lists resting *bids* only, on both sides (probe 1): YES bids at price ``p``
and NO bids at price ``q``. A NO bid at ``q`` is a YES offer at ``1 - q`` and vice versa, so

* buying YES walks the NO bids from the highest ``q`` down (YES ask levels ``1 - q`` ascending);
* buying NO walks the YES bids from the highest ``p`` down (NO ask levels ``1 - p`` ascending).

``walk_taker`` fills level by level and charges the exact whole-cent taker fee per level
(``fees.taker_fee``, each level is a separate trade); it never fills more than the displayed depth.

``MakerSimulator`` rests one passive quote per (market, side) and fills it only when a later book shows
the opposite side strictly through the resting price (a touch, i.e. equality, never fills).
Mandatory adverse-selection switch: every resting quote is cancelled, and no new quote is placed, while
``in_adverse_window`` is true: minutes :51-:56 of every hour (routine ASOS/METAR prints) and within
``nwp_guard`` of a scheduled NWP/guidance drop.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, Decimal

from sports.contracts import fees

ONE = Decimal(1)
CENT = Decimal("0.01")
ASOS_WINDOW_MINUTES = range(51, 57)  # :51 .. :56 inclusive
NWP_GUARD = dt.timedelta(minutes=3)


@dataclass(frozen=True)
class Level:
    price: Decimal  # dollars
    qty: int


@dataclass(frozen=True)
class Book:
    ticker: str
    ts: dt.datetime
    yes_bids: tuple[Level, ...]  # sorted best (highest) first
    no_bids: tuple[Level, ...]

    @classmethod
    def from_api(cls, ticker: str, ts: dt.datetime, ob: dict) -> "Book":
        """Parse ``GET /markets/{ticker}/orderbook`` (dollar strings or legacy integer cents)."""

        def levels(dollars_key: str, cents_key: str) -> tuple[Level, ...]:
            raw = ob.get(dollars_key)
            out = []
            if raw:
                for p, q in raw:
                    out.append(Level(Decimal(str(p)), int(Decimal(str(q)).to_integral_value(ROUND_FLOOR))))
            else:
                for p, q in ob.get(cents_key) or []:
                    out.append(Level(Decimal(int(p)) / 100, int(q)))
            out = [lv for lv in out if lv.qty > 0 and Decimal(0) < lv.price < ONE]
            return tuple(sorted(out, key=lambda lv: lv.price, reverse=True))

        return cls(ticker, ts, levels("yes_dollars", "yes"), levels("no_dollars", "no"))

    def yes_asks(self) -> tuple[Level, ...]:
        return tuple(Level(ONE - lv.price, lv.qty) for lv in self.no_bids)  # ascending ask

    def no_asks(self) -> tuple[Level, ...]:
        return tuple(Level(ONE - lv.price, lv.qty) for lv in self.yes_bids)

    def best_yes_bid(self) -> Decimal | None:
        return self.yes_bids[0].price if self.yes_bids else None

    def best_yes_ask(self) -> Decimal | None:
        return ONE - self.no_bids[0].price if self.no_bids else None


@dataclass(frozen=True)
class TakerFill:
    side: str
    requested: int
    filled: int
    cost: Decimal
    fees: Decimal
    vwap: Decimal | None
    levels: tuple[tuple[Decimal, int], ...]

    @property
    def partial(self) -> bool:
        return self.filled < self.requested


def walk_taker(book: Book, side: str, qty: int, limit: Decimal | None = None,
               unit: Decimal = fees.DEFAULT_FEE_UNIT) -> TakerFill:
    """Buy ``qty`` contracts of ``side`` ('yes' / 'no') against displayed depth, never past ``limit``."""
    if side not in ("yes", "no"):
        raise ValueError("side must be 'yes' or 'no'")
    if qty <= 0:
        raise ValueError("qty must be positive")
    asks = book.yes_asks() if side == "yes" else book.no_asks()
    left, cost, fee, used = qty, Decimal(0), Decimal(0), []
    for lv in asks:
        if left == 0:
            break
        if limit is not None and lv.price > limit:
            break
        take = min(left, lv.qty)
        cost += lv.price * take
        fee += fees.taker_fee(lv.price, take, unit=unit)
        used.append((lv.price, take))
        left -= take
    filled = qty - left
    return TakerFill(side, qty, filled, cost, fee, (cost / filled) if filled else None, tuple(used))


def in_adverse_window(ts: dt.datetime, nwp_drops: list[dt.datetime] = (), guard: dt.timedelta = NWP_GUARD) -> bool:
    """True during :51-:56 of any hour (ASOS prints) or within ``guard`` of a scheduled NWP/guidance drop."""
    if ts.minute in ASOS_WINDOW_MINUTES:
        return True
    return any(abs(ts - d) <= guard for d in nwp_drops)


@dataclass
class RestingQuote:
    ticker: str
    side: str  # 'yes' bid or 'no' bid
    price: Decimal
    qty: int
    placed_ts: dt.datetime


@dataclass
class MakerSimulator:
    """Paper passive quoting: place / cancel / fill bookkeeping only. Never sends anything anywhere."""

    edge: Decimal = Decimal("0.03")
    qty: int = 1
    quotes: dict = field(default_factory=dict)
    events: list = field(default_factory=list)

    def step(self, book: Book, p_yes: float | None, nwp_drops: list[dt.datetime] = ()) -> list[dict]:
        ts, out = book.ts, []
        adverse = in_adverse_window(ts, list(nwp_drops))
        # 1. mandatory adverse-selection switch first: inside the window a quote is cancelled, never filled
        #    (a book observed at :51-:56 cannot fill a quote that is pulled from :51:00)
        if adverse:
            for key in [k for k in self.quotes if k[0] == book.ticker]:
                q = self.quotes.pop(key)
                out.append({"ts": ts, "ticker": q.ticker, "action": "cancel", "side": q.side, "price": q.price,
                            "qty": q.qty, "reason": "adverse-selection window (ASOS :51-:56 or NWP drop)"})
            self.events += out
            return out
        # 2. fills: a resting bid fills only if the opposite side now crosses it
        for key in [k for k in self.quotes if k[0] == book.ticker]:
            q = self.quotes[key]
            ask = book.best_yes_ask() if q.side == "yes" else (ONE - book.best_yes_bid() if book.best_yes_bid() else None)
            if ask is not None and ask < q.price:  # strictly through; a touch (ask == price) never fills
                out.append({"ts": ts, "ticker": q.ticker, "action": "fill", "side": q.side, "price": q.price,
                            "qty": q.qty, "reason": "opposite side crossed the resting price"})
                del self.quotes[key]
        # 3. passive quoting
        if p_yes is not None:
            fair = Decimal(str(round(p_yes, 4)))
            for side, target in (("yes", fair - self.edge), ("no", (ONE - fair) - self.edge)):
                px = (target / CENT).to_integral_value(ROUND_FLOOR) * CENT
                best = book.best_yes_bid() if side == "yes" else (book.no_bids[0].price if book.no_bids else None)
                opp = book.best_yes_ask() if side == "yes" else (ONE - book.yes_bids[0].price if book.yes_bids else None)
                if opp is not None and px >= opp:  # passive only: never marketable, at most one tick below the ask
                    px = opp - CENT
                key = (book.ticker, side)
                if px <= 0 or px >= ONE or (best is not None and px <= best):
                    if key in self.quotes:  # no longer competitive: pull it
                        q = self.quotes.pop(key)
                        out.append({"ts": ts, "ticker": q.ticker, "action": "cancel", "side": side, "price": q.price,
                                    "qty": q.qty, "reason": "not inside the spread at fair - edge"})
                    continue
                cur = self.quotes.get(key)
                if cur is None or cur.price != px:
                    self.quotes[key] = RestingQuote(book.ticker, side, px, self.qty, ts)
                    out.append({"ts": ts, "ticker": book.ticker, "action": "place", "side": side, "price": px,
                                "qty": self.qty, "reason": f"fair {fair} - edge {self.edge}"})
        self.events += out
        return out
