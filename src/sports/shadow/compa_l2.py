"""Challenger v2 Component A on live L2 books (paper only): pure functions, no I/O.

The live counterpart of ``v2.backtest.simulate`` with components ``{"A"}`` (B and C off), so the realism replay
compares like with like:

* **Event view** (``event_view``): the event's markets in bracket order (ascending strike, the "less than" tail
  first), each book's touch in integer cents and whether the bracket is quotable: two-sided, uncrossed, on the
  1-cent grid and polled within ``max_book_age_seconds`` (the backtest's ``two_sided & quote_fresh``).
* **Plan** (``plan_event``): ``p`` normalised to sum 1; ``amm.quote_event`` with the event's held position (fills
  of its earlier anchors); admission by ``select_orders_live`` = ``amm.select_orders`` started from the event's
  still-resting orders (empty whenever anchors are further apart than the rest window, which is always the case
  for 06 / 10 / 14 with a 60-minute rest, and then identical to ``amm.select_orders``), every candidate checked
  by ``amm.fits_caps`` against the $3.00 event cap, the 3-contract bracket-side cap and the $12.00 portfolio cap
  over the climate date's other events. Both functions are the Z3-proven code in ``sports.v2.amm``.
* **Risk** (``event_risk``): the held position's worst-case settlement loss and the conservative worst case of
  held + resting (any subset of the resting orders filling). A paper fill moves an order from resting to held,
  which never raises the conservative bound, so the cap admitted at posting holds through every fill.
* **Settlement source** (``classify_settlement_source``): which source the market rules / event metadata name
  (The Weather Company, the National Weather Service, or both), and the NWS CLI product code the rules cite.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Sequence

import numpy as np

from sports.v2 import amm
from sports.v2.config import AMMConfig

HUNDRED = Decimal(100)


def amm_config(params) -> AMMConfig:
    """``AMMConfig`` from the frozen challenger ``strategy.amm`` block (B: skew / router off)."""
    d = params.model_dump() if hasattr(params, "model_dump") else dict(params)
    d.pop("portfolio_cap_cents", None)
    cfg = AMMConfig(**d)
    if cfg.use_simplex_skew or cfg.use_router:
        raise ValueError("Component A only: the simplex skew and router (component B) are off")
    return cfg


def bracket_key(m: dict) -> tuple:
    """Ascending strike: a 'less' tail (no floor) first, then the between brackets, then the 'greater' tail."""
    fl = m.get("floor_strike")
    cap = m.get("cap_strike")
    return (-math.inf if fl is None else float(fl), math.inf if cap is None else float(cap), m["ticker"])


def on_grid(x: Decimal | None) -> bool:
    return x is not None and (x * HUNDRED) == (x * HUNDRED).to_integral_value()


@dataclass(frozen=True)
class EventView:
    tickers: tuple[str, ...]
    bid_c: tuple[int, ...]
    ask_c: tuple[int, ...]
    quotable: tuple[bool, ...]
    mid: tuple[Decimal | None, ...]
    why: tuple[str, ...]


def event_view(tickers: Sequence[str], books: dict, book_ts: dict, now: dt.datetime, max_age_s: float) -> EventView:
    bid, ask, ok, mid, why = [], [], [], [], []
    for t in tickers:
        b = books.get(t)
        ts = book_ts.get(t)
        yb = b.yes_bid if b is not None else None
        ya = b.yes_ask if b is not None else None
        reason = ""
        if b is None or ts is None:
            reason = "no book"
        elif (now - ts).total_seconds() > max_age_s:
            reason = f"stale book ({(now - ts).total_seconds():.0f}s)"
        elif yb is None or ya is None:
            reason = "book not two-sided"
        elif ya <= yb:
            reason = "crossed or locked book"
        elif not (on_grid(yb) and on_grid(ya)):
            reason = "touch off the 1-cent grid"
        good = reason == ""
        bid.append(int(yb * HUNDRED) if good else 0)
        ask.append(int(ya * HUNDRED) if good else 100)
        ok.append(good)
        mid.append((yb + ya) / 2 if (yb is not None and ya is not None) else None)
        why.append(reason)
    return EventView(tuple(tickers), tuple(bid), tuple(ask), tuple(ok), tuple(mid), tuple(why))


def normalised(probs: dict[str, float], tickers: Sequence[str]) -> np.ndarray | None:
    p = np.array([probs.get(t, np.nan) for t in tickers], dtype="float64")
    if len(p) < 2 or not np.all(np.isfinite(p)) or np.any(p < 0) or p.sum() <= 0:
        return None
    return p / p.sum()


def select_orders_live(quotes, held: amm.Position, resting_own: Sequence[tuple], cfg: AMMConfig,
                       other_events_wc: int = 0, portfolio_cap: int | None = None) -> list:
    """``amm.select_orders`` with the event's still-resting orders already admitted (identical when none rest)."""
    chosen: list[tuple] = list(resting_own)
    out = []
    for x in quotes:
        size = amm.order_size(cfg)
        if size <= 0:
            continue
        order = (x.bracket, x.side, size, x.price_cents)
        ok, _ = amm.fits_caps(held, chosen, order, cfg, other_events_wc, portfolio_cap)
        if ok:
            chosen.append(order)
            out.append((x, size))
    return out


def plan_event(p: np.ndarray, view: EventView, held: amm.Position, resting_own: Sequence[tuple], cfg: AMMConfig,
               other_events_wc: int, portfolio_cap: int) -> dict:
    qe = amm.quote_event(p, list(view.bid_c), list(view.ask_c), list(view.quotable), held, cfg, 0.0, None)
    chosen = select_orders_live(qe["quotes"], held, resting_own, cfg, other_events_wc, portfolio_cap)
    return {"r": qe["r"], "center": qe["center"], "h": qe["h"], "quotes": qe["quotes"], "chosen": chosen}


def event_risk(held: amm.Position, resting: Sequence[tuple]) -> tuple[int, int]:
    """(held worst-case settlement loss, conservative worst case of held + any subset of resting), cents."""
    return int(amm.worst_case_loss_cents(held)), int(amm.conservative_worst_case_cents(held, list(resting)))


def held_from_fills(n: int, fills: Sequence[tuple]) -> amm.Position:
    pos = amm.Position(n)
    for j, side, size, pc in fills:
        pos = pos.add(int(j), int(side), int(size), int(pc))
    return pos


def order_cost(side: int, price_cents: int) -> Decimal:
    px = Decimal(int(price_cents)) / HUNDRED
    return px if side == 1 else Decimal(1) - px


# ---------------------------------------------------------------- settlement source (market rules)
_CLI = re.compile(r"\b(CLI[A-Z]{3})\b")


def classify_settlement_source(*texts: str | None) -> dict:
    t = " ".join(x for x in texts if x)
    low = t.lower()
    twc = "weather company" in low or "weather.com" in low
    nws = ("national weather service" in low or re.search(r"\bnws\b", low) is not None
           or "weather.gov" in low or "climatological report" in low)
    cls = "TWC+NWS" if twc and nws else "TWC" if twc else "NWS" if nws else "unknown"
    codes = sorted(set(_CLI.findall(t)))
    return {"source_class": cls, "mentions_twc": twc, "mentions_nws": nws, "cli_code": ",".join(codes) or None}


def replace_cfg(cfg: AMMConfig, **kw) -> AMMConfig:
    return dataclasses.replace(cfg, **kw)
