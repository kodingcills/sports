"""Portfolio-level risk caps on top of Component A's per-event cap (regional correlation guard).

Component A admits an order only if the conservative worst case of its event (held position plus **any** subset of
the resting orders and the candidate, ``amm.conservative_worst_case_cents``) stays within $3.00. Across 24-44
temperature markets that cap alone allows 44 x $3 = $132 of same-day worst-case loss, and a regional heatwave or
cold snap can realise many neighbouring events' worst cases together. This layer adds, per climate date:

* ``daily_wc_cents``: sum over every event of the date of the event's conservative worst case;
* ``region_wc_cents``: the same sum restricted to the events of one region (correlated stations grouped);
* ``date_gross_cents``: sum of the cost of every held contract and every resting order of the date (capital that
  can be lost, whatever settles).

Why summing worst cases is the right (and tight) bound
-----------------------------------------------------
Events of different stations settle on different variables, so any combination of outcomes ``(k_e)`` is possible,
including a perfectly correlated one. For every event ``loss_e(k_e, fills) <= wc_e`` (the conservative bound covers
every outcome and every fill subset), hence ``sum_e loss_e <= sum_e wc_e``; the bound is attained by choosing each
event's worst outcome, so no correlation assumption is needed and none is made. The admission check below keeps
``sum wc`` within the caps after every candidate; fills never raise ``wc`` (formal F2), so the caps hold through
every fill sequence. ``tests/formal/test_portfolio_formal.py`` proves this with Z3 on the code below executed
symbolically, and ``tests/test_portfolio_risk.py`` checks it by exhaustive enumeration on random portfolios.

Negative worst cases (a locked-in profit) are floored at 0 before summing, so one event's hedge never buys room for
another event's risk.

All arithmetic is in integer cents; every function takes an ``ops`` namespace (``amm.IntOps`` concretely, a Z3 twin
in the proofs).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from . import amm
from .config import AMMConfig

# Correlated-station groups (Kalshi high-temperature settlement stations). AUS / SAT / HOU / DFW sit with the Gulf
# because their heat / cold regimes follow Gulf moisture and Texas fronts more than the Plains; OKC is Midwest.
REGIONS: dict[str, tuple[str, ...]] = {
    "Northeast": ("KNYC", "KPHL", "KBOS", "KDCA", "KEWR", "KTTN"),
    "Gulf/Southeast": ("KMIA", "KAUS", "KHOU", "KMSY", "KATL", "KSAT", "KDFW"),
    "Midwest": ("KMDW", "KORD", "KMSP", "KSDF", "KOKC"),
    "Mountain": ("KDEN", "KLAS", "KPHX"),
    "West Coast": ("KLAX", "KSAN", "KSFO", "KSEA"),
}
UNKNOWN_REGION = "unassigned"


def region_of(station: str, regions: Mapping[str, Sequence[str]] = REGIONS) -> str:
    for r, sts in regions.items():
        if station in sts:
            return r
    return UNKNOWN_REGION


_DATE_RE = re.compile(r"-(\d{2}[A-Z]{3}\d{2})$")


def date_key(event_ticker: str) -> str:
    """Climate-date key of a Kalshi event ticker (``KXHIGHNY-26DEC21`` -> ``26DEC21``)."""
    m = _DATE_RE.search(event_ticker)
    return m.group(1) if m else event_ticker.rsplit("-", 1)[-1]


@dataclass(frozen=True)
class PortfolioCapConfig:
    """Hard caps in cents. ``None`` switches a cap off."""

    daily_wc_cents: int | None = 1200
    region_wc_cents: int | None = 600
    date_gross_cents: int | None = None
    regions: Mapping[str, Sequence[str]] = field(default_factory=lambda: dict(REGIONS))

    def __post_init__(self):
        for k in ("daily_wc_cents", "region_wc_cents", "date_gross_cents"):
            v = getattr(self, k)
            if v is not None and (not isinstance(v, int) or v < 0):
                raise ValueError(f"{k} must be a non-negative integer number of cents or None")
        seen = {}
        for r, sts in self.regions.items():
            for s in sts:
                if s in seen:
                    raise ValueError(f"{s} is in two regions ({seen[s]}, {r})")
                seen[s] = r


# ---------------------------------------------------------------- per-event quantities (integer cents)
def event_wc(held: amm.Position, resting: Sequence[tuple], ops=amm.IntOps):
    """Conservative worst case of held + any subset of resting, floored at 0."""
    return ops.imax(0, amm.conservative_worst_case_cents(held, list(resting), ops))


def order_cost_cents(order: tuple):
    j, side, size, px = order
    return size * px if side == 1 else size * (100 - px)


def event_gross(held: amm.Position, resting: Sequence[tuple]):
    """Cost of every held contract plus every resting order (the most the event can lose, whatever fills)."""
    tot = sum(held.yes_cost) + sum(held.no_cost)
    for o in resting:
        tot = tot + order_cost_cents(o)
    return tot


@dataclass(frozen=True)
class EventExposure:
    event_ticker: str
    station: str
    wc_cents: int
    gross_cents: int


def exposure(event_ticker: str, station: str, held: amm.Position, resting: Sequence[tuple]) -> EventExposure:
    return EventExposure(event_ticker, station, int(event_wc(held, resting)), int(event_gross(held, resting)))


# ---------------------------------------------------------------- admission
def portfolio_ok(cand_wc, cand_gross, cand_region: str, others: Sequence[tuple], cfg: PortfolioCapConfig,
                 ops=amm.IntOps):
    """``others``: ``(region, wc_cents, gross_cents)`` of every **other** event of the same climate date. True iff the
    candidate event's post-order (wc, gross) keeps the date and the region within their caps."""
    tot_wc, reg_wc, tot_gross = cand_wc, cand_wc, cand_gross
    for (r, w, g) in others:
        tot_wc = tot_wc + w
        tot_gross = tot_gross + g
        if r == cand_region:
            reg_wc = reg_wc + w
    conds = []
    if cfg.daily_wc_cents is not None:
        conds.append(tot_wc <= cfg.daily_wc_cents)
    if cfg.region_wc_cents is not None:
        conds.append(reg_wc <= cfg.region_wc_cents)
    if cfg.date_gross_cents is not None:
        conds.append(tot_gross <= cfg.date_gross_cents)
    return ops.And(*conds) if conds else True


def fits_all(held: amm.Position, resting: Sequence[tuple], order: tuple, acfg: AMMConfig, region: str,
             others: Sequence[tuple], pcfg: PortfolioCapConfig, legacy_other_wc=0, legacy_portfolio_cap=None,
             ops=amm.IntOps):
    """Component A's ``fits_caps`` (event cap, bracket cap, legacy date cap) AND the portfolio caps.

    Returns ``(ok, event_wc_after, event_gross_after)``."""
    ok_a, _ = amm.fits_caps(held, resting, order, acfg, legacy_other_wc, legacy_portfolio_cap, ops)
    after = list(resting) + [order]
    w = event_wc(held, after, ops)
    g = event_gross(held, after)
    ok_p = portfolio_ok(w, g, region, others, pcfg, ops)
    return ops.And(ok_a, ok_p), w, g


def select_orders(quotes, held: amm.Position, acfg: AMMConfig, region: str, others: Sequence[tuple],
                  pcfg: PortfolioCapConfig, resting_own: Sequence[tuple] = (), legacy_other_wc: int = 0,
                  legacy_portfolio_cap: int | None = None) -> list:
    """Greedy expected-edge-ordered admission (``amm.select_orders`` / ``compa_l2.select_orders_live``) with the
    portfolio caps. Identical to the Component A selection whenever no portfolio cap binds."""
    chosen: list[tuple] = list(resting_own)
    out = []
    for x in quotes:
        size = amm.order_size(acfg)
        if size <= 0:
            continue
        order = (x.bracket, x.side, size, x.price_cents)
        ok, _, _ = fits_all(held, chosen, order, acfg, region, others, pcfg, legacy_other_wc, legacy_portfolio_cap)
        if ok:
            chosen.append(order)
            out.append((x, size))
    return out


# ---------------------------------------------------------------- book of record
class PortfolioRiskCap:
    """Tracks every event's held position and resting orders; answers admission and audits the invariants.

    Deterministic and composable: ``admit`` is the per-order gate (call it after / instead of ``amm.fits_caps``);
    ``plan`` filters a Component A plan; ``audit`` recomputes every cap from scratch (call after each fill)."""

    def __init__(self, cfg: PortfolioCapConfig, acfg: AMMConfig | None = None, station_of=None):
        self.cfg = cfg
        self.acfg = acfg or AMMConfig()
        self.station_of = station_of or _station_of_ticker
        self.held: dict[str, amm.Position] = {}
        self.resting: dict[str, list] = {}

    # state
    def set_event(self, event_ticker: str, held: amm.Position, resting: Sequence[tuple] = ()) -> None:
        self.held[event_ticker] = held
        self.resting[event_ticker] = list(resting)

    def on_fill(self, event_ticker: str, order: tuple, filled: int) -> None:
        """``filled`` contracts of the resting ``order`` filled: move them from resting to held."""
        j, side, size, px = order
        rest = self.resting.get(event_ticker, [])
        if order not in rest or not (0 < filled <= size):
            raise ValueError("fill of an order that is not resting, or a bad fill size")
        rest.remove(order)
        if filled < size:
            rest.append((j, side, size - filled, px))
        self.held[event_ticker] = self.held[event_ticker].add(j, side, filled, px)

    def cancel(self, event_ticker: str, order: tuple | None = None) -> None:
        if order is None:
            self.resting[event_ticker] = []
        else:
            self.resting.get(event_ticker, []).remove(order)

    def region(self, event_ticker: str) -> str:
        return region_of(self.station_of(event_ticker), self.cfg.regions)

    def others(self, event_ticker: str) -> list[tuple]:
        d = date_key(event_ticker)
        out = []
        for ev, h in self.held.items():
            if ev == event_ticker or date_key(ev) != d:
                continue
            rest = self.resting.get(ev, [])
            out.append((self.region(ev), int(event_wc(h, rest)), int(event_gross(h, rest))))
        return out

    # admission
    def admit(self, event_ticker: str, order: tuple) -> bool:
        held = self.held.get(event_ticker)
        if held is None:
            raise KeyError(f"unknown event {event_ticker}")
        ok, _, _ = fits_all(held, self.resting.get(event_ticker, []), order, self.acfg, self.region(event_ticker),
                            self.others(event_ticker), self.cfg)
        return bool(ok)

    def plan(self, event_ticker: str, quotes) -> list:
        held = self.held.setdefault(event_ticker, amm.Position(self._n(quotes)))
        return select_orders(quotes, held, self.acfg, self.region(event_ticker), self.others(event_ticker), self.cfg,
                             self.resting.get(event_ticker, []))

    @staticmethod
    def _n(quotes) -> int:
        return max([q.bracket for q in quotes], default=1) + 1

    # audit
    def totals(self) -> dict:
        """Per climate date: total wc, per-region wc and gross (cents), recomputed from scratch."""
        out: dict = {}
        for ev, h in self.held.items():
            rest = self.resting.get(ev, [])
            d = out.setdefault(date_key(ev), {"wc": 0, "gross": 0, "regions": {}})
            w, g = int(event_wc(h, rest)), int(event_gross(h, rest))
            d["wc"] += w
            d["gross"] += g
            r = self.region(ev)
            d["regions"][r] = d["regions"].get(r, 0) + w
        return out

    def audit(self) -> list[str]:
        bad = []
        for d, t in self.totals().items():
            if self.cfg.daily_wc_cents is not None and t["wc"] > self.cfg.daily_wc_cents:
                bad.append(f"{d}: daily worst case {t['wc']} > {self.cfg.daily_wc_cents}")
            if self.cfg.date_gross_cents is not None and t["gross"] > self.cfg.date_gross_cents:
                bad.append(f"{d}: gross {t['gross']} > {self.cfg.date_gross_cents}")
            for r, w in t["regions"].items():
                if self.cfg.region_wc_cents is not None and w > self.cfg.region_wc_cents:
                    bad.append(f"{d}/{r}: regional worst case {w} > {self.cfg.region_wc_cents}")
        return bad


def _station_of_ticker(event_ticker: str) -> str:
    from ..contracts.schemas import STATIONS

    series = event_ticker.split("-", 1)[0]
    st = STATIONS.get(series)
    if st is None:
        raise KeyError(f"no station for series {series}")
    return st.station_id


def realised_loss_cents(held: amm.Position, outcome: int, fills: Sequence[tuple] = ()) -> int:
    """Settlement loss of ``held`` plus the given (partial) fills when bracket ``outcome`` settles YES."""
    pos = held
    for (j, side, z, px) in fills:
        pos = pos.add(j, side, z, px)
    return amm.outcome_losses_cents(pos)[outcome]
