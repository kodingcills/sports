"""Formal gate of the portfolio risk caps and the defensive quote-puller.

* P1 (Z3, symbolic positions): three events (two in one region), symbolic held positions and symbolic prices of
  every resting order and candidate. If ``portfolio.fits_all`` admits the candidate, then for **every** joint
  settlement ``(k_0, k_1, k_2)`` (any correlation) and **every** fill subset of every event's resting orders and the
  candidate, the realised loss summed over the date is <= the daily cap, summed over the region <= the regional cap,
  and <= the gross cap. Run on the code itself (``ops`` = Z3), for several cap settings and candidates.
* P2 (Z3): a (partial) fill of a resting order never raises an event's floored worst case and leaves its gross
  exposure unchanged, so caps admitted at posting hold through every fill sequence.
* P3 (Z3 Datalog over the static call graph): no order / account endpoint is reachable from the defensive puller, the
  portfolio cap, or the two research drivers; a negative control injected into the puller is detected.
"""

from __future__ import annotations

import itertools

import pytest
import z3

from sports.v2 import amm
from sports.v2 import portfolio as pf
from sports.v2.config import AMMConfig

from . import callgraph as cg
from .test_v2_formal import Z3Ops
from .test_z3_invariants import _inject, datalog_order_reachable

N = 3
PROOFS: list[str] = []
NEW_ROOTS = ("sports.shadow.defensive_pull", "sports.v2.portfolio", "sports.analysis.defensive_replay",
             "sports.analysis.portfolio_risk_eval")
# the public API a daemon would call: every method is an entry point, not only what the research drivers call
API_ENTRIES = tuple(
    f"sports.shadow.defensive_pull:{n}" for n in (
        "DefensivePullFeed.start_thread", "DefensivePullFeed.run", "DefensivePullFeed.ingest", "DefensivePullFeed.drain",
        "DefensivePullFeed.stop", "QuotePullPolicy.gate", "QuotePullPolicy.is_pulled", "QuotePullPolicy.on_recompute",
        "PullLogger.flush", "MetarTriggerDetector.set_event", "KalshiWeatherSource.fetch", "KalshiWeatherSource.poll",
        "TgftpSource.poll", "AwcSource.poll", "smoke", "main")
) + tuple(f"sports.v2.portfolio:{n}" for n in (
    "PortfolioRiskCap.admit", "PortfolioRiskCap.plan", "PortfolioRiskCap.audit", "PortfolioRiskCap.on_fill",
    "PortfolioRiskCap.cancel", "select_orders", "fits_all"))


def prove(name: str, claim, *assumptions, timeout_ms: int = 180_000) -> None:
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(*assumptions)
    s.add(z3.Not(claim))
    r = s.check()
    assert r == z3.unsat, f"{name}: {r}; counterexample {s.model() if r == z3.sat else ''}"
    PROOFS.append(name)


def sym_position(tag: str):
    yn = [z3.Int(f"{tag}yn{j}") for j in range(N)]
    yc = [z3.Int(f"{tag}yc{j}") for j in range(N)]
    nn = [z3.Int(f"{tag}nn{j}") for j in range(N)]
    nc = [z3.Int(f"{tag}nc{j}") for j in range(N)]
    dom = []
    for j in range(N):
        dom += [yn[j] >= 0, nn[j] >= 0, yc[j] >= yn[j], yc[j] <= 99 * yn[j], nc[j] >= nn[j], nc[j] <= 99 * nn[j]]
    return amm.Position(N, yn, yc, nn, nc), dom


def sym_orders(tag: str, layout):
    out, dom = [], []
    for i, (j, side, size) in enumerate(layout):
        p = z3.Int(f"{tag}p{i}")
        dom += [p >= 1, p <= 99]
        out.append((j, side, size, p))
    return out, dom


def realised(held: amm.Position, orders, k: int, fills):
    """Loss when bracket ``k`` settles YES and order i fills ``fills[i]`` (symbolic bool, full size). Outcomes are
    enumerated concretely by the caller (every joint settlement), which keeps every term linear."""
    cost = sum(held.yes_cost) + sum(held.no_cost)
    tot = cost - amm.payout_cents(held, k)
    for o, b in zip(orders, fills):
        tot = tot + z3.If(b, amm.order_loss_cents(o, k), 0)
    return tot


LAYOUTS = [  # (resting orders of events 0, 1, 2)
    ([(0, 1, 1)], [(2, 1, 1), (0, -1, 1)], [(1, 1, 1)]),
    ([(1, -1, 1), (1, 1, 1)], [(0, 1, 2)], [(2, -1, 1), (0, -1, 1)]),
]
CANDIDATES = [(1, -1, 1), (2, 1, 1), (0, 1, 2)]
CAPS = [
    pf.PortfolioCapConfig(daily_wc_cents=600, region_wc_cents=300, date_gross_cents=900),
    pf.PortfolioCapConfig(daily_wc_cents=None, region_wc_cents=450, date_gross_cents=None),
    pf.PortfolioCapConfig(daily_wc_cents=750, region_wc_cents=None, date_gross_cents=None),
]


@pytest.mark.parametrize("li", range(len(LAYOUTS)))
@pytest.mark.parametrize("ci", range(len(CANDIDATES)))
@pytest.mark.parametrize("pi", range(len(CAPS)))
def test_p1_admission_bounds_every_joint_settlement_and_fill_subset(li, ci, pi):
    """THEOREM P1 (see module docstring). Events 0 and 1 share a region; event 2 is alone in another."""
    acfg = AMMConfig()
    pcfg = CAPS[pi]
    regions = ["Northeast", "Northeast", "Mountain"]
    held, dom = [], []
    for e in range(3):
        h, d = sym_position(f"e{e}")
        held.append(h)
        dom += d
    rest = []
    for e in range(3):
        o, d = sym_orders(f"e{e}r", LAYOUTS[li][e])
        rest.append(o)
        dom += d
    cand, d = sym_orders("c", [CANDIDATES[ci]])
    cand = cand[0]
    dom += d
    others = [(regions[e], pf.event_wc(held[e], rest[e], Z3Ops), pf.event_gross(held[e], rest[e])) for e in (1, 2)]
    legacy = sum(pf.event_wc(held[e], rest[e], Z3Ops) for e in (1, 2))
    # induction hypothesis: the other events were admitted under the same caps earlier, so their own state satisfies
    # the per-event cap and the caps of the regions the candidate does not touch
    for e in (1, 2):
        dom.append(amm.conservative_worst_case_cents(held[e], rest[e], Z3Ops) <= acfg.max_event_loss_cents)
    if pcfg.region_wc_cents is not None:
        dom.append(others[1][1] <= pcfg.region_wc_cents)
    ok, _, _ = pf.fits_all(held[0], rest[0], cand, acfg, regions[0], others, pcfg, legacy, None, ops=Z3Ops)
    orders = [rest[0] + [cand], rest[1], rest[2]]
    fills = [[z3.Bool(f"f{e}_{i}") for i in range(len(orders[e]))] for e in range(3)]
    L = [[realised(held[e], orders[e], k, fills[e]) for k in range(N)] for e in range(3)]
    gross = sum(pf.event_gross(held[e], orders[e]) for e in range(3))
    bound = []
    for k0, k1, k2 in itertools.product(range(N), repeat=3):  # every joint settlement, any correlation
        a, b, c = L[0][k0], L[1][k1], L[2][k2]
        bound.append(a <= acfg.max_event_loss_cents)
        if pcfg.daily_wc_cents is not None:
            bound.append(a + b + c <= pcfg.daily_wc_cents)
        if pcfg.region_wc_cents is not None:
            bound += [a + b <= pcfg.region_wc_cents, c <= pcfg.region_wc_cents]
        if pcfg.date_gross_cents is not None:
            bound += [a + b + c <= pcfg.date_gross_cents, a + b + c <= gross]
    prove(f"P1 layout={li} cand={ci} caps={pi}", z3.Implies(ok, z3.And(*bound)), *dom)


def test_p1_is_not_vacuous():
    """The admission predicate is satisfiable together with a binding cap (the solver can admit and reject)."""
    acfg = AMMConfig()
    pcfg = CAPS[0]
    h, dom = sym_position("v")
    cand, d = sym_orders("vc", [(1, 1, 1)])
    ok, w, _ = pf.fits_all(h, [], cand[0], acfg, "Northeast", [("Northeast", z3.IntVal(250), z3.IntVal(250))], pcfg,
                           250, None, ops=Z3Ops)
    for want in (True, False):
        s = z3.Solver()
        s.add(*dom, *d, ok == want)
        assert s.check() == z3.sat
    PROOFS.append("P1 non-vacuity")


@pytest.mark.parametrize("layout", [[(0, 1, 1)], [(1, 1, 1), (1, -1, 1)], [(0, 1, 2), (2, -1, 1)]])
def test_p2_fills_never_raise_the_floored_bound_and_keep_gross(layout):
    """THEOREM P2."""
    h, dom = sym_position("g")
    rest, d = sym_orders("gr", layout)
    dom += d
    before_w = pf.event_wc(h, rest, Z3Ops)
    before_g = pf.event_gross(h, rest)
    for i, o in enumerate(rest):
        for z in range(1, o[2] + 1):
            ah = h.add(o[0], o[1], z, o[3])
            left = [r for kk, r in enumerate(rest) if kk != i] + ([(o[0], o[1], o[2] - z, o[3])] if z < o[2] else [])
            prove(f"P2 layout={len(layout)} order={i} fill={z}",
                  z3.And(pf.event_wc(ah, left, Z3Ops) <= before_w, pf.event_gross(ah, left) == before_g), *dom)


# ---------------------------------------------------------------- P3 read-only reachability
def test_p3_no_order_endpoint_reachable_from_the_new_modules():
    g = cg.build_graph(roots=NEW_ROOTS, extra_entries=API_ENTRIES)
    reach = g.reachable()
    for n in API_ENTRIES + ("sports.shadow.defensive_pull:TgftpSource.fetch", "sports.shadow.defensive_pull:AwcSource.fetch_all",
              "sports.shadow.defensive_pull:KalshiWeatherSource.fetch",
              "sports.shadow.defensive_pull:MetarTriggerDetector.observe",
              "sports.shadow.defensive_pull:DefensivePullFeed.ingest", "sports.v2.portfolio:fits_all",
              "sports.v2.portfolio:PortfolioRiskCap.admit", "sports.analysis.defensive_replay:run",
              "sports.analysis.portfolio_risk_eval:run"):
        assert n in reach, n
    assert g.sinks == {}, f"order / write sinks in the closure: {g.sinks}"
    assert datalog_order_reachable(g) == z3.unsat
    PROOFS.append("P3 defensive puller / portfolio cap read-only")


@pytest.mark.parametrize("module,func,call", [
    ("sports.shadow.defensive_pull", "KalshiWeatherSource.fetch", "self.session.post('https://x', json={})"),
    ("sports.shadow.defensive_pull", "DefensivePullFeed.ingest", "self.session.get('/portfolio/orders')"),
    ("sports.v2.portfolio", "PortfolioRiskCap.admit", "create_order(ticker='X')"),
])
def test_p3_negative_controls_are_detected(module, func, call):
    g = cg.build_graph(overrides=_inject(module, func, call, ""), roots=NEW_ROOTS, extra_entries=API_ENTRIES)
    assert g.sinks, "injected order call not detected"
    assert datalog_order_reachable(g) == z3.sat
