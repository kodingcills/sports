"""Formal gate of the city-agnostic M3 + Component A challenger shadow (``sports.shadow.compa_daemon``).

* F1 (Z3 Datalog over the static call graph): no Kalshi order-placement / account endpoint is reachable from the
  challenger daemon; the analysis is not vacuous (its read path, Component A planning and fill bookkeeping are
  reachable) and negative controls injected into the challenger's own code are detected.
* F2 (Z3, symbolic positions): a paper fill moves an order from resting to held and never raises the conservative
  per-outcome loss bound, so the cap admitted at posting holds through every fill sequence the daemon replays.
* F3 (Z3): ``select_orders_live`` started from the event's still-resting orders admits a candidate only if every
  subset of (resting + admitted + candidate) fills within the $3.00 event cap and the portfolio cap.
* F4 (Hypothesis): random multi-event, multi-anchor live sessions through ``compa_l2`` with random books and random
  strict fills: the held worst case never exceeds $3.00 per event, the conservative bound never increases on a
  fill, and every climate date's portfolio worst case stays within $12.00.
* F5 (Hypothesis): the same random sessions through the in-process zero-weather control (``dummy_control``:
  midpoint +/- 2c through Component A's post-only band and caps): every quote is post-only and inside the band,
  and the control respects the same $3.00 event and $12.00 portfolio caps through every fill.

F1 covers the telemetry (``compa_telemetry``), the control (``dummy_control``) and the scorecard CLI
(``scorecard``): all are in the analysed closure, none reaches an order / account endpoint.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import z3
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from sports.shadow import compa_config as cc
from sports.shadow import compa_l2 as ca
from sports.shadow import dummy_control as dc
from sports.v2 import amm
from sports.v2.config import AMMConfig

from . import callgraph as cg
from .test_v2_formal import Z3Ops, _sym_position
from .test_z3_invariants import _inject, datalog_order_reachable

N = 6
PROOFS: list[str] = []


def prove(name: str, claim, *assumptions, timeout_ms: int = 120_000) -> None:
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(*assumptions)
    s.add(z3.Not(claim))
    r = s.check()
    assert r == z3.unsat, f"{name}: {r}; counterexample {s.model() if r == z3.sat else ''}"
    PROOFS.append(name)


# ---------------------------------------------------------------- F1 read-only safety of the challenger daemon
def test_f1_no_order_endpoint_reachable_from_the_challenger_daemon():
    """THEOREM F1: no order / account endpoint call is reachable from ``sports.shadow.compa_daemon``."""
    g = cg.build_graph()
    reach = g.reachable()
    for n in ("sports.shadow.compa_daemon:main", "sports.shadow.compa_daemon:HardenedKalshiReader.get",
              "sports.shadow.compa_daemon:CompAShadowDaemon._decide_event",
              "sports.shadow.compa_daemon:CompAShadowDaemon._fill", "sports.shadow.compa_daemon:CompAShadowDaemon._kill",
              "sports.shadow.compa_l2:plan_event", "sports.shadow.compa_l2:select_orders_live", "sports.v2.amm:fits_caps",
              "sports.shadow.agn_runtime:LiveAgnStack.predict", "sports.shadow.agn_runtime:build_agn_live_store",
              "sports.shadow.client:ReadOnlySession.request", "sports.shadow.client:ReadOnlySession.send",
              "sports.shadow.dummy_control:DummyMidpointEngine.decide", "sports.shadow.dummy_control:dummy_quotes",
              "sports.shadow.dummy_control:DummyMidpointEngine._fill",
              "sports.shadow.dummy_control:DummyMidpointEngine.on_trades",
              "sports.shadow.compa_telemetry:MarkoutTracker.on_book", "sports.shadow.compa_telemetry:log_depth",
              "sports.shadow.scorecard:main", "sports.shadow.scorecard:snapshot"):
        assert n in reach, n
    assert g.sinks == {}, f"order / write sinks present in the shadow closure: {g.sinks}"
    assert datalog_order_reachable(g) == z3.unsat
    PROOFS.append("F1 challenger daemon read-only")


@pytest.mark.parametrize("module,func,call,defn", [
    ("sports.shadow.compa_daemon", "HardenedKalshiReader.get", "self.s.post(KALSHI_API + path, json={})", ""),
    ("sports.shadow.compa_daemon", "CompAShadowDaemon._paper_quote", "self.kalshi.get('/portfolio/orders')", ""),
    ("sports.shadow.compa_l2", "plan_event", "_formal_nc(None)",
     "def _formal_nc(api):\n    return api.create_order(ticker='X', side='yes', count=1)\n"),
    ("sports.shadow.agn_runtime", "StationHistory.metar", "self.iem.session.request(method, 'https://x')", ""),
    ("sports.shadow.dummy_control", "DummyMidpointEngine.decide", "self.books(ev)[0].post('https://x', json={})", ""),
    ("sports.shadow.dummy_control", "DummyMidpointEngine._post", "con.execute('/portfolio/orders')", ""),
    ("sports.shadow.compa_telemetry", "MarkoutTracker.on_book", "_formal_nc(None)",
     "def _formal_nc(api):\n    return api.place_order(ticker='X', side='yes', count=1)\n"),
    ("sports.shadow.scorecard", "collect", "requests.Session().put('https://x')", ""),
])
def test_f1_negative_controls_in_challenger_code_are_detected(module, func, call, defn):
    g = cg.build_graph(overrides=_inject(module, func, call, defn))
    assert g.sinks, "injected order call not detected"
    assert datalog_order_reachable(g) == z3.sat


# ---------------------------------------------------------------- F2 fills never raise the conservative bound
def test_f2_a_fill_never_raises_the_conservative_bound():
    """THEOREM F2: for symbolic held positions and prices, every resting layout and every order of it, the
    conservative per-outcome loss after that order fills is <= the bound before the fill."""
    held, dom = _sym_position("f")
    a, b, c = z3.Ints("fa fb fc")
    pdom = [x >= 1 for x in (a, b, c)] + [x <= 99 for x in (a, b, c)]
    layouts = [[(0, 1, 1, a)], [(2, -1, 1, a)], [(1, 1, 1, a), (1, -1, 1, b)],
               [(0, 1, 1, a), (3, -1, 1, b), (5, 1, 1, c)], [(4, 1, 2, a), (4, 1, 1, b)]]
    n = 0
    for rest in layouts:
        before = amm.conservative_losses_cents(held, rest, Z3Ops)
        for i, o in enumerate(rest):
            for z in range(1, o[2] + 1):  # full or partial fill of order i
                after_held = held.add(o[0], o[1], z, o[3])
                left = [r for k, r in enumerate(rest) if k != i] + ([(o[0], o[1], o[2] - z, o[3])] if z < o[2] else [])
                after = amm.conservative_losses_cents(after_held, left, Z3Ops)
                prove(f"F2 layout={len(rest)} order={i} fill={z}", z3.And(*[x <= y for x, y in zip(after, before)]),
                      *dom, *pdom)
                n += 1
    assert n == 1 + 1 + 2 + 3 + 3


# ---------------------------------------------------------------- F3 live admission from resting orders
def test_f3_live_admission_bounds_every_fill_subset():
    """THEOREM F3: with resting own-event orders already admitted, ``fits_caps`` accepting a candidate implies
    every subset of resting + candidate fills within the event cap and the portfolio cap."""
    cfg = AMMConfig()
    held, dom = _sym_position("g")
    other = z3.Int("g_other")
    px, rp = z3.Ints("g_px g_rp")
    cap_p = 1200
    for j, side, rest in [(2, 1, [(2, -1, 1, rp)]), (0, -1, [(3, 1, 1, rp)]), (5, 1, [(5, 1, 1, rp)])]:
        ok, _ = amm.fits_caps(held, rest, (j, side, 1, px), cfg, other, cap_p, Z3Ops)
        claims = []
        allo = rest + [(j, side, 1, px)]
        for mask in itertools.product((0, 1), repeat=len(allo)):
            pos = held
            for o, m in zip(allo, mask):
                if m:
                    pos = pos.add(*o)
            for x in amm.outcome_losses_cents(pos):
                claims += [x <= cfg.max_event_loss_cents, other + x <= cap_p]
        prove(f"F3 j={j} side={side}", z3.Implies(ok, z3.And(*claims)), *dom, px >= 1, px <= 99, rp >= 1, rp <= 99,
              other >= 0)


# ---------------------------------------------------------------- F4 random live sessions
HYP = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@st.composite
def sessions(draw):
    n_events = draw(st.integers(1, 4))
    anchors = draw(st.integers(1, 3))
    steps = []
    for _ in range(anchors):
        for e in range(n_events):
            p = draw(st.lists(st.floats(0.01, 1.0), min_size=N, max_size=N))
            bids = draw(st.lists(st.integers(1, 90), min_size=N, max_size=N))
            spreads = draw(st.lists(st.integers(1, 8), min_size=N, max_size=N))
            quotable = draw(st.lists(st.booleans(), min_size=N, max_size=N))
            fills = draw(st.lists(st.booleans(), min_size=12, max_size=12))
            steps.append((e, p, bids, spreads, quotable, fills))
    return n_events, steps


@HYP
@given(sessions())
def test_f4_random_live_sessions_respect_every_cap(s):
    """THEOREM F4 (property): live sessions never breach the event or portfolio caps."""
    cfg, _ = cc.load_challenger()
    acfg = ca.amm_config(cfg.strategy.amm)
    cap, pcap = acfg.max_event_loss_cents, cfg.strategy.amm.portfolio_cap_cents
    n_events, steps = s
    held = {e: amm.Position(N) for e in range(n_events)}
    resting: dict = {e: [] for e in range(n_events)}
    for e, p, bids, spreads, quotable, fills in steps:
        resting[e] = []  # the previous anchor's orders expired (60-minute rest, anchors 4 h apart)
        pv = np.array(p) / np.sum(p)
        bb = [min(b, 98) for b in bids]
        ba = [min(b + s_, 99) for b, s_ in zip(bb, spreads)]
        view = ca.EventView(tuple(range(N)), tuple(bb), tuple(ba), tuple(quotable), (None,) * N, ("",) * N)
        others = sum(ca.event_risk(held[k], resting[k])[1] for k in held if k != e)
        plan = ca.plan_event(pv, view, held[e], resting[e], acfg, others, pcap)
        for q, size in plan["chosen"]:
            resting[e].append((q.bracket, q.side, size, q.price_cents))
            assert view.quotable[q.bracket] and q.edge >= acfg.min_edge - 1e-12
        port = sum(ca.event_risk(held[k], resting[k])[1] for k in held)
        assert port <= pcap
        # random strict fills of the resting orders, one at a time
        for o, f in zip(list(resting[e]), fills):
            if not f:
                continue
            before = ca.event_risk(held[e], resting[e])[1]
            held[e] = held[e].add(*o)
            resting[e].remove(o)
            h_wc, cons = ca.event_risk(held[e], resting[e])
            assert h_wc <= cap and cons <= before
        assert sum(ca.event_risk(held[k], resting[k])[1] for k in held) <= pcap


@HYP
@given(sessions())
def test_f5_random_dummy_control_sessions_respect_every_cap(s):
    """THEOREM F5 (property): the zero-weather control is post-only inside the band and never breaches a cap."""
    cfg, _ = cc.load_challenger()
    acfg = ca.amm_config(cfg.strategy.amm)
    cap, pcap = acfg.max_event_loss_cents, cfg.strategy.amm.portfolio_cap_cents
    n_events, steps = s
    held = {e: amm.Position(N) for e in range(n_events)}
    resting: dict = {e: [] for e in range(n_events)}
    for e, _, bids, spreads, quotable, fills in steps:
        resting[e] = []
        bb = [min(b, 98) for b in bids]
        ba = [min(b + s_, 99) for b, s_ in zip(bb, spreads)]
        view = ca.EventView(tuple(range(N)), tuple(bb), tuple(ba), tuple(quotable), (None,) * N, ("",) * N)
        others = sum(ca.event_risk(held[k], resting[k])[1] for k in held if k != e)
        for q in dc.dummy_quotes(view, acfg):
            j = q.bracket
            assert view.quotable[j] and q.edge >= acfg.min_edge - 1e-12
            if q.side == 1:
                assert bb[j] - acfg.max_depth_ticks <= q.price_cents <= min(bb[j] + acfg.improve_ticks, ba[j] - 1)
                assert q.price_cents <= (bb[j] + ba[j]) / 2 - 100 * dc.HALF_SPREAD + 1e-9
            else:
                assert max(ba[j] - acfg.improve_ticks, bb[j] + 1) <= q.price_cents <= ba[j] + acfg.max_depth_ticks
                assert q.price_cents >= (bb[j] + ba[j]) / 2 + 100 * dc.HALF_SPREAD - 1e-9
        chosen = ca.select_orders_live(dc.dummy_quotes(view, acfg), held[e], resting[e], acfg, others, pcap)
        resting[e] = [(q.bracket, q.side, size, q.price_cents) for q, size in chosen]
        assert sum(ca.event_risk(held[k], resting[k])[1] for k in held) <= pcap
        for o, f in zip(list(resting[e]), fills):
            if not f:
                continue
            before = ca.event_risk(held[e], resting[e])[1]
            held[e] = held[e].add(*o)
            resting[e].remove(o)
            h_wc, cons = ca.event_risk(held[e], resting[e])
            assert h_wc <= cap and cons <= before
        assert sum(ca.event_risk(held[k], resting[k])[1] for k in held) <= pcap


def test_zz_compa_proof_count():
    assert len(PROOFS) >= 1 + 10 + 3, PROOFS
    print(f"challenger Z3 obligations discharged: {len(PROOFS)}")
