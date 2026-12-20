"""Release candidate v1.2-a: formal checks of the only new execution code (the fixed-Kelly sizer of the diagnostic
row) and of the wiring of s4 probabilities into Component A.

* Z3: Component A's ``amm.fits_caps`` (production code on symbolic integers) bounds every subset / partial fill
  for order sizes 3..10 (the v2 suite proves sizes 1-2; Kelly sizes reach the depth cap of 10).
* Hypothesis: the sizer's admitted orders are whole contracts in [1, depth cap] whose every fill subset stays within
  the $3.00 event cap and the 3-contract one-sided bracket cap; with no positive edge at fee 0 Kelly sizes nothing;
  Component A's quotes on any probability vector the s4 loader can deliver are post-only and on the 1c grid.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import z3
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from sports.candidate.config import FixedKelly
from sports.candidate.sizing import KellySizer, kelly_sizes
from sports.v2 import amm
from sports.v2.config import AMMConfig

N = 6
HYP = settings(max_examples=600, deadline=None, suppress_health_check=[HealthCheck.too_slow])
PROOFS: list[str] = []


class Z3Ops:
    @staticmethod
    def imin(a, b):
        return z3.If(a <= b, a, b)

    @staticmethod
    def imax(a, b):
        return z3.If(a >= b, a, b)

    ite = staticmethod(z3.If)
    And = staticmethod(z3.And)
    Or = staticmethod(z3.Or)
    Not = staticmethod(z3.Not)


def prove(name: str, claim, *assumptions, timeout_ms: int = 120_000) -> None:
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(*assumptions)
    s.add(z3.Not(claim))
    r = s.check()
    assert r == z3.unsat, f"{name}: {r}; counterexample {s.model() if r == z3.sat else ''}"
    PROOFS.append(name)


def _sym_position(tag: str):
    yn = [z3.Int(f"{tag}yn{j}") for j in range(N)]
    yc = [z3.Int(f"{tag}yc{j}") for j in range(N)]
    nn = [z3.Int(f"{tag}nn{j}") for j in range(N)]
    nc = [z3.Int(f"{tag}nc{j}") for j in range(N)]
    dom = []
    for j in range(N):
        dom += [yn[j] >= 0, nn[j] >= 0, yc[j] >= yn[j], yc[j] <= 99 * yn[j], nc[j] >= nn[j], nc[j] <= 99 * nn[j]]
    return amm.Position(N, yn, yc, nn, nc), dom


def _fill_subsets(orders):
    for fills in itertools.product(*[range(o[2] + 1) for o in orders]):
        yield [(o[0], o[1], z, o[3]) for o, z in zip(orders, fills) if z > 0]


@pytest.mark.parametrize("size", list(range(3, 11)))
def test_z3_caps_hold_for_kelly_sizes(size):
    """fits_caps(held, resting, (j, side, size, px)) => every partial fill of the resting orders and the new order
    keeps the realised event worst case <= $3.00 and the portfolio <= cap; one-sided bracket cap holds."""
    cfg = AMMConfig()
    held, dom = _sym_position("k")
    other = z3.Int("other")
    cap_p = 4 * cfg.max_event_loss_cents
    px, rp, rq = z3.Ints("px rp rq")
    rdom = [rp >= 1, rp <= 99, rq >= 1, rq <= 99, px >= 1, px <= 99, other >= 0]
    for j in range(N):
        for side in (1, -1):
            for resting in ([], [(j, -side, 2, rp)], [((j + 1) % N, side, 1, rq), (j, -side, 1, rp)]):
                order = (j, side, size, px)
                ok, _ = amm.fits_caps(held, resting, order, cfg, other, cap_p, Z3Ops)
                after = held
                for r in list(resting) + [order]:
                    after = after.add(*r)
                claims = []
                for filled in _fill_subsets(list(resting) + [order]):
                    realised = held
                    for r in filled:
                        realised = realised.add(*r)
                    for x in amm.outcome_losses_cents(realised):
                        claims += [x <= cfg.max_event_loss_cents, other + x <= cap_p]
                one_side = (after.yes_n[j] - held.no_n[j]) if side == 1 else (after.no_n[j] - held.yes_n[j])
                prove(f"kelly caps size={size} j={j} side={side} resting={len(resting)}",
                      z3.Implies(ok, z3.And(*claims, one_side <= cfg.max_bracket_contracts)), *dom, *rdom)


# ---------------------------------------------------------------- Hypothesis
probs = st.lists(st.floats(0.001, 1.0), min_size=N, max_size=N).map(lambda v: np.array(v) / np.sum(v))
books = st.lists(st.tuples(st.integers(1, 97), st.integers(1, 6)), min_size=N, max_size=N)
helds = st.lists(st.tuples(st.integers(-1, 1), st.integers(0, 2), st.integers(1, 99)), min_size=0, max_size=4)


def _held(spec):
    pos = amm.Position(N)
    for i, (side, size, px) in enumerate(spec):
        if side != 0 and size > 0:
            pos = pos.add(i % N, side, size, px)
    return pos


@HYP
@given(probs, books, helds, st.floats(0.0, 0.02))
def test_hyp_kelly_sizer_admits_only_capped_whole_contracts(p, book, held_spec, premium):
    cfg = AMMConfig(use_simplex_skew=False, use_router=False)
    bb = np.array([b for b, _ in book])
    ba = np.minimum(bb + np.array([s for _, s in book]), 99)
    held = _held(held_spec)
    if amm.worst_case_loss_cents(held) > cfg.max_event_loss_cents:
        return
    q = amm.quote_event(p, bb, ba, [True] * N, held, cfg, premium)["quotes"]
    k = FixedKelly.from_m4()
    sizer = KellySizer(k)
    chosen = sizer(q, p, held, cfg, 0, None)
    orders = [(x.bracket, x.side, s, x.price_cents) for x, s in chosen]
    for x, s in chosen:
        assert isinstance(s, int) and 1 <= s <= k.depth_cap
        assert 1 <= x.price_cents <= 99 and (x.price_cents < ba[x.bracket] if x.side == 1 else x.price_cents > bb[x.bracket])
    assert amm.conservative_worst_case_cents(held, orders) <= cfg.max_event_loss_cents
    if sum(o[2] for o in orders) <= 8:  # exhaustive fill subsets when small enough
        for filled in _fill_subsets(orders):
            pos = held
            for r in filled:
                pos = pos.add(*r)
            assert amm.worst_case_loss_cents(pos) <= cfg.max_event_loss_cents
    for j in range(N):
        assert held.yes_n[j] + sum(o[2] for o in orders if o[0] == j and o[1] == 1) - held.no_n[j] <= cfg.max_bracket_contracts
        assert held.no_n[j] + sum(o[2] for o in orders if o[0] == j and o[1] == -1) - held.yes_n[j] <= cfg.max_bracket_contracts


@HYP
@given(probs, st.lists(st.integers(0, 30), min_size=N, max_size=N))
def test_hyp_kelly_sizes_nothing_without_edge(p, markup):
    """Fee 0: a YES purchase at price >= p_j and a NO purchase at price >= 1 - p_j have no edge -> size 0."""
    from sports.v2.amm import Quote

    quotes = []
    for j in range(N):
        yes_px = int(np.ceil(p[j] * 100)) + markup[j]          # YES bought at yes_px >= p_j
        no_yes_px = int(np.floor(p[j] * 100)) - markup[j]      # NO bought at 1 - no_yes_px >= 1 - p_j
        if yes_px <= 99:  # off-grid prices are not quotes (clamping them onto the grid would create an edge)
            quotes.append(Quote(j, 1, yes_px, float(p[j]), 0.0, 0, "direct"))
        if no_yes_px >= 1:
            quotes.append(Quote(j, -1, no_yes_px, float(p[j]), 0.0, 0, "direct"))
    for side in (1, -1):
        one_side = [x for x in quotes if x.side == side]
        if one_side:
            assert all(v == 0 for v in kelly_sizes(one_side, p, FixedKelly.from_m4()).values())


def test_fixed_kelly_is_the_frozen_m4_diagnostic():
    k = FixedKelly.from_m4()
    assert (k.bankroll, k.depth_cap, k.fee_rate, k.shrink) == (50.0, 10, 0.0, "none")


def test_zz_candidate_proof_count():
    assert len(PROOFS) == 8 * N * 2 * 3, len(PROOFS)
    print(f"candidate Z3 obligations discharged: {len(PROOFS)}")
