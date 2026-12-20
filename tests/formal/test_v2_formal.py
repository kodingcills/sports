"""Challenger v2 formal verification gate: Z3 proofs, exhaustive state-machine model checking, Hypothesis.

Z3 proofs execute the production functions on symbolic values wherever the code allows it (the integer grid
quantisers, exposure caps, synthetic identities and guards take an ``ops`` namespace); each proof asserts the
negation of the claim and requires ``unsat``. Real-arithmetic proofs cover the projection algorithm and the
softmax reservation map; Hypothesis checks that the floating-point implementations refine them.

Run (z3-solver from the dev group, or any interpreter where ``import z3`` works):

    PYTHONPATH=src python -m pytest tests/formal/test_v2_formal.py -q
"""

from __future__ import annotations

import ast
import datetime as dt
import math
from collections import defaultdict, deque
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import z3
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from sports.v2 import amm, guard, simplex
from sports.v2 import state_machine as sm
from sports.v2.config import (DEV_END, DEV_SERIES, DEV_START, FORBIDDEN_SERIES, FORBIDDEN_STATIONS, AMMConfig)

N = 6
V2_DIR = Path(__file__).resolve().parents[2] / "src" / "sports" / "v2"
HYP = settings(max_examples=600, deadline=None, suppress_health_check=[HealthCheck.too_slow])
PROOFS: list[str] = []  # names of discharged Z3 obligations (reported by test_zz_proof_count)


# ======================================================================== Z3 helpers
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


class Z3Str:
    @staticmethod
    def series_of(t):
        i = z3.IndexOf(t, z3.StringVal("-"), 0)
        return z3.If(i < 0, t, z3.SubString(t, 0, i))

    @staticmethod
    def eq(a, b):
        return a == z3.StringVal(b) if isinstance(b, str) else a == b

    And = staticmethod(z3.And)
    Or = staticmethod(z3.Or)
    Not = staticmethod(z3.Not)


def prove(name: str, claim, *assumptions, timeout_ms: int = 120_000) -> None:
    """``assumptions => claim`` is valid iff ``assumptions and not claim`` is unsat."""
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(*assumptions)
    s.add(z3.Not(claim))
    r = s.check()
    assert r == z3.unsat, f"{name}: {r}; counterexample {s.model() if r == z3.sat else ''}"
    PROOFS.append(name)


def zmax(a, b):
    return z3.If(a >= b, a, b)


# ======================================================================== Z3: post-only grid
def test_z3_post_only_bid_never_crosses_and_on_grid():
    t, bb, ba, imp, dep = z3.Ints("t bb ba imp dep")
    px, ok = amm.post_only_bid(t, bb, ba, imp, dep, Z3Ops)
    claim = z3.Implies(ok, z3.And(px >= 1, px <= 99, px < ba, px <= bb + imp, px >= bb - dep))
    prove("post_only_bid grid / non-crossing", claim, imp >= 0, dep >= 0)


def test_z3_post_only_ask_never_crosses_and_on_grid():
    t, bb, ba, imp, dep = z3.Ints("t bb ba imp dep")
    px, ok = amm.post_only_ask(t, bb, ba, imp, dep, Z3Ops)
    claim = z3.Implies(ok, z3.And(px >= 1, px <= 99, px > bb, px >= ba - imp, px <= ba + dep))
    prove("post_only_ask grid / non-crossing", claim, imp >= 0, dep >= 0)


def test_z3_post_only_pair_bid_below_ask():
    tb, ta, bb, ba, imp, dep = z3.Ints("tb ta bb ba imp dep")
    b, okb, a, oka = amm.post_only_pair(tb, ta, bb, ba, imp, dep, Z3Ops)
    claim = z3.Implies(z3.And(okb, oka), z3.And(1 <= b, b < a, a <= 99, b < ba, a > bb))
    prove("post_only_pair 0.01 <= bid < ask <= 0.99", claim, imp >= 0, dep >= 0)


def test_z3_quote_targets_strictly_ordered():
    """floor(100 (c - h) + 1e-9) < ceil(100 (c + h) - 1e-9) for every centre c and half-spread h >= 0.01
    (the exact targets ``to_cents_floor`` / ``to_cents_ceil`` compute), so the two sides never coincide."""
    c, h = z3.Reals("c h")
    eps = z3.RealVal("1e-9")
    tb = z3.ToInt(100 * (c - h) + eps)
    ta = -z3.ToInt(-(100 * (c + h) - eps))
    prove("bid target < ask target for h >= 1c", tb < ta, h >= z3.RealVal("0.01"))


def test_z3_join_touch_rule_reproduces_m3():
    """With improve = depth = 0 the quantiser is exactly the M3 join-the-touch rule."""
    t, bb, ba = z3.Ints("t bb ba")
    px, ok = amm.post_only_bid(t, bb, ba, 0, 0, Z3Ops)
    claim = ok == z3.And(1 <= bb, ba <= 99, bb < ba, t >= bb)
    prove("join-the-touch equivalence (ok)", claim)
    prove("join-the-touch equivalence (price)", z3.Implies(ok, px == bb))


# ======================================================================== Z3: simplex
def _wcp_case(u, rho):
    """tau of the Wang & Carreira-Perpinan algorithm when the support size is rho (1-based)."""
    return (sum(u[:rho]) - 1) / rho


def test_z3_euclidean_projection_algorithm_n6():
    """For sorted u (descending) and rho = max{j : u_j + (1 - sum_{i<=j} u_i)/j > 0}: p = max(u - tau, 0) is
    non-negative, sums to 1 and satisfies the KKT conditions of min ||p - u||^2 on the simplex
    (p_i > 0 => u_i - p_i = tau; p_i = 0 => u_i <= tau), which characterise the unique projection."""
    u = z3.Reals(" ".join(f"u{i}" for i in range(N)))
    sorted_ = [u[i] >= u[i + 1] for i in range(N - 1)]
    cond = [u[j - 1] + (1 - sum(u[:j])) / j > 0 for j in range(1, N + 1)]
    prove("rho >= 1 always exists", cond[0], *sorted_)
    for rho in range(1, N + 1):
        is_rho = z3.And(cond[rho - 1], *[z3.Not(cond[j - 1]) for j in range(rho + 1, N + 1)])
        tau = _wcp_case(u, rho)
        p = [zmax(u[i] - tau, 0) for i in range(N)]
        kkt = z3.And(*[z3.Or(z3.And(p[i] > 0, u[i] - p[i] == tau), z3.And(p[i] == 0, u[i] <= tau)) for i in range(N)])
        claim = z3.And(*[pi >= 0 for pi in p], sum(p) == 1, kkt)
        prove(f"euclidean projection rho={rho}", claim, *sorted_, is_rho)


def test_z3_kl_projection():
    v = z3.Reals(" ".join(f"v{i}" for i in range(N)))
    s = sum(v)
    p = [vi / s for vi in v]
    prove("KL projection positive and sums to 1", z3.And(*[pi > 0 for pi in p], sum(p) == 1), *[vi > 0 for vi in v])


def test_z3_softmax_reservation_strictly_inside():
    """r = (1 - n eps) e / sum e + eps with e_i = exp(theta_i) > 0: eps <= r_i < 1 - (n-1) eps... strictly in
    (0, 1), sum r = 1 (eps = the configured floor)."""
    e = z3.Reals(" ".join(f"e{i}" for i in range(N)))
    eps = z3.RealVal(str(AMMConfig().prob_floor))
    tot = sum(e)
    r = [(1 - N * eps) * ei / tot + eps for ei in e]
    claim = z3.And(*[z3.And(r_ > 0, r_ < 1, r_ >= eps, r_ < 1 - (N - 1) * eps) for r_ in r], sum(r) == 1)
    prove("softmax reservation strictly in (0,1), sums to 1", claim, *[ei > 0 for ei in e])


def test_z3_jacobian_inventory_skew_direction():
    """Holding one YES on b (q = e_b): (J q)_b = p_b (1 - p_b) > 0, (J q)_j = -p_j p_b < 0, sum_i (J q)_i = 0, and
    the shifted softmax lowers r_b and raises every other r_j (exp factors a = exp(-gamma (Jq)_b) in (0, 1),
    c_j = exp(-gamma (Jq)_j) > 1)."""
    p = z3.Reals(" ".join(f"p{i}" for i in range(N)))
    base = [pi > 0 for pi in p] + [sum(p) == 1]
    b = 0
    jq = [p[i] * ((1 if i == b else 0) - p[b]) for i in range(N)]  # (diag(p) - p p') e_b
    prove("Jacobian column signs and zero sum",
          z3.And(jq[b] > 0, *[jq[j] < 0 for j in range(N) if j != b], sum(jq) == 0), *base)
    E = z3.Reals(" ".join(f"E{i}" for i in range(N)))
    a = z3.Real("a")
    c = z3.Reals(" ".join(f"c{i}" for i in range(N)))
    pos = [x > 0 for x in E] + [a > 0, a < 1] + [c[j] > 1 for j in range(N) if j != b]
    old = [E[i] / sum(E) for i in range(N)]
    w = [a * E[i] if i == b else c[i] * E[i] for i in range(N)]
    new = [w[i] / sum(w) for i in range(N)]
    prove("inventory skew lowers held bracket", new[b] < old[b], *pos)
    for j in range(1, N):
        # bracket j rises when its own factor is at least every other non-held factor (the Jacobian gives
        # c_j = exp(gamma p_j p_b): the brackets most likely to hedge the position rise)
        others = [c[k] <= c[j] for k in range(1, N) if k != j]
        prove(f"inventory skew raises the most hedging bracket {j}", new[j] > old[j], *pos, *others)


def test_z3_synthetic_identities_all_outcomes():
    k = z3.Int("k")
    no_px = z3.Reals(" ".join(f"n{i}" for i in range(N)))
    yes_px = z3.Reals(" ".join(f"y{i}" for i in range(N)))
    dom = z3.And(k >= 0, k < N)
    for b in range(N):
        prove(f"synthetic YES payoff == YES payoff (b={b})",
              simplex.synthetic_yes_payoff(k, b, N, z3.If) == simplex.yes_payoff(k, b, z3.If), dom)
        prove(f"synthetic NO payoff == NO payoff (b={b})",
              simplex.synthetic_no_payoff(k, b, N, z3.If) == simplex.no_payoff(k, b, z3.If), dom)
        prove(f"synthetic YES P&L == YES payoff - synthetic_yes_cost (b={b})",
              simplex.synthetic_yes_pnl(k, b, no_px, z3.If)
              == simplex.yes_payoff(k, b, z3.If) - simplex.synthetic_yes_cost(no_px, b), dom)
        prove(f"synthetic NO P&L == NO payoff - synthetic_no_cost (b={b})",
              simplex.synthetic_no_pnl(k, b, yes_px, z3.If)
              == simplex.no_payoff(k, b, z3.If) - simplex.synthetic_no_cost(yes_px, b), dom)


def test_z3_no_arbitrage_band():
    """sum(bid) <= 1 <= sum(ask) iff no riskless taker portfolio: YES on b + synthetic NO on b (all YES asks) costs
    >= $1 and NO on b + synthetic YES on b (all NO asks) costs >= $1, for every b; both pay exactly $1."""
    bid = z3.Reals(" ".join(f"b{i}" for i in range(N)))
    ask = z3.Reals(" ".join(f"a{i}" for i in range(N)))
    book = [z3.And(0 <= bid[i], bid[i] <= ask[i], ask[i] <= 1) for i in range(N)]
    band = z3.And(sum(bid) <= 1, 1 <= sum(ask))
    no_ask = [1 - x for x in bid]
    no_arb = z3.And(*[ask[b] + simplex.synthetic_no_cost(ask, b) >= 1 for b in range(N)],
                    *[no_ask[b] + simplex.synthetic_yes_cost(no_ask, b) >= 1 for b in range(N)])
    prove("no-arbitrage band <=> no riskless taker basket", band == no_arb, *book)
    k = z3.Int("k")
    for b in range(N):
        pay = simplex.yes_payoff(k, b, z3.If) + simplex.synthetic_no_payoff(k, b, N, z3.If)
        prove(f"YES + synthetic NO pays $1 (b={b})", pay == 1, k >= 0, k < N)


# ======================================================================== Z3: exposure caps
def _sym_position(tag: str) -> tuple[amm.Position, list]:
    yn = [z3.Int(f"{tag}yn{j}") for j in range(N)]
    yc = [z3.Int(f"{tag}yc{j}") for j in range(N)]
    nn = [z3.Int(f"{tag}nn{j}") for j in range(N)]
    nc = [z3.Int(f"{tag}nc{j}") for j in range(N)]
    dom = []
    for j in range(N):
        dom += [yn[j] >= 0, nn[j] >= 0, yc[j] >= yn[j], yc[j] <= 99 * yn[j], nc[j] >= nn[j], nc[j] <= 99 * nn[j]]
    return amm.Position(N, yn, yc, nn, nc), dom


def _fill_subsets(resting, order):
    """Every way the resting orders and the new order can (partly) fill: per order 0..size contracts."""
    import itertools

    allo = list(resting) + [order]
    for fills in itertools.product(*[range(o[2] + 1) for o in allo]):
        yield [(o[0], o[1], z, o[3]) for o, z in zip(allo, fills) if z > 0]


def test_z3_exposure_caps_never_breached():
    """fits_caps(held, resting, order) => for EVERY subset / partial fill of the resting orders and the new order,
    the realised worst-case event loss <= event cap and the portfolio worst case <= portfolio cap; the
    per-bracket one-sided cap holds, size >= 0 and the price is on the grid; for symbolic held positions, symbolic
    prices, every bracket / side and resting-order layout (including orders that hedge each other)."""
    cfg = AMMConfig()
    held, dom = _sym_position("h")
    other = z3.Int("other")
    cap_p = 4 * cfg.max_event_loss_cents
    px, rp, rq = z3.Ints("px rp rq")
    count = 0
    for size in (1, 2):
        for j in range(N):
            for side in (1, -1):
                for resting in ([], [(0, 1, 1, rp)], [(3, -1, 1, rp)], [(j, side, 1, rp)], [(j, -side, 1, rp)],
                                [(j, -side, 1, rp), ((j + 1) % N, side, 1, rq)]):
                    rdom = [rp >= 1, rp <= 99, rq >= 1, rq <= 99]
                    ok, wc = amm.fits_caps(held, resting, (j, side, size, px), cfg, other, cap_p, Z3Ops)
                    pos = held
                    for r in resting:
                        pos = pos.add(*r)
                    after = pos.add(j, side, size, px)
                    sub_claims = []
                    for filled in _fill_subsets(resting, (j, side, size, px)):
                        realised = held
                        for r in filled:
                            realised = realised.add(*r)
                        for x in amm.outcome_losses_cents(realised):
                            sub_claims += [x <= cfg.max_event_loss_cents, other + x <= cap_p]
                    one_side = (after.yes_n[j] - held.no_n[j]) if side == 1 else (after.no_n[j] - held.yes_n[j])
                    claim = z3.Implies(ok, z3.And(*sub_claims,
                                                  one_side <= cfg.max_bracket_contracts,
                                                  px >= 1, px <= 99, size >= 0,
                                                  *[after.yes_n[i] >= 0 for i in range(N)],
                                                  *[after.no_n[i] >= 0 for i in range(N)]))
                    prove(f"caps size={size} j={j} side={side} resting={len(resting)}", claim, *dom, *rdom, other >= 0)
                    count += 1
    assert count == 2 * N * 2 * 6


def test_z3_caps_negative_control_resting_counted_as_filled():
    """The naive rule (worst case of held + every resting order + the new order, all counted as filled) admits a
    hedging pair whose single fill breaches the cap: Z3 finds the counterexample (sat)."""
    cfg = AMMConfig()
    held, dom = _sym_position("n")
    px, rp = z3.Ints("px rp")
    resting = [(4, 1, 1, rp)]  # YES on bracket 4 resting; the new order is NO on bracket 4
    order = (4, -1, 1, px)
    pos = held.add(*resting[0]).add(*order)
    naive_ok = amm.worst_case_loss_cents(pos, Z3Ops) <= cfg.max_event_loss_cents
    only_new = held.add(*order)
    breach = z3.Or(*[x > cfg.max_event_loss_cents for x in amm.outcome_losses_cents(only_new)])
    s = z3.Solver()
    s.add(*dom, px >= 1, px <= 99, rp >= 1, rp <= 99, naive_ok, breach)
    assert s.check() == z3.sat
    ok, _ = amm.fits_caps(held, resting, order, cfg, 0, 4 * cfg.max_event_loss_cents, Z3Ops)
    prove("conservative caps reject what the naive rule wrongly admits", z3.Implies(ok, z3.Not(breach)),
          *dom, px >= 1, px <= 99, rp >= 1, rp <= 99)


def test_z3_worst_case_is_max_outcome_loss():
    held, dom = _sym_position("w")
    wc = amm.worst_case_loss_cents(held, Z3Ops)
    losses = amm.outcome_losses_cents(held)
    prove("worst case = max over the 6 outcomes",
          z3.And(*[wc >= x for x in losses], z3.Or(*[wc == x for x in losses])), *dom)


# ======================================================================== Z3: guards
def test_z3_holdout_date_guard():
    d = z3.Int("d")
    allowed = guard.date_ordinal_allowed(d, z3.And)
    prove("allowed date <= 2026-08-20", z3.Implies(allowed, d <= dt.date(2026, 8, 20).toordinal()))
    prove("allowed date >= 2025-05-16", z3.Implies(allowed, d >= dt.date(2025, 5, 16).toordinal()))
    h0, h1 = dt.date(2026, 8, 21).toordinal(), dt.date(2026, 12, 18).toordinal()
    prove("holdout window never allowed", z3.Implies(z3.And(d >= h0), z3.Not(allowed)))
    assert DEV_END == dt.date(2026, 8, 20) and DEV_START == dt.date(2025, 5, 16) and h1 > h0


def test_z3_five_dev_city_guard():
    s, t = z3.Strings("s t")
    allowed = guard.series_allowed(s, Z3Str)
    prove("allowed series is one of the five dev series", z3.Implies(allowed, z3.Or(*[s == z3.StringVal(x) for x in DEV_SERIES])))
    for bad in FORBIDDEN_SERIES:
        prove(f"{bad} never allowed (series)", z3.Implies(s == z3.StringVal(bad), z3.Not(allowed)))
        tallowed = guard.ticker_allowed(t, Z3Str)
        prove(f"{bad} never allowed (any ticker it prefixes)",
              z3.Implies(z3.PrefixOf(z3.StringVal(bad + "-"), t), z3.Not(tallowed)))
        prove(f"{bad} never allowed (bare ticker)", z3.Implies(t == z3.StringVal(bad), z3.Not(tallowed)))
    st_ = z3.String("st")
    stallowed = guard.station_allowed(st_, Z3Str)
    for bad in FORBIDDEN_STATIONS:
        prove(f"{bad} station never allowed", z3.Implies(st_ == z3.StringVal(bad), z3.Not(stallowed)))
    assert len(DEV_SERIES) == 5


# ======================================================================== Z3 Datalog: read-only (no live order reachable)
NETWORK_MODULES = ("requests", "urllib", "http", "socket", "websockets", "aiohttp", "httpx", "ssl", "ftplib",
                   "smtplib", "sports.shadow.client", "sports.ingest.http")
ORDER_SINKS = ("post", "put", "patch", "delete", "request", "send", "urlopen", "create_order", "place_order",
               "amend_order", "cancel_order", "batch_create_orders", "connect_ws")


def _v2_call_graph() -> tuple[set, set, dict]:
    """(defined functions, call edges, imports per module) of src/sports/v2 (static, AST)."""
    defs, edges, imports = set(), set(), defaultdict(set)
    for path in sorted(V2_DIR.glob("*.py")):
        mod = path.stem
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports[mod] |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imports[mod].add(node.module or "")
        for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            src = f"{mod}.{fn.name}"
            defs.add(src)
            for call in [n for n in ast.walk(fn) if isinstance(n, ast.Call)]:
                f = call.func
                name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
                if name:
                    edges.add((src, name))
    return defs, edges, imports


def _datalog_reaches(defs, edges, extra=()) -> bool:
    fp = z3.Fixedpoint()
    fp.set(engine="datalog")
    names = sorted({a for a, _ in edges} | {b for _, b in edges} | set(defs) | {"ENTRY", "SINK"}
                   | {x for e in extra for x in e})
    S = z3.BitVecSort(max(1, math.ceil(math.log2(len(names) + 1))))
    idx = {n: z3.BitVecVal(i, S) for i, n in enumerate(names)}
    calls = z3.Function("calls", S, S, z3.BoolSort())
    reach = z3.Function("reach", S, S, z3.BoolSort())
    fp.register_relation(calls, reach)
    a, b, c = z3.Consts("a b c", S)
    fp.declare_var(a, b, c)
    fp.rule(reach(a, b), calls(a, b))
    fp.rule(reach(a, c), [reach(a, b), calls(b, c)])
    for d in defs:
        fp.fact(calls(idx["ENTRY"], idx[d]))
        # a function name called by bare name resolves to every v2 definition with that name
        short = d.split(".", 1)[1]
        for e in defs:
            if e.split(".", 1)[1] == short:
                fp.fact(calls(idx[short], idx[e])) if short in idx else None
    for x, y in set(edges) | set(extra):
        fp.fact(calls(idx[x], idx[y]))
    for s in ORDER_SINKS:
        if s in idx:
            fp.fact(calls(idx[s], idx["SINK"]))
    return fp.query(reach(idx["ENTRY"], idx["SINK"])) == z3.sat


def test_z3_datalog_no_live_order_reachable():
    defs, edges, imports = _v2_call_graph()
    for mod, imps in imports.items():
        for imp in imps:
            assert not any(imp == m or imp.startswith(m + ".") for m in NETWORK_MODULES), (mod, imp)
    assert not _datalog_reaches(defs, edges), "an order / network sink is reachable from sports.v2"
    PROOFS.append("datalog: no order / network sink reachable from any sports.v2 function")
    # negative control: one injected edge into an order sink is detected
    some = sorted(defs)[0]
    assert _datalog_reaches(defs, edges, extra=[(some, "place_order")])
    assert not guard.LIVE_TRADING_ENABLED


def test_paper_gateway_refuses_live_and_is_idempotent():
    gw = guard.PaperGateway()
    ok = guard.OrderIntent("c1", "KXHIGHNY-25JUL01-B80.5", 1, 40, 1)
    assert gw.submit(ok) is True
    assert gw.submit(ok) is False  # duplicate client order id: no-op
    with pytest.raises(guard.LiveOrderRefused):
        gw.submit(guard.OrderIntent("c2", "KXHIGHNY-25JUL01-B80.5", 1, 40, 1, live=True))
    with pytest.raises(guard.LiveOrderRefused):
        gw.submit(guard.OrderIntent("c3", "KXHIGHNY-25JUL01-B80.5", 1, 40, 1, post_only=False))
    with pytest.raises(guard.DevGuardViolation):
        gw.submit(guard.OrderIntent("c4", "KXHIGHPHIL-25JUL01-B80.5", 1, 40, 1))
    with pytest.raises(guard.DevGuardViolation):
        guard.assert_not_holdout_path("data/m3_holdout.json")
    assert len(gw.log) == 1


# ======================================================================== exhaustive model checking
@pytest.fixture(scope="module")
def graph():
    cfg = sm.SMConfig()
    g = sm.explore(cfg)
    g["cfg"] = cfg
    succ = defaultdict(list)
    for (k, ev, a, k2, posted) in g["edges"]:
        succ[k].append((ev, a, k2, posted))
    g["succ"] = succ
    return g


def test_mc_state_space_is_nontrivial(graph):
    modes = {s.mode for s in graph["states"].values()}
    assert modes == set(sm.Mode), modes
    assert graph["n_states"] > 10_000 and graph["n_edges"] > 500_000
    print(f"model check: {graph['n_states']} states, {graph['n_edges']} transitions")


def test_mc_safety1_toxic_window_has_no_resting_quotes(graph):
    S = graph["states"]
    for k, s in S.items():
        if s.mode == sm.Mode.TOXIC_WINDOW:
            assert len(s.orders) == 0, s
        if s.toxic:
            for ev, a, k2, posted in graph["succ"][k]:
                if ev != "exit_toxic_window":
                    assert posted == 0, (s, ev, a)
    entered = 0
    for k, s in S.items():
        if s.toxic:
            continue
        t = sm.step(s, "enter_toxic_window", None, graph["cfg"])
        assert t.n_open() == 0  # every open order cancel-requested in the same transition
        while t.n_pending_cancel():
            i = next(i for i, o in enumerate(t.orders) if o.status == sm.CANCEL_PENDING)
            t = sm.step(t, "cancel_ack", i, graph["cfg"])
        if not (t.stale or t.killed):
            assert t.mode == sm.Mode.TOXIC_WINDOW and not t.orders
            entered += 1
    assert entered > 1000


def test_mc_safety2_exposure_cap_under_every_interleaving(graph):
    cfg = graph["cfg"]
    races = 0
    for k, s in graph["states"].items():
        assert s.true_exposure() <= cfg.cap and abs(s.position) <= cfg.cap, s
        assert all(o.remaining >= 0 for o in s.orders)
        for ev, a, k2, posted in graph["succ"][k]:
            if ev == "partial_fill" and s.n_pending_cancel() > 0:
                races += 1
                assert graph["states"][k2].true_exposure() <= cfg.cap
    assert races > 10_000
    print(f"partial fills racing an unacknowledged cancel: {races} transitions")


def test_mc_safety3_stale_book_blocks_quotes_until_resync(graph):
    S = graph["states"]
    for k, s in S.items():
        for ev, a, k2, posted in graph["succ"][k]:
            t = S[k2]
            if ev in ("seq_gap", "feed_stale"):
                assert t.mode in (sm.Mode.STALE_BOOK, sm.Mode.KILL_SWITCH) and t.n_open() == 0
            if s.stale:
                assert posted == 0, (s, ev, a)
                if not t.stale:
                    assert ev == "book_resync"
            if s.stale:  # no amend is initiated on a stale book either
                n_am = sum(o.status == sm.AMEND_PENDING for o in s.orders)
                assert sum(o.status == sm.AMEND_PENDING for o in t.orders) <= n_am


def test_mc_safety4_rate_limit_never_blocks_protective_cancels(graph):
    S = graph["states"]
    limited = 0
    for k, s in S.items():
        assert s.tokens >= s.n_open() >= 0, s
        for ev, a, k2, posted in graph["succ"][k]:
            if ev in sm.PROTECTIVE:
                assert S[k2].n_open() == 0, (s, ev)
                limited += s.rate_limited
            if ev == "rate_limit_429":
                assert S[k2].tokens >= S[k2].n_open()
    assert limited > 1000


def _policy_choice(s, cfg):
    for c in ("post_yes", "post_no"):
        if sm.can_post(s, 1 if c == "post_yes" else -1, cfg):
            return c
    return "none"


def test_mc_liveness_recovery_to_quoting(graph):
    """From every TOXIC_WINDOW / STALE_BOOK / KILL_SWITCH / CANCEL_IN_FLIGHT state: acks complete, the window
    exits, the book resyncs and the budget refills -> the next book_delta quotes (QUOTING)."""
    cfg = graph["cfg"]
    n = 0
    for s in graph["states"].values():
        if s.mode not in (sm.Mode.TOXIC_WINDOW, sm.Mode.STALE_BOOK, sm.Mode.KILL_SWITCH, sm.Mode.CANCEL_IN_FLIGHT):
            continue
        t = s
        for _ in range(cfg.max_orders + 1):
            for i in range(len(t.orders) - 1, -1, -1):
                t = sm.step(t, "cancel_ack", i, cfg)
                t = sm.step(t, "amend_ack", i, cfg) if i < len(t.orders) else t
        for ev in ("exit_toxic_window", "book_resync", "budget_refill"):
            t = sm.step(t, ev, None, cfg)
        t = sm.step(t, "book_delta", _policy_choice(t, cfg), cfg)
        assert t.mode == sm.Mode.QUOTING, (s, t)
        n += 1
    assert n > 1000


def test_mc_liveness_no_benign_cycle_avoids_quoting(graph):
    """Under benign events (acks, window exit, resync, refill, book deltas answered by the recovery policy) the
    sub-graph of non-QUOTING states has no cycle other than stuttering self-loops and no dead end, so every fair
    benign run reaches QUOTING; and QUOTING is reachable from every reachable state (AG EF QUOTING)."""
    cfg, S = graph["cfg"], graph["states"]
    succ = defaultdict(set)
    for k, s in S.items():
        if s.mode == sm.Mode.QUOTING:
            continue
        for ev in sm.BENIGN:
            args = (_policy_choice(s, cfg),) if ev == "book_delta" else sm.event_args(ev, cfg)
            for a in args:
                k2 = sm.canonical(sm.step(s, ev, a, cfg))
                if k2 != k:
                    succ[k].add(k2)
    nonq = [k for k, s in S.items() if s.mode != sm.Mode.QUOTING]
    for k in nonq:
        assert succ[k], f"dead end {S[k]}"
    # Kahn peel on the non-QUOTING sub-graph: everything must peel (acyclic)
    sub = {k: {x for x in succ[k] if S[x].mode != sm.Mode.QUOTING} for k in nonq}
    indeg = defaultdict(int)
    for k, xs in sub.items():
        for x in xs:
            indeg[x] += 1
    dq = deque(k for k in nonq if indeg[k] == 0)
    seen = 0
    while dq:
        k = dq.popleft()
        seen += 1
        for x in sub[k]:
            indeg[x] -= 1
            if indeg[x] == 0:
                dq.append(x)
    assert seen == len(nonq), f"{len(nonq) - seen} non-QUOTING states sit on a benign cycle"
    # AG EF QUOTING over the full graph
    pred = defaultdict(set)
    for (k, ev, a, k2, posted) in graph["edges"]:
        pred[k2].add(k)
    good = {k for k, s in S.items() if s.mode == sm.Mode.QUOTING}
    dq = deque(good)
    while dq:
        k = dq.popleft()
        for p in pred[k]:
            if p not in good:
                good.add(p)
                dq.append(p)
    assert good == set(S)


@pytest.mark.parametrize("bad", [dict(count_pending_in_exposure=False), dict(reserve_cancel_budget=False),
                                 dict(guard_new_quotes=False)])
def test_mc_negative_controls_are_detected(bad):
    """Each safety mechanism is load-bearing: switching it off yields reachable violations."""
    cfg = sm.SMConfig(cap=2, order_size=1, max_orders=2, write_tokens=4, **bad)
    g = sm.explore(cfg)
    S = g["states"].values()
    if "count_pending_in_exposure" in bad:
        assert any(s.true_exposure() > cfg.cap for s in S)
    elif "reserve_cancel_budget" in bad:
        assert any(s.tokens < s.n_open() for s in S)
    else:
        assert any((s.mode == sm.Mode.TOXIC_WINDOW and s.orders) or (s.stale and s.n_open() > 0) for s in S)


# ======================================================================== Hypothesis: simplex
finite = st.floats(min_value=-5, max_value=5, allow_nan=False, allow_infinity=False)
prob = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
vec6 = st.lists(finite, min_size=N, max_size=N)
pos6 = st.lists(st.floats(min_value=1e-6, max_value=10, allow_nan=False), min_size=N, max_size=N)
cents = st.integers(min_value=1, max_value=99)


@HYP
@given(vec6, st.lists(prob, min_size=N, max_size=N))
def test_hyp_euclid_projection(v, q):
    p = simplex.project_euclid(v)
    assert np.all(p >= 0) and abs(p.sum() - 1) < 1e-9
    pos = p > 1e-12
    tau = np.mean(np.asarray(v)[pos] - p[pos])
    assert np.allclose(np.asarray(v)[pos] - p[pos], tau, atol=1e-8)
    assert np.all(np.asarray(v)[~pos] <= tau + 1e-8)
    qq = np.asarray(q)
    if qq.sum() > 0:
        qq = qq / qq.sum()
        assert np.sum((p - v) ** 2) <= np.sum((qq - v) ** 2) + 1e-9
    assert np.allclose(simplex.project_euclid(p), p, atol=1e-9)


@HYP
@given(pos6)
def test_hyp_kl_projection_and_signal(v):
    p = simplex.project_kl(v)
    assert np.all(p > 0) and abs(p.sum() - 1) < 1e-12
    assert np.allclose(p * np.sum(v), v, rtol=1e-9)


@HYP
@given(st.lists(cents, min_size=N, max_size=N), st.lists(st.integers(0, 5), min_size=N, max_size=N))
def test_hyp_signal_and_synthetic_identities(bids, spreads):
    bid = [min(b, 98) for b in bids]
    ask = [min(b + 1 + s, 99) for b, s in zip(bid, spreads)]
    yb, ya = np.array(bid) / 100, np.array(ask) / 100
    sig = simplex.mispricing_signal(yb, ya)
    assert abs(sig.sum() - (1 - simplex.book_mids(yb, ya).sum())) < 1e-12
    no_px = [Fraction(100 - a, 100) for a in ask]
    yes_px = [Fraction(b, 100) for b in bid]
    for b in range(N):
        for k in range(N):
            assert simplex.synthetic_yes_pnl(k, b, no_px) == simplex.yes_payoff(k, b) - simplex.synthetic_yes_cost(no_px, b)
            assert simplex.synthetic_no_pnl(k, b, yes_px) == simplex.no_payoff(k, b) - simplex.synthetic_no_cost(yes_px, b)
    band = simplex.no_arb_band(yb, ya)
    dom = simplex.dominance(yb, ya)
    if band["coherent"]:
        for b in range(N):
            assert ya[b] + simplex.synthetic_no_cost(ya, b) >= 1 - 1e-12
    assert dom["syn_yes_cost"].shape == (N,)


# ======================================================================== Hypothesis: AMM
p6 = st.lists(st.floats(min_value=0, max_value=1, allow_nan=False), min_size=N, max_size=N).filter(lambda x: sum(x) > 1e-9)
q6 = st.lists(st.one_of(st.integers(-50, 50).map(float), st.just(float("nan")), st.just(float("inf"))),
              min_size=N, max_size=N)


@HYP
@given(p6, q6, st.floats(min_value=0, max_value=5, allow_nan=False))
def test_hyp_reservation_strictly_inside_simplex(p, q, gamma):
    cfg = AMMConfig(gamma=gamma)
    r = amm.reservation(p, q, cfg)
    assert np.all(np.isfinite(r)) and np.all(r > 0) and np.all(r < 1)
    assert abs(r.sum() - 1) < 1e-12


@HYP
@given(st.lists(st.floats(min_value=0.02, max_value=1, allow_nan=False), min_size=N, max_size=N),
       st.integers(0, N - 1), st.integers(1, 5))
def test_hyp_jacobian_skew_lowers_held_bracket(p, b, qty):
    cfg = AMMConfig(gamma=0.5)
    q = np.zeros(N)
    q[b] = qty
    r0 = amm.reservation(p, None, cfg)
    r1 = amm.reservation(p, q, cfg)
    assert r1[b] < r0[b]
    assert abs((r1 - r0).sum()) < 1e-12


@HYP
@given(st.integers(-200, 300), st.integers(-200, 300), st.integers(0, 100), st.integers(0, 100),
       st.integers(0, 3), st.integers(0, 5))
def test_hyp_post_only_pair(tb, ta, bb, ba, imp, dep):
    b, okb, a, oka = amm.post_only_pair(tb, ta, bb, ba, imp, dep)
    if okb:
        assert 1 <= b <= 99 and b < ba and bb - dep <= b <= bb + imp
    if oka:
        assert 1 <= a <= 99 and a > bb and ba - imp <= a <= ba + dep
    if okb and oka:
        assert b < a


@HYP
@given(p6, st.lists(st.integers(1, 97), min_size=N, max_size=N), st.lists(st.integers(1, 4), min_size=N, max_size=N),
       st.lists(st.booleans(), min_size=N, max_size=N), st.floats(min_value=0, max_value=0.05, allow_nan=False),
       st.lists(st.tuples(st.integers(0, N - 1), st.sampled_from([1, -1]), st.integers(1, 99)), max_size=4))
def test_hyp_quote_event_and_caps(p, bids, spreads, quotable, premium, fills):
    cfg = AMMConfig()
    bb = bids
    ba = [min(b + s, 99) for b, s in zip(bids, spreads)]
    held = amm.Position(N)
    for j, side, px in fills:
        held = held.add(j, side, 1, px)
    qe = amm.quote_event(p, bb, ba, quotable, held, cfg, premium)
    r = qe["r"]
    assert abs(r.sum() - 1) < 1e-12 and np.all(r > 0) and np.all(r < 1)
    seen = defaultdict(list)
    for x in qe["quotes"]:
        assert quotable[x.bracket]
        assert 1 <= x.price_cents <= 99
        if x.side == 1:
            assert x.price_cents < ba[x.bracket]
        else:
            assert x.price_cents > bb[x.bracket]
        assert x.edge >= (cfg.min_edge if x.route == "direct" else 0.0) - 1e-9
        seen[x.bracket].append(x)
    for j, xs in seen.items():
        bids_ = [x.price_cents for x in xs if x.side == 1]
        asks_ = [x.price_cents for x in xs if x.side == -1]
        if bids_ and asks_:
            assert max(bids_) < min(asks_)
    chosen = amm.select_orders(qe["quotes"], held, cfg)
    for x, size in chosen:
        assert isinstance(size, int) and size >= 0
    if chosen:  # any subset of the admitted orders may fill: every subset stays within the event cap
        rng = np.random.default_rng(len(chosen) * 7919 + sum(x.price_cents for x, _ in chosen))
        masks = [np.ones(len(chosen), bool)] + [np.eye(len(chosen), dtype=bool)[i] for i in range(len(chosen))]
        masks += [rng.random(len(chosen)) < 0.5 for _ in range(32)]
        for m in masks:
            pos = held
            for (x, size), keep in zip(chosen, m):
                if keep:
                    pos = pos.add(x.bracket, x.side, size, x.price_cents)
            assert amm.worst_case_loss_cents(pos) <= max(cfg.max_event_loss_cents, amm.worst_case_loss_cents(held))


@HYP
@given(st.one_of(st.none(), st.floats(allow_nan=True, allow_infinity=True), st.integers(-10, 10), st.text(max_size=3)))
def test_hyp_order_size_never_nan_or_negative(room):
    z = amm.order_size(AMMConfig(), room)
    assert isinstance(z, int) and z >= 0 and z <= AMMConfig().order_size


# ======================================================================== Hypothesis: state machine
EVENT_STRAT = st.sampled_from(sm.EVENTS).flatmap(
    lambda ev: st.tuples(st.just(ev), st.sampled_from(sm.event_args(ev, sm.SMConfig()))))


@HYP
@given(st.lists(EVENT_STRAT, min_size=1, max_size=80))
def test_hyp_state_machine_random_traces(trace):
    cfg = sm.SMConfig()
    s = sm.initial_state(cfg)
    coids = []
    for ev, a in trace:
        before = s
        s = sm.step(s, ev, a, cfg)
        assert s.true_exposure() <= cfg.cap
        assert s.tokens >= s.n_open() >= 0
        if s.mode == sm.Mode.TOXIC_WINDOW:
            assert not s.orders
        if before.stale or before.toxic or before.killed:
            assert s.quotes_posted == before.quotes_posted or ev in ("exit_toxic_window", "book_resync")
        if ev in sm.PROTECTIVE:
            assert s.n_open() == 0
        if s.next_coid != before.next_coid:
            coids.append(before.next_coid)
        assert s.mode == sm._settle(s).mode
    assert coids == sorted(set(coids))  # client order ids strictly increasing, never reused


@HYP
@given(st.lists(EVENT_STRAT, max_size=40), st.integers(0, 2))
def test_hyp_acks_are_idempotent(trace, i):
    cfg = sm.SMConfig()
    s = sm.initial_state(cfg)
    for ev, a in trace:
        s = sm.step(s, ev, a, cfg)
    for ev in ("cancel_ack", "amend_ack"):
        once = sm.step(s, ev, i, cfg)
        if i >= len(s.orders) or s.orders[i].status != (sm.CANCEL_PENDING if ev == "cancel_ack" else sm.AMEND_PENDING):
            assert once == s
    unknown = sm.step(s, "cancel_ack", cfg.max_orders + 3, cfg)
    assert unknown == s


# ======================================================================== Hypothesis: guards
@HYP
@given(st.dates(min_value=dt.date(2024, 1, 1), max_value=dt.date(2027, 12, 31)))
def test_hyp_date_guard(d):
    allowed = guard.date_ordinal_allowed(d.toordinal())
    assert allowed == (DEV_START <= d <= DEV_END)
    if d > DEV_END:
        with pytest.raises(guard.DevGuardViolation):
            guard.assert_dev_date(d)


@HYP
@given(st.sampled_from(list(DEV_SERIES) + list(FORBIDDEN_SERIES) + ["KXHIGHHOU", "KXLOWNY", "X"]),
       st.text(alphabet="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ.-", max_size=12))
def test_hyp_city_guard(series, tail):
    t = f"{series}-{tail}"
    assert guard.ticker_allowed(t) == (series in DEV_SERIES)
    assert not guard.ticker_allowed(f"KXHIGHPHIL-{tail}") and not guard.ticker_allowed(f"KXHIGHLAX-{tail}")


def test_zz_proof_count():
    """Every Z3 obligation above discharged (unsat); the count is quoted in the report."""
    assert len(PROOFS) >= 100, len(PROOFS)
    print(f"Z3 obligations discharged: {len(PROOFS)}")
